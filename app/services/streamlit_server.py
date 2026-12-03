"""Launch Streamlit with a passive session monitor and a static pause page.

The small, capability-checked factory hook adds one route to Streamlit's
existing ASGI server. Normal health, upload and WebSocket handling is retained.
No Fly token or Fly API access is required inside the application.
"""
from __future__ import annotations

import html
import inspect
import logging
import os
from pathlib import Path
import sys
import threading
import time
from urllib.parse import unquote, urlsplit

from app.services import bo_runner
from app.services.idle_supervisor import HEARTBEAT_PATH_ENV, RUN_ID_ENV

LOGGER = logging.getLogger("compass.sessions")
IDLE_PATH = "/compass-idle"


def probe_capabilities() -> dict:
    """Read-only deployment preflight for the runtime APIs this wrapper uses."""
    import streamlit
    from streamlit.runtime.runtime import Runtime, RuntimeState
    from streamlit.web.server.starlette import starlette_server

    javascript_html = "unsafe_allow_javascript" in inspect.signature(streamlit.html).parameters
    factory = getattr(starlette_server, "create_starlette_app", None)
    route_factory = (callable(factory)
                     and list(inspect.signature(factory).parameters) == ["runtime"])
    session_states = (hasattr(Runtime, "state")
                      and hasattr(RuntimeState, "NO_SESSIONS_CONNECTED")
                      and hasattr(RuntimeState, "ONE_OR_MORE_SESSIONS_CONNECTED"))
    result = {
        "streamlit_version": streamlit.__version__,
        "javascript_html": javascript_html,
        "server_backend": "starlette",
        "route_factory": bool(route_factory),
        "session_states": bool(session_states),
        "supported": bool(javascript_html and route_factory and session_states),
    }
    if not result["supported"]:
        raise RuntimeError(f"Unsupported Streamlit idle-runtime capabilities: {result}")
    return result


def safe_resume_path(value: str | None) -> str:
    """Allow only a local application path; never produce an open redirect."""
    if not isinstance(value, str) or len(value) > 4096:
        return "/"
    decoded = value
    for _ in range(3):
        if (not decoded.startswith("/") or decoded.startswith("//")
                or "\\" in decoded or any(ord(char) < 32 or ord(char) == 127 for char in decoded)):
            return "/"
        try:
            parsed = urlsplit(decoded)
        except ValueError:
            return "/"
        if parsed.scheme or parsed.netloc or parsed.path.rstrip("/") == IDLE_PATH:
            return "/"
        following = unquote(decoded)
        if following == decoded:
            break
        decoded = following
    return value


async def idle_page(request):
    from starlette.responses import HTMLResponse

    resume = html.escape(safe_resume_path(request.query_params.get("return")), quote=True)
    body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MOF COMPASS | Session paused</title><link rel="icon" href="data:,">
<style>body{{font:17px/1.5 system-ui,sans-serif;margin:0;background:#f7f9fc;color:#192539}}
main{{max-width:36rem;margin:12vh auto;padding:2rem}}h1{{font-size:2rem;line-height:1.2}}
a{{display:inline-block;background:#185b98;color:white;padding:.8rem 1.2rem;border-radius:.4rem;text-decoration:none}}
a:focus-visible{{outline:3px solid #192539;outline-offset:4px}}</style></head>
<body><main><h1>Session paused</h1><p>This inactive tab has disconnected so MOF COMPASS can sleep after calculations finish.</p>
<p>Running calculations continue. Saved results are available when you return. Unsaved form entries need to be entered again.</p>
<a href="{resume}">Resume MOF COMPASS</a></main></body></html>"""
    return HTMLResponse(body, headers={
        "Cache-Control": "no-store",
        "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "same-origin",
    })


def install_idle_route() -> None:
    from starlette.routing import Route
    from streamlit.web.server.starlette import starlette_server

    original = starlette_server.create_starlette_app
    if getattr(original, "_compass_idle_route", False):
        return

    def create_with_idle_route(runtime):
        app = original(runtime)
        app.router.routes.insert(0, Route(IDLE_PATH, idle_page, methods=["GET"]))
        return app

    create_with_idle_route._compass_idle_route = True
    starlette_server.create_starlette_app = create_with_idle_route


def publish_sessions(path: Path, run_id: str, stopped: threading.Event) -> None:
    from streamlit import runtime
    from streamlit.runtime.runtime import RuntimeState

    last_error = None
    while not stopped.is_set():
        try:
            state = runtime.get_instance().state if runtime.exists() else RuntimeState.INITIAL
            ready = state in {RuntimeState.NO_SESSIONS_CONNECTED,
                              RuntimeState.ONE_OR_MORE_SESSIONS_CONNECTED}
            bo_runner._atomic_write_json(path, {
                "run_id": run_id, "pid": os.getpid(), "monotonic_at": time.monotonic(),
                "ready": ready,
                "connected": state == RuntimeState.ONE_OR_MORE_SESSIONS_CONNECTED,
                "state": state.value,
            })
            last_error = None
        except Exception as exc:
            if type(exc) != last_error:
                LOGGER.exception("Unable to publish Streamlit session state; idle stop is disabled until recovery")
                last_error = type(exc)
        stopped.wait(0.5)


def main(argv: list[str] | None = None) -> int:
    capabilities = probe_capabilities()
    install_idle_route()
    heartbeat = os.environ.get(HEARTBEAT_PATH_ENV)
    run_id = os.environ.get(RUN_ID_ENV)
    if not heartbeat or not run_id:
        raise RuntimeError("Start Streamlit through app.services.idle_supervisor.")
    LOGGER.info("Idle runtime capabilities: %s", capabilities)
    stopped = threading.Event()
    monitor = threading.Thread(target=publish_sessions,
                               args=(Path(heartbeat), run_id, stopped), daemon=True)
    monitor.start()
    from streamlit.web import cli

    args = argv if argv is not None else [
        "run", "app/streamlit_app.py", "--server.port", os.environ.get("PORT", "8501"),
        "--server.address", "0.0.0.0", "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ]
    try:
        cli.main(args=args, prog_name="streamlit", standalone_mode=False)
    finally:
        stopped.set()
        monitor.join(timeout=2)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    raise SystemExit(main(sys.argv[1:] or None))
