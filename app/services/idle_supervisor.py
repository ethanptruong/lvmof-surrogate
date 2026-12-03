"""Stop the web machine only after browsers and durable workers are idle.

Fly must use auto_start_machines=true, auto_stop_machines="off", and an
on-failure restart policy. Proxy traffic alone does not describe a detached
calculation. This supervisor exits successfully only for an intentional idle
stop (or an external shutdown), so a server failure still restarts the machine.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from filelock import FileLock, Timeout

from app.services import bo_runner

LOGGER = logging.getLogger("compass.idle")
HEARTBEAT_PATH_ENV = "COMPASS_RUNTIME_HEARTBEAT_PATH"
RUN_ID_ENV = "COMPASS_RUNTIME_RUN_ID"


@dataclass(frozen=True)
class IdleSettings:
    timeout_seconds: float = 600.0
    poll_seconds: float = 1.0
    heartbeat_max_age_seconds: float = 10.0
    shutdown_seconds: float = 20.0

    @classmethod
    def from_environment(cls) -> "IdleSettings":
        timeout = float(os.environ.get("COMPASS_IDLE_TIMEOUT_SECONDS", "600"))
        if not math.isfinite(timeout) or timeout < 1:
            raise ValueError("COMPASS_IDLE_TIMEOUT_SECONDS must be a finite number of at least 1.")
        return cls(timeout_seconds=timeout)


def runtime_directory() -> Path:
    """Operational receipts share the durable jobs volume, outside job IDs."""
    directory = bo_runner.jobs_dir() / "runtime"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    return directory


def _snapshot(path: Path, run_id: str, server_pid: int, now: float,
              max_age: float) -> dict | None:
    try:
        value = bo_runner._read_json(path)
        age = now - float(value["monotonic_at"])
        if (value.get("run_id") != run_id or value.get("pid") != server_pid
                or not 0 <= age <= max_age
                or value.get("ready") is not True
                or not isinstance(value.get("connected"), bool)):
            return None
        return value
    except (OSError, KeyError, ValueError, TypeError):
        return None


def _pending_work(directory: Path) -> str | None:
    """Inspect under admission.lock and compute.lock, without changing jobs."""
    if (directory / "deployment.json").exists():
        return "deployment"
    if any(directory.glob("cancel-*.json")):
        return "cancellation"
    for job in directory.iterdir():
        if not job.is_dir() or re.fullmatch(r"[0-9a-f]{32}", job.name) is None:
            continue
        # The execution lock covers worker startup and terminal serialization,
        # including the interval before/after the shared compute lock is held.
        try:
            with FileLock(str(job / "execution.lock"), timeout=0):
                pass
        except Timeout:
            return "worker"
        try:
            state = bo_runner._read_json(job / "status.json")
            if state.get("running") and bo_runner._worker_alive(state):
                return "starting_or_live_worker"
        except (OSError, KeyError, TypeError, ValueError):
            # Unknown state must not be mistaken for proof of inactivity.
            return "unreadable_job"
    return None


@contextmanager
def shutdown_fence():
    """Keep new work outside shutdown, using the existing lock order.

    A worker launcher holds admission.lock through Popen and PID publication.
    Taking admission before compute, then checking execution locks and live
    starting records, closes the otherwise unsafe launch-to-compute interval.
    The caller keeps this context open until the web server has exited.
    """
    directory = bo_runner.jobs_dir()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with ExitStack() as locks:
        blocker = None
        try:
            locks.enter_context(FileLock(str(directory / "admission.lock"), timeout=0))
            locks.enter_context(FileLock(str(directory / "compute.lock"), timeout=0))
            blocker = _pending_work(directory)
        except Timeout:
            blocker = "compute_or_admission"
        except OSError:
            blocker = "unreadable_work_state"
        yield blocker


def _stop_server(server: subprocess.Popen, timeout: float) -> int:
    if server.poll() is None:
        server.terminate()
    try:
        return server.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        LOGGER.error("Streamlit did not stop within %.1fs; terminating the web process", timeout)
        server.kill()
        return server.wait()


def _exit_code(returncode: int) -> int:
    # An unrequested clean web-server exit is still a failure of the service.
    return max(1, returncode if returncode >= 0 else 128 - returncode)


def run_supervisor(command: list[str] | None = None, *,
                   settings: IdleSettings | None = None) -> int:
    settings = settings or IdleSettings.from_environment()
    command = command or [sys.executable, "-u", "-m", "app.services.streamlit_server"]
    run_id = uuid.uuid4().hex
    receipt_dir = runtime_directory()
    started_at = time.time()
    stopping = threading.Event()
    received_signal: list[int] = []

    def request_stop(signum, _frame):
        received_signal.append(signum)
        stopping.set()

    previous_handlers = {}
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[signum] = signal.signal(signum, request_stop)

    server = None
    reason, code, server_code = "supervisor_error", 1, None
    blocker_counts: dict[str, int] = {}
    last_session_state = None
    try:
        with tempfile.TemporaryDirectory(prefix="compass-runtime-") as temporary:
            heartbeat = Path(temporary) / "sessions.json"
            server = subprocess.Popen(
                command, cwd=bo_runner.PROJECT_ROOT, stdin=subprocess.DEVNULL,
                env={**os.environ, HEARTBEAT_PATH_ENV: str(heartbeat), RUN_ID_ENV: run_id},
            )
            bo_runner._atomic_write_json(receipt_dir / "current.json", {
                "run_id": run_id, "started_at": started_at,
                "supervisor_pid": os.getpid(), "server_pid": server.pid,
                "heartbeat_path": str(heartbeat),
                "idle_timeout_seconds": settings.timeout_seconds,
            })
            LOGGER.info("Started run %s; idle timeout %.1fs", run_id, settings.timeout_seconds)
            last_busy = time.monotonic()
            last_reason = object()
            while True:
                server_code = server.poll()
                if server_code is not None:
                    reason, code = "server_exit", _exit_code(server_code)
                    LOGGER.error("Streamlit exited unexpectedly with code %s", server_code)
                    break
                if stopping.is_set():
                    reason, code = "external_shutdown", 0
                    server_code = _stop_server(server, settings.shutdown_seconds)
                    break
                now = time.monotonic()
                state = _snapshot(heartbeat, run_id, server.pid, now,
                                  settings.heartbeat_max_age_seconds)
                last_session_state = state.get("state") if state is not None else None
                blocker = "session_monitor_unavailable" if state is None else None
                if state is not None and state["connected"]:
                    blocker = "connected_browser"
                if blocker is None:
                    with shutdown_fence() as work_blocker:
                        blocker = work_blocker
                        if blocker is None and now - last_busy >= settings.timeout_seconds:
                            # Re-read session state after acquiring the launch
                            # fence. Never use an old disconnected snapshot.
                            latest = _snapshot(heartbeat, run_id, server.pid,
                                               time.monotonic(),
                                               settings.heartbeat_max_age_seconds)
                            if latest is None or latest["connected"]:
                                blocker = "session_changed"
                            elif server.poll() is not None:
                                server_code = server.returncode
                                reason, code = "server_exit", _exit_code(server_code)
                                break
                            else:
                                LOGGER.info("Idle timeout reached; stopping Streamlit with no admitted work")
                                server_code = _stop_server(server, settings.shutdown_seconds)
                                # A forced kill is not a successful clean idle
                                # exit. Restart so a stuck server is visible.
                                reason = "idle" if server_code == 0 else "idle_stop_failed"
                                code = 0 if server_code == 0 else _exit_code(server_code)
                                break
                if blocker is not None:
                    last_busy = time.monotonic()
                    blocker_counts[blocker] = blocker_counts.get(blocker, 0) + 1
                if blocker != last_reason:
                    LOGGER.info("Idle protection: %s", blocker or "idle countdown")
                    bo_runner._atomic_write_json(receipt_dir / "activity.json", {
                        "run_id": run_id, "changed_at": time.time(),
                        "blocker": blocker, "session_state": last_session_state,
                    })
                    last_reason = blocker
                stopping.wait(settings.poll_seconds)
    except Exception:
        LOGGER.exception("Idle supervisor failed")
        if server is not None:
            server_code = _stop_server(server, settings.shutdown_seconds)
        raise
    finally:
        try:
            bo_runner._atomic_write_json(receipt_dir / "last_exit.json", {
                "run_id": run_id, "reason": reason, "exit_code": code,
                "server_exit_code": server_code, "started_at": started_at,
                "stopped_at": time.time(), "idle_timeout_seconds": settings.timeout_seconds,
                "signal": received_signal[0] if received_signal else None,
                "blocker_counts": blocker_counts, "last_session_state": last_session_state,
            })
        finally:
            for signum, previous in previous_handlers.items():
                signal.signal(signum, previous)
    return code


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    return run_supervisor()


if __name__ == "__main__":
    raise SystemExit(main())
