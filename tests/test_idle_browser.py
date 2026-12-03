"""Synthetic-app browser checks for idle pause, with no laboratory data.

Run with a Python containing Playwright. COMPASS_BROWSER_TEST_PYTHON names the
Python containing the deployed Streamlit version. The browser uses a new local
profile, never an attached or signed-in browser. Chromium is a test dependency,
not an application dependency.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

from app.ui.idle_browser import _idle_html, render_idle_browser


ROOT = Path(__file__).resolve().parents[1]
TEST_PYTHON = os.environ.get("COMPASS_BROWSER_TEST_PYTHON")
CHROMIUM = os.environ.get("COMPASS_BROWSER_TEST_CHROMIUM")
HAS_BROWSER = bool(TEST_PYTHON and importlib.util.find_spec("playwright"))
REQUIRE_BROWSER = os.environ.get("COMPASS_REQUIRE_BROWSER_TESTS") == "1"

FIXTURE = '''
import os
import time
import streamlit as st
from app.ui.idle_browser import render_idle_browser

st.set_page_config(page_title="Idle fixture")
os.environ["COMPASS_IDLE_TIMEOUT_SECONDS"] = os.environ["COMPASS_TEST_BROWSER_TIMEOUT"]
render_idle_browser()
st.title("Idle browser fixture")
with st.form("unsubmitted"):
    st.text_input("Unsubmitted draft")
    st.form_submit_button("Submit draft")

@st.fragment(run_every="200ms")
def progress():
    st.session_state["ticks"] = st.session_state.get("ticks", 0) + 1
    st.caption(f"Automatic progress {st.session_state['ticks']}")
    now = time.monotonic()
    previous = st.session_state.setdefault("last_full_rerun", now)
    if st.query_params.get("automatic_rerun") == "1" and now - previous >= 0.4:
        st.session_state["last_full_rerun"] = now
        st.rerun()
progress()
'''

LAUNCHER = '''
import sys
from app.services.idle_supervisor import IdleSettings, run_supervisor
command = [sys.executable, "-m", "app.services.streamlit_server", "run", sys.argv[1],
           "--server.port", sys.argv[2], "--server.address", "127.0.0.1",
           "--server.headless", "true", "--browser.gatherUsageStats", "false",
           "--server.fileWatcherType", "none"]
raise SystemExit(run_supervisor(command, settings=IdleSettings(
    timeout_seconds=float(sys.argv[3]), poll_seconds=0.1)))
'''


class IdleBrowserActivationTests(unittest.TestCase):
    def test_direct_development_launch_has_no_absent_idle_route(self):
        with patch.dict(os.environ, {"COMPASS_RUNTIME_RUN_ID": ""}):
            with patch.dict(sys.modules, {"streamlit": None}):
                self.assertIsNone(render_idle_browser())


class IdleBrowserScriptTests(unittest.TestCase):
    """Execute the shipped JavaScript with a synthetic DOM and clock."""

    def test_event_and_timer_contracts(self):
        node = shutil.which("node") or os.environ.get("CODEX_PRIMARY_RUNTIME_NODE")
        if not node:
            self.fail("Node is required to execute the idle browser script checks")
        script = _idle_html(600).removeprefix("<script>\n").removesuffix("\n</script>")
        harness = r'''
const vm = require("node:vm");
const assert = require("node:assert/strict");
const script = SCRIPT;

function fixture() {
  let clock = 1000000;
  const intervals = new Map();
  const destinations = [];
  function target() {
    const listeners = new Map();
    return {
      addEventListener(name, callback) {
        const set = listeners.get(name) || new Set();
        set.add(callback); listeners.set(name, set);
      },
      removeEventListener(name, callback) { listeners.get(name)?.delete(callback); },
      send(name, trusted = true) {
        for (const callback of listeners.get(name) || []) callback({isTrusted: trusted});
      },
      count(name) { return (listeners.get(name) || new Set()).size; },
    };
  }
  const elements = [];
  function element(tag) {
    return {...target(), tag, style: {}, hidden: false, children: [],
      setAttribute() {}, append(...children) { this.children.push(...children); },
      remove() { this.removed = true; },
    };
  }
  const document = {...target(), visibilityState: "visible", body: element("body"),
    createElement(tag) { const value = element(tag); elements.push(value); return value; },
  };
  const window = {...target(),
    location: {pathname: "/Recommend", search: "?job=" + "a".repeat(32),
               replace(url) { destinations.push(url); }},
    setInterval(callback) { const id = intervals.size + 1; intervals.set(id, callback); return id; },
    clearInterval(id) { intervals.delete(id); },
  };
  const context = vm.createContext({window, document,
      Date: {now: () => clock}, encodeURIComponent});
  const run = () => vm.runInContext(script, context);
  run();
  return {window, document, destinations, intervals, run, elements,
    advance(seconds, tick = true) {
      clock += seconds * 1000;
      if (tick) for (const callback of intervals.values()) callback();
    },
  };
}

// Renders and synthetic inputs do not renew an unattended page.
let f = fixture();
f.advance(300); f.run(); f.document.send("input", false);
assert.equal(f.intervals.size, 1);
assert.equal(f.document.count("input"), 1);
f.advance(301);
assert.equal(f.destinations.length, 1);
assert.equal(decodeURIComponent(f.destinations[0].split("return=")[1]),
             "/Recommend?job=" + "a".repeat(32));
f.advance(600);
assert.equal(f.destinations.length, 1);

// Input before submission extends the timer without a backend heartbeat.
f = fixture();
f.advance(500); f.document.send("input"); f.advance(500);
assert.equal(f.destinations.length, 0);
f.advance(101);
assert.equal(f.destinations.length, 1);

// A frozen page checks the expired deadline before processing return events.
for (const event of ["visibilitychange", "focus", "pageshow", "resume"]) {
  f = fixture();
  f.document.visibilityState = "hidden";
  f.advance(601, false);
  f.document.visibilityState = "visible";
  (event === "focus" || event === "pageshow" ? f.window : f.document).send(event);
  assert.equal(f.destinations.length, 1, event);
}

// Merely hiding a tab is not activity; a timely human return is activity.
f = fixture();
f.advance(500); f.document.visibilityState = "hidden";
f.document.send("visibilitychange"); f.advance(101);
assert.equal(f.destinations.length, 1);
f = fixture();
f.advance(500); f.window.send("focus"); f.advance(500);
assert.equal(f.destinations.length, 0);

// Navigation keeps the most recent persisted job reference, not the initial URL.
f = fixture();
f.window.location.search = "?job=" + "b".repeat(32);
f.advance(601);
assert.equal(decodeURIComponent(f.destinations[0].split("return=")[1]),
             "/Recommend?job=" + "b".repeat(32));

// A visible pre-pause notice provides an explicit, trusted keep-active action.
f = fixture();
f.advance(571);
const notice = f.elements.find(value => value.id === "compass-idle-countdown");
assert.equal(notice.hidden, false);
assert.equal(notice.children[0].textContent, "This tab pauses in 29 seconds.");
notice.children[1].send("click");
assert.equal(notice.hidden, true);
f.advance(300);
assert.equal(f.destinations.length, 0);
console.log("idle browser event contracts passed");
'''.replace("SCRIPT", json.dumps(script), 1)
        result = subprocess.run([node, "-"], input=harness, text=True,
                                capture_output=True, timeout=10, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("idle browser event contracts passed", result.stdout)


@unittest.skipUnless(HAS_BROWSER or REQUIRE_BROWSER,
                     "Set COMPASS_BROWSER_TEST_PYTHON; install Playwright and Chromium")
class IdleBrowserIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not HAS_BROWSER:
            raise RuntimeError("Required browser tests lack COMPASS_BROWSER_TEST_PYTHON or Playwright")
        from playwright.sync_api import sync_playwright

        cls.playwright = sync_playwright().start()
        cls.browser = cls.playwright.chromium.launch(
            executable_path=CHROMIUM, headless=True, args=["--no-sandbox"])

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.playwright.stop()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="compass-browser-test-")
        self.directory = Path(self.temporary.name)
        self.context = self.browser.new_context()
        self.page = self.context.new_page()
        self.process = None
        self.log = None
        self.requests = []
        self.sockets = []
        self.closed_sockets = []
        self.context.on("request", lambda request: self.requests.append(request.url))

        def websocket_opened(connection):
            self.sockets.append(connection.url)
            connection.on("close", lambda: self.closed_sockets.append(connection.url))

        self.page.on("websocket", websocket_opened)

    def tearDown(self):
        self.context.close()
        if self.process is not None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=5)
        if self.log is not None:
            self.log.close()
        self.temporary.cleanup()

    def start(self, *, server_timeout=3, browser_timeout=3, query=""):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        fixture = self.directory / "fixture.py"
        fixture.write_text(FIXTURE)
        self.log = (self.directory / "server.log").open("w")
        environment = {
            **os.environ,
            "PYTHONPATH": str(ROOT),
            "COMPASS_JOB_DIR": str(self.directory / "jobs"),
            "COMPASS_IDLE_TIMEOUT_SECONDS": str(server_timeout),
            "COMPASS_TEST_BROWSER_TIMEOUT": str(browser_timeout),
        }
        self.process = subprocess.Popen(
            [TEST_PYTHON, "-u", "-c", LAUNCHER, str(fixture), str(port), str(server_timeout)],
            cwd=ROOT, env=environment, start_new_session=True,
            stdout=self.log, stderr=subprocess.STDOUT)
        self.base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 20
        while True:
            if self.process.poll() is not None:
                self.fail((self.directory / "server.log").read_text())
            try:
                with urlopen(self.base_url + "/_stcore/health", timeout=0.5) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            if time.monotonic() >= deadline:
                self.fail("Synthetic Streamlit fixture did not become healthy")
            time.sleep(0.05)
        self.page.goto(self.base_url + "/" + query)
        self.page.wait_for_function("Boolean(window.__compassIdleBrowserV1)", timeout=15000)
        self.page.get_by_role("textbox", name="Unsubmitted draft").wait_for()

    def await_idle(self):
        self.page.wait_for_url("**/compass-idle?return=*", timeout=7000)
        self.page.get_by_role("heading", name="Session paused").wait_for()

    def await_backend_session(self, connected, *, timeout=2):
        """Observe a fresh server-side state while pumping browser events.

        Document navigation and the browser's old-WebSocket close callback are
        asynchronous. The server's actual session state is the shutdown gate.
        Require a new heartbeat from this launch, not an earlier startup value.
        """
        observed_after = time.monotonic()
        deadline = observed_after + timeout
        current = json.loads((self.directory / "jobs/runtime/current.json").read_text())
        heartbeat_path = Path(current["heartbeat_path"])
        expected = "ONE_OR_MORE_SESSIONS_CONNECTED" if connected else "NO_SESSIONS_CONNECTED"
        latest = None
        while time.monotonic() < deadline:
            try:
                latest = json.loads(heartbeat_path.read_text())
            except (OSError, ValueError):
                latest = None
            if (isinstance(latest, dict)
                    and latest.get("run_id") == current["run_id"]
                    and latest.get("pid") == current["server_pid"]
                    and latest.get("ready") is True
                    and latest.get("connected") is connected
                    and latest.get("state") == expected
                    and observed_after <= latest.get("monotonic_at", 0) <= time.monotonic()):
                return latest
            if self.process.poll() is not None:
                break
            self.page.wait_for_timeout(50)
        activity_path = self.directory / "jobs/runtime/activity.json"
        activity = activity_path.read_text() if activity_path.exists() else "unavailable"
        server_log = (self.directory / "server.log").read_text()[-6000:]
        self.fail(
            f"No fresh backend session state {expected}; last heartbeat={latest!r}; "
            f"activity={activity}; process exit={self.process.poll()!r}; "
            f"browser sockets opened={len(self.sockets)}, close callbacks={len(self.closed_sockets)}\n"
            f"{server_log}"
        )

    def test_automatic_reruns_and_synthetic_events_do_not_prevent_stop(self):
        reference = "a" * 32
        query = f"?job={reference}&automatic_rerun=1"
        self.start(query=query)
        self.await_backend_session(True)
        self.page.evaluate("""() => {
            setInterval(() => document.dispatchEvent(new Event('input')), 100);
        }""")
        self.await_idle()
        self.assertEqual(parse_qs(urlsplit(self.page.url).query)["return"], ["/" + query])
        self.assertEqual(self.page.get_by_role("link", name="Resume MOF COMPASS").get_attribute("href"), "/" + query)
        self.assertTrue(self.sockets)
        requests_after_pause = len(self.requests)
        sockets_after_pause = len(self.sockets)
        self.await_backend_session(False)
        self.page.wait_for_timeout(1200)
        self.assertEqual(len(self.requests), requests_after_pause)
        self.assertEqual(len(self.sockets), sockets_after_pause)
        self.assertEqual(self.process.wait(timeout=6), 0)
        self.page.wait_for_timeout(1200)
        self.assertEqual(len(self.requests), requests_after_pause)
        self.assertEqual(len(self.sockets), sockets_after_pause)
        receipt = json.loads((self.directory / "jobs/runtime/last_exit.json").read_text())
        self.assertEqual(receipt["reason"], "idle")
        self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(receipt["server_exit_code"], 0)
        self.assertIsNone(receipt["signal"])
        self.assertEqual(receipt["last_session_state"], "NO_SESSIONS_CONNECTED")
        self.assertGreater(receipt["blocker_counts"].get("connected_browser", 0), 0)

    def test_typing_in_an_unsubmitted_form_extends_browser_activity(self):
        self.start()
        draft = self.page.get_by_role("textbox", name="Unsubmitted draft")
        draft.fill("first draft")
        self.page.wait_for_timeout(2000)
        draft.fill("continued draft")
        self.page.wait_for_timeout(2000)
        self.assertEqual(draft.input_value(), "continued draft")
        self.assertNotIn("/compass-idle", self.page.url)
        self.await_idle()

    def test_a_frozen_tab_checks_the_expired_deadline_before_resuming(self):
        self.start(server_timeout=10)
        protocol = self.context.new_cdp_session(self.page)
        protocol.send("Page.setWebLifecycleState", {"state": "frozen"})
        time.sleep(4)
        protocol.send("Page.setWebLifecycleState", {"state": "active"})
        self.await_idle()
        self.assertEqual(self.page.get_by_role("link", name="Resume MOF COMPASS").get_attribute("href"), "/")

    def test_stay_active_control_extends_the_countdown(self):
        self.start()
        control = self.page.get_by_role("button", name="Stay active")
        control.wait_for(state="visible", timeout=2500)
        # Moving the mouse toward the control already renews activity and
        # hides the notice. Keyboard activation avoids racing that behavior.
        control.press("Enter")
        self.page.wait_for_timeout(1800)
        self.assertNotIn("/compass-idle", self.page.url)
        self.await_idle()


if __name__ == "__main__":
    unittest.main()
