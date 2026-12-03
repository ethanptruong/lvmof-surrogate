"""Exercise process lifetime and admission races without lab/model data."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.error import URLError
from urllib.request import urlopen
import uuid

from filelock import FileLock, Timeout

from app.services import bo_runner
from app.services.idle_supervisor import IdleSettings, shutdown_fence
from app.services.streamlit_server import safe_resume_path


SERVER = r'''
import json, os, signal, sys, time
from pathlib import Path
from app.services.bo_runner import _atomic_write_json
control = Path(os.environ["COMPASS_TEST_CONTROL"])
heartbeat = Path(os.environ["COMPASS_RUNTIME_HEARTBEAT_PATH"])
def stop(signum, frame):
    (control / "terminating").touch()
    deadline = time.monotonic() + 8
    while (control / "hold_termination").exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
while True:
    if (control / "crash").exists():
        raise SystemExit(7)
    if not (control / "freeze_heartbeat").exists():
        _atomic_write_json(heartbeat, {
            "run_id": os.environ["COMPASS_RUNTIME_RUN_ID"], "pid": os.getpid(),
            "monotonic_at": time.monotonic(), "ready": True,
            "connected": (control / "connected").exists(),
        })
    time.sleep(0.02)
'''

WORKER = r'''
import sys, time
from app.services import job_worker
from app.services.bo_runner import job_directory
job_id = sys.argv[1]
directory = job_directory(job_id)
def execute(kind, args):
    (directory / "entered").touch()
    deadline = time.monotonic() + 15
    while not (directory / "release").exists():
        if time.monotonic() >= deadline:
            raise RuntimeError("Synthetic worker was not released")
        time.sleep(0.02)
    result = directory / "selected.csv"
    result.write_text("batch_rank,temperature_k\n1,300\n")
    return {"csv_path": str(result), "meta": {"synthetic": True}}
raise SystemExit(job_worker.run_job(job_id, executor=execute))
'''


class IdleRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.jobs = self.root / "jobs"
        self.control = self.root / "control"
        self.control.mkdir()
        self.environment = patch.dict(os.environ, {
            "COMPASS_JOB_DIR": str(self.jobs), "COMPASS_TEST_CONTROL": str(self.control),
            "COMPASS_IDLE_TIMEOUT_SECONDS": "1",
        })
        self.environment.start()
        self.processes = []
        self.logs = []

    def tearDown(self):
        (self.control / "hold_termination").unlink(missing_ok=True)
        for process in reversed(self.processes):
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        deadline = time.monotonic() + 2
        while any(p in bo_runner._PROCESSES.values() for p in self.processes) and time.monotonic() < deadline:
            time.sleep(0.02)
        for log in self.logs:
            log.close()
        self.environment.stop()
        self.temporary.cleanup()

    def until(self, predicate, timeout=8):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.02)
        self.fail("Timed out waiting for runtime state")

    def start(self, *, command=None, timeout=0.5, heartbeat_age=1, shutdown_seconds=2):
        command = command or [sys.executable, "-u", "-c", SERVER]
        code = (
            "from app.services.idle_supervisor import run_supervisor, IdleSettings; "
            f"raise SystemExit(run_supervisor({command!r}, settings=IdleSettings("
            f"timeout_seconds={timeout!r},poll_seconds=0.025,"
            f"heartbeat_max_age_seconds={heartbeat_age!r},shutdown_seconds={shutdown_seconds!r})))"
        )
        log = (self.root / f"supervisor-{len(self.processes)}.log").open("w+")
        self.logs.append(log)
        process = subprocess.Popen([sys.executable, "-u", "-c", code],
                                   cwd=bo_runner.PROJECT_ROOT, stdout=log, stderr=log)
        self.processes.append(process)
        self.until(lambda: (self.jobs / "runtime" / "current.json").exists()
                   or process.poll() is not None)
        self.assertIsNone(process.poll(), log.read())
        return process

    def receipt(self):
        return json.loads((self.jobs / "runtime" / "last_exit.json").read_text())

    def start_worker(self):
        real_popen = subprocess.Popen

        def launch(command, **kwargs):
            child = real_popen([sys.executable, "-u", "-c", WORKER, command[-1]], **kwargs)
            self.processes.append(child)
            return child

        with patch.object(bo_runner.subprocess, "Popen", side_effect=launch):
            status = bo_runner.start_job("recommend", {})
        self.until(lambda: (bo_runner.job_directory(status.job_id) / "entered").exists())
        return status

    def test_disconnected_worker_survives_idle_and_result_survives_restart(self):
        (self.control / "connected").touch()
        supervisor = self.start()
        status = self.start_worker()
        directory = bo_runner.job_directory(status.job_id)
        (self.control / "connected").unlink()
        time.sleep(0.8)  # Longer than the idle threshold, while the worker owns compute.
        self.assertIsNone(supervisor.poll())
        self.assertTrue(bo_runner.load_job(status.job_id).running)
        (directory / "release").touch()
        self.until(lambda: not bo_runner.refresh_status(status).running)
        saved_status = (directory / "status.json").read_bytes()
        saved_result = (directory / "selected.csv").read_bytes()
        time.sleep(0.2)
        self.assertIsNone(supervisor.poll())  # Completion gets its own idle grace.
        self.assertEqual(supervisor.wait(timeout=5), 0)
        self.assertEqual(self.receipt()["reason"], "idle")
        original_run = self.receipt()["run_id"]
        restarted = self.start()
        self.assertEqual(bo_runner.load_job(status.job_id).result, status.result)
        self.assertEqual((directory / "status.json").read_bytes(), saved_status)
        self.assertEqual((directory / "selected.csv").read_bytes(), saved_result)
        self.assertEqual(restarted.wait(timeout=5), 0)
        self.assertNotEqual(self.receipt()["run_id"], original_run)

    def test_connected_browser_and_stale_monitor_prevent_shutdown(self):
        (self.control / "connected").touch()
        supervisor = self.start(heartbeat_age=0.1)
        time.sleep(0.7)
        self.assertIsNone(supervisor.poll())
        (self.control / "freeze_heartbeat").touch()
        (self.control / "connected").unlink()
        time.sleep(0.7)
        self.assertIsNone(supervisor.poll())
        (self.control / "freeze_heartbeat").unlink()
        self.assertEqual(supervisor.wait(timeout=5), 0)

    def test_deployment_and_cancel_barriers_preserve_machine(self):
        self.jobs.mkdir()
        for name in ("deployment.json", "cancel-" + "a" * 32 + ".json"):
            with self.subTest(marker=name):
                marker = self.jobs / name
                marker.write_text("{}")
                supervisor = self.start()
                time.sleep(0.7)
                self.assertIsNone(supervisor.poll())
                marker.unlink()
                self.assertEqual(supervisor.wait(timeout=5), 0)

    def test_stale_running_record_does_not_keep_machine_alive(self):
        job = self.jobs / uuid.uuid4().hex
        job.mkdir(parents=True)
        (job / "status.json").write_text(json.dumps({
            "running": True, "pid": 2**30, "process_token": "old-boot:1",
            "started_at": time.time() - 1000,
        }))
        before = (job / "status.json").read_bytes()
        supervisor = self.start()
        self.assertEqual(supervisor.wait(timeout=5), 0)
        self.assertEqual((job / "status.json").read_bytes(), before)

    def test_starting_worker_without_compute_lock_is_protected(self):
        self.jobs.mkdir()
        job = self.jobs / uuid.uuid4().hex
        with FileLock(str(self.jobs / "admission.lock")):
            supervisor = self.start()
            job.mkdir()
            (job / "status.json").write_text(json.dumps({
                "running": True, "pid": None, "started_at": time.time(),
            }))
            time.sleep(0.7)
            self.assertIsNone(supervisor.poll())
        time.sleep(0.7)
        self.assertIsNone(supervisor.poll())
        (job / "status.json").write_text(json.dumps({
            "running": True, "pid": None, "started_at": time.time() - 1000,
        }))
        self.assertEqual(supervisor.wait(timeout=5), 0)

    def test_shutdown_keeps_admission_fenced_until_web_process_exits(self):
        (self.control / "hold_termination").touch()
        supervisor = self.start(shutdown_seconds=5)
        self.until(lambda: (self.control / "terminating").exists())
        with self.assertRaises(Timeout):
            with bo_runner.compute_admission():
                self.fail("New work entered during web-server shutdown")
        self.assertIsNone(supervisor.poll())
        (self.control / "hold_termination").unlink()
        self.assertEqual(supervisor.wait(timeout=5), 0)

    def test_compute_state_transaction_blocks_shutdown_without_a_job(self):
        self.jobs.mkdir()
        with bo_runner.compute_state_guard():
            with shutdown_fence() as blocker:
                self.assertEqual(blocker, "compute_or_admission")

    def test_server_crash_propagates_for_fly_restart(self):
        supervisor = self.start(timeout=2)
        (self.control / "crash").touch()
        self.assertEqual(supervisor.wait(timeout=5), 7)
        self.assertEqual(self.receipt()["reason"], "server_exit")
        self.assertEqual(self.receipt()["exit_code"], 7)

    def test_health_requests_do_not_keep_real_streamlit_awake(self):
        try:
            import streamlit  # noqa: F401
        except ImportError:
            self.skipTest("Streamlit integration dependency is not installed")
        fixture = self.root / "minimal_app.py"
        fixture.write_text("import streamlit as st\nst.title('Idle runtime fixture')\n")
        with socket.socket() as endpoint:
            endpoint.bind(("127.0.0.1", 0))
            port = endpoint.getsockname()[1]
        command = [sys.executable, "-m", "app.services.streamlit_server", "run", str(fixture),
                   "--server.port", str(port), "--server.address", "127.0.0.1",
                   "--server.headless", "true", "--browser.gatherUsageStats", "false"]
        supervisor = self.start(command=command, timeout=1.5)
        healthy = 0
        deadline = time.monotonic() + 12
        while supervisor.poll() is None and time.monotonic() < deadline:
            try:
                with urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=0.25) as response:
                    self.assertEqual(response.status, 200)
                    healthy += 1
            except (URLError, TimeoutError):
                pass
            time.sleep(0.1)
        self.assertEqual(supervisor.wait(timeout=3), 0)
        self.assertGreaterEqual(healthy, 4)
        self.assertEqual(self.receipt()["reason"], "idle")
        self.assertEqual(self.receipt()["server_exit_code"], 0)


class IdleResumeTests(unittest.TestCase):
    def test_resume_retains_local_job_link_and_rejects_external_targets(self):
        self.assertEqual(safe_resume_path("/Recommend?job=" + "a" * 32),
                         "/Recommend?job=" + "a" * 32)
        for value in (None, "https://example.com", "//example.com", "/\\example.com",
                      "/%2fexample.com", "/%255cexample.com", "/\nexample.com",
                      "/compass-idle?return=/", "/" + "a" * 5000):
            with self.subTest(value=value):
                self.assertEqual(safe_resume_path(value), "/")

    def test_invalid_idle_configuration_is_rejected(self):
        for value in ("0", "-1", "nan", "inf"):
            with patch.dict(os.environ, {"COMPASS_IDLE_TIMEOUT_SECONDS": value}):
                with self.assertRaises(ValueError):
                    IdleSettings.from_environment()


if __name__ == "__main__":
    unittest.main()
