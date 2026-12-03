"""Real Linux cancellation processes, using synthetic work and no model imports."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from unittest.mock import patch

from app.services import bo_runner


WORKER = r'''
import json, os, signal, subprocess, sys, time
from pathlib import Path
from app.services import bo_runner, job_worker
job_id = sys.argv[1]
directory = bo_runner.job_directory(job_id)
request = bo_runner._read_json(directory / "request.json")
if request["args"].get("delay_start"):
    time.sleep(0.5)
def execute(kind, args):
    if args.get("child"):
        child_code = "import os,signal,sys,time; from pathlib import Path; signal.signal(signal.SIGTERM,signal.SIG_IGN); Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)"
        child = subprocess.Popen([sys.executable, "-c", child_code, str(directory / "child.pid")])
        deadline = time.monotonic() + 5
        while not (directory / "child.pid").exists():
            if time.monotonic() > deadline:
                raise RuntimeError("Child startup failed")
            time.sleep(0.01)
    print("Scoring candidates...", flush=True)
    (directory / "entered").touch()
    if args.get("wait"):
        deadline = time.monotonic() + 30
        while not (directory / "release").exists():
            if time.monotonic() > deadline:
                raise RuntimeError("Synthetic work exceeded deadline")
            time.sleep(0.02)
    csv = directory / "selected.csv"
    csv.write_text("rank,value\n1,42\n")
    return {"csv_path": str(csv), "meta": {"synthetic": True}}
if request["args"].get("legacy"):
    from filelock import FileLock
    with FileLock(str(directory / "execution.lock")), FileLock(str(bo_runner.jobs_dir() / "compute.lock")):
        state = bo_runner._read_json(directory / "status.json")
        state.update(pid=os.getpid(), process_token=bo_runner._process_token(os.getpid()))
        bo_runner._atomic_write_json(directory / "status.json", state)
        result = execute("recommend", request["args"])
        state.update(running=False, phase="Done", error=None, result=result, finished_at=time.time())
        bo_runner._atomic_write_json(directory / "status.json", state)
else:
    raise SystemExit(job_worker.run_job(job_id, executor=execute))
'''


@unittest.skipUnless(sys.platform == "linux" and hasattr(os, "pidfd_open"), "Linux pidfd cancellation")
class JobCancellationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {"COMPASS_JOB_DIR": self.temporary.name})
        self.env.start()
        self.real_popen = subprocess.Popen
        self.children = []

        def launch(command, **kwargs):
            if "--cancel" not in command:
                command = [sys.executable, "-u", "-c", WORKER, command[-1]]
            process = self.real_popen(command, **kwargs)
            self.children.append(process)
            return process

        self.launch = patch.object(bo_runner.subprocess, "Popen", side_effect=launch)
        self.launch.start()

    def tearDown(self):
        # Every process in this fixture has its own test-owned session. Also
        # remove an ignoring child if an assertion interrupted the lifecycle.
        for process in self.children:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=5)
        self.until(lambda: not any(process in bo_runner._PROCESSES.values()
                                   or process in bo_runner._CANCELLERS.values()
                                   for process in self.children))
        self.launch.stop()
        self.env.stop()
        self.temporary.cleanup()

    def until(self, predicate, timeout=12):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                self.fail("Timed out waiting for cancellation lifecycle")
            time.sleep(0.02)

    def finish(self, status):
        self.until(lambda: not bo_runner.refresh_status(status).running)
        return status

    def manual_job(self, args=None, **state_fields):
        job_id = uuid.uuid4().hex
        directory = bo_runner.job_directory(job_id)
        directory.mkdir()
        state = {"job_id": job_id, "kind": "recommend", "running": True,
                 "phase": "Starting...", "started_at": time.time(), "finished_at": None,
                 "pid": None, "process_token": None, "error": None, "result": None}
        state.update(state_fields)
        bo_runner._atomic_write_json(directory / "request.json", {"kind": "recommend", "args": args or {}})
        bo_runner._atomic_write_json(directory / "status.json", state)
        return job_id, directory

    def launch_manual(self, job_id):
        process = self.real_popen([sys.executable, "-u", "-c", WORKER, job_id],
                                  cwd=bo_runner.PROJECT_ROOT, env=os.environ.copy(),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  start_new_session=True)
        self.children.append(process)
        return process

    def test_cancel_is_nonblocking_durable_repeatable_and_frees_slot(self):
        status = bo_runner.start_job("recommend", {"wait": True})
        directory = bo_runner.job_directory(status.job_id)
        self.until(lambda: (directory / "entered").exists())
        started = time.monotonic()
        stopping = bo_runner.cancel_job(status.job_id)
        self.assertLess(time.monotonic() - started, 1.0)
        self.assertTrue(stopping.cancel_requested)
        self.finish(stopping)
        self.assertTrue(stopping.cancelled)
        self.assertEqual(stopping.phase, "Cancelled")
        self.assertIsNone(stopping.result)
        self.assertIsNone(stopping.error)
        self.assertTrue((directory / "request.json").is_file())
        self.assertTrue((directory / "output.log").is_file())
        again = bo_runner.cancel_job(status.job_id)
        self.assertEqual(again.finished_at, stopping.finished_at)
        self.assertTrue(again.cancelled)
        next_job = bo_runner.start_job("recommend", {})
        self.finish(next_job)
        self.assertIsNone(next_job.error)

    def test_ignoring_child_is_killed_after_leader_exits_and_slot_stays_reserved(self):
        status = bo_runner.start_job("recommend", {"wait": True, "child": True})
        directory = bo_runner.job_directory(status.job_id)
        self.until(lambda: (directory / "entered").exists())
        original = bo_runner._read_json(directory / "status.json")
        child_pid = int((directory / "child.pid").read_text())
        child_token = bo_runner._process_token(child_pid)
        bo_runner.cancel_job(status.job_id)
        self.until(lambda: bo_runner._process_token(original["pid"]) != original["process_token"])
        self.assertEqual(bo_runner._process_token(child_pid), child_token)
        pending = bo_runner.load_job(status.job_id)
        self.assertTrue(pending.running)
        self.assertEqual(pending.phase, "Stopping calculation...")
        with self.assertRaisesRegex(bo_runner.ComputeBusyError, "stopping"):
            bo_runner.start_job("recommend", {})
        with self.assertRaisesRegex(bo_runner.ComputeBusyError, "stopping"):
            with bo_runner.compute_state_guard():
                self.fail("State edit entered during descendant shutdown")
        self.finish(pending)
        self.assertTrue(pending.cancelled)
        self.assertIsNone(bo_runner._process_token(child_pid))
        with bo_runner.compute_state_guard():
            pass
        next_job = bo_runner.start_job("recommend", {})
        self.finish(next_job)
        self.assertIsNone(next_job.error)

    def test_controller_restarts_without_local_process_registry(self):
        status = bo_runner.start_job("recommend", {"wait": True, "child": True})
        directory = bo_runner.job_directory(status.job_id)
        self.until(lambda: (directory / "entered").exists())
        bo_runner.cancel_job(status.job_id)
        self.until(lambda: "terminate_sent_at" in bo_runner._read_json(directory / "cancel.json"))
        controller = bo_runner._CANCELLERS[status.job_id]
        controller.kill()
        controller.wait(timeout=5)
        bo_runner._PROCESSES.pop(status.job_id, None)
        self.assertTrue(bo_runner._cancellation_barrier(status.job_id).exists())
        recovered = bo_runner.load_job(status.job_id)
        self.finish(recovered)
        self.assertTrue(recovered.cancelled)
        child_pid = int((directory / "child.pid").read_text())
        self.assertIsNone(bo_runner._process_token(child_pid))

    def test_pid_mismatch_never_signals_and_completed_result_is_untouched(self):
        token = bo_runner._process_token(os.getpid())
        mismatched = token.rsplit(":", 1)[0] + ":0"
        job_id, directory = self.manual_job(pid=os.getpid(), process_token=mismatched)
        with patch.object(bo_runner, "_signal_process") as send:
            result = bo_runner.cancel_job(job_id)
        send.assert_not_called()
        self.assertFalse(result.running)
        self.assertFalse(result.cancelled)
        self.assertIn("interrupted", result.error)
        self.assertFalse((directory / "cancel.json").exists())
        completed = bo_runner.start_job("recommend", {})
        self.finish(completed)
        original = (bo_runner.job_directory(completed.job_id) / "status.json").read_bytes()
        with patch.object(bo_runner, "_signal_process") as send:
            stopped = bo_runner.cancel_job(completed.job_id)
        send.assert_not_called()
        self.assertEqual(stopped.result, completed.result)
        self.assertEqual((bo_runner.job_directory(completed.job_id) / "status.json").read_bytes(), original)

    def test_cancel_before_worker_records_pid_never_enters_science(self):
        job_id, directory = self.manual_job({"wait": True})
        status = bo_runner.cancel_job(job_id)
        self.launch_manual(job_id)
        self.finish(status)
        self.assertTrue(status.cancelled)
        self.assertFalse((directory / "entered").exists())

    def test_legacy_completion_during_request_preserves_saved_result(self):
        job_id, directory = self.manual_job({"wait": True, "legacy": True})
        process = self.launch_manual(job_id)
        self.until(lambda: (directory / "entered").exists())
        with patch.object(bo_runner, "_ensure_canceller"):
            bo_runner.cancel_job(job_id)
            (directory / "release").touch()
            process.wait(timeout=5)
        bo_runner.resume_pending_cancellations()
        self.until(lambda: not bo_runner._cancellation_barrier(job_id).exists())
        recovered = bo_runner.load_job(job_id)
        self.assertFalse(recovered.running)
        self.assertFalse(recovered.cancelled)
        self.assertEqual(recovered.phase, "Done")
        self.assertEqual(Path(recovered.result["csv_path"]).read_text(), "rank,value\n1,42\n")

    def test_pending_stop_recovers_after_reboot_without_original_job_url(self):
        job_id, directory = self.manual_job(pid=os.getpid(), process_token="previous-boot:1")
        request = {"job_id": job_id, "requested_at": time.time() - 60,
                   "worker_pid": os.getpid(), "worker_token": "previous-boot:1", "members": []}
        # Only the barrier survived the interrupted atomic two-file publication.
        bo_runner._atomic_write_json(bo_runner._cancellation_barrier(job_id), request)
        with self.assertRaisesRegex(bo_runner.ComputeBusyError, "stopping"):
            bo_runner.start_job("recommend", {})
        self.until(lambda: not bo_runner._cancellation_barrier(job_id).exists())
        recovered = bo_runner.load_job(job_id)
        self.assertTrue(recovered.cancelled)
        self.assertTrue((directory / "cancel.json").is_file())

    def test_deployment_fence_blocks_admission_but_preserves_nested_transaction(self):
        marker = bo_runner.jobs_dir() / "deployment.json"
        owner = "f" * 32
        with bo_runner.compute_state_guard():
            bo_runner._atomic_write_json(marker, {"owner": owner})
            with bo_runner.compute_state_guard():
                pass
        with self.assertRaisesRegex(bo_runner.ComputeBusyError, "updated"):
            bo_runner.start_job("recommend", {})
        with self.assertRaises(bo_runner.ComputeBusyError):
            with bo_runner.compute_state_guard():
                pass
        with patch.dict(os.environ, {"COMPASS_DEPLOYMENT_OWNER": owner}):
            replay = bo_runner.start_job("recommend", {})
            self.finish(replay)
            self.assertIsNone(replay.error)
            bo_runner._atomic_write_json(bo_runner.jobs_dir() / ("cancel-" + "0" * 32 + ".json"), {})
            with self.assertRaisesRegex(bo_runner.ComputeBusyError, "stopping"):
                bo_runner.start_job("recommend", {})
        marker.write_text("{")
        with self.assertRaises(bo_runner.ComputeBusyError):
            bo_runner.start_job("recommend", {})

    def test_worker_rechecks_deployment_fence_after_launch(self):
        status = bo_runner.start_job("recommend", {"delay_start": True})
        bo_runner._atomic_write_json(bo_runner.jobs_dir() / "deployment.json", {"owner": "e" * 32})
        self.finish(status)
        self.assertIn("updated", status.error)
        self.assertFalse((bo_runner.job_directory(status.job_id) / "entered").exists())

    def test_postlaunch_metadata_failure_does_not_claim_worker_stopped(self):
        write = bo_runner._atomic_write_json
        raised = False
        def once(path, value):
            nonlocal raised
            if not raised and path.name == "status.json" and value.get("pid"):
                raised = True
                raise OSError("Synthetic post-launch metadata failure")
            return write(path, value)
        with patch.object(bo_runner, "_atomic_write_json", side_effect=once):
            status = bo_runner.start_job("recommend", {"wait": True})
        self.assertTrue(raised)
        self.assertTrue(status.running)
        directory = bo_runner.job_directory(status.job_id)
        self.until(lambda: (directory / "entered").exists())
        self.assertTrue(bo_runner.load_job(status.job_id).running)
        (directory / "release").touch()
        self.finish(status)
        self.assertIsNone(status.error)

    def test_replacement_uses_fresh_id_saved_request_and_idempotent_link(self):
        arguments = {"wait": True, "bo_linker": "C", "bo_acquisition": "lfbo_ssl"}
        original = bo_runner.start_job("recommend", arguments)
        directory = bo_runner.job_directory(original.job_id)
        self.until(lambda: (directory / "entered").exists())
        stopped = bo_runner.cancel_job(original.job_id)
        self.finish(stopped)
        saved = bo_runner.get_recommend_request(original.job_id)
        self.assertEqual(saved, arguments)
        saved["bo_acquisition"] = "lfbo"
        replacement = bo_runner.start_job("recommend", saved)
        self.assertNotEqual(original.job_id, replacement.job_id)
        bo_runner.link_restarted_job(original.job_id, replacement.job_id)
        bo_runner.link_restarted_job(original.job_id, replacement.job_id)
        self.assertEqual(bo_runner.load_job(original.job_id).restarted_as, replacement.job_id)
        self.assertEqual(bo_runner.get_recommend_request(original.job_id), arguments)
        with self.assertRaises(ValueError):
            bo_runner.link_restarted_job(replacement.job_id, original.job_id)
        self.until(lambda: (bo_runner.job_directory(replacement.job_id) / "entered").exists())
        (bo_runner.job_directory(replacement.job_id) / "release").touch()
        self.finish(replacement)


if __name__ == "__main__":
    unittest.main()
