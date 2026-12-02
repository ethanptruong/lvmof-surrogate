"""Exercise the job lifecycle using real subprocesses, without lab/model data."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

from app.services import bo_runner


# Only the scientific handler is replaced; process launch, locking, output,
# status writes, recovery and exit detection all use the production code.
FIXTURE = r'''
from pathlib import Path
import os, sys, time
from app.services import job_worker
from app.services.job_worker import run_job
from app.services.bo_runner import job_directory
# Shorten only the synthetic worker's interval so periodic sampling is tested.
job_worker.PROFILE_INTERVAL_SECONDS = 0.05
job_id = sys.argv[1]
directory = job_directory(job_id)
def execute(kind, args):
    print("Scoring candidates...", flush=True)
    if args.get("_test_resource_phase"):
        print("[features] Cache hit - unchanged data.", flush=True)
        print("[recommend_resource] time=1234.5 phase=" + args["_test_resource_phase"] + " rss_mib=1000.0 peak_mib=1492.0", flush=True)
    (directory / "entered").touch()
    if args.get("_test_wait"):
        deadline = time.monotonic() + 15
        while not (directory / "release").exists():
            if time.monotonic() > deadline:
                raise RuntimeError("Fixture release timed out")
            time.sleep(0.02)
    if args.get("_test_error"):
        raise RuntimeError("Synthetic calculation failed")
    result = directory / "selected.csv"
    result.write_text("batch_rank,temperature_k\n1,300\n")
    response = {"csv_path": str(result), "meta": {"test": True}}
    if args.get("_test_missing_metadata"):
        response["meta"] = {
            "shap_batch": {"rows": [{
                "feature_value": float("nan"),
                "contributions": [float("inf"), float("-inf"), 0.25],
                "rank": 1,
            }]},
            "similarity": None, "literal_text": "NaN", "present": True,
        }
    if args.get("_test_invalid_required"):
        response["csv_path"] = float("nan")
    return response
raise SystemExit(run_job(job_id, executor=execute))
'''


class LightweightControllerImportTests(unittest.TestCase):
    def test_controller_import_stays_lightweight_in_fresh_process(self):
        completed = subprocess.run(
            [sys.executable, "-c",
             "import sys; from app.services import bo_runner; "
             "assert not ({'main', 'torch'} & set(sys.modules))"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


class BackgroundJobTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {"COMPASS_JOB_DIR": self.directory.name})
        self.env.start()
        self.real_popen = subprocess.Popen
        self.children = []

        def launch(command, **kwargs):
            process = self.real_popen(
                [sys.executable, "-u", "-c", FIXTURE, command[-1]], **kwargs,
            )
            self.children.append(process)
            return process

        self.launch = patch.object(bo_runner.subprocess, "Popen", side_effect=launch)
        self.launch.start()

    def tearDown(self):
        for child in self.children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
        # Let the small monitor thread reap/read before removing its directory.
        self.until(lambda: not any(p in bo_runner._PROCESSES.values() for p in self.children))
        self.launch.stop()
        self.env.stop()
        self.directory.cleanup()

    def until(self, predicate, timeout=8):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                self.fail("Timed out waiting for worker state")
            time.sleep(0.02)

    def finish(self, status):
        self.until(lambda: not bo_runner.refresh_status(status).running)
        return status

    def test_result_survives_reconnect_and_preserves_exact_request(self):
        previously_loaded = set(sys.modules)
        stdout = sys.stdout
        status = bo_runner.start_recommend(
            linker_smiles="C", precursor_smiles="[Au]", modulator_smiles=None,
            batch_size=3, surrogate="rf_mi", acquisition="lfbo_ssl",
            observed_pairs=True,
        )
        self.finish(status)
        recovered = bo_runner.load_job(status.job_id)
        self.assertFalse(recovered.running)
        self.assertIsNone(recovered.error)
        self.assertEqual(recovered.result, status.result)
        self.assertEqual(Path(recovered.result["csv_path"]).parent.name, status.job_id)
        self.assertIs(sys.stdout, stdout)
        request = json.loads((bo_runner.job_directory(status.job_id) / "request.json").read_text())
        self.assertEqual(request["args"]["bo_linker"], "C")
        self.assertEqual(request["args"]["bo_precursor"], "[Au]")
        self.assertEqual(request["args"]["bo_acquisition"], "lfbo_ssl")
        self.assertTrue(request["args"]["bo_observed_pairs"])
        self.assertEqual(request["args"]["bo_batch_size"], 3)
        self.assertFalse({"main", "torch"} & (set(sys.modules) - previously_loaded))

    def test_recommend_service_defaults_to_lfbo(self):
        with patch.object(bo_runner, "start_job") as launch:
            bo_runner.start_recommend(
                linker_smiles="C", precursor_smiles="[Au]", modulator_smiles=None,
                batch_size=3,
            )
        launch.assert_called_once()
        self.assertEqual(launch.call_args.args[0], "recommend")
        self.assertEqual(launch.call_args.args[1]["bo_acquisition"], "lfbo")
        self.assertIsNone(launch.call_args.args[1]["bo_batch_strategy"])

    def test_second_job_refused_before_scientific_work(self):
        first = bo_runner.start_job("simulate", {"_test_wait": True})
        first_dir = bo_runner.job_directory(first.job_id)
        self.until(lambda: (first_dir / "entered").exists())
        recovered = bo_runner.load_job(first.job_id)
        self.assertTrue(recovered.running)
        self.assertEqual(recovered.phase, "Scoring candidates...")
        second = bo_runner.start_job("retune", {})
        self.finish(second)
        self.assertIn("Another compute job", second.error)
        self.assertFalse((bo_runner.job_directory(second.job_id) / "entered").exists())
        self.assertIsNone(second.result)
        (first_dir / "release").touch()
        self.finish(first)
        self.assertIsNone(first.error)

    def test_resource_phase_supersedes_stale_feature_loading_on_reconnect(self):
        status = bo_runner.start_job("recommend", {
            "_test_wait": True, "_test_resource_phase": "surrogate_ready",
        })
        directory = bo_runner.job_directory(status.job_id)
        self.until(lambda: (directory / "entered").exists())
        self.assertEqual(bo_runner.load_job(status.job_id).phase, "Preparing candidate search...")
        for phase in ("catalog_ready", "search_space_ready", "neighborhood_select",
                      "neighborhood_ready", "target_features", "target_features_ready",
                      "sample_candidates", "candidates_ready", "candidate_featurization",
                      "acquisition_matrix_prepare", "acquisition_classifier_fit",
                      "acquisition_classifier_predict"):
            label = bo_runner._phase_from_line(f"[recommend_resource] time=1234.5 phase={phase} rss_mib=1000.0")
            self.assertIsNotNone(label)
            self.assertNotIn(label, ("Loading features...", "Working..."))
        self.assertEqual(bo_runner._phase_from_line("[recommend_resource] phase=future_phase"), "Working...")
        (directory / "release").touch()
        self.finish(status)
        self.assertEqual(status.phase, "Done")

    def test_stack_profiling_is_disabled_without_explicit_flag(self):
        with patch.dict(os.environ, {"COMPASS_PROFILE": "0"}):
            status = bo_runner.start_job("recommend", {})
            self.finish(status)
        directory = bo_runner.job_directory(status.job_id)
        self.assertIsNone(status.error)
        self.assertFalse((directory / "profile.log").exists())
        self.assertFalse(any("worker_profile" in line for line in status.log))

    def test_opt_in_passive_profile_stays_out_of_ui_log(self):
        sentinel = "SYNTHETIC_PROFILE_LOCAL_VALUE"
        with patch.dict(os.environ, {"COMPASS_PROFILE": "1"}):
            status = bo_runner.start_job("recommend", {
                "_test_wait": True, "_test_private_value": sentinel,
            })
        directory = bo_runner.job_directory(status.job_id)
        self.until(lambda: (directory / "entered").exists())
        profile = directory / "profile.log"
        self.assertEqual(stat.S_IMODE(profile.stat().st_mode), 0o600)
        self.until(lambda: len(profile.read_text().splitlines()) >= 2)
        raw = profile.read_text()
        samples = [json.loads(line) for line in raw.splitlines()]
        for sample in samples:
            self.assertEqual(set(sample), {"time", "frames"})
            self.assertIsInstance(sample["time"], float)
            for frame in sample["frames"]:
                self.assertEqual(set(frame), {"filename", "lineno"})
                self.assertIsInstance(frame["filename"], str)
                self.assertIsInstance(frame["lineno"], int)
                self.assertGreater(frame["lineno"], 0)
        self.assertIn("job_worker.py", raw)
        self.assertNotIn(sentinel, raw)
        self.assertNotIn('"filename":', (directory / "output.log").read_text())
        self.assertFalse(any('"filename":' in line for line in bo_runner.load_job(status.job_id).log))
        (directory / "release").touch()
        self.finish(status)
        self.assertIsNone(status.error)

    def test_profile_thread_stops_and_file_closes_on_failure(self):
        from app.services import job_worker
        directory = Path(self.directory.name)
        sampled = threading.Event()
        handles = []

        def capture_profile(profile):
            handles.append(profile)
            sampled.set()

        with patch.dict(os.environ, {"COMPASS_PROFILE": "1"}), \
                patch.object(job_worker, "_write_profile_sample", side_effect=capture_profile):
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                with job_worker._profile_job(directory):
                    self.assertTrue(sampled.wait(timeout=2.0))
                    raise RuntimeError("synthetic failure")
            self.assertEqual(job_worker.PROFILE_INTERVAL_SECONDS, 30)
            self.assertTrue(handles[0].closed)
            self.assertFalse(any(thread.name == "compass-profile" for thread in threading.enumerate()))

    def test_worker_exception_does_not_publish_old_result(self):
        completed = bo_runner.start_job("recommend", {})
        self.finish(completed)
        failed = bo_runner.start_job("recommend", {"_test_error": True})
        self.finish(failed)
        self.assertIn("Synthetic calculation failed", failed.error)
        self.assertIsNone(failed.result)
        self.assertEqual(failed.phase, "Failed")
        self.assertTrue(any("RuntimeError" in line for line in failed.log))
        self.assertEqual(bo_runner.load_job(failed.job_id).error, failed.error)

    def test_missing_optional_metadata_survives_persistence_and_reconnect(self):
        status = bo_runner.start_job("recommend", {"_test_missing_metadata": True})
        self.finish(status)
        self.assertIsNone(status.error)
        recovered = bo_runner.load_job(status.job_id)
        self.assertEqual(recovered.result["meta"], {
            "shap_batch": {"rows": [{
                "feature_value": None,
                "contributions": [None, None, 0.25],
                "rank": 1,
            }]},
            "similarity": None, "literal_text": "NaN", "present": True,
        })
        self.assertEqual(Path(recovered.result["csv_path"]).read_text(),
                         "batch_rank,temperature_k\n1,300\n")
        record = (bo_runner.job_directory(status.job_id) / "status.json").read_text()
        def invalid_constant(value):
            self.fail(f"Non-standard numeric JSON survived normalization: {value}")
        self.assertEqual(json.loads(record, parse_constant=invalid_constant)["result"], recovered.result)

    def test_invalid_required_result_value_is_not_normalized_to_success(self):
        status = bo_runner.start_job("recommend", {
            "_test_missing_metadata": True, "_test_invalid_required": True,
        })
        self.finish(status)
        self.assertIsNotNone(status.error)
        self.assertEqual(status.exit_code, 1)
        self.assertIsNone(status.result)
        self.assertIsNone(bo_runner.load_job(status.job_id).result)

    @unittest.skipUnless(os.name == "posix", "POSIX signal semantics")
    def test_killed_worker_reports_signal_without_claiming_oom(self):
        status = bo_runner.start_job("recommend", {"_test_wait": True})
        self.until(lambda: (bo_runner.job_directory(status.job_id) / "entered").exists())
        self.children[-1].kill()
        self.finish(status)
        self.assertIn("SIGKILL", status.error)
        self.assertNotIn("out of memory", status.error.lower())
        self.assertEqual(status.exit_code, -signal.SIGKILL)
        self.assertIsNone(status.result)
        self.assertFalse(bo_runner.load_job(status.job_id).running)

    def test_reused_pid_is_not_treated_as_live_worker(self):
        job_id = "a" * 32
        directory = bo_runner.job_directory(job_id)
        directory.mkdir()
        bo_runner._atomic_write_json(directory / "status.json", {
            "kind": "recommend", "running": True, "phase": "Scoring candidates...",
            "started_at": time.time() - 60, "pid": os.getpid(),
            "process_token": "different-boot:1", "result": None,
        })
        status = bo_runner.load_job(job_id)
        self.assertFalse(status.running)
        self.assertIn("interrupted", status.error)
        self.assertIsNone(status.result)

    def test_logs_and_job_paths_are_bounded(self):
        log_path = Path(self.directory.name) / "large.log"
        log_path.write_text("".join(f"line {index}: " + "x" * 200 + "\n" for index in range(5000)))
        lines = bo_runner._tail_log(log_path)
        self.assertLessEqual(len(lines), bo_runner.MAX_LOG_LINES)
        self.assertLessEqual(sum(len(line.encode()) for line in lines), bo_runner.MAX_LOG_BYTES)
        self.assertTrue(lines[-1].startswith("line 4999:"))
        for invalid in ("../request", "", "a" * 31, "A" * 32, None):
            self.assertIsNone(bo_runner.load_job(invalid))

    def test_missing_recommendation_result_is_an_error(self):
        from app.services import job_worker
        # An old CSV must never be selected when the current handler aborts
        # without producing its own result.
        old_csv = Path(self.directory.name) / "old.csv"
        old_csv.write_text("old result\n")
        fake_main = types.SimpleNamespace(_run_recommend=lambda args: None)
        with patch.dict(sys.modules, {"main": fake_main}), patch.object(job_worker, "_resolve_batch_strategy"):
            with self.assertRaisesRegex(RuntimeError, "did not return"):
                job_worker._execute("recommend", vars(bo_runner._default_args()))
            fake_main._run_recommend = lambda args: {"csv_path": str(old_csv.parent / "missing.csv")}
            with self.assertRaisesRegex(RuntimeError, "not saved"):
                job_worker._execute("recommend", vars(bo_runner._default_args()))

    def test_completed_request_is_not_replayed(self):
        from app.services import job_worker
        status = bo_runner.start_job("recommend", {})
        self.finish(status)
        def forbidden(*args):
            self.fail("Completed worker request was executed twice")
        self.assertEqual(job_worker.run_job(status.job_id, executor=forbidden), 0)

    def test_launch_failure_is_persisted(self):
        with patch.object(bo_runner.subprocess, "Popen", side_effect=OSError("Cannot launch")):
            status = bo_runner.start_job("recommend", {})
        self.assertFalse(status.running)
        self.assertIn("Unable to start", status.error)
        self.assertEqual(bo_runner.load_job(status.job_id).error, status.error)

    def test_duplicate_launch_does_not_overwrite_live_job_status(self):
        first = bo_runner.start_job("recommend", {"_test_wait": True})
        directory = bo_runner.job_directory(first.job_id)
        self.until(lambda: (directory / "entered").exists())
        original_pid = json.loads((directory / "status.json").read_text())["pid"]
        duplicate = self.real_popen(
            [sys.executable, "-u", "-c", FIXTURE, first.job_id],
            cwd=bo_runner.PROJECT_ROOT, env=os.environ.copy(),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        self.children.append(duplicate)
        output, _ = duplicate.communicate(timeout=5)
        self.assertEqual(duplicate.returncode, 0, output.decode())
        recovered = bo_runner.load_job(first.job_id)
        self.assertTrue(recovered.running)
        self.assertIsNone(recovered.error)
        self.assertIsNone(recovered.result)
        self.assertEqual(json.loads((directory / "status.json").read_text())["pid"], original_pid)
        (directory / "release").touch()
        self.finish(first)
        self.assertIsNone(first.error)

    def test_batch_edits_and_reset_wait_for_compute_and_support_nested_guard(self):
        import joblib
        from app.services import data_writer, status as status_service, trainer
        checkpoint = Path(self.directory.name) / "recommend_state.pkl"
        state = {"iteration": 2, "recommendations": [
            {"iteration": 1, "top_candidates": [{"temperature_k": 300}]},
        ]}
        joblib.dump(state, checkpoint)
        original_bytes = checkpoint.read_bytes()
        campaign = checkpoint.parent / "campaign_test.pkl"
        joblib.dump({"campaign_id": "test", "trust_region": {}}, campaign)
        with patch.object(status_service, "RECOMMEND_STATE", str(checkpoint)), patch.object(trainer, "RECOMMEND_STATE", str(checkpoint)):
            active = bo_runner.start_job("recommend", {"_test_wait": True})
            directory = bo_runner.job_directory(active.job_id)
            self.until(lambda: (directory / "entered").exists())
            with self.assertRaisesRegex(data_writer.WriteError, "compute job is running"):
                data_writer.update_recommendation_batch(1, [{"temperature_k": 350}])
            with self.assertRaisesRegex(bo_runner.ComputeBusyError, "compute job is running"):
                trainer.reset_recommend_state()
            self.assertEqual(checkpoint.read_bytes(), original_bytes)
            (directory / "release").touch()
            self.finish(active)
            # The page holds an outer guard while saving CSV + checkpoint.
            with bo_runner.compute_state_guard():
                data_writer.update_recommendation_batch(1, [{"temperature_k": 350}])
            self.assertEqual(joblib.load(checkpoint)["recommendations"][0]["top_candidates"], [{"temperature_k": 350}])
            self.assertTrue(trainer.reset_recommend_state())
            self.assertTrue(checkpoint.exists())  # Request provenance survives a campaign reset.
            self.assertFalse(campaign.exists())
            self.assertEqual(len(list((checkpoint.parent / "campaign_resets").glob("*/campaign_test.pkl"))), 1)


if __name__ == "__main__":
    unittest.main()
