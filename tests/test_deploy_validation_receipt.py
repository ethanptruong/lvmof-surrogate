"""Private validation proof survives failed promotion without credentials."""
from __future__ import annotations

import copy
from contextlib import ExitStack, contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from scripts import deploy_compass as deploy


def fixture():
    run = "12345-1"
    owner = hashlib.sha256(run.encode()).hexdigest()[:16]
    identity = {"sha256": "a" * 64, "rows": 775}
    policy = {"surrogate": "rf_mi", "acquisition": "lfbo", "batch_strategy": "diverse_greedy",
        "batch_size": 3, "diversity_lambda": 0.3, "acquisition_representation": "surrogate",
        "interactive_spread_calibration": False,
        "score_weight_policy": {"enabled": False, "effective_alpha": 0.0, "configured_alpha": 0.5,
            "threshold": 7.0, "min_frequency": 0.001},
        "lfbo_policy": {"gamma": 0.15, "adaptive_gamma": False, "zero_utility_policy": "equal_priority"}}
    smoke = {key: True for key in ("ok", "ui_recovery", "request_replayed", "acquisition_route_verified",
        "lfbo_probes_passed", "distinct_batch", "finite_selected_scores", "use_current_defaults",
        "copied_target_constraints_preserved", "current_defaults_policy_verified", "input_identity_verified",
        "input_unchanged", "worker_input_identity_verified", "analysis_receipt_verified", "campaign_state_replayed",
        "supervised_no_browser_sessions", "supervised_web_health", "supervised_run_identity_verified",
        "detached_worker_outlived_idle_timeout")}
    smoke.update(lfbo_probes={"schema_version": 1, **{key: True for key in ("nondegenerate_design",
        "nondegenerate_classifier", "zero_utility_design", "zero_utility_equal_priority", "no_ei_fallback", "subprocess_exit_verified")}},
        actual_acquisition_route="classifier", full_classifier_path=True, effective_acquisition="lfbo",
        final_acquisition="lfbo", fallback_triggered=False, worker_exit_code=0, oom_kill_count=0,
        supervised_runtime_samples=30, recommendation_seconds=300.0, candidate_pool_rows=13440, request_batch_size=3,
        analysis_source_records=775, analysis_eligible_records=772, analysis_excluded_records=3, analysis_scored_records=772,
        current_default_policy=policy, raw_input_sha256_start=identity["sha256"], raw_input_sha256_end=identity["sha256"])
    smoke.update({key: "b" * 64 for key in ("request_sha256", "effective_settings_sha256", "candidate_pool_sha256",
        "exported_scientific_sha256", "exported_csv_sha256", "campaign_start_sha256", "analysis_receipt_sha256")})
    lifecycle = {key: True for key in ("detached_worker_outlived_idle_timeout", "no_browser_sessions", "clean_idle_exit",
        "restart_web_health", "original_input_preserved", "exported_result_preserved", "default_job_directory_idle_stop")}
    lifecycle.update(final_machine_state="stopped", idle_timeout_seconds=120, supervised_run_id="c" * 32,
        restart_run_id="d" * 32, supervised_started_at=1796321000.0, restart_started_at=1796321500.0)
    state = {"owner": owner, "production_id": "synthetic-production", "production_volume": "vol_" + "a" * 16,
        "smoke_volume": "vol_" + "b" * 16, "baseline_image": "registry.fly.io/mof-compass@sha256:" + "c" * 64,
        "candidate_image": "registry.fly.io/mof-compass@sha256:" + "d" * 64,
        "original_config": {"env": {"PRIVATE_SETTING": "PRIVATE_CREDENTIAL"}}, "lease_nonce": "PRIVATE_CREDENTIAL",
        "lifecycle_verified": True, "lifecycle_proof": lifecycle, "validated_streamlit_version": "1.58.0",
        "smoke_runs": [copy.deepcopy(smoke), copy.deepcopy(smoke)]}
    manifest = {"repair_id": "e" * 64, "files": [{"path": "docker-entrypoint.sh", "before_sha256": "f" * 64,
        "after_sha256": "0" * 64}, {"path": "app/services/idle_supervisor.py", "before_sha256": None, "after_sha256": "1" * 64}]}
    plan = {"production_profile": deploy.IDLE_PRODUCTION_PROFILE}
    return state, plan, manifest, identity


class ValidationReceiptTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"GITHUB_RUN_ID": "12345", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_SHA": "2" * 40})
        self.env.start(); self.addCleanup(self.env.stop)
        self.clock = patch.object(deploy.time, "time", return_value=1796322000.0)
        self.clock.start(); self.addCleanup(self.clock.stop)
        self.state, self.plan, self.manifest, self.identity = fixture()
        self.receipt = deploy.validation_receipt(self.state, self.plan, self.manifest, self.identity)

    def request(self, receipt=None):
        receipt = self.receipt if receipt is None else receipt
        digest = hashlib.sha256(json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        return {"action": "write", "owner": self.state["owner"], "receipt": receipt, "receipt_sha256": digest}

    @contextmanager
    def volume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root / "checkpoints").mkdir()
            real_open = os.open
            def mapped_open(path, *args, **kwargs):
                return real_open(str(root) if path == "/data" else path, *args, **kwargs)
            with patch("os.open", side_effect=mapped_open):
                yield root, root / "checkpoints/deployments" / self.state["owner"] / "validated.json"

    def test_builder_keeps_exact_identity_without_config_or_credentials(self):
        encoded = json.dumps(self.receipt)
        self.assertNotIn("PRIVATE_CREDENTIAL", encoded)
        self.assertNotIn("PRIVATE_SETTING", encoded)
        self.assertNotIn("lease_nonce", encoded)
        self.assertNotIn("original_config", self.receipt)
        self.assertEqual(self.receipt["input_identity"], self.identity)
        self.assertEqual(self.receipt["source_files"], self.manifest["files"])
        self.assertEqual(self.receipt["smoke_runs"][1]["request_sha256"], self.state["smoke_runs"][1]["request_sha256"])
        self.assertEqual(self.receipt["original_config_sha256"], hashlib.sha256(
            json.dumps(self.state["original_config"], sort_keys=True, separators=(",", ":")).encode()).hexdigest())

    def test_existing_validation_gates_cannot_be_replaced_by_receipt(self):
        for change in ("lifecycle", "smoke", "input", "repeat", "supervised"):
            state = copy.deepcopy(self.state)
            if change == "lifecycle": state["lifecycle_verified"] = False
            if change == "smoke": state["smoke_runs"][0]["oom_kill_count"] = 1
            if change == "input": state["smoke_runs"][1]["raw_input_sha256_start"] = "3" * 64
            if change == "repeat": state["smoke_runs"][1]["request_sha256"] = "3" * 64
            if change == "supervised": state["smoke_runs"][1]["supervised_web_health"] = False
            with self.subTest(change=change), self.assertRaises(deploy.RepairError):
                deploy.validation_receipt(state, self.plan, self.manifest, self.identity)

    def test_schema_refuses_unknown_credentials_bad_owner_and_large_payload(self):
        for location in ((), ("runtime",), ("default_policy",), ("default_policy", "score_weight_policy"), ("lifecycle",)):
            receipt = copy.deepcopy(self.receipt)
            target = receipt
            for key in location: target = target[key]
            target["FLY_API_TOKEN"] = "PRIVATE_CREDENTIAL"
            with self.subTest(location=location), patch("os.open") as open_file, self.assertRaises(ValueError):
                deploy.remote_validation_receipt(self.request(receipt))
            open_file.assert_not_called()
        for owner in ("../escape", "f" * 16):
            with patch("os.open") as open_file, self.assertRaises(ValueError):
                deploy.remote_validation_receipt({**self.request(), "owner": owner})
            open_file.assert_not_called()
        oversized = {**self.receipt, "extra": "x" * 262144}
        with self.assertRaisesRegex(ValueError, "validation_receipt_too_large"):
            deploy.remote_validation_receipt(self.request(oversized))

    def test_atomic_private_write_readback_and_identical_retry(self):
        with self.volume() as (root, path):
            request = self.request()
            result = deploy.remote_validation_receipt(request)
            self.assertEqual(result, {"saved": True, "receipt_sha256": request["receipt_sha256"]})
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(json.loads(path.read_bytes()), self.receipt)
            before = path.stat().st_ino
            self.assertEqual(deploy.remote_validation_receipt(request), result)
            self.assertEqual(path.stat().st_ino, before)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_conflicting_receipt_and_wrong_hash_never_overwrite(self):
        with self.volume() as (root, path):
            with self.assertRaisesRegex(ValueError, "validation_receipt_identity_mismatch"):
                deploy.remote_validation_receipt({**self.request(), "receipt_sha256": "f" * 64})
            self.assertFalse(path.exists())
            deploy.remote_validation_receipt(self.request())
            before = path.read_bytes()
            changed = copy.deepcopy(self.receipt); changed["validated_at"] += 1
            with self.assertRaisesRegex(ValueError, "validation_receipt_identity_mismatch"):
                deploy.remote_validation_receipt(self.request(changed))
            self.assertEqual(path.read_bytes(), before)

    def test_failed_publication_leaves_no_partial_receipt(self):
        with self.volume() as (root, path), patch("os.link", side_effect=OSError("synthetic disk failure")):
            with self.assertRaises(OSError):
                deploy.remote_validation_receipt(self.request())
            self.assertFalse(path.exists())
            self.assertEqual(list(path.parent.iterdir()), [])

    def test_symlink_directory_and_file_are_rejected(self):
        with self.volume() as (root, path):
            outside = root / "outside"; outside.mkdir()
            (root / "checkpoints/deployments").symlink_to(outside, target_is_directory=True)
            with self.assertRaises(OSError):
                deploy.remote_validation_receipt(self.request())
            self.assertEqual(list(outside.iterdir()), [])
        with self.volume() as (root, path):
            path.parent.mkdir(parents=True)
            outside = root / "outside"; outside.write_text("preserved")
            path.symlink_to(outside)
            with self.assertRaises(OSError):
                deploy.remote_validation_receipt(self.request())
            self.assertEqual(outside.read_text(), "preserved")

    def test_public_event_reports_boolean_only_after_verified_readback(self):
        def write(machine_id, function, request, **kwargs):
            self.assertEqual(machine_id, self.state["production_id"])
            self.assertIs(function, deploy.remote_validation_receipt)
            return {"saved": True, "receipt_sha256": request["receipt_sha256"]}
        with patch.object(deploy, "ssh", side_effect=write), patch.object(deploy, "save_state"), patch.object(deploy, "emit") as emit:
            deploy.persist_validation_receipt(self.state, self.plan, self.manifest, self.identity)
        emit.assert_called_once_with("validation_receipt_saved", validation_receipt_saved=True)
        with patch.object(deploy, "ssh", return_value={"saved": True, "receipt_sha256": "f" * 64}), \
                patch.object(deploy, "save_state") as save, patch.object(deploy, "emit") as emit:
            with self.assertRaisesRegex(deploy.RepairError, "validation_receipt_write_unverified"):
                deploy.persist_validation_receipt(self.state, self.plan, self.manifest, self.identity)
        save.assert_not_called(); emit.assert_not_called()

    def test_cleanup_success_and_failure_preserve_private_receipt(self):
        for fail in (False, True):
            with self.subTest(fail=fail), self.volume() as (root, path):
                deploy.remote_validation_receipt(self.request())
                before = path.read_bytes()
                state_file = root / "runner-state.json"; state_file.write_text("{}")
                state = {"owner": self.state["owner"], "volume_name": "synthetic-smoke-volume"}
                with patch.object(deploy, "api", side_effect=deploy.RepairError("synthetic_failure") if fail else None,
                                  return_value=[]), patch.object(deploy, "state_path", return_value=state_file), \
                        patch.object(deploy, "emit"), patch.object(deploy.signal, "alarm"):
                    if fail:
                        with self.assertRaises(deploy.RepairError): deploy.cleanup(state)
                    else:
                        deploy.cleanup(state)
                self.assertEqual(path.read_bytes(), before)

    def test_remote_writer_runs_with_only_its_own_source(self):
        namespace = {}
        exec(compile(inspect.getsource(deploy.remote_validation_receipt), "<remote-receipt>", "exec"), namespace)
        result = namespace["remote_validation_receipt"]({"action": "validate", "owner": self.state["owner"], "receipt": self.receipt})
        self.assertEqual(result["receipt_sha256"], self.request()["receipt_sha256"])

    def test_validation_only_interface_requires_exact_enabled_reviewed_plan(self):
        plan = deploy.load_manifest(deploy.ROOT / "scripts/compass-repair.json")
        result = {"production_id": "synthetic", "owner": self.state["owner"],
                  "receipt_sha256": self.request()["receipt_sha256"], "receipt": self.receipt}
        with patch.object(deploy, "deploy", return_value=result) as run:
            self.assertIs(deploy.validate_candidate_only(plan), result)
        run.assert_called_once_with(plan, smoke_only=True)
        for changes in ({"enabled": False}, {"expected_input_rows": 751}, {"smoke_repetitions": 1}):
            with self.subTest(changes=changes), patch.object(deploy, "deploy") as run:
                with self.assertRaisesRegex(deploy.RepairError, "validation_only_plan_unreviewed"):
                    deploy.validate_candidate_only({**plan, **changes})
            run.assert_not_called()

    def test_already_applied_candidate_binds_private_state_for_validation(self):
        repair_id = "e" * 64
        digest = "c" * 64
        base = "registry.fly.io/mof-compass@sha256:" + digest
        plan = {"production_profile": deploy.IDLE_PRODUCTION_PROFILE,
                "paths": ["docker-entrypoint.sh"], "changed_paths": ["docker-entrypoint.sh"]}
        probe = {"repair_id": repair_id, "hashes": {"docker-entrypoint.sh": "f" * 64},
                 "runtime_entrypoint_sha256": "f" * 64}
        state = {"owner": self.state["owner"]}
        with patch.object(deploy, "public_repair_inputs", return_value=({}, repair_id)), \
                patch.object(deploy, "capture", side_effect=[b"", b"", b'["/usr/local/bin/docker-entrypoint.sh"]']), \
                patch.object(deploy, "image_probe", return_value=probe), patch.object(deploy, "save_state") as save:
            candidate, manifest, already_applied = deploy.build_candidate(plan,
                {"registry": "registry.fly.io", "repository": "mof-compass", "digest": "sha256:" + digest}, state, probe)
        self.assertIs(already_applied, True)
        self.assertEqual(candidate, base)
        self.assertEqual(state["baseline_image"], base)
        self.assertEqual(state["candidate_image"], base)
        self.assertEqual(state["runtime_manifest"], manifest)
        self.assertEqual(manifest["files"], [{"path": "docker-entrypoint.sh",
            "before_sha256": "f" * 64, "after_sha256": "f" * 64}])
        save.assert_called_once_with(state)

    def test_validation_only_retains_fresh_proof_and_never_promotes(self):
        config = {"image": self.state["baseline_image"], "guest": {"cpu_kind": "shared", "cpus": 2, "memory_mb": 2048},
            "env": {}, "mounts": [{"path": "/data", "volume": self.state["production_volume"]}],
            "services": [{"protocol": "tcp", "internal_port": 8501}]}
        production = {"id": "production", "region": "sjc", "state": "started", "config": config, "image_ref": {}}
        plan = {**self.plan, "enabled": True, "paths": [row["path"] for row in self.manifest["files"]],
            "use_current_defaults": True, "expected_input_rows": 775, "smoke_repetitions": 2,
            "smoke_cpu_kind": "performance", "smoke_cpus": 1, "smoke_memory_mb": 4096}
        for drift in (None, "source", "input"):
            order, calls, written = [], [], []
            def api(method, path, body=None, **kwargs):
                calls.append((method, path))
                if method == "GET" and path == "/machines": return [production]
                if method == "GET" and path == "/machines/production": return production
                if method == "GET" and path == "/volumes/" + self.state["production_volume"]:
                    return {"encrypted": True, "attached_machine_id": "production", "size_gb": 10}
                if method == "POST" and path == "/volumes": return {"id": self.state["smoke_volume"]}
                if method == "POST" and path == "/machines": return {"id": "clone"}
                self.fail("unexpected API operation during validation-only run")
            def ssh(machine, function, payload, **kwargs):
                if function is deploy.remote_deployment_fence:
                    self.assertEqual(payload["action"], "probe")
                    return {"admission_contract_verified": True}
                if function is deploy.remote_probe:
                    hashes = {row["path"]: row["before_sha256" if machine == "production" else "after_sha256"]
                              for row in self.manifest["files"]}
                    entrypoint = hashes["docker-entrypoint.sh"]
                    if machine == "production" and "lifecycle" in order:
                        order.append("fresh_source")
                        if drift == "source": hashes["docker-entrypoint.sh"] = "9" * 64
                    return {"hashes": hashes, "runtime_entrypoint_sha256": entrypoint, "streamlit_version": "1.58.0",
                        "scratch_disk_backed": True, "scratch_filesystem": "overlay", "scratch_available_bytes": 8 * 1024**3,
                        "jobs": {"scan_complete": True, "active_jobs": 0, "uncertain_jobs": 0}}
                if function is deploy.remote_input_identity:
                    if machine == "production" and "lifecycle" in order:
                        order.append("fresh_input")
                        if drift == "input": return {**self.identity, "sha256": "9" * 64}
                    return self.identity
                if function is deploy.remote_smoke:
                    order.append("smoke" + str(payload["run_index"]))
                    return copy.deepcopy(self.state["smoke_runs"][payload["run_index"] - 1])
                if function is deploy.remote_validation_receipt:
                    self.assertEqual(machine, "production")
                    self.assertEqual(order[-2:], ["fresh_source", "fresh_input"])
                    order.append("receipt"); written.append(payload["receipt"])
                    proof = deploy.remote_validation_receipt({"action": "validate", "owner": payload["owner"], "receipt": payload["receipt"]})
                    self.assertEqual(proof["receipt_sha256"], payload["receipt_sha256"])
                    return {"saved": True, **proof}
                self.fail("unexpected SSH operation during validation-only run")
            def build(plan, image, state, probe):
                state["baseline_image"] = self.state["baseline_image"]
                state["candidate_image"] = self.state["candidate_image"]
                return self.state["candidate_image"], self.manifest, False
            def start(state, manifest):
                state.update(lifecycle_run_id="c" * 32, lifecycle_started_at=1796321000.0,
                             validated_streamlit_version="1.58.0")
                order.append("supervisor")
            def lifecycle(state, manifest, smoke, identity):
                deploy.require_supervised_smoke(smoke)
                state.update(lifecycle_verified=True, lifecycle_proof=copy.deepcopy(self.state["lifecycle_proof"]))
                order.append("lifecycle")
            with self.subTest(drift=drift), ExitStack() as stack:
                patches = {"api": {"side_effect": api}, "ssh": {"side_effect": ssh},
                    "preflight_staging_restart": {"side_effect": lambda *args: order.append("restart_preflight")},
                    "build_candidate": {"side_effect": build}, "start_staging_runtime": {"side_effect": start},
                    "finish_staging_lifecycle": {"side_effect": lifecycle}, "save_state": {}, "emit": {},
                    "wait_for": {"return_value": {}}, "newest_snapshot": {"return_value": {"id": "snapshot"}}}
                for name, options in patches.items(): stack.enter_context(patch.object(deploy, name, **options))
                snapshot = stack.enter_context(patch.object(deploy, "fresh_snapshot"))
                cleanup = stack.enter_context(patch.object(deploy, "cleanup"))
                if drift:
                    with self.assertRaises(deploy.RepairError): deploy.deploy(plan, smoke_only=True)
                    self.assertEqual(written, [])
                else:
                    result = deploy.deploy(plan, smoke_only=True)
                    self.assertEqual(result["receipt"], written[0])
                    self.assertEqual(result["production_id"], "production")
                    self.assertEqual(order, ["restart_preflight", "smoke1", "supervisor", "smoke2", "lifecycle", "fresh_source", "fresh_input", "receipt"])
                snapshot.assert_called_once()
                cleanup.assert_called_once()
            self.assertFalse(any(method != "GET" and path.startswith("/machines/production") for method, path in calls))


if __name__ == "__main__":
    unittest.main()
