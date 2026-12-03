"""Exact authorization, preservation, and rollback for on-demand Fly sizing."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import io
import json
from pathlib import Path
import sys
import tempfile
import tomllib
from types import ModuleType, SimpleNamespace
import unittest
import urllib.error
from unittest.mock import patch

from scripts import deploy_compass as deploy


def profile_plan():
    return {"production_profile": deploy.IDLE_PRODUCTION_PROFILE,
            "smoke_cpu_kind": "performance", "smoke_cpus": 1, "smoke_memory_mb": 4096}


def original_config():
    return {"image": "original", "guest": {"cpu_kind": "shared", "cpus": 2,
                "memory_mb": 2048, "kernel_args": ["synthetic-preserved-setting"]},
            "env": {"PRIVATE_SYNTHETIC_SETTING": "preserved", "PORT": "8501"},
            "mounts": [{"path": "/data", "volume": "synthetic-original-volume"}],
            "services": [{"protocol": "tcp", "internal_port": 8501,
                "autostop": "suspend", "autostart": True, "min_machines_running": 1,
                "ports": [{"port": 80, "handlers": ["http"], "force_https": True},
                          {"port": 443, "handlers": ["tls", "http"]}],
                "checks": [{"type": "http", "path": "/_stcore/health", "interval": "30s"}]}],
            "restart": {"policy": "always", "max_retries": 10},
            "metadata": {"synthetic-private-marker": "preserved"},
            "init": {}, "dns": {"skip_registration": False}}


class IdleProfileTests(unittest.TestCase):
    def test_build_diagnostics_allow_only_fixed_codes(self):
        marker = b"#9 0.2 COMPASS_REPAIR_BUILD_V1 "
        record = {"status": "repair_failed", "code": "changed_private_deployment_file",
                  "private": "PRIVATE SOURCE AND PATH"}
        with patch.object(deploy, "emit") as emit:
            deploy.report_build_failure(b"PRIVATE OUTPUT", marker + json.dumps(record).encode())
        emit.assert_called_once_with("repair_build_diagnostic", code="changed_private_deployment_file")
        for invalid in ({**record, "code": "PRIVATE"}, {**record, "code": {"PRIVATE": "value"}},
                        {**record, "status": "PRIVATE"}):
            with patch.object(deploy, "emit") as emit:
                deploy.report_build_failure(marker + json.dumps(invalid).encode(), b"PRIVATE")
            emit.assert_not_called()

    def test_performance_promotion_requires_exact_reviewed_profile(self):
        plan = profile_plan()
        self.assertEqual(deploy.smoke_guest(plan, smoke_only=False), deploy.IDLE_GUEST)
        del plan["production_profile"]
        with self.assertRaisesRegex(deploy.RepairError, "performance_smoke_only_required"):
            deploy.smoke_guest(plan, smoke_only=False)
        for profile in (None, True, 1, {}, [], "performance-4gb", "performance-8gb-idle-v1"):
            with self.subTest(profile=profile), patch.object(deploy, "api") as request:
                with self.assertRaisesRegex(deploy.RepairError, "invalid_production_profile"):
                    deploy.deploy({**profile_plan(), "production_profile": profile,
                                   "enabled": True, "paths": ["main.py"]})
                request.assert_not_called()

    def test_profile_forbids_other_stage_sizes_and_active_job_restart(self):
        for change in ({"smoke_cpu_kind": "shared", "smoke_cpus": 4},
                       {"smoke_cpu_kind": "shared", "smoke_cpus": 2, "smoke_memory_mb": 2048},
                       {"restart_active_recommendation": True}):
            with self.subTest(change=change), patch.object(deploy, "api") as request:
                with self.assertRaises(deploy.RepairError):
                    deploy.deploy({**profile_plan(), "enabled": True, "paths": ["main.py"], **change})
                request.assert_not_called()

    def test_target_changes_only_authorized_fields(self):
        original = original_config()
        before = copy.deepcopy(original)
        expected = copy.deepcopy(original)
        expected["image"] = "candidate"
        expected["guest"].update(cpu_kind="performance", cpus=1, memory_mb=4096)
        expected["services"][0].update(autostop=False, autostart=True, min_machines_running=0)
        expected["env"]["COMPASS_IDLE_TIMEOUT_SECONDS"] = "600"
        expected["restart"] = {"policy": "on-failure", "max_retries": 3}
        self.assertEqual(deploy.production_config(profile_plan(), original, "candidate"), expected)
        self.assertEqual(original, before)
        self.assertEqual(deploy.production_config(profile_plan(), expected, "candidate"), expected)
        legacy = copy.deepcopy(original); legacy["image"] = "candidate"
        self.assertEqual(deploy.production_config({}, original, "candidate"), legacy)

    def test_stopped_target_wakes_only_with_existing_exact_idle_profile(self):
        config = deploy.production_config(profile_plan(), original_config(), "current")
        stopped = {"id": "synthetic-production", "state": "stopped", "config": config}
        running = {**stopped, "state": "started"}
        with patch.object(deploy, "api") as request, patch.object(deploy, "wait_for", return_value=running), patch.object(deploy, "emit"):
            self.assertEqual(deploy.wake_existing_idle_production(profile_plan(), stopped), running)
        request.assert_called_once_with("POST", "/machines/synthetic-production/start")
        for original in (original_config(), {**config, "env": {}}):
            with patch.object(deploy, "api") as request, self.assertRaises(deploy.RepairError):
                deploy.wake_existing_idle_production(profile_plan(), {**stopped, "config": original})
            request.assert_not_called()

    def test_unreviewed_process_service_schedule_and_size_are_refused(self):
        for change in ({"init": {"exec": ["private-runtime"]}},
                       {"init": {"entrypoint": ["private-runtime"]}},
                       {"init": {"cmd": ["private-runtime"]}},
                       {"processes": [{"exec": ["private-runtime"]}]},
                       {"schedule": "weekly"}, {"auto_destroy": True},
                       {"size": "performance-8x"}, {"services": []},
                       {"services": [{"protocol": "tcp", "internal_port": 8000}]},
                       {"services": [{"protocol": "udp", "internal_port": 8501}]},
                       {"guest": {"cpu_kind": "performance", "cpus": 2, "memory_mb": 8192}}):
            with self.subTest(change=change):
                original = {**original_config(), **change}
                before = copy.deepcopy(original)
                with self.assertRaises(deploy.RepairError):
                    deploy.production_config(profile_plan(), original, "candidate")
                self.assertEqual(original, before)

    def test_manifest_and_fly_config_agree_on_authorized_target(self):
        plan = deploy.load_manifest(deploy.ROOT / "scripts/compass-repair.json")
        self.assertEqual(plan["production_profile"], deploy.IDLE_PRODUCTION_PROFILE)
        self.assertIs(plan["smoke_only"], False)
        self.assertEqual(deploy.smoke_guest(plan, smoke_only=False), deploy.IDLE_GUEST)
        config = tomllib.loads((deploy.ROOT / "fly.toml").read_text())
        self.assertEqual(config["env"]["COMPASS_IDLE_TIMEOUT_SECONDS"], "600")
        self.assertEqual(config["http_service"]["auto_stop_machines"], "off")
        self.assertIs(config["http_service"]["auto_start_machines"], True)
        self.assertEqual(config["http_service"]["min_machines_running"], 0)
        self.assertEqual(config["vm"], [{"size": "performance-1x", "memory": "4gb"}])
        self.assertEqual(config["restart"], [{"policy": "on-failure", "retries": 3}])

    def test_runtime_entrypoint_must_match_source_before_and_after_update(self):
        manifest = {"files": [{"path": "docker-entrypoint.sh", "before_sha256": "old",
                               "after_sha256": "new"}]}
        for digest, state in (("old", "before"), ("new", "after")):
            probe = {"hashes": {"docker-entrypoint.sh": digest}, "runtime_entrypoint_sha256": digest}
            self.assertEqual(deploy.source_state(probe, manifest), state)
            for installed in (None, "unreviewed"):
                with self.assertRaisesRegex(deploy.RepairError, "runtime_entrypoint_mismatch"):
                    deploy.source_state({**probe, "runtime_entrypoint_sha256": installed}, manifest)

    def test_rollback_restores_exact_original_resource_and_lifecycle_config(self):
        original = original_config()
        expected = deploy.production_config(profile_plan(), original, "candidate")
        state = {"production_update_pending": True, "production_verified": False,
                 "production_id": "synthetic-production", "candidate_image": "candidate",
                 "original_config": original, "expected_config": expected, "lease_nonce": "synthetic-nonce"}
        current = {"config": expected, "instance_id": "synthetic-current-instance"}
        with patch.object(deploy, "api", return_value=current) as request, \
                patch.object(deploy, "get_lease", return_value={"nonce": "synthetic-nonce"}), \
                patch.object(deploy, "save_state"), patch.object(deploy, "wait_for"), patch.object(deploy, "emit"):
            deploy.rollback_if_needed(state)
        request.assert_any_call("POST", "/machines/synthetic-production",
            {"config": original, "current_version": "synthetic-current-instance"}, nonce="synthetic-nonce")
        self.assertIs(state["production_update_pending"], False)

    def test_rollback_refuses_changes_outside_recorded_target(self):
        original = original_config()
        expected = deploy.production_config(profile_plan(), original, "candidate")
        for changed in ("mounts", "env", "guest", "services", "restart", "original_image"):
            with self.subTest(changed=changed):
                current = copy.deepcopy(expected)
                if changed == "original_image": current["image"] = original["image"]
                else: current[changed] = {"unrelated": "change"}
                state = {"production_update_pending": True, "production_id": "synthetic-production",
                         "candidate_image": "candidate", "original_config": original, "expected_config": expected}
                with patch.object(deploy, "api", return_value={"config": current}) as request:
                    with self.assertRaisesRegex(deploy.RepairError, "rollback_refused_configuration_drift"):
                        deploy.rollback_if_needed(state)
                request.assert_called_once_with("GET", "/machines/synthetic-production")

    def test_clean_stop_accepts_documented_omitted_zero_fields_but_rejects_errors(self):
        event = {"exited_at": "2026-12-03T12:00:00Z"}
        def machine(value):
            return {"state": "stopped", "events": [{"request": {"exit_event": value}}]}
        deploy.require_clean_machine_stop(machine(event), not_before=1)
        deploy.require_clean_machine_stop(machine({**event, "exit_code": 0, "oom_killed": False}), not_before=1)
        for change in ({"exit_code": 1}, {"guest_exit_code": 137}, {"oom_killed": True},
                       {"signal": 15}, {"requested_stop": True}, {"restarting": True},
                       {"exit_code": False}, {"exited_at": None}, {"exited_at": "invalid"}):
            with self.subTest(change=change), patch.object(deploy, "emit"), self.assertRaises(deploy.RepairError):
                deploy.require_clean_machine_stop(machine({**event, **change}), not_before=1)
        with patch.object(deploy, "emit"), self.assertRaises(deploy.RepairError):
            deploy.require_clean_machine_stop(machine(event), not_before=9999999999)
        conflicting = machine(event)
        conflicting["events"][0]["request"]["MonitorEvent"] = {"exit_event": {"exited_at": "2026-12-03T12:01:00Z"}}
        with patch.object(deploy, "emit"), self.assertRaisesRegex(deploy.RepairError, "staging_idle_exit_disagreement"):
            deploy.require_clean_machine_stop(conflicting, not_before=1)

    def test_clean_stop_accepts_observed_fly_unsignaled_exit(self):
        # Actual exit fields from the owned staged validation run. Reconstruct
        # its stopped state before cleanup changed the archived state.
        observed = {"type": "exit", "timestamp": 1796323138461,
                    "request": {"exit_event": {
                        "exited_at": "2026-12-03T18:38:58.239Z",
                        "exit_code": 0, "guest_exit_code": 0,
                        "signal": -1, "guest_signal": -1,
                        "oom_killed": False, "requested_stop": False, "restarting": False}}}
        machine = {"state": "stopped", "events": [observed]}
        before = copy.deepcopy(machine)
        started_at = deploy.datetime.fromisoformat("2026-12-03T18:31:30+00:00").timestamp()
        with patch.object(deploy, "emit") as emit:
            deploy.require_clean_machine_stop(machine, not_before=started_at)
        emit.assert_not_called()
        self.assertEqual(machine, before)

    def test_clean_stop_normalizes_equivalent_no_signal_envelopes(self):
        event = {"exited_at": "2026-12-03T18:38:58.239Z"}
        forms = ({}, {"signal": 0, "guest_signal": 0},
                 {"signal": -1, "guest_signal": -1}, {"signal": -1, "guest_signal": 0},
                 {"signal": 0, "guest_signal": -1})
        for direct in forms:
            for monitor in forms:
                with self.subTest(direct=direct, monitor=monitor), patch.object(deploy, "emit") as emit:
                    deploy.require_clean_machine_stop({"state": "stopped", "events": [{"request": {
                        "exit_event": {**event, **direct},
                        "MonitorEvent": {"exit_event": {**event, **monitor}}}}]}, not_before=1)
                emit.assert_not_called()

    def test_clean_stop_rejects_nonzero_codes_signals_and_bad_types(self):
        event = {"exited_at": "2026-12-03T18:38:58.239Z"}
        groups = (("exit_code", "guest_exit_code"), ("signal", "guest_signal"),
                  ("oom_killed", "requested_stop", "restarting"))
        rejected = ((-2, -1, 1, 137, True, False, 0.0, "0", None),
                    (-2, -9, 1, 9, 15, True, False, -1.0, "-1", None),
                    (True, 0, 1, "false", None))
        for fields, values in zip(groups, rejected):
            for field in fields:
                for value in values:
                    with self.subTest(field=field, value=value), patch.object(deploy, "emit"), \
                            self.assertRaisesRegex(deploy.RepairError, "staging_idle_exit_not_clean"):
                        deploy.require_clean_machine_stop({"state": "stopped", "events": [
                            {"request": {"exit_event": {**event, field: value}}}]}, not_before=1)

    def test_clean_stop_timestamp_and_shape_diagnostics_never_expose_payload(self):
        cases = [
            ({"state": "stopped", "events": "PRIVATE"}, "invalid_event_collection"),
            ({"state": "stopped", "events": ["PRIVATE"]}, "invalid_event"),
            ({"state": "stopped", "events": [{"request": "PRIVATE"}]}, "invalid_request"),
            ({"state": "stopped", "events": [{"request": {"MonitorEvent": "PRIVATE"}}]}, "invalid_monitor_event"),
            ({"state": "stopped", "events": [{"request": {"exit_event": "PRIVATE"}}]}, "invalid_exit_event"),
        ]
        for stamp in (None, 1796323138239, "PRIVATE", "2026-12-03T18:38:58", "1970-01-01T00:00:00Z"):
            cases.append(({"state": "stopped", "events": [{"request": {
                "exit_event": {"exited_at": stamp, "private": "PRIVATE"}}}]}, "invalid_exit_timestamp"))
        for machine, category in cases:
            with self.subTest(category=category), patch.object(deploy, "emit") as emit:
                with self.assertRaisesRegex(deploy.RepairError, "staging_idle_exit_not_clean"):
                    deploy.require_clean_machine_stop(machine, not_before=1)
            emit.assert_called_once_with("staging_idle_exit_diagnostic", category=category)
            self.assertNotIn("PRIVATE", str(emit.call_args))

    def test_clean_stop_stale_event_diagnostic_preserves_current_run_boundary(self):
        with patch.object(deploy, "emit") as emit:
            with self.assertRaisesRegex(deploy.RepairError, "staging_idle_exit_not_clean"):
                deploy.require_clean_machine_stop({"state": "stopped", "events": [{"request": {
                    "exit_event": {"exited_at": "2026-12-03T18:38:58.239Z", "signal": -1}}}]},
                    not_before=9999999999)
        emit.assert_called_once_with("staging_idle_exit_diagnostic", category="exit_before_current_run")

    def test_short_idle_timeout_is_restricted_to_owned_cordoned_clone(self):
        state = {"owner": "a" * 16, "production_id": "production", "production_volume": "prod-volume",
                 "smoke_machine": "clone", "smoke_volume": "clone-volume", "candidate_image": "candidate"}
        config = {"image": "candidate", "guest": deploy.IDLE_GUEST.copy(),
                  "mounts": [{"path": "/data", "volume": "clone-volume"}],
                  "metadata": {deploy.OWNER_KEY: state["owner"]},
                  "env": {"COMPASS_REPAIR_SMOKE": state["owner"]},
                  "init": {"exec": ["/bin/sleep", "infinity"]}}
        machine = {"id": "clone", "config": config}
        updated = deploy.stage_runtime_config(state, machine)
        self.assertEqual(updated["init"], {})
        self.assertEqual(updated["env"]["COMPASS_IDLE_TIMEOUT_SECONDS"], "120")
        self.assertTrue(updated["env"]["COMPASS_JOB_DIR"].endswith(state["owner"] + "-run2"))
        self.assertEqual(config["init"], {"exec": ["/bin/sleep", "infinity"]})
        default = deploy.stage_runtime_config(state, {"id": "clone", "config": updated}, default_job_directory=True)
        self.assertNotIn("COMPASS_JOB_DIR", default["env"])
        for change in ({"services": [{"internal_port": 8501}]}, {"checks": None},
                       {"metadata": {deploy.OWNER_KEY: "another-owner"}},
                       {"mounts": [{"path": "/data", "volume": "prod-volume"}]},
                       {"image": "another-image"}):
            with self.subTest(change=change), self.assertRaises(deploy.RepairError):
                deploy.stage_runtime_config(state, {"id": "clone", "config": {**config, **change}})
        with self.assertRaises(deploy.RepairError):
            deploy.stage_runtime_config(state, {"id": "production", "config": config})

    def test_worker_proof_requires_live_compute_longer_than_idle_timeout(self):
        proof = {"supervised_no_browser_sessions": True, "supervised_web_health": True,
                 "supervised_run_identity_verified": True, "detached_worker_outlived_idle_timeout": True,
                 "supervised_runtime_samples": 30, "recommendation_seconds": 300}
        deploy.require_supervised_smoke(proof)
        for key, value in proof.items():
            changed = {**proof, key: False if type(value) is bool else 1}
            with self.subTest(key=key), self.assertRaises(deploy.RepairError):
                deploy.require_supervised_smoke(changed)
        private = {**proof, "exported_csv_path": "/data/PRIVATE.csv", "exported_csv_sha256": "PRIVATE",
                   "supervised_run_id": "PRIVATE", "runtime_receipts": {"owner": "PRIVATE"}}
        self.assertNotIn("PRIVATE", json.dumps(deploy.sanitize_smoke(private, [])))

    def test_lifecycle_explicitly_starts_updated_owned_clone_before_health_checks(self):
        started_at = deploy.datetime.fromisoformat("2026-12-03T12:00:00+00:00").timestamp()
        state = {"owner": "a" * 16, "production_id": "production", "production_volume": "prod-volume",
                 "smoke_machine": "clone", "smoke_volume": "clone-volume", "candidate_image": "candidate",
                 "lifecycle_run_id": "b" * 32, "lifecycle_started_at": started_at,
                 "lifecycle_job_directory": "/data/checkpoints/repair-smoke-jobs/synthetic-run2"}
        config = {"image": "candidate", "guest": deploy.IDLE_GUEST.copy(),
                  "mounts": [{"path": "/data", "volume": "clone-volume"}],
                  "metadata": {deploy.OWNER_KEY: state["owner"]}, "init": {},
                  "env": {"COMPASS_REPAIR_SMOKE": state["owner"],
                          "COMPASS_JOB_DIR": state["lifecycle_job_directory"]}}
        stopped = {"id": "clone", "state": "stopped", "instance_id": "old-instance", "config": config,
                   "events": [{"request": {"exit_event": {"exited_at": "2026-12-03T12:05:00Z", "signal": -1}}}]}
        second_stop = {**stopped, "events": [{"request": {"exit_event": {
            "exited_at": "2026-12-03T12:09:00Z", "signal": -1}}}]}
        proof = {"supervised_no_browser_sessions": True, "supervised_web_health": True,
                 "supervised_run_identity_verified": True, "detached_worker_outlived_idle_timeout": True,
                 "supervised_runtime_samples": 30, "recommendation_seconds": 300,
                 "exported_csv_path": "/data/synthetic.csv", "exported_csv_sha256": "d" * 64}
        identity = {"sha256": "e" * 64, "rows": 775}
        probe = {
            "capabilities": {"streamlit_version": "1.58.0", "server_backend": "starlette",
                "javascript_html": True, "route_factory": True, "session_states": True, "supported": True},
            "current": {"run_id": "c" * 32, "started_at": started_at + 360,
                "server_pid": 20, "supervisor_pid": 1, "idle_timeout_seconds": 120},
            "session_state": {"run_id": "c" * 32, "pid": 20, "ready": True, "connected": False},
            "previous_exit": {"run_id": state["lifecycle_run_id"], "reason": "idle", "exit_code": 0,
                "server_exit_code": 0, "signal": None, "idle_timeout_seconds": 120,
                "started_at": started_at, "stopped_at": started_at + 300},
            "artifact_sha256": proof["exported_csv_sha256"],
        }
        order = []
        def restart(actual_state, actual_stopped, target, *, phase):
            self.assertEqual(actual_state, state)
            self.assertEqual(actual_stopped, stopped)
            self.assertEqual(phase, "staging_restart")
            self.assertEqual(target, deploy.stage_runtime_config(state, stopped, default_job_directory=True))
            self.assertNotIn("COMPASS_JOB_DIR", target["env"])
            order.extend(["update", "start"])
            return {**stopped, "state": "started", "config": target}
        def health(machine_id, manifest):
            self.assertEqual(machine_id, "clone")
            self.assertEqual(order, ["update", "start"])
            order.append("health")
        with patch.object(deploy, "wait_for", side_effect=[stopped, second_stop]) as wait, \
                patch.object(deploy, "update_owned_staging_and_start", side_effect=restart) as restart_call, \
                patch.object(deploy, "wait_health", side_effect=health), \
                patch.object(deploy, "ssh", side_effect=[identity, probe]) as ssh, \
                patch.object(deploy, "save_state"), patch.object(deploy, "emit") as emit:
            deploy.finish_staging_lifecycle(state, {"files": []}, proof, identity)
        self.assertEqual(order, ["update", "start", "health"])
        self.assertEqual(restart_call.call_count, 1)
        self.assertEqual(wait.call_count, 2)
        self.assertTrue(all(call.kwargs["seconds"] == 300 for call in wait.call_args_list))
        self.assertEqual(ssh.call_args_list[0].args[1], deploy.remote_input_identity)
        self.assertEqual(ssh.call_args_list[1].args[1], deploy.remote_idle_runtime)
        self.assertEqual(ssh.call_args_list[1].args[2]["previous_job_dir"], state["lifecycle_job_directory"])
        self.assertIs(state["lifecycle_verified"], True)
        self.assertEqual(emit.call_args.args[0], "staging_lifecycle_verified")
        self.assertIs(emit.call_args.kwargs["default_job_directory_idle_stop"], True)

    @contextmanager
    def fence_fixture(self):
        contract = deploy.deployment_fence_contract()
        with tempfile.TemporaryDirectory() as directory:
            jobs = Path(directory) / "jobs"; jobs.mkdir()
            source = deploy.ROOT / "app/services/bo_runner.py"
            actual_path = Path
            def mapped_path(*args, **kwargs):
                if args and str(args[0]) == "/data/checkpoints/jobs": return jobs
                if args and str(args[0]) == "/app/app/services/bo_runner.py": return source
                return actual_path(*args, **kwargs)
            locked = []
            blocked = set()
            @contextmanager
            def acquire(path):
                if str(path) in blocked: raise BlockingIOError("synthetic held lock")
                locked.append(Path(path).name)
                yield
            class Busy(RuntimeError): pass
            def check_admission():
                if (jobs / "deployment.json").exists(): raise Busy()
            module = ModuleType("app.services")
            module.bo_runner = SimpleNamespace(jobs_dir=lambda: jobs,
                _file_lock=lambda path: SimpleNamespace(acquire=lambda timeout: acquire(path)),
                _worker_alive=lambda value: value.get("synthetic_live", False),
                _check_admission=check_admission, ComputeBusyError=Busy,
                _atomic_write_json=lambda path, value: path.write_text(json.dumps(value)))
            with patch("pathlib.Path", side_effect=mapped_path), patch("os.chdir"), \
                    patch.dict(sys.modules, {"app.services": module}), patch.object(sys, "path", sys.path.copy()), \
                    patch.dict("os.environ", {"COMPASS_DEPLOYMENT_OWNER": ""}):
                yield jobs, contract, locked, blocked

    def test_fence_verifies_live_contract_and_releases_only_own_marker(self):
        with self.fence_fixture() as (jobs, contract, locked, blocked):
            request = {"owner": "a" * 32, "contract": contract, "action": "probe"}
            self.assertTrue(deploy.remote_deployment_fence(request)["admission_contract_verified"])
            self.assertEqual(list(jobs.iterdir()), [])
            self.assertTrue(deploy.remote_deployment_fence({**request, "action": "acquire"})["fenced"])
            self.assertEqual(locked[:2], ["admission.lock", "compute.lock"])
            marker = jobs / "deployment.json"
            before = marker.read_bytes()
            with self.assertRaisesRegex(ValueError, "deployment_fence_owned_elsewhere"):
                deploy.remote_deployment_fence({**request, "owner": "b" * 32, "action": "release"})
            self.assertEqual(marker.read_bytes(), before)
            self.assertTrue(deploy.remote_deployment_fence({**request, "action": "release"})["released"])
            self.assertFalse(marker.exists())
            with self.assertRaisesRegex(ValueError, "live_admission_contract_mismatch"):
                deploy.remote_deployment_fence({**request, "contract": {**contract, "start_job": "unreviewed"}})
            self.assertFalse(marker.exists())

    def test_fence_refuses_live_pending_and_unknown_jobs_without_mutation(self):
        for record in ({"running": True, "synthetic_live": True}, {"running": "unknown"}, None):
            with self.subTest(record=record), self.fence_fixture() as (jobs, contract, locked, blocked):
                job = jobs / ("b" * 32); job.mkdir()
                if record is not None: (job / "status.json").write_text(json.dumps(record))
                with self.assertRaises(ValueError):
                    deploy.remote_deployment_fence({"owner": "a" * 32, "contract": contract, "action": "acquire"})
                self.assertFalse((jobs / "deployment.json").exists())
        with self.fence_fixture() as (jobs, contract, locked, blocked):
            blocked.add(str(jobs / "compute.lock"))
            with self.assertRaises(BlockingIOError):
                deploy.remote_deployment_fence({"owner": "a" * 32, "contract": contract, "action": "acquire"})
            self.assertFalse((jobs / "deployment.json").exists())
            self.assertTrue(deploy.remote_deployment_fence({"owner": "a" * 32, "contract": contract, "action": "release"})["released"])


class LifecycleRestartTests(unittest.TestCase):
    def setUp(self):
        self.before = {"image": "private-image", "env": {"PRIVATE": "private-value"},
            "mounts": [{"volume": "private-volume", "path": "/data"}], "init": {}, "services": [], "checks": {}}
        self.after = copy.deepcopy(self.before); self.after["env"]["REVIEWED"] = "new"

    def machine(self, version, state, config):
        return {"id": "clone", "instance_id": version, "state": state, "config": copy.deepcopy(config)}

    @contextmanager
    def transport(self, *, failure=None, drift=None, old_reads=1):
        old = self.machine("v1", "stopped", self.before)
        new = self.machine("v2", "created", self.after)
        records, saved = [], []
        situation = {"updated": False, "ready_reads": old_reads, "starts": 0,
            "lease": {"nonce": "owned-v1", "version": "v1", "expires_at": 1600.0}}
        def request(method, path, body=None, **kwargs):
            records.append((method, path, copy.deepcopy(body), copy.deepcopy(kwargs)))
            if path.endswith("/lease"):
                if method == "GET": return {"data": copy.deepcopy(situation["lease"])}
                if method == "DELETE": situation["lease"] = {}; return {}
                if method == "POST":
                    situation["lease"] = {"nonce": "owned-v2", "version": "v2", "expires_at": 1600.0}
                    return {"data": copy.deepcopy(situation["lease"])}
            if method == "GET":
                if not situation["updated"]: return copy.deepcopy(old)
                if situation["ready_reads"]:
                    situation["ready_reads"] -= 1; return copy.deepcopy(old)
                result = copy.deepcopy(new)
                if drift == "version": result["instance_id"] = "unreviewed-v3"
                if drift == "config": result["config"]["env"]["PRIVATE"] = "changed"
                return result
            if path == "/machines/clone" and method == "POST":
                if failure == "update": raise deploy.RepairError("api_http_412")
                self.assertEqual(body["current_version"], "v1")
                self.assertIs(body["skip_launch"], True)
                self.assertIs(body["skip_service_registration"], True)
                self.assertEqual(kwargs["nonce"], "owned-v1")
                situation["updated"] = True
                return copy.deepcopy(new)
            if path == "/machines/clone/start":
                self.assertEqual(situation["ready_reads"], 0)
                self.assertEqual(kwargs["nonce"], "owned-v2")
                self.assertEqual(situation["lease"]["version"], "v2")
                situation["starts"] += 1
                if failure and situation["starts"] == 1:
                    error = deploy.RepairError("api_http_412"); error.fly_category = failure
                    if failure in {"build_not_ready", "created_not_ready"}: new["state"] = "stopped"
                    if drift == "lease": situation["lease"]["nonce"] = "FOREIGN"
                    raise error
                new["state"] = "started"; return {}
            raise AssertionError((method, path))
        with patch.object(deploy, "api", side_effect=request), patch.object(deploy.time, "time", return_value=1000.0), patch.object(deploy.time, "sleep"), patch.object(deploy, "emit") as emit:
            yield records, saved, situation, emit

    def run_helper(self, saved):
        return deploy.update_stopped_machine_and_start("clone", self.before, self.after,
            phase="staging_restart", nonce="owned-v1", save_nonce=lambda nonce: saved.append(nonce))

    def test_new_version_is_observed_and_lease_rebound_before_single_start(self):
        with self.transport(old_reads=2) as (records, saved, situation, emit):
            result = self.run_helper(saved)
        self.assertEqual(result["state"], "started")
        self.assertEqual(situation["starts"], 1)
        self.assertEqual(saved, [None, "owned-v2"])
        post_update = next(index for index, row in enumerate(records) if row[:2] == ("POST", "/machines/clone"))
        start = next(index for index, row in enumerate(records) if row[:2] == ("POST", "/machines/clone/start"))
        self.assertGreaterEqual(sum(row[:2] == ("GET", "/machines/clone") for row in records[post_update + 1:start]), 4)
        self.assertNotIn("private-value", str(emit.call_args_list))

    def test_exact_official_refusals_allow_one_guarded_retry(self):
        for category in ("build_not_ready", "created_not_ready"):
            with self.subTest(category=category), self.transport(failure=category) as (records, saved, situation, emit):
                self.assertEqual(self.run_helper(saved)["state"], "started")
                self.assertEqual(situation["starts"], 2)

    def test_unknown_or_capacity_412_is_not_retried(self):
        for category in ("unclassified", "volume_placement_capacity", "replacement_in_progress", "stopping"):
            with self.subTest(category=category), self.transport(failure=category) as (records, saved, situation, emit):
                with self.assertRaisesRegex(deploy.RepairError, "api_http_412"): self.run_helper(saved)
                self.assertEqual(situation["starts"], 1)
                diagnostic = [call.kwargs for call in emit.call_args_list if call.args == ("machine_lifecycle_api_failure",)]
                self.assertEqual(diagnostic[-1]["operation"], "start")
                self.assertEqual(diagnostic[-1]["category"], category)

    def test_failed_update_is_not_retried_or_started(self):
        with self.transport(failure="update") as (records, saved, situation, emit):
            with self.assertRaisesRegex(deploy.RepairError, "api_http_412"): self.run_helper(saved)
        self.assertEqual(situation["starts"], 0)
        self.assertEqual(sum(row[:2] == ("POST", "/machines/clone") for row in records), 1)
        self.assertEqual(emit.call_args.kwargs["operation"], "update")

    def test_unexpected_config_version_or_retry_lease_never_starts(self):
        for drift in ("version", "config", "lease"):
            with self.subTest(drift=drift), self.transport(failure="build_not_ready" if drift == "lease" else None, drift=drift) as (records, saved, situation, emit):
                with self.assertRaises(deploy.RepairError): self.run_helper(saved)
                self.assertEqual(situation["starts"], 1 if drift == "lease" else 0)

    def test_error_envelope_only_accepts_exact_official_refusal(self):
        message = "machine build not ready, retry the start request"
        self.assertEqual(deploy.machine_api_error_category(412, {"error": message, "status": "failed_precondition"}), "build_not_ready")
        for body in ({"message": message}, {"error": "private prefix " + message}, {"error": message, "status": "unknown"},
                     {"error": message, "status": []}, {"error": message, "status": {}}, {"error": {"message": message}}):
            with self.subTest(body=body): self.assertEqual(deploy.machine_api_error_category(412, body), "unclassified")
        self.assertEqual(deploy.machine_api_error_category(412, {"error": message, "status": "volume_placement_capacity"}), "volume_placement_capacity")

    def test_http_diagnostic_never_prints_private_error_body(self):
        error = urllib.error.HTTPError("https://private.invalid", 412, "PRIVATE", {}, io.BytesIO(json.dumps({"error": "PRIVATE_BODY", "status": "unknown"}).encode()))
        with patch.dict(deploy.os.environ, {"FLY_API_TOKEN": "PRIVATE_TOKEN"}), patch.object(deploy.urllib.request, "urlopen", side_effect=error), patch.object(deploy, "emit") as emit:
            with self.assertRaisesRegex(deploy.RepairError, "api_http_412"):
                deploy.lifecycle_api("staging_restart", "start", "POST", "/machines/clone/start", nonce="PRIVATE_NONCE")
        self.assertNotIn("PRIVATE", str(emit.call_args_list))
        self.assertEqual(emit.call_args.kwargs, {"phase": "staging_restart", "operation": "start", "http_status": 412, "category": "unclassified"})

    def test_stage_lease_released_after_failed_restart_and_recoverable_in_cleanup(self):
        state = {"owner": "a" * 16, "production_id": "production", "production_volume": "prodvol",
            "smoke_machine": "clone", "smoke_volume": "clonevol", "candidate_image": "candidate", "smoke_lease_nonce": "OWNED"}
        with patch.object(deploy, "stage_runtime_config"), patch.object(deploy, "update_stopped_machine_and_start", side_effect=deploy.RepairError("synthetic_failure")), patch.object(deploy, "release_staging_lifecycle_lease") as release:
            with self.assertRaises(deploy.RepairError): deploy.update_owned_staging_and_start(state, {"config": {}}, {}, phase="staging_restart")
        release.assert_called_once_with(state, phase="staging_restart")
        with patch.object(deploy, "lifecycle_api", return_value={"data": {"nonce": "OWNED"}}) as api, patch.object(deploy, "save_state"):
            deploy.release_staging_lifecycle_lease(state, phase="staging_restart")
        self.assertNotIn("smoke_lease_nonce", state)
        self.assertEqual(api.call_args.args[2], "DELETE")
        self.assertEqual(api.call_args.kwargs["nonce"], "OWNED")

    def test_cleanup_releases_only_owned_stage_lease_before_clone_delete(self):
        for observed in ("OWNED", "FOREIGN"):
            state = {"owner": "a" * 16, "production_id": "production", "production_volume": "prodvol",
                "smoke_machine": "clone", "smoke_volume": "clonevol", "candidate_image": "candidate",
                "smoke_lease_nonce": "OWNED", "volume_name": "temporary"}
            order = []
            def api(method, path, body=None, **kwargs):
                if method == "GET" and path == "/machines":
                    return [{"id": "clone", "config": {"metadata": {deploy.OWNER_KEY: state["owner"]}}}]
                if method == "GET" and path.endswith("/lease"): return {"data": {"nonce": observed}}
                if method == "DELETE" and path.endswith("/lease"):
                    self.assertEqual(kwargs["nonce"], "OWNED"); order.append("lease_release"); return {}
                if method == "DELETE" and path == "/machines/clone?force=true":
                    self.assertEqual(order, ["lease_release"]); order.append("clone_delete"); return {}
                if method == "GET" and path == "/volumes": return []
                raise AssertionError((method, path))
            with self.subTest(observed=observed), tempfile.TemporaryDirectory() as directory, patch.object(deploy, "rollback_if_needed"), patch.object(deploy, "api", side_effect=api), patch.object(deploy, "save_state"), patch.object(deploy, "state_path", return_value=Path(directory) / "state.json"), patch.object(deploy, "emit"):
                if observed == "FOREIGN":
                    with self.assertRaises(deploy.RepairError): deploy.cleanup(state)
                    self.assertEqual(order, [])
                else:
                    deploy.cleanup(state)
                    self.assertEqual(order, ["lease_release", "clone_delete"])

    def test_early_preflight_changes_only_stage_metadata_and_keeps_scientific_runtime_cold(self):
        state = {"owner": "a" * 16, "production_id": "production", "production_volume": "prodvol", "smoke_machine": "clone", "smoke_volume": "clonevol", "candidate_image": "candidate"}
        config = {"image": "candidate", "guest": deploy.IDLE_GUEST.copy(), "services": [], "checks": {},
            "mounts": [{"path": "/data", "volume": "clonevol"}], "metadata": {deploy.OWNER_KEY: state["owner"]},
            "env": {"COMPASS_REPAIR_SMOKE": state["owner"]}, "init": {"exec": ["/bin/sleep", "infinity"]}, "restart": {"policy": "no"}}
        machine = {"id": "clone", "state": "started", "config": config, "instance_id": "v1"}
        stopped = {**machine, "state": "stopped"}
        identity = {"sha256": "a" * 64, "rows": 775}
        manifest = {"files": [{"path": "docker-entrypoint.sh", "before_sha256": "b" * 64, "after_sha256": "c" * 64}]}
        probe = {"hashes": {"docker-entrypoint.sh": "c" * 64}, "runtime_entrypoint_sha256": "c" * 64, "scratch_disk_backed": True}
        order = []
        def acquire(actual_state, actual_machine, *, phase):
            order.append("lease")
            actual_state["smoke_lease_nonce"] = "OWNED"
        def api(phase, operation, method, path, body=None, **kwargs):
            if operation == "stop":
                self.assertEqual(order, ["lease"])
                self.assertEqual(kwargs["nonce"], "OWNED"); order.append("stop")
            return machine
        with patch.object(deploy, "lifecycle_api", side_effect=api), patch.object(deploy, "acquire_staging_lifecycle_lease", side_effect=acquire), patch.object(deploy, "release_staging_lifecycle_lease") as release, patch.object(deploy, "wait_for", return_value=stopped), patch.object(deploy, "update_owned_staging_and_start") as restart, patch.object(deploy, "ssh", side_effect=[probe, identity]) as ssh, patch.object(deploy, "wait_health") as health, patch.object(deploy, "emit"):
            deploy.preflight_staging_restart(state, manifest, identity)
        target = restart.call_args.args[2]
        expected = copy.deepcopy(config); expected["metadata"]["compass-lifecycle-preflight"] = state["owner"]
        self.assertEqual(target, expected)
        self.assertEqual(restart.call_args.kwargs["phase"], "staging_preflight")
        health.assert_not_called()
        self.assertEqual([call.args[1] for call in ssh.call_args_list], [deploy.remote_probe, deploy.remote_input_identity])
        self.assertEqual(ssh.call_args_list[1].args[2], {"before_entrypoint": True})
        release.assert_called_once_with(state, phase="staging_preflight")
        self.assertEqual(order, ["lease", "stop"])
        def failing_api(phase, operation, *args, **kwargs):
            if operation == "stop": raise deploy.RepairError("api_http_412")
            return machine
        with patch.object(deploy, "lifecycle_api", side_effect=failing_api), patch.object(deploy, "acquire_staging_lifecycle_lease", side_effect=acquire), patch.object(deploy, "release_staging_lifecycle_lease") as release, patch.object(deploy, "ssh") as ssh:
            with self.assertRaises(deploy.RepairError): deploy.preflight_staging_restart(state, manifest, identity)
        release.assert_called_once_with(state, phase="staging_preflight")
        ssh.assert_not_called()


if __name__ == "__main__":
    unittest.main()
