"""Host transition guards preserve the original and never serve two writers."""
from __future__ import annotations

import copy
from contextlib import ExitStack, contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import migrate_compass_host as migration


def configuration():
    return {"image": migration.SOURCE_IMAGE, "guest": {"cpu_kind": "shared", "cpus": 2, "memory_mb": 2048},
        "services": [{"internal_port": 8501, "protocol": "tcp", "ports": [{"port": 443, "handlers": ["tls", "http"]}]}],
        "env": {"PRIVATE_SETTING": "PRIVATE_VALUE"}, "init": {}, "metadata": {},
        "mounts": [{"volume": migration.SOURCE_VOLUME, "path": "/data"}], "restart": {"policy": "always"}}


def volume():
    return {"id": migration.SOURCE_VOLUME, "attached_machine_id": migration.SOURCE_MACHINE,
        "encrypted": True, "region": "sjc", "name": "compass_data", "size_gb": 5,
        "state": "created", "zone": "source-zone", "auto_backup_enabled": True, "snapshot_retention": 5}


def plan():
    result = json.loads(migration.PLAN_PATH.read_bytes())
    result["enabled"] = True
    result.pop("resume_validation", None)
    return result


class HostTransitionTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"GITHUB_RUN_ID": "12345", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_SHA": "2" * 40})
        self.env.start(); self.addCleanup(self.env.stop)
        self.owner = hashlib.sha256(b"12345-1").hexdigest()[:16]
        self.original = configuration()
        self.target = migration.target_config({"production_profile": migration.deploy.IDLE_PRODUCTION_PROFILE},
            self.original, "registry.fly.io/mof-compass@sha256:" + "d" * 64, "vol_" + "b" * 16, self.owner)
        self.state = {"owner": self.owner, "source_run": "12345-1", "source_commit": "2" * 40,
            "source_machine": migration.SOURCE_MACHINE, "source_volume": migration.SOURCE_VOLUME,
            "source_volume_details": volume(), "original_config": self.original, "target_config": self.target,
            "candidate_image": self.target["image"], "destination_machine": "a" * 14,
            "destination_volume": "vol_" + "b" * 16, "receipt_sha256": "3" * 64,
            "input_identity": {"sha256": "4" * 64, "rows": 775},
            "volume_identity": {"sha256": "5" * 64, "files": 4, "bytes": 40, "entries": 8}}

    def machine(self, config=None):
        return {"id": self.state["destination_machine"], "name": "compass-idle-" + self.owner,
            "region": "sjc", "state": "started", "instance_id": "VERSION", "config": copy.deepcopy(config or self.target)}

    def test_disabled_plan_performs_no_remote_work(self):
        checked = migration.load_plan()
        checked["enabled"] = False
        with patch.object(migration.deploy, "api") as api, patch.object(migration.deploy, "validate_candidate_only") as validate:
            migration.transition(checked)
        api.assert_not_called(); validate.assert_not_called()

    def test_enabled_plan_requires_exact_capacity_evidence(self):
        for change in ({"capacity_evidence": None}, {"source_volume_id": "vol_wrong"},
                       {"source_machine_id": "abcabc"}, {"enabled": "true"},
                       {"capacity_evidence": {"workflow_run_id": 1, "commit_sha": "a" * 40, "category": "lease"}}):
            candidate = {**plan(), **change}
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "plan.json"; path.write_text(json.dumps(candidate))
                with self.subTest(change=change), self.assertRaises(migration.TransitionError):
                    migration.load_plan(path)

    def test_fork_uses_original_with_explicit_capacity_and_preserves_backups(self):
        request = migration.fork_request(volume(), plan())
        self.assertEqual(request["source_volume_id"], migration.SOURCE_VOLUME)
        self.assertEqual(request["compute"], {"cpu_kind": "performance", "cpus": 1, "memory_mb": 4096})
        self.assertIs(request["require_unique_zone"], True)
        self.assertEqual((request["auto_backup_enabled"], request["snapshot_retention"], request["size_gb"]), (True, 5, 5))
        self.assertNotIn("snapshot_id", request)
        changed = volume(); changed["id"] = "vol_" + "c" * 16
        with self.assertRaises(migration.TransitionError): migration.fork_request(changed, plan())

    def test_fork_rejects_original_host_mount_and_policy_drift(self):
        fork = {**volume(), "id": self.state["destination_volume"], "zone": "new-zone", "attached_machine_id": None}
        migration.require_fork(fork, volume())
        for key, value in (("zone", "source-zone"), ("id", migration.SOURCE_VOLUME), ("encrypted", False),
                           ("attached_machine_id", migration.SOURCE_MACHINE), ("snapshot_retention", 1)):
            with self.subTest(key=key), self.assertRaises(migration.TransitionError):
                migration.require_fork({**fork, key: value}, volume())

    def test_target_preserves_private_config_and_only_reviewed_changes(self):
        self.assertEqual(self.target["env"]["PRIVATE_SETTING"], "PRIVATE_VALUE")
        self.assertEqual(self.target["services"][0]["ports"], self.original["services"][0]["ports"])
        self.assertEqual(self.target["guest"], migration.deploy.IDLE_GUEST)
        self.assertEqual(self.target["env"]["COMPASS_IDLE_TIMEOUT_SECONDS"], "600")
        self.assertIs(self.target["services"][0]["autostart"], True)
        self.assertIs(self.target["services"][0]["autostop"], False)
        self.assertEqual(self.target["services"][0]["min_machines_running"], 0)
        self.assertEqual(self.original, configuration())

    def test_extra_original_mount_options_are_preserved_exactly(self):
        original = configuration()
        original["mounts"][0].update(name="compass_data", size_gb=5, encrypted=True)
        source = {"id": migration.SOURCE_MACHINE, "region": "sjc", "state": "started", "instance_id": "V", "config": original}
        migration.require_original(source, plan(), copy.deepcopy(original))
        target = migration.target_config({"production_profile": migration.deploy.IDLE_PRODUCTION_PROFILE}, original,
            self.target["image"], self.state["destination_volume"], self.owner)
        expected = copy.deepcopy(original["mounts"]); expected[0]["volume"] = self.state["destination_volume"]
        self.assertEqual(target["mounts"], expected)
        self.assertEqual(original["mounts"][0]["volume"], migration.SOURCE_VOLUME)
        state = {**self.state, "target_config": target}
        migration.require_destination(self.machine(target), state)
        changed = copy.deepcopy(target); changed["mounts"][0]["size_gb"] = 6
        with self.assertRaises(migration.TransitionError):
            migration.require_destination(self.machine(changed), state, full_config=False)

    def test_original_mount_options_never_relax_volume_path_or_count(self):
        for mounts in ([{"volume": "vol_wrong", "path": "/data", "name": "compass_data"}],
                       [{"volume": migration.SOURCE_VOLUME, "path": "/other", "name": "compass_data"}],
                       configuration()["mounts"] * 2):
            original = configuration(); original["mounts"] = mounts
            source = {"id": migration.SOURCE_MACHINE, "region": "sjc", "state": "started", "instance_id": "V", "config": original}
            with self.subTest(mounts=mounts), patch.object(migration.deploy, "emit") as emit:
                with self.assertRaises(migration.TransitionError): migration.require_original(source, plan())
                fields = emit.call_args.kwargs
                self.assertEqual(set(fields), {"image_matches", "single_mount", "mount_path_matches", "mount_volume_matches"})
                self.assertTrue(all(type(value) is bool for value in fields.values()))
                with self.assertRaises(migration.TransitionError):
                    migration.target_config({"production_profile": migration.deploy.IDLE_PRODUCTION_PROFILE}, original,
                        self.target["image"], self.state["destination_volume"], self.owner)

    def test_image_mismatch_is_distinguished_without_exposing_config(self):
        original = configuration(); original["image"] = "PRIVATE_IMAGE_VALUE"
        source = {"id": migration.SOURCE_MACHINE, "region": "sjc", "state": "started", "instance_id": "V", "config": original}
        with patch.object(migration.deploy, "emit") as emit, self.assertRaises(migration.TransitionError):
            migration.require_original(source, plan())
        self.assertEqual(emit.call_args.kwargs, {"image_matches": False, "single_mount": True,
            "mount_path_matches": True, "mount_volume_matches": True})

    def test_destination_allows_only_exact_two_reviewed_configs(self):
        migration.require_destination(self.machine(), self.state)
        inspection = migration.inspection_config(self.target)
        migration.require_destination(self.machine(inspection), self.state, full_config=False)
        with self.assertRaises(migration.TransitionError):
            migration.require_destination(self.machine(inspection), self.state)
        for key, value in (("env", {"PRIVATE_SETTING": "changed"}), ("init", {"exec": ["unreviewed"]}),
                           ("services", [{"protocol": "tcp", "internal_port": 1234}]), ("restart", {"policy": "always"})):
            for original in (self.target, inspection):
                bad = copy.deepcopy(original); bad[key] = value
                with self.subTest(key=key), self.assertRaises(migration.TransitionError):
                    migration.require_destination(self.machine(bad), self.state, full_config=False)

    def test_documented_empty_forms_do_not_hide_executable_changes(self):
        inspection = migration.inspection_config(self.target)
        normalized = copy.deepcopy(inspection)
        normalized["init"].update(entrypoint=None, cmd=None, tty=False)
        normalized["restart"]["max_retries"] = 0
        normalized["services"] = None; normalized["checks"] = None
        migration.require_destination(self.machine(normalized), self.state, full_config=False)
        normalized["init"]["entrypoint"] = ["other"]
        with self.assertRaises(migration.TransitionError):
            migration.require_destination(self.machine(normalized), self.state, full_config=False)

    def test_source_volume_policy_drift_blocks_mutation(self):
        source = {"id": migration.SOURCE_MACHINE, "region": "sjc", "state": "stopped", "instance_id": "V", "config": self.original}
        with patch.object(migration, "current_machine", return_value=source), patch.object(migration.deploy, "api", return_value={**volume(), "snapshot_retention": 10}):
            with self.assertRaisesRegex(migration.TransitionError, "source_volume_policy_changed"):
                migration.source_guard(self.state, plan(), stopped=True)

    def test_foreign_lease_is_never_overridden(self):
        with patch.object(migration.deploy, "get_lease", return_value={"nonce": "OTHER"}), patch.object(migration.deploy, "api") as api:
            with self.assertRaisesRegex(migration.TransitionError, "machine_leased_elsewhere"):
                migration.ensure_lease(self.state, "destination")
        api.assert_not_called()

    def test_near_expiry_lease_is_replaced_before_mutation(self):
        state = {**self.state, "destination_lease": "OWNED"}
        with patch.object(migration.time, "time", return_value=1000), patch.object(migration.deploy, "get_lease", return_value={"nonce": "OWNED", "expires_at": 1200}), patch.object(migration, "save_state"), patch.object(migration.deploy, "api", return_value={"data": {"nonce": "RENEWED"}}) as api:
            self.assertEqual(migration.ensure_lease(state, "destination"), "RENEWED")
        self.assertEqual([call.args[0] for call in api.call_args_list], ["DELETE", "POST"])
        self.assertEqual(state["destination_lease"], "RENEWED")

    def test_public_handoff_attempt_prevents_all_automatic_rollback(self):
        state = {**self.state, "public_cutover_attempted": True, "completed": False}
        with patch.object(migration, "load_state", return_value=state), patch.object(migration, "load_plan", return_value=plan()), patch.object(migration, "source_guard"), patch.object(migration, "current_machine", return_value=self.machine()), patch.object(migration, "release_leases"), patch.object(migration.deploy, "api") as api, patch.object(migration.deploy, "ssh") as ssh:
            with self.assertRaisesRegex(migration.TransitionError, "public_handoff_requires_verification"):
                migration.cleanup()
        api.assert_not_called(); ssh.assert_not_called()

    def test_completed_cleanup_does_not_stop_a_new_user_job(self):
        state = {**self.state, "public_cutover_attempted": True, "completed": True}
        with patch.object(migration, "load_state", return_value=state), patch.object(migration, "load_plan", return_value=plan()), patch.object(migration, "source_guard"), patch.object(migration, "current_machine", return_value=self.machine()), patch.object(migration, "release_leases"), patch.object(migration.deploy, "api") as api, patch.object(migration.deploy, "ssh") as ssh:
            migration.cleanup()
        api.assert_not_called(); ssh.assert_not_called()

    def test_remote_helpers_are_self_contained_and_do_not_use_smoke_bypass(self):
        for helper in (migration.remote_volume_fingerprint, migration.remote_transition_record, migration.remote_production_runtime):
            namespace = {}; exec(inspect.getsource(helper), namespace)
            with self.subTest(helper=helper.__name__), self.assertRaises((ValueError, KeyError)):
                namespace[helper.__name__]({})
        source = inspect.getsource(migration.verify_new_runtime)
        self.assertNotIn("deploy.remote_idle_runtime", source)
        self.assertIn("remote_production_runtime", source)

    @contextmanager
    def mapped_volume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real_path, real_open = Path, os.open
            def mapped_path(value, *args):
                return real_path(root if str(value) == "/data" else value, *args)
            def mapped_open(value, *args, **kwargs):
                return real_open(str(root) if value == "/data" else value, *args, **kwargs)
            with patch("pathlib.Path", side_effect=mapped_path), patch("os.open", side_effect=mapped_open), patch("os.path.ismount", return_value=True), patch("os.sync"):
                yield root

    def test_full_volume_identity_covers_data_checkpoints_docs_runtime_and_links(self):
        with self.mapped_volume() as root:
            for name in ("data/workbook.xlsx", "checkpoints/model.pkl", "docs/figure.png", "checkpoints/jobs/runtime/current.json"):
                path = root / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(name.encode())
            (root / "data/link").symlink_to("workbook.xlsx")
            first = migration.remote_volume_fingerprint({"action": "fingerprint"})
            self.assertEqual(first["files"], 4)
            for name in ("data/workbook.xlsx", "checkpoints/model.pkl", "docs/figure.png", "checkpoints/jobs/runtime/current.json"):
                path = root / name; original = path.read_bytes(); path.write_bytes(b"changed")
                self.assertNotEqual(migration.remote_volume_fingerprint({"action": "fingerprint"}), first)
                path.write_bytes(original)
            self.assertEqual(migration.remote_volume_fingerprint({"action": "fingerprint"}), first)
            (root / "data/link").unlink(); (root / "data/link").symlink_to("different")
            self.assertNotEqual(migration.remote_volume_fingerprint({"action": "fingerprint"}), first)

    def test_transition_record_private_atomic_and_refuses_replacement(self):
        with self.mapped_volume() as root:
            parent = root / "checkpoints/deployments" / self.owner; parent.mkdir(parents=True, mode=0o700)
            parent.parent.chmod(0o700)
            value = migration.record(self.state, "prepared")
            request = {"owner": self.owner, "phase": "prepared", "record": value}
            result = migration.remote_transition_record(request)
            path = parent / "host-transition-prepared.json"
            self.assertEqual(result, {"saved": True, "sha256": migration.digest(value)})
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertNotIn("PRIVATE_VALUE", path.read_text())
            before = path.read_bytes()
            changed = copy.deepcopy(value); changed["source_commit"] = "f" * 40
            with self.assertRaisesRegex(ValueError, "transition_record_identity_mismatch"):
                migration.remote_transition_record({**request, "record": changed})
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(parent.iterdir()), [path])

    def test_record_rejects_credentials_and_symlink_directory(self):
        with self.mapped_volume() as root:
            parent = root / "checkpoints/deployments" / self.owner; parent.mkdir(parents=True, mode=0o700)
            parent.parent.chmod(0o700)
            value = migration.record(self.state, "prepared")
            with self.assertRaises(ValueError):
                migration.remote_transition_record({"owner": self.owner, "phase": "prepared", "record": {**value, "FLY_API_TOKEN": "SECRET"}})
            parent.rmdir(); parent.symlink_to(root, target_is_directory=True)
            with self.assertRaises(OSError):
                migration.remote_transition_record({"owner": self.owner, "phase": "prepared", "record": value})

    def test_no_code_path_deletes_original_machine_or_volume(self):
        source = inspect.getsource(migration)
        self.assertNotIn('"DELETE", "/volumes/', source)
        for line in source.splitlines():
            if '"DELETE", "/machines/' in line:
                self.assertIn('"/lease"', line)

    def proof(self):
        from test_deploy_validation_receipt import fixture
        state, repair, manifest, identity = fixture()
        state.update(production_id=migration.SOURCE_MACHINE, production_volume=migration.SOURCE_VOLUME,
            baseline_image=migration.SOURCE_IMAGE, original_config=self.original)
        receipt = migration.deploy.validation_receipt(state, repair, manifest, identity)
        return {"production_id": migration.SOURCE_MACHINE, "owner": self.owner,
            "receipt_sha256": migration.digest(receipt), "receipt": receipt}

    def test_proof_binds_same_run_source_config_volume_input_and_full_classifier(self):
        source = {"id": migration.SOURCE_MACHINE, "config": self.original,
            "image_ref": {"registry": "registry.fly.io", "repository": "mof-compass", "digest": migration.SOURCE_IMAGE.split("@", 1)[1]}}
        with patch.object(migration.time, "time", return_value=1796322000.0):
            proof = self.proof()
            self.assertEqual(migration.require_proof(proof, plan(), source), proof["receipt"])
            for key, value in (("source_commit", "f" * 40), ("original_volume_id", "vol_" + "f" * 16),
                               ("original_config_sha256", "f" * 64), ("validated_at", 1796321000.0)):
                bad = copy.deepcopy(proof); bad["receipt"][key] = value
                bad["receipt_sha256"] = migration.digest(bad["receipt"])
                with self.subTest(key=key), self.assertRaises((ValueError, migration.TransitionError)):
                    migration.require_proof(bad, plan(), source)
            bad = copy.deepcopy(proof)
            for run in bad["receipt"]["smoke_runs"]:
                run.update(analysis_eligible_records=771, analysis_excluded_records=4, analysis_scored_records=771)
            bad["receipt_sha256"] = migration.digest(bad["receipt"])
            with self.assertRaisesRegex(migration.TransitionError, "scientific_population_changed"):
                migration.require_proof(bad, plan(), source)

    def test_resolved_baseline_is_pinned_separately_from_configured_index(self):
        with patch.object(migration.time, "time", return_value=1796322000.0):
            proof = self.proof()
            proof["receipt"]["baseline_image"] = "registry.fly.io/mof-compass@sha256:" + "a" * 64
            proof["receipt_sha256"] = migration.digest(proof["receipt"])
            source = {"id": migration.SOURCE_MACHINE, "config": self.original,
                "image_ref": {"registry": "registry.fly.io", "repository": "mof-compass", "digest": "sha256:" + "a" * 64}}
            migration.require_proof(proof, plan(), source)
            wrong = copy.deepcopy(source); wrong["image_ref"]["digest"] = "sha256:" + "b" * 64
            with self.assertRaises(migration.TransitionError): migration.require_proof(proof, plan(), wrong)
            wrong = copy.deepcopy(source); wrong["config"]["image"] = proof["receipt"]["baseline_image"]
            with self.assertRaises(migration.TransitionError): migration.require_proof(proof, plan(), wrong)

    def test_exact_prior_proof_has_fixed_age_and_new_workflow_ownership(self):
        from scripts import resume_compass_validation as retained
        with patch.object(migration.time, "time", return_value=1796322000.0):
            proof = self.proof()
        receipt = proof["receipt"]
        selector = retained.expected_selector()
        receipt.update(owner=selector["owner"], source_run=selector["source_run"], source_commit=selector["source_commit"], candidate_image=selector["candidate_image"])
        with patch.object(retained.time, "time", return_value=receipt["validated_at"] + 7200):
            retained.validate_retained_receipt(receipt, selector["owner"], selector)
        for age in (-1, 7201):
            with self.subTest(age=age), patch.object(retained.time, "time", return_value=receipt["validated_at"] + age), self.assertRaises(migration.deploy.RepairError):
                retained.validate_retained_receipt(receipt, selector["owner"], selector)
        for field, value in (("source_commit", "f" * 40), ("candidate_image", "registry.fly.io/mof-compass@sha256:" + "f" * 64), ("max_age_seconds", 7201)):
            with self.subTest(field=field), self.assertRaises(migration.deploy.RepairError):
                retained.validate_selector({**selector, field: value})
        state = {**self.state, "validation_owner": selector["owner"], "validation_source_run": selector["source_run"], "validation_source_commit": selector["source_commit"]}
        with self.mapped_volume() as root:
            prior = root / "checkpoints/deployments" / selector["owner"]; prior.mkdir(parents=True, mode=0o700); prior.parent.chmod(0o700)
            old_receipt = prior / "validated.json"; old_receipt.write_bytes(b"immutable-private-proof"); old_receipt.chmod(0o600)
            value = migration.record(state, "prepared")
            migration.remote_transition_record({"owner": state["owner"], "phase": "prepared", "record": value})
            current = prior.parent / state["owner"]
            self.assertEqual(current.stat().st_mode & 0o777, 0o700)
            self.assertEqual(value["owner"], self.owner)
            self.assertEqual(value["source_run"], "12345-1")
            self.assertEqual(value["validation_owner"], selector["owner"])
            self.assertFalse((current / "validated.json").exists())
            self.assertEqual(old_receipt.read_bytes(), b"immutable-private-proof")

    def test_read_only_scientific_context_matches_validation_digest_algorithm(self):
        from scripts import resume_compass_validation as retained
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); app = root / "app"; data = root / "data"
            app.mkdir(); jobs = data / "checkpoints/jobs"; jobs.mkdir(parents=True)
            (app / "checkpoints").symlink_to(data / "checkpoints", target_is_directory=True)
            (app / "config.py").write_text('BO_CHECKPOINT_DIR = "checkpoints/bo"\n')
            job = jobs / ("a" * 32); job.mkdir()
            (job / "status.json").write_text(json.dumps({"started_at": 123.0}))
            args = {"bo_acquisition": "lfbo_ssl", "chemical": "PRIVATE", "bo_batch_size": 9}
            (job / "request.json").write_text(json.dumps({"kind": "recommend", "args": args}))
            campaign = data / "checkpoints/bo"; campaign.mkdir(); (campaign / "state.json").write_bytes(b"private-campaign")
            actual_path = Path
            def mapped(value, *parts):
                value = str(value)
                if value == "/app" or value.startswith("/app/"): value = str(app) + value[4:]
                if value == "/data" or value.startswith("/data/"): value = str(data) + value[5:]
                return actual_path(value, *parts)
            with patch("pathlib.Path", side_effect=mapped), patch.dict(os.environ, {"FLY_MACHINE_ID": migration.SOURCE_MACHINE}):
                result = retained.remote_scientific_context_identity({"machine_id": migration.SOURCE_MACHINE})
            replay = {**args, "bo_surrogate": "rf_mi", "bo_acquisition": "lfbo", "bo_batch_strategy": "diverse_greedy", "bo_batch_size": 3, "bo_diversity_lambda": 0.3, "bo_ranking_target": False}
            expected = {"request_sha256": migration.digest(replay), "campaign_start_sha256": migration.digest([
                {"path": "state.json", "sha256": hashlib.sha256(b"private-campaign").hexdigest()}])}
            self.assertEqual(result, expected)
            self.assertEqual(json.loads((job / "request.json").read_bytes())["args"], args)
            self.assertEqual((campaign / "state.json").read_bytes(), b"private-campaign")

    def test_full_transition_fences_stops_copies_verifies_then_exposes_stopped_target(self):
        events, saved, leases = [], [], {}
        with patch.object(migration.time, "time", return_value=1796322000.0):
            proof = self.proof()
        original_machine = {"id": migration.SOURCE_MACHINE, "name": "original", "region": "sjc", "state": "started", "instance_id": "V1", "config": copy.deepcopy(self.original),
            "image_ref": {"registry": "registry.fly.io", "repository": "mof-compass", "digest": migration.SOURCE_IMAGE.split("@", 1)[1]}}
        machines = {migration.SOURCE_MACHINE: original_machine}
        volumes = {migration.SOURCE_VOLUME: volume()}
        identity = {"sha256": "8" * 64, "files": 8, "bytes": 800, "entries": 16}
        def api(method, path, body=None, **kwargs):
            events.append((method, path))
            if path.endswith("/lease"):
                machine_id = path.split("/")[2]
                if method == "GET": return {"data": copy.deepcopy(leases.get(machine_id, {}))}
                if method == "DELETE": leases.pop(machine_id, None); return {"ok": True}
                if method == "POST":
                    leases[machine_id] = {"nonce": "new-owned-lease", "version": machines[machine_id]["instance_id"], "expires_at": 1796322600.0}
                    return {"data": copy.deepcopy(leases[machine_id])}
            if method == "GET" and path.startswith("/volumes/"):
                return copy.deepcopy(volumes[path.split("/")[2]])
            if method == "GET" and path.startswith("/machines/"):
                return copy.deepcopy(machines[path.split("/")[2]])
            if method == "POST" and path == "/volumes":
                self.assertEqual(machines[migration.SOURCE_MACHINE]["state"], "stopped")
                self.assertEqual(body["source_volume_id"], migration.SOURCE_VOLUME)
                row = {**volume(), "id": self.state["destination_volume"], "attached_machine_id": None, "zone": "new-zone"}
                volumes[row["id"]] = row
                return copy.deepcopy(row)
            if method == "POST" and path == "/machines":
                self.assertIs(body["skip_service_registration"], True)
                self.assertEqual(body["config"]["services"], [])
                row = self.machine(body["config"])
                machines[row["id"]] = row
                volumes[self.state["destination_volume"]]["attached_machine_id"] = row["id"]
                return copy.deepcopy(row)
            if method == "POST" and path.startswith("/machines/"):
                bits = path.split("/"); row = machines[bits[2]]
                if len(bits) == 3:
                    self.assertEqual(row["state"], "stopped")
                    self.assertIs(body["skip_launch"], True)
                    self.assertIs(body["skip_service_registration"], True)
                    self.assertEqual(body["current_version"], row["instance_id"])
                    row["config"] = copy.deepcopy(body["config"]); row["instance_id"] = "V2"
                    return copy.deepcopy(row)
                elif bits[3] == "stop": row["state"] = "stopped"
                elif bits[3] == "start": row["state"] = "started"
                elif bits[3] == "uncordon":
                    self.assertEqual(row["id"], self.state["destination_machine"])
                    self.assertEqual(row["state"], "stopped")
                    self.assertEqual(machines[migration.SOURCE_MACHINE]["state"], "stopped")
                    self.assertIs(saved[-1]["public_cutover_attempted"], True)
                elif bits[3] != "cordon": raise AssertionError(path)
                return {"ok": True}
            raise AssertionError((method, path))
        def ssh(machine_id, function, request, **kwargs):
            events.append((function.__name__, machine_id))
            if function is migration.deploy.remote_probe:
                return {"health": True, "jobs": {"scan_complete": True, "active_jobs": 0, "uncertain_jobs": 0},
                    "hashes": {row["path"]: row["before_sha256"] for row in proof["receipt"]["source_files"]},
                    "runtime_entrypoint_sha256": proof["receipt"]["runtime"]["installed_entrypoint_before_sha256"]}
            if function is migration.deploy.remote_deployment_fence:
                return {"released" if request["action"] == "release" else "fenced": True, "admission_contract_verified": True}
            if function is migration.deploy.remote_input_identity: return proof["receipt"]["input_identity"]
            if function is migration.remote_transition_record: return {"saved": True, "sha256": migration.digest(request["record"])}
            if function is migration.remote_volume_fingerprint: return identity
            raise AssertionError(function.__name__)
        def lease(state, which):
            state[which + "_lease"] = which + "-OWNED"
            machine_id = state[which + "_machine"]
            leases[machine_id] = {"nonce": state[which + "_lease"], "version": machines[machine_id]["instance_id"], "expires_at": 1796322600.0}
            return state[which + "_lease"]
        def validate(repair):
            events.append(("VALIDATION", "complete")); return proof
        def runtime(state):
            events.append(("RUNTIME", "verified"))
            migration.require_destination(machines[state["destination_machine"]], state)
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {"RUNNER_TEMP": directory}))
            stack.enter_context(patch.object(migration.time, "time", return_value=1796322000.0))
            stack.enter_context(patch.object(migration.signal, "alarm"))
            alarm = migration.signal.alarm
            stack.enter_context(patch.object(migration.deploy, "api", side_effect=api))
            stack.enter_context(patch.object(migration.deploy, "ssh", side_effect=ssh))
            stack.enter_context(patch.object(migration.deploy, "validate_candidate_only", side_effect=validate))
            stack.enter_context(patch.object(migration, "ensure_lease", side_effect=lease))
            stack.enter_context(patch.object(migration, "save_state", side_effect=lambda value: saved.append(copy.deepcopy(value))))
            stack.enter_context(patch.object(migration, "verify_new_runtime", side_effect=runtime))
            migration.transition(plan())
            alarm.assert_called_with(900)
        self.assertIs(saved[-1]["completed"], True)
        self.assertEqual(machines[migration.SOURCE_MACHINE]["state"], "stopped")
        self.assertEqual(machines[self.state["destination_machine"]]["state"], "stopped")
        first_fence = events.index(("remote_deployment_fence", migration.SOURCE_MACHINE))
        self.assertLess(events.index(("VALIDATION", "complete")), first_fence)
        self.assertLess(events.index(("POST", "/machines/" + migration.SOURCE_MACHINE + "/stop")), events.index(("POST", "/volumes")))
        copied = events.index(("remote_volume_fingerprint", self.state["destination_machine"]))
        started = events.index(("POST", "/machines/" + self.state["destination_machine"] + "/start"))
        self.assertLess(copied, started)
        self.assertLess(events.index(("RUNTIME", "verified")), events.index(("POST", "/machines/" + self.state["destination_machine"] + "/uncordon")))


if __name__ == "__main__":
    unittest.main()
