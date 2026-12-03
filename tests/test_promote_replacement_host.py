import copy
import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import promote_replacement_host as p


class PromotionTests(unittest.TestCase):
    def machine(self):
        return {"id": p.migration.SOURCE_MACHINE, "region": "sjc", "state": "started", "instance_id": "synthetic-version",
            "config": {"image": p.migration.SOURCE_IMAGE, "mounts": [{"volume": p.NEW_VOLUME, "path": "/data", "extend_threshold_percent": 80}],
                "guest": {"cpu_kind": "shared", "cpus": 2, "memory_mb": 2048}, "env": {"PRIVATE": "synthetic"}}}

    def receipt(self, machine):
        old = copy.deepcopy(machine["config"]); old["mounts"][0]["volume"] = p.migration.SOURCE_VOLUME
        return {"original_volume_id": p.migration.SOURCE_VOLUME, "original_config_sha256": p.migration.digest(old), "baseline_image": "resolved"}

    def test_only_exact_volume_substitution_is_accepted(self):
        machine = self.machine(); receipt = self.receipt(machine)
        with patch.object(p.retained.retained, "resolved_image", return_value="resolved"):
            old = p.require_mapping(machine, receipt)
            self.assertEqual(old["mounts"][0]["extend_threshold_percent"], 80)
            self.assertEqual(machine["config"]["mounts"][0]["volume"], p.NEW_VOLUME)
            for key, value in (("image", "wrong"), ("env", {}), ("guest", {"memory_mb": 4096})):
                changed = copy.deepcopy(machine); changed["config"][key] = value
                with self.subTest(key=key), self.assertRaises(p.migration.TransitionError): p.require_mapping(changed, receipt)

    def test_wrong_mount_or_unreviewed_volume_rejected(self):
        for mount in ([{"volume": p.migration.SOURCE_VOLUME, "path": "/data"}], [{"volume": p.NEW_VOLUME, "path": "/elsewhere"}], []):
            machine = self.machine(); machine["config"]["mounts"] = mount
            with self.subTest(mount=mount), self.assertRaises(p.migration.TransitionError): p.require_machine(machine)
        volume = {"id": p.NEW_VOLUME, "name": "compass_data", "region": "sjc", "zone": "c9e3", "state": "created", "size_gb": 5,
            "encrypted": True, "attached_machine_id": p.migration.SOURCE_MACHINE, "auto_backup_enabled": True, "snapshot_retention": 60}
        p.require_volume(volume)
        for key, value in (("zone", "old"), ("encrypted", False), ("auto_backup_enabled", False), ("snapshot_retention", 7), ("size_gb", True)):
            changed = {**volume, key: value}
            with self.subTest(key=key), self.assertRaises(p.migration.TransitionError): p.require_volume(changed)

    def test_prior_barrier_owner_stays_unchanged(self):
        state = {"machine": p.migration.SOURCE_MACHINE, "prior_prepared": {"synthetic": True}, "fence_contract": {}}
        with patch.object(p.deploy, "ssh", side_effect=[{"prepared": state["prior_prepared"], "fence_present": True}, {"fenced": True, "admission_contract_verified": True}]) as ssh:
            p.require_prior_fence(state)
            self.assertEqual(ssh.call_args.args[2]["owner"], p.recovery.FAILED_FENCE)
            self.assertEqual(ssh.call_args.args[2]["action"], "acquire")
        with patch.object(p.deploy, "ssh", return_value={"prepared": state["prior_prepared"], "fence_present": False}):
            with self.assertRaises(p.migration.TransitionError): p.require_prior_fence(state)

    def test_retained_scientific_population_and_classifier_cannot_drift(self):
        row = {"analysis_source_records": 775, "analysis_eligible_records": 772, "analysis_excluded_records": 3,
            "full_classifier_path": True, "actual_acquisition_route": "classifier"}
        receipt = {"smoke_runs": [copy.deepcopy(row), copy.deepcopy(row)]}
        p.require_scientific_population(receipt)
        for key, value in (("analysis_source_records", 751), ("analysis_eligible_records", 771),
                ("analysis_excluded_records", 4), ("full_classifier_path", False), ("actual_acquisition_route", "equal_priority")):
            changed = copy.deepcopy(receipt); changed["smoke_runs"][1][key] = value
            with self.subTest(key=key), self.assertRaises(p.migration.TransitionError): p.require_scientific_population(changed)
        with self.assertRaises(p.migration.TransitionError): p.require_scientific_population({"smoke_runs": []})

    def test_no_rollback_after_admission_release(self):
        state = {"rollback_closed": True, "completed": False, "target_config": {}, "machine": p.migration.SOURCE_MACHINE}
        with patch.object(p, "load_state", return_value=state), patch.object(p, "guard"), patch.object(p, "release_lease") as release, patch.object(p, "update_and_start") as update, patch.object(p.deploy, "emit"):
            p.cleanup()
            release.assert_called_once_with(state); update.assert_not_called()

    def test_uncertain_start_is_observed_without_second_start(self):
        state = {"machine": p.migration.SOURCE_MACHINE, "nonce": "private"}
        with patch.object(p, "ensure_lease"), patch.object(p.deploy, "api", side_effect=TimeoutError) as api, patch.object(p, "observe_state", return_value={"state": "started"}) as observed, patch.object(p.deploy, "emit"):
            self.assertEqual(p.single_state_action(state, {}, "start"), {"state": "started"})
            self.assertEqual(api.call_count, 1); observed.assert_called_once_with(state, {}, "started")

    def test_both_promotion_phases_execute_the_shared_lifecycle_helper(self):
        from test_deploy_idle_profile import LifecycleRestartTests
        fixture = LifecycleRestartTests(); fixture.setUp()
        for phase in ("replacement_promotion", "replacement_rollback"):
            state = {"machine": "clone", "nonce": "owned-v1"}
            with self.subTest(phase=phase), fixture.transport(old_reads=1) as (records, saved, situation, emit), patch.object(p, "save_state"):
                result = p.update_and_start(state, fixture.before, fixture.after, phase)
                self.assertEqual(result["state"], "started")
                self.assertEqual(situation["starts"], 1)
                self.assertEqual(state["nonce"], "owned-v2")
                self.assertEqual(emit.call_args.kwargs["phase"], "destination_runtime")

    def test_no_fork_or_new_scientific_run(self):
        source = inspect.getsource(p)
        self.assertNotIn('api("POST", "/volumes"', source)
        self.assertNotIn("validate_candidate_only(", source)
        self.assertNotIn("remote_smoke(", source)
        self.assertNotIn('"/destroy"', source)
        self.assertNotIn("migrated=True", source)

    def test_remote_record_rejects_wrong_target_before_writes(self):
        with patch.dict(p.os.environ, {"FLY_MACHINE_ID": "wrong"}):
            with self.assertRaises(ValueError): p.remote_promotion_record({"phase": "prepared", "record": {}})


if __name__ == "__main__": unittest.main()
