"""Deployment smoke gates using synthetic requests and public policy values.

These standard-library tests run before a Fly snapshot is created. The actual
LFBO fitting probes run separately in the candidate image's Python runtime.
"""
from __future__ import annotations

import ast
import copy
import hashlib
from contextlib import ExitStack
import inspect
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import deploy_compass as deploy


PROBE_PROOF = {"schema_version": 1, "nondegenerate_design": True,
    "nondegenerate_classifier": True, "zero_utility_design": True,
    "zero_utility_equal_priority": True, "no_ei_fallback": True}


def helpers():
    names = {"current_default_policy", "prepare_replay", "require_classifier_route",
             "inspect_exported_rows", "require_actual_route", "require_current_policy",
             "lfbo_probe_source", "run_lfbo_probes", "stable_digest", "verify_analysis_receipt", "inspect_full_candidate_pool"}
    tree = ast.parse(inspect.getsource(deploy.remote_smoke))
    functions = [node for node in tree.body[0].body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(functions) == len(names)
    namespace = {"json": json, "math": math, "subprocess": subprocess, "sys": sys, "hashlib": hashlib}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "<smoke-contract>", "exec"), namespace)
    return namespace


def fixture_config():
    config = ModuleType("config")
    values = {"BO_DEFAULT_SURROGATE": "rf_mi", "BO_DEFAULT_ACQUISITION": "lfbo",
              "BO_BATCH_SIZE": 3, "BO_DIVERSITY_LAMBDA": 0.3,
              "BO_TAIL_WEIGHT_ENABLED": False, "BO_TAIL_WEIGHT_ALPHA": 0.5,
              "BO_TAIL_WEIGHT_THRESHOLD": 7.0, "BO_TAIL_WEIGHT_MIN_FREQ": 0.001,
              "BO_LFBO_GAMMA": 0.15, "BO_LFBO_ADAPTIVE_GAMMA": False}
    for key, value in values.items(): setattr(config, key, value)
    return config


class DefaultSmokeTests(unittest.TestCase):
    def setUp(self):
        self.functions = helpers()
        self.config = fixture_config()
        self.config_patch = patch.dict(sys.modules, {"config": self.config})
        self.config_patch.start()
        self.addCleanup(self.config_patch.stop)

    def policy(self):
        return self.functions["current_default_policy"]()

    def metadata(self, *, zero=True):
        policy = self.policy()
        return {
            "provenance": {"settings": copy.deepcopy(policy)},
            "score_weight_policy": copy.deepcopy(policy["score_weight_policy"]),
            "lfbo_policy": copy.deepcopy(policy["lfbo_policy"]),
            "acq_fallback": {"triggered": False, "primary": "lfbo", "final": "lfbo", "reason": None},
            "acquisition": {
                "requested_method": "lfbo", "effective_method": "lfbo", "fallback_reason": None,
                "status": "degenerate" if zero else "fitted", "degeneracy_reason": "no_positive_utility" if zero else None,
                "observed_rows": 12, "positive_rows": 0 if zero else 2, "negative_reference_rows": 12,
                "zero_utility_policy": "equal_priority", "gamma": 0.15,
                "tie_policy": "seeded_selection_among_equal_priorities" if zero else "zero_positive_utility",
                "representation": "surrogate" if zero else "fitted_surrogate_feature_pipeline",
                "formula_version": "song2022-ei-author-7d3364d-maximize-v1",
                "source_url": "https://github.com/lfbo-ml/lfbo/blob/7d3364dd0eeab5ac2cfcfcb17c02473d89146195/model.py",
                "weight_normalization": "positive_mean_then_equal_class_mass_then_total_mean",
            },
        }

    def rows(self, *, zero=True):
        return [{"recipe_id": "synthetic-recipe-" + str(index), "batch_rank": str(index + 1) if index < 3 else "",
                 "pxrd_predicted": "4.25", "uncertainty": "0.5", "acquisition_value": "0.0" if zero else "0.25"}
                for index in range(5)]

    def smoke(self, *, zero=True):
        phases = ["acquisition_ready"] if zero else ["acquisition_classifier_fit", "acquisition_classifier_predict", "acquisition_ready"]
        result = {
            "ok": True, "ui_recovery": True, "request_replayed": True, "oom_kill_count": 0,
            "acquisition_labels": {"mode": "lfbo", "observed_rows": 12, "positive_rows": 0 if zero else 2, "fallback_ei": 0},
            "resource_trace": [{"phase": phase} for phase in phases],
            "effective_acquisition": "lfbo", "final_acquisition": "lfbo", "fallback_triggered": False,
            "use_current_defaults": True, "request_batch_size": 3, "current_defaults_policy_verified": True,
            "copied_target_constraints_preserved": True, "current_default_policy": self.policy(),
            "lfbo_probes_passed": True, "lfbo_probes": {**PROBE_PROOF, "subprocess_exit_verified": True},
        }
        result.update(self.functions["inspect_exported_rows"](self.rows(zero=zero), 3))
        result.update(self.functions["require_actual_route"](result, self.metadata(zero=zero), "lfbo", allow_equal_utility=True))
        return result

    def test_manifest_requires_boolean_and_separates_current_defaults_from_restart(self):
        plan = {"schema_version": 2, "enabled": True, "baseline_commit": "a" * 40,
                "paths": ["main.py"], "changed_paths": ["main.py"], "use_current_defaults": True}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            for smoke_only in (True, False):
                path.write_text(json.dumps({**plan, "smoke_only": smoke_only}))
                self.assertIs(deploy.load_manifest(path)["use_current_defaults"], True)
            for value in (None, 1, 0, "true", "false", [], {}):
                path.write_text(json.dumps({**plan, "use_current_defaults": value}))
                with self.assertRaisesRegex(deploy.RepairError, "invalid_current_defaults_option"):
                    deploy.load_manifest(path)
            for change in ({"restart_active_recommendation": True, "replay_acquisition": "lfbo"},
                           {"smoke_only": True, "replay_acquisition": "lfbo"}):
                path.write_text(json.dumps({**plan, **change}))
                with self.assertRaisesRegex(deploy.RepairError, "current_defaults_conflict_with_replay"):
                    deploy.load_manifest(path)

    def test_manifest_bounds_real_input_rows_and_repetitions(self):
        plan = {"schema_version": 2, "enabled": True, "baseline_commit": "a" * 40,
                "paths": ["main.py"], "changed_paths": ["main.py"],
                "expected_input_rows": 12, "smoke_repetitions": 2}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            path.write_text(json.dumps(plan))
            self.assertEqual(deploy.load_manifest(path)["expected_input_rows"], 12)
            for key, values in (("expected_input_rows", (True, 0, -1, 1000001, None, "12")),
                                ("smoke_repetitions", (True, 0, 3, None, "2"))):
                for value in values:
                    path.write_text(json.dumps({**plan, key: value}))
                    with self.subTest(key=key, value=value), self.assertRaises(deploy.RepairError):
                        deploy.load_manifest(path)

    def test_snapshot_input_probe_reads_mount_before_entrypoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            app_root, volume_root = root / "app", root / "volume"
            (app_root / "data").mkdir(parents=True)
            (volume_root / "data").mkdir(parents=True)
            (app_root / "config.py").write_text('DATA_FILE_PATH = "data/synthetic.xlsx"\n')
            (app_root / "data/synthetic.xlsx").write_bytes(b"obsolete baked input")
            active = volume_root / "data/synthetic.xlsx"
            active.write_bytes(b"current mounted input")
            fake_pathlib = ModuleType("pathlib")
            def mapped_path(value):
                text = str(value)
                if text == "/app": return app_root
                if text == "/data": return volume_root
                if text.startswith("/app/"): return app_root / text[5:]
                return Path(value)
            fake_pathlib.Path = mapped_path
            reads = []
            worksheet = SimpleNamespace(iter_rows=lambda **kwargs: iter([
                ("header",), ("row1",), (None,), ("row3",), (None,)]))
            workbook = SimpleNamespace(worksheets=[worksheet], close=lambda: None)
            fake_openpyxl = ModuleType("openpyxl")
            def load_workbook(path, **kwargs):
                reads.append(path)
                return workbook
            fake_openpyxl.load_workbook = load_workbook
            with patch.dict(sys.modules, {"pathlib": fake_pathlib, "openpyxl": fake_openpyxl}):
                identity = deploy.remote_input_identity({"before_entrypoint": True})
                self.assertEqual(identity, {"sha256": hashlib.sha256(active.read_bytes()).hexdigest(), "rows": 3})
                self.assertEqual(reads, [active])
                with self.assertRaisesRegex(ValueError, "input_path_outside_volume"):
                    deploy.remote_input_identity({})
                (app_root / "data/synthetic.xlsx").unlink()
                (app_root / "data").rmdir()
                (app_root / "data").symlink_to(volume_root / "data", target_is_directory=True)
                self.assertEqual(deploy.remote_input_identity({}), identity)
                (app_root / "data").unlink()
                (app_root / "data").symlink_to(root / "unexpected", target_is_directory=True)
                with self.assertRaisesRegex(ValueError, "input_path_outside_volume"):
                    deploy.remote_input_identity({"before_entrypoint": True})
            self.assertEqual(active.read_bytes(), b"current mounted input")

    def test_input_identity_rejects_wrong_population_and_drift(self):
        identity = {"sha256": "a" * 64, "rows": 12}
        self.assertEqual(deploy.require_input_identity(identity, expected_rows=12, expected=identity), identity)
        for replacement in ({"sha256": "PRIVATE"}, {"sha256": "A" * 64},
                            {"rows": True}, {"rows": 0}, {"rows": 13}):
            with self.subTest(replacement=replacement), self.assertRaises(deploy.RepairError):
                deploy.require_input_identity({**identity, **replacement}, expected_rows=12, expected=identity)
        with self.assertRaisesRegex(deploy.RepairError, "input_changed_since_snapshot"):
            deploy.require_input_identity({**identity, "sha256": "b" * 64}, expected=identity)

    def identity_smoke(self):
        smoke = self.smoke()
        smoke.update(input_identity_verified=True, input_unchanged=True,
                     worker_input_identity_verified=True, analysis_receipt_verified=True,
                     raw_input_sha256_start="a" * 64, raw_input_sha256_end="a" * 64,
                     request_sha256="b" * 64, effective_settings_sha256="c" * 64,
                     candidate_pool_sha256="d" * 64, exported_scientific_sha256="e" * 64,
                     campaign_start_sha256="f" * 64, campaign_state_replayed=True)
        return smoke

    def test_repetition_requires_identical_inputs_state_pool_and_scientific_output(self):
        first = self.identity_smoke()
        second = copy.deepcopy(first)
        identity = {"sha256": "a" * 64, "rows": 12}
        deploy.require_smoke_identity(first, identity)
        deploy.require_smoke_identity(second, identity, previous=first)
        self.assertIs(second["repeat_identity_verified"], True)
        for key in ("raw_input_sha256_start", "raw_input_sha256_end", "request_sha256",
                    "effective_settings_sha256", "candidate_pool_sha256",
                    "exported_scientific_sha256", "campaign_start_sha256"):
            changed = self.identity_smoke(); changed[key] = "9" * 64
            with self.subTest(key=key), self.assertRaises(deploy.RepairError):
                deploy.require_smoke_identity(changed, identity, previous=first)
        for key in ("input_identity_verified", "input_unchanged", "worker_input_identity_verified",
                    "analysis_receipt_verified", "campaign_state_replayed"):
            changed = self.identity_smoke(); changed[key] = False
            with self.subTest(key=key), self.assertRaises(deploy.RepairError):
                deploy.require_smoke_identity(changed, identity, previous=first)

    def test_analysis_receipt_proves_eligibility_and_observed_matrix(self):
        receipt = {"schema_version": 1, "source_data_sha256": "a" * 64,
            "training_eligibility": {"source_records": 12, "eligible_records": 11, "excluded_records": 1,
                "selection_used_outcomes": False, "raw_records_preserved": True},
            "analysis_records": 11, "scored_records": 11,
            "solvent_fraction_precision": {"source_records_modified": False,
                "rows_reconciled": 1, "fraction_cells_reconciled": 2}}
        def metadata(value):
            digest = self.functions["stable_digest"](value)
            return {"analysis_receipt": value, "analysis_receipt_sha256": digest,
                    "provenance": {"analysis_receipt_sha256": digest,
                        "training_ids": ["synthetic-" + str(index) for index in range(11)]}}
        def check(value, *, matrix_rows=11, source_rows=12):
            self.functions["result"] = {"resource_trace": [{"phase": "features_ready", "rows": matrix_rows}]}
            self.functions["verify_analysis_receipt"](metadata(value), "a" * 64, source_rows)
        check(receipt)
        self.assertIs(self.functions["result"]["analysis_receipt_verified"], True)
        self.assertEqual(self.functions["result"]["analysis_eligible_records"], 11)
        self.assertEqual(self.functions["result"]["analysis_fraction_cells_derived"], 2)
        for section, key, value in ((None, "source_data_sha256", "b" * 64),
                (None, "scored_records", 10), (None, "analysis_records", 12),
                ("training_eligibility", "source_records", 11),
                ("training_eligibility", "excluded_records", 0),
                ("training_eligibility", "selection_used_outcomes", True),
                ("training_eligibility", "raw_records_preserved", False),
                ("solvent_fraction_precision", "source_records_modified", True)):
            changed = copy.deepcopy(receipt)
            (changed if section is None else changed[section])[key] = value
            with self.subTest(section=section, key=key), self.assertRaisesRegex(ValueError, "analysis_receipt_unproven"):
                check(changed)
        for options in ({"matrix_rows": 12}, {"source_rows": 13}):
            with self.assertRaisesRegex(ValueError, "analysis_receipt_unproven"):
                check(receipt, **options)
        bad = metadata(receipt); bad["provenance"]["analysis_receipt_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "analysis_receipt_unproven"):
            self.functions["verify_analysis_receipt"](bad, "a" * 64, 12)

    def test_full_candidate_count_is_verified_separately_from_capped_export(self):
        smoke = {"exported_rows": 100,
                 "resource_trace": [{"phase": "candidate_features_ready", "rows": 1234}]}
        check = self.functions["inspect_full_candidate_pool"]
        self.assertEqual(check({"recipe_count": 1234}, smoke), 1234)
        for metadata, changed in (({"recipe_count": 100}, smoke),
                ({"recipe_count": True}, smoke), ({"recipe_count": 1234}, {**smoke, "exported_rows": 1235}),
                ({"recipe_count": 1234}, {**smoke, "resource_trace": []})):
            with self.assertRaisesRegex(ValueError, "candidate_pool_count_unproven"):
                check(metadata, changed)

    def test_measurements_are_public_but_private_identities_are_not(self):
        smoke = self.identity_smoke()
        smoke.update(cgroup_sampled_peak_bytes=1000, memory_min_available_kib=2000,
                     machine_memory_samples=4, vm_cpu_total_seconds_delta=3.0,
                     analysis_source_records=12, analysis_eligible_records=11,
                     worker_cpu_seconds_last_sample=2.0,
                     cgroup_peak_scope="machine_lifetime_including_prior_runs",
                     memory_available_scope="sampled_minimum_not_continuous_peak",
                     cpu_delta_scope="whole_machine_request_window")
        report = deploy.sanitize_smoke(smoke, ["main.py"])
        for key in smoke:
            if "sha256" in key:
                self.assertNotIn(key, report)
        for key in ("cgroup_sampled_peak_bytes", "memory_min_available_kib", "machine_memory_samples",
                    "vm_cpu_total_seconds_delta", "analysis_source_records", "analysis_eligible_records",
                    "worker_cpu_seconds_last_sample", "cgroup_peak_scope", "memory_available_scope", "cpu_delta_scope"):
            self.assertEqual(report[key], smoke[key])

    def test_two_smokes_preserve_production_and_reject_warm_or_live_drift(self):
        config = {"image": "original", "guest": {"cpu_kind": "shared", "cpus": 2, "memory_mb": 2048},
                  "mounts": [{"path": "/data", "volume": "original-volume"}]}
        production = {"id": "aabbcc", "region": "sjc", "state": "started", "config": config, "image_ref": {}}
        manifest = {"files": [{"path": "main.py", "before_sha256": "old", "after_sha256": "new"}]}
        for mode in ("valid", "warm_drift", "live_drift"):
            calls, payloads = [], []
            live_reads = 0
            def fake_api(method, path, body=None, **kwargs):
                calls.append((method, path))
                if method == "GET" and path == "/machines": return [production]
                if method == "GET" and path == "/machines/aabbcc": return production
                if path == "/volumes/original-volume": return {"encrypted": True, "attached_machine_id": "aabbcc", "size_gb": 10}
                if method == "POST" and path == "/volumes": return {"id": "temporary-volume"}
                if method == "POST" and path == "/machines": return {"id": "ddeeff"}
                raise AssertionError("unexpected API call")
            def fake_ssh(machine_id, function, payload, **kwargs):
                nonlocal live_reads
                if function is deploy.remote_input_identity:
                    if machine_id == "aabbcc": live_reads += 1
                    digest = "b" if mode == "live_drift" and machine_id == "aabbcc" and live_reads > 1 else "a"
                    return {"sha256": digest * 64, "rows": 12}
                if function is deploy.remote_smoke:
                    payloads.append(payload)
                    smoke = self.identity_smoke()
                    if mode == "warm_drift" and len(payloads) == 2:
                        smoke["candidate_pool_sha256"] = "9" * 64
                    return smoke
                return {"hashes": {"main.py": "old" if machine_id == "aabbcc" else "new"},
                        "scratch_disk_backed": True, "scratch_filesystem": "overlay", "scratch_available_bytes": 8 * 1024**3,
                        "jobs": {"scan_complete": True, "active_jobs": 0, "uncertain_jobs": 0}}
            with ExitStack() as stack:
                stack.enter_context(patch.dict("os.environ", {"GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "1"}))
                for name, options in {"api": {"side_effect": fake_api}, "ssh": {"side_effect": fake_ssh},
                    "build_candidate": {"return_value": ("candidate", manifest, False)}, "save_state": {},
                    "cleanup": {}, "fresh_snapshot": {}, "newest_snapshot": {"return_value": {"id": "snapshot"}},
                    "wait_for": {"return_value": {}}}.items():
                    stack.enter_context(patch.object(deploy, name, **options))
                emitted = stack.enter_context(patch.object(deploy, "emit"))
                plan = {"enabled": True, "paths": ["main.py"], "use_current_defaults": True,
                        "smoke_only": mode != "live_drift", "smoke_repetitions": 2,
                        "expected_input_rows": 12, "smoke_timeout_seconds": 1200}
                if mode == "valid":
                    deploy.deploy(plan)
                    complete = next(call for call in emitted.call_args_list if call.args == ("isolated_validation_complete",))
                    self.assertEqual(complete.kwargs["completed_requests"], 2)
                    self.assertIs(complete.kwargs["repeat_identity_verified"], True)
                else:
                    expected = "repeated_recommendation_changed" if mode == "warm_drift" else "input_changed_since_snapshot"
                    with self.assertRaisesRegex(deploy.RepairError, expected):
                        deploy.deploy(plan)
            self.assertEqual([payload["run_index"] for payload in payloads], [1, 2])
            self.assertEqual(payloads[0]["expected_input_sha256"], payloads[1]["expected_input_sha256"])
            self.assertTrue(all(payload["timeout_seconds"] <= 1200 for payload in payloads))
            self.assertFalse(any(method != "GET" and path.startswith("/machines/aabbcc") for method, path in calls))

    def test_stale_runtime_defaults_are_rejected(self):
        for key, value in {"BO_DEFAULT_SURROGATE": "rf_cl_mi", "BO_DEFAULT_ACQUISITION": "lfbo_ssl",
                           "BO_BATCH_SIZE": 4, "BO_DIVERSITY_LAMBDA": 0.5, "BO_TAIL_WEIGHT_ENABLED": True,
                           "BO_LFBO_GAMMA": 0.25, "BO_LFBO_ADAPTIVE_GAMMA": True}.items():
            with self.subTest(key=key), patch.object(self.config, key, value):
                with self.assertRaisesRegex(ValueError, "current_defaults_config_mismatch"):
                    self.policy()

    def test_current_defaults_override_only_model_and_selection_fields(self):
        saved = {"args": {"bo_acquisition": "lfbo_ssl", "bo_surrogate": "rf_cl_mi", "bo_batch_size": 8,
            "bo_batch_strategy": "constant_liar", "bo_diversity_lambda": 0.8, "bo_ranking_target": True,
            "bo_linker": "PRIVATE_TEST_TARGET", "bo_precursor": "PRIVATE_TEST_PRECURSOR",
            "bo_modulator": "PRIVATE_TEST_MODULATOR", "bo_reaction_hours": 96.0,
            "bo_total_volume_ml": 3.0, "bo_metal_over_linker": 2.0, "bo_include_mlr": False,
            "bo_observed_pairs": True, "bo_campaign": "PRIVATE_TEST_CAMPAIGN", "extra_constraints": [1, 2]}}
        before = copy.deepcopy(saved)
        replay, report = self.functions["prepare_replay"](saved, {"use_current_defaults": True})
        expected = {"bo_acquisition": "lfbo", "bo_surrogate": "rf_mi", "bo_batch_size": 3,
                    "bo_batch_strategy": "diverse_greedy", "bo_diversity_lambda": 0.3, "bo_ranking_target": False}
        self.assertEqual(replay, {**saved["args"], **expected})
        self.assertEqual(saved, before)
        self.assertIs(report["copied_target_constraints_preserved"], True)
        self.assertEqual({row["parameter"]: row["effective"] for row in report["default_overrides"]}, expected)
        self.assertNotIn("PRIVATE_TEST", json.dumps(report))
        self.assertEqual(report["source_acquisition"], "lfbo_ssl")
        self.assertEqual(report["effective_acquisition"], "lfbo")

    def test_replay_flag_validation_and_private_override_values(self):
        saved = {"args": {"bo_acquisition": "lfbo_ssl", "bo_surrogate": "PRIVATE_UNKNOWN", "bo_batch_size": "PRIVATE_SIZE"}}
        replay, report = self.functions["prepare_replay"](saved, {"use_current_defaults": True})
        self.assertEqual(replay["bo_surrogate"], "rf_mi")
        self.assertNotIn("PRIVATE", json.dumps(report))
        for options in ({"use_current_defaults": 1}, {"use_current_defaults": True, "authorized_restart": True},
                        {"use_current_defaults": True, "replay_acquisition": "lfbo", "smoke_only": True}):
            with self.assertRaises(ValueError): self.functions["prepare_replay"](saved, options)
        self.assertEqual(self.functions["prepare_replay"](saved, {})[0], saved["args"])

    def test_metadata_proves_actual_unweighted_default_policy(self):
        for zero in (True, False):
            self.assertEqual(self.functions["require_current_policy"](self.metadata(zero=zero)), self.policy())
        for key, value in {"surrogate": "rf_cl_mi", "acquisition": "lfbo_ssl", "batch_size": 4,
                           "diversity_lambda": 0.5, "batch_strategy": "constant_liar",
                           "acquisition_representation": "raw"}.items():
            metadata = self.metadata()
            metadata["provenance"]["settings"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "current_defaults_policy_unproven"):
                self.functions["require_current_policy"](metadata)
        for section, key, value in (("score_weight_policy", "enabled", 0), ("score_weight_policy", "effective_alpha", 0.5),
                                    ("lfbo_policy", "adaptive_gamma", True), ("lfbo_policy", "gamma", 0.25)):
            metadata = self.metadata()
            metadata[section][key] = value
            with self.assertRaisesRegex(ValueError, "current_defaults_policy_unproven"):
                self.functions["require_current_policy"](metadata)
        metadata = self.metadata(zero=False)
        metadata["acquisition"]["representation"] = "explicit_raw_features"
        with self.assertRaisesRegex(ValueError, "current_defaults_policy_unproven"):
            self.functions["require_current_policy"](metadata)

    def test_equal_utility_is_exploration_without_a_classifier_claim(self):
        smoke = self.smoke()
        self.assertIs(smoke["full_classifier_path"], False)
        self.assertEqual(smoke["actual_acquisition_route"], "equal_priority")
        deploy.require_smoke_contract(smoke, use_current_defaults=True)
        with self.assertRaisesRegex(ValueError, "nondegenerate_acquisition_required"):
            self.functions["require_classifier_route"](smoke, "lfbo")
        with self.assertRaisesRegex(ValueError, "nondegenerate_acquisition_required"):
            self.functions["require_actual_route"](smoke, self.metadata(), "lfbo")
        with self.assertRaises(deploy.RepairError): deploy.require_smoke_contract(smoke)

    def test_equal_utility_rejects_nonzero_priorities_or_classifier_execution(self):
        for change in ({"exported_priorities_zero": False}, {"exported_priorities_zero": 1},
                       {"resource_trace": []}, {"resource_trace": [{"phase": "acquisition_classifier_fit"}, {"phase": "acquisition_ready"}]}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "equal_utility_route_invalid"):
                self.functions["require_actual_route"]({**self.smoke(), **change}, self.metadata(), "lfbo", allow_equal_utility=True)

    def test_equal_utility_rejects_wrong_or_missing_acquisition_metadata(self):
        replacements = {"requested_method": "ei", "effective_method": "ei", "fallback_reason": "explicit_zero_utility_policy",
            "status": "fitted", "degeneracy_reason": None, "zero_utility_policy": "ei", "tie_policy": "positive_epsilon",
            "positive_rows": 1, "observed_rows": 11, "negative_reference_rows": 10,
            "formula_version": "legacy", "source_url": "PRIVATE_URL", "weight_normalization": "positive_class_mean_only"}
        for key, value in replacements.items():
            metadata = self.metadata()
            metadata["acquisition"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.functions["require_actual_route"](self.smoke(), metadata, "lfbo", allow_equal_utility=True)
        for key in ("acquisition", "acq_fallback"):
            metadata = self.metadata(); metadata.pop(key)
            with self.assertRaises(ValueError):
                self.functions["require_actual_route"](self.smoke(), metadata, "lfbo", allow_equal_utility=True)
        for key in ("fallback_reason", "degeneracy_reason", "zero_utility_policy"):
            metadata = self.metadata(); metadata["acquisition"].pop(key)
            with self.assertRaises(ValueError):
                self.functions["require_actual_route"](self.smoke(), metadata, "lfbo", allow_equal_utility=True)

    def test_fallback_and_inconsistent_logs_always_fail(self):
        for key, value in {"triggered": True, "final": "ei", "primary": "lfbo_ssl", "reason": "fallback"}.items():
            metadata = self.metadata(); metadata["acq_fallback"][key] = value
            with self.assertRaisesRegex(ValueError, "actual_acquisition_metadata_invalid"):
                self.functions["require_actual_route"](self.smoke(), metadata, "lfbo", allow_equal_utility=True)
        for key, value in {"fallback_ei": 1, "observed_rows": 0, "positive_rows": 2, "mode": "lfbo_ssl"}.items():
            smoke = self.smoke(); smoke["acquisition_labels"][key] = value
            with self.assertRaisesRegex(ValueError, "actual_acquisition_metadata_invalid"):
                self.functions["require_actual_route"](smoke, self.metadata(), "lfbo", allow_equal_utility=True)

    def test_positive_utility_requires_complete_original_classifier_path(self):
        smoke = self.smoke(zero=False)
        deploy.require_smoke_contract(smoke)
        self.assertIs(smoke["full_classifier_path"], True)
        for phases in (["acquisition_ready"], ["acquisition_classifier_predict", "acquisition_classifier_fit", "acquisition_ready"],
                       ["acquisition_classifier_fit", "acquisition_ready"]):
            changed = {**smoke, "resource_trace": [{"phase": phase} for phase in phases]}
            with self.assertRaisesRegex(ValueError, "acquisition_classifier_path_missing"):
                self.functions["require_actual_route"](changed, self.metadata(zero=False), "lfbo", allow_equal_utility=True)

    def test_export_requires_finite_scores_and_distinct_selected_recipes(self):
        inspect_rows = self.functions["inspect_exported_rows"]
        self.assertIs(inspect_rows(self.rows(), 3)["exported_priorities_zero"], True)
        rows = self.rows(); rows[4]["acquisition_value"] = "0.1"
        self.assertIs(inspect_rows(rows, 3)["exported_priorities_zero"], False)
        for index, key, value in ((0, "pxrd_predicted", "nan"), (1, "uncertainty", "inf"),
            (2, "uncertainty", "-1"), (4, "acquisition_value", "nan"), (4, "acquisition_value", "1.1"),
            (1, "recipe_id", "synthetic-recipe-0"), (1, "recipe_id", ""), (1, "batch_rank", "1"),
            (1, "batch_rank", "1.5"), (1, "batch_rank", "nan")):
            rows = self.rows(); rows[index][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError): inspect_rows(rows, 3)

    def test_deployment_requires_both_probes_actual_route_ui_and_zero_oom(self):
        for key in ("ok", "ui_recovery", "request_replayed", "acquisition_route_verified", "lfbo_probes_passed",
                    "distinct_batch", "finite_selected_scores", "copied_target_constraints_preserved", "current_defaults_policy_verified"):
            smoke = self.smoke(); smoke.pop(key)
            with self.subTest(key=key), self.assertRaises(deploy.RepairError):
                deploy.require_smoke_contract(smoke, use_current_defaults=True)
        for key in PROBE_PROOF.keys() | {"subprocess_exit_verified"}:
            smoke = self.smoke(); smoke["lfbo_probes"].pop(key)
            with self.assertRaises(deploy.RepairError): deploy.require_smoke_contract(smoke, use_current_defaults=True)
        for change in ({"oom_kill_count": 1}, {"oom_kill_count": False}, {"full_classifier_path": True},
                       {"fallback_triggered": True}, {"final_acquisition": "ei"}, {"request_batch_size": 4},
                       {"current_default_policy": {}}, {"use_current_defaults": False}):
            with self.subTest(change=change), self.assertRaises(deploy.RepairError):
                deploy.require_smoke_contract({**self.smoke(), **change}, use_current_defaults=True)
        smoke = self.smoke(); smoke.pop("oom_kill_count")
        with self.assertRaises(deploy.RepairError): deploy.require_smoke_contract(smoke, use_current_defaults=True)

    def test_current_defaults_reach_disposable_smoke_and_preserve_live_job_guard(self):
        config = {"image": "original", "guest": {"cpu_kind": "shared", "cpus": 2, "memory_mb": 2048},
                  "mounts": [{"path": "/data", "volume": "original-volume"}]}
        production = {"id": "aabbcc", "region": "sjc", "state": "started", "config": config, "image_ref": {}}
        manifest = {"files": [{"path": "main.py", "before_sha256": "old", "after_sha256": "new"}]}
        for smoke_only in (True, False):
            calls, smoke_payloads = [], []
            def fake_api(method, path, body=None, **kwargs):
                calls.append((method, path, body))
                if method == "GET" and path == "/machines": return [production]
                if method == "GET" and path == "/machines/aabbcc": return production
                if path == "/volumes/original-volume": return {"encrypted": True, "attached_machine_id": "aabbcc", "size_gb": 10}
                if method == "POST" and path == "/volumes": return {"id": "temporary-volume"}
                if method == "POST" and path == "/machines": return {"id": "ddeeff"}
                raise AssertionError("unexpected API call")
            def fake_ssh(machine_id, function, payload, **kwargs):
                if function is deploy.remote_smoke:
                    self.assertEqual(machine_id, "ddeeff")
                    smoke_payloads.append(payload)
                    return self.smoke()
                return {"hashes": {"main.py": "old" if machine_id == "aabbcc" else "new"},
                        "scratch_disk_backed": True, "scratch_filesystem": "overlay", "scratch_available_bytes": 8 * 1024**3,
                        "jobs": {"scan_complete": True, "active_jobs": 1, "uncertain_jobs": 0}}
            with ExitStack() as stack:
                stack.enter_context(patch.dict("os.environ", {"GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "1"}))
                for name, options in {
                    "api": {"side_effect": fake_api}, "ssh": {"side_effect": fake_ssh},
                    "build_candidate": {"return_value": ("candidate", manifest, False)},
                    "save_state": {}, "cleanup": {}, "fresh_snapshot": {},
                    "newest_snapshot": {"return_value": {"id": "snapshot"}}, "wait_for": {"return_value": {}}
                }.items(): stack.enter_context(patch.object(deploy, name, **options))
                emitted = stack.enter_context(patch.object(deploy, "emit"))
                plan = {"enabled": True, "paths": ["main.py"], "use_current_defaults": True, "smoke_only": smoke_only}
                if smoke_only:
                    deploy.deploy(plan)
                    complete = next(call for call in emitted.call_args_list if call.args == ("isolated_validation_complete",))
                    self.assertIs(complete.kwargs["full_classifier_path"], False)
                    self.assertEqual(complete.kwargs["actual_acquisition_route"], "equal_priority")
                else:
                    with self.assertRaisesRegex(deploy.RepairError, "production_compute_job_active"): deploy.deploy(plan)
            self.assertEqual(len(smoke_payloads), 1)
            self.assertIs(smoke_payloads[0]["use_current_defaults"], True)
            self.assertNotIn("authorized_restart", smoke_payloads[0])
            self.assertNotIn("replay_acquisition", smoke_payloads[0])
            self.assertFalse(any(method != "GET" and path.startswith("/machines/aabbcc") for method, path, _ in calls))
            staged = next(body for method, path, body in calls if method == "POST" and path == "/machines")
            self.assertEqual(staged["config"]["guest"], {"cpu_kind": "shared", "cpus": 2, "memory_mb": 2048})
            self.assertEqual(staged["config"]["services"], [])

    def test_current_defaults_do_not_authorize_production_resource_changes(self):
        production = {"id": "aabbcc", "state": "started", "config": {
            "guest": {"cpu_kind": "shared", "cpus": 2, "memory_mb": 2048}, "mounts": [{"path": "/data"}]}}
        with patch.dict("os.environ", {"GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "1"}), patch.object(deploy, "api", return_value=[production]) as api:
            with self.assertRaisesRegex(deploy.RepairError, "smoke_resource_mismatch_for_deployment"):
                deploy.deploy({"enabled": True, "paths": ["main.py"], "use_current_defaults": True,
                               "smoke_cpus": 4, "smoke_memory_mb": 4096})
        api.assert_called_once_with("GET", "/machines")

    def test_probe_subprocess_is_bounded_and_success_payload_is_exact(self):
        program = self.functions["lfbo_probe_source"]()
        compile(program, "<lfbo-probes>", "exec")
        response = SimpleNamespace(returncode=0, stdout=json.dumps(PROBE_PROOF), stderr="")
        with patch.object(subprocess, "run", return_value=response) as run:
            proof = self.functions["run_lfbo_probes"]()
        self.assertIs(proof["lfbo_probes_passed"], True)
        self.assertIs(proof["lfbo_probes"]["subprocess_exit_verified"], True)
        self.assertEqual(run.call_args.args[0], [sys.executable, "-c", program])
        self.assertEqual(run.call_args.kwargs, {"capture_output": True, "text": True, "timeout": 60, "check": False, "cwd": "/app"})
        for invalid in ({}, {**PROBE_PROOF, "nondegenerate_classifier": False},
                        {**PROBE_PROOF, "zero_utility_equal_priority": 1}, {**PROBE_PROOF, "private": "PRIVATE"}):
            with patch.object(subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=json.dumps(invalid), stderr="PRIVATE")):
                with self.assertRaisesRegex(ValueError, "^lfbo_probe_failed$"): self.functions["run_lfbo_probes"]()
        for response in (SimpleNamespace(returncode=1, stdout=json.dumps(PROBE_PROOF), stderr="PRIVATE"),
                         SimpleNamespace(returncode=0, stdout="PRIVATE", stderr="")):
            with patch.object(subprocess, "run", return_value=response):
                with self.assertRaisesRegex(ValueError, "^lfbo_probe_failed$"): self.functions["run_lfbo_probes"]()
        with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("PRIVATE", 60)):
            with self.assertRaisesRegex(ValueError, "^lfbo_probe_failed$"): self.functions["run_lfbo_probes"]()

    def test_reports_keep_public_policy_and_drop_private_fields(self):
        smoke = self.smoke()
        smoke.update(meta={"smiles": "PRIVATE_TARGET", "threshold": "PRIVATE_THRESHOLD"},
            default_overrides=[{"parameter": "bo_surrogate", "source": "rf_cl_mi", "effective": "rf_mi", "changed": True},
                               {"parameter": "bo_linker", "source": "PRIVATE_TARGET", "effective": "PRIVATE_TARGET", "changed": False}],
            private_request="PRIVATE_REQUEST")
        smoke["current_default_policy"]["private"] = "PRIVATE_POLICY"
        smoke["current_default_policy"]["score_weight_policy"]["private"] = "PRIVATE_POLICY"
        smoke["lfbo_probes"]["private"] = "PRIVATE_PROBE"
        safe = deploy.sanitize_smoke(smoke, ["main.py"])
        self.assertNotIn("PRIVATE", json.dumps(safe))
        self.assertIs(safe["full_classifier_path"], False)
        self.assertEqual(safe["actual_acquisition_route"], "equal_priority")
        self.assertEqual(len(safe["default_overrides"]), 1)
        self.assertEqual(safe["current_default_policy"]["surrogate"], "rf_mi")
        self.assertIs(safe["lfbo_probes"]["nondegenerate_classifier"], True)


if __name__ == "__main__":
    unittest.main()
