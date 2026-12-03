"""Scientific workflow regressions using synthetic data and temporary files."""

import copy
import contextlib
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from bo_metrics import compute_surrogate_calibration
from bo_paired_compare import paired_compare, _holm_adjust
from campaign_state import (canonical_target, campaign_identity, new_campaign,
                            assimilate_completed_results, linked_result_fields)
from scientific_provenance import (SCIENCE_VERSION, file_digest, atomic_json, digest_json,
                                   validated_parameter_checkpoint, external_resource_identity)


class ParameterProvenanceTests(unittest.TestCase):
    def test_tuning_reuse_requires_exact_data_code_environment_and_schema(self):
        schema = {"feature_names": ["x"], "discrete_mask": [False]}
        provenance = {"data_sha256": "data", "code_sha256": "code", "environment": {"numpy": "2"}}
        checkpoint = {"science_version": SCIENCE_VERSION, "schema_sha256": digest_json(schema),
                      "provenance": provenance, "best_rf_mi_params": {"n_estimators": 5}}
        selected, status = validated_parameter_checkpoint(checkpoint, schema=schema, provenance=provenance)
        self.assertEqual(selected, checkpoint)
        self.assertEqual(status["source"], "matching_tuning_checkpoint")
        for key in provenance:
            changed = {**provenance, key: "changed"}
            selected, status = validated_parameter_checkpoint(checkpoint, schema=schema, provenance=changed)
            self.assertEqual(selected, {})
            self.assertEqual(status["reason"], "data_code_or_environment_changed")
        selected, status = validated_parameter_checkpoint(checkpoint, schema={"feature_names": ["y"]}, provenance=provenance)
        self.assertEqual(selected, {})
        self.assertEqual(status["reason"], "feature_schema_changed")


class CoverageTests(unittest.TestCase):
    def result(self, truth, mu, sigma):
        predictor = SimpleNamespace(predict=lambda X: (np.asarray(mu), np.asarray(sigma)))
        return compute_surrogate_calibration(predictor, np.zeros((len(truth), 1)), truth,
                                            validation_population="synthetic")

    def test_zero_width_errors_remain_in_denominator(self):
        result = self.result(np.r_[np.ones(95), np.zeros(5)], np.zeros(100),
                             np.r_[np.zeros(95), np.ones(5)])
        self.assertEqual(result["fraction_within_1sigma"], 0.05)
        self.assertEqual(result["n_valid"], 100)
        self.assertEqual(result["n_zero_sigma"], 95)
        np.testing.assert_array_equal(result["observed_coverage"], np.full(19, 0.05))

    def test_all_zero_width_predictions_still_have_coverage(self):
        result = self.result([1, 0, 2], [0, 0, 0], [0, 0, 0])
        self.assertEqual(result["fraction_within_2sigma"], 1 / 3)
        self.assertEqual(result["n_standardized"], 0)
        self.assertEqual(result["status"], "diagnostic_only")

    def test_invalid_values_are_not_removed_from_a_reliability_estimate(self):
        result = self.result([1, 2], [1, np.nan], [1, 1])
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["n_invalid"], 1)
        self.assertNotIn("fraction_within_1sigma", result)

    def test_shape_mismatch_is_an_error(self):
        with self.assertRaises(ValueError):
            self.result([1, 2], [1], [1, 1])


class PairedComparisonTests(unittest.TestCase):
    def table(self, delta):
        rows = []
        for seed, value in enumerate(delta):
            rows.extend([{"method": f"a|seed={seed}", "AF": float(value), "split_id": str(seed)},
                         {"method": f"b|seed={seed}", "AF": 0.0, "split_id": str(seed)}])
        return pd.DataFrame(rows)

    def test_both_tails_are_direct_tests(self):
        delta = np.array([-3, -2, -1, -4, -2, 1, -5, -6, 2, 0], dtype=float)
        metric = paired_compare(self.table(delta), "a", "b")["metrics"]["AF"]
        self.assertEqual(metric["p_less"], float(wilcoxon(delta, alternative="less", zero_method="zsplit").pvalue))
        self.assertEqual(metric["p_greater"], float(wilcoxon(delta, alternative="greater", zero_method="zsplit").pvalue))
        self.assertEqual(metric["p_value"], float(wilcoxon(delta, alternative="two-sided", zero_method="zsplit").pvalue))

    def test_holm_is_monotone_and_restores_metric_order(self):
        np.testing.assert_allclose(_holm_adjust([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])

    def test_nonsignificance_is_not_equivalence(self):
        metric = paired_compare(self.table([0] * 10), "a", "b")["metrics"]["AF"]
        self.assertEqual(metric["decision"], "no_detected_difference")
        self.assertEqual(metric["p_adjusted"], 1.0)

    def test_seed_labels_do_not_override_mismatched_split_identity(self):
        frame = self.table([1, 2, 3])
        frame.loc[1, "split_id"] = "different"
        with self.assertRaises(ValueError):
            paired_compare(frame, "a", "b")


class FakeRegion:
    def __init__(self):
        self.full_bounds = {"temperature_k": (280, 380)}
        self.center = {"temperature_k": 330}
        self.scores = []

    def update(self, score):
        self.scores.append(score)

    def recenter(self, center):
        self.center.update(center)

    def to_dict(self):
        return {"center": dict(self.center), "scores": list(self.scores)}


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.target = canonical_target("[Zn+2]", "CCO", None)
        self.identity, descriptor = campaign_identity(self.target, campaign_name="synthetic")
        self.state = new_campaign(self.identity, descriptor)
        self.candidate = {"recipe_id": "recipe-one", "temperature_k": 320.0}
        self.request = {"request_id": "request-one", "campaign_id": self.identity,
                        "target": self.target, "top_candidates": [self.candidate], "preview": False}
        self.row = {**self.target, "experiment_id": "exp-one", "temperature_k": 320.0,
                    "pxrd_score": 7, **linked_result_fields(self.request, self.candidate, {})}
        self.region = FakeRegion()

    def test_request_without_completed_results_does_not_update_region(self):
        state, events = assimilate_completed_results(self.state, [], [self.request], self.region)
        self.assertEqual(events, [])
        self.assertEqual(self.region.scores, [])
        self.assertEqual(state["consumed_results"], {})

    def test_completed_result_is_consumed_exactly_once(self):
        state, events = assimilate_completed_results(self.state, [self.row], [self.request], self.region)
        state_again, again = assimilate_completed_results(state, [self.row], [self.request], self.region)
        self.assertEqual(len(events), 1)
        self.assertEqual(again, [])
        self.assertEqual(self.region.scores, [7.0])
        self.assertEqual(state_again, state)
        self.assertEqual(self.state["consumed_results"], {})

    def test_preview_is_scientifically_state_neutral(self):
        state, events = assimilate_completed_results(self.state, [self.row], [self.request], self.region, preview=True)
        self.assertEqual(state, self.state)
        self.assertEqual(events, [])
        self.assertEqual(self.region.scores, [])

    def test_different_target_and_preview_request_do_not_assimilate(self):
        other = {**self.row, "smiles_linker_1": "CCN"}
        _, events = assimilate_completed_results(self.state, [other], [self.request], self.region)
        self.assertFalse(events)
        _, events = assimilate_completed_results(self.state, [self.row], [{**self.request, "preview": True}], self.region)
        self.assertFalse(events)

    def test_changed_assimilated_result_requires_explicit_reset(self):
        state, _ = assimilate_completed_results(self.state, [self.row], [self.request], self.region)
        with self.assertRaisesRegex(ValueError, "changed or was removed"):
            assimilate_completed_results(state, [{**self.row, "pxrd_score": 8}], [self.request], self.region)

    def test_unknown_recipe_is_not_matched_by_shape_or_float_equality(self):
        with self.assertRaisesRegex(ValueError, "unknown recommended recipe"):
            assimilate_completed_results(self.state, [{**self.row, "recommended_recipe_id": "other"}], [self.request], self.region)


class ProvenanceTests(unittest.TestCase):
    def test_local_cosmo_profile_change_invalidates_resource_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing = external_resource_identity(root)
            self.assertEqual(missing["cosmo_profiles"]["status"], "missing")
            self.assertEqual(missing["cosmo_index"]["status"], "missing")
            profiles = root / "data/solvent_cosmo"
            profiles.mkdir(parents=True)
            profile = profiles / "VT2005-0001-PROF.txt"
            profile.write_text("synthetic-profile-one")
            before = external_resource_identity(root)
            profile.write_text("synthetic-profile-two")
            after = external_resource_identity(root)
            self.assertNotEqual(digest_json(before), digest_json(after))
            self.assertNotEqual(before["cosmo_profiles"]["catalog_sha256"],
                                after["cosmo_profiles"]["catalog_sha256"])

    def test_same_mtime_and_size_do_not_hide_content_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.bin"
            path.write_bytes(b"abcd")
            timestamp = path.stat().st_mtime_ns
            first = file_digest(path)
            path.write_bytes(b"wxyz")
            os.utime(path, ns=(timestamp, timestamp))
            self.assertNotEqual(first, file_digest(path))

    def test_atomic_metadata_failure_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            atomic_json(path, {"version": 1})
            before = path.read_bytes()
            with patch("scientific_provenance.os.replace", side_effect=OSError("synthetic")):
                with self.assertRaises(OSError):
                    atomic_json(path, {"version": 2})
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])


class WorkbookValidationTests(unittest.TestCase):
    def row(self, identifier="experiment-1", score=7):
        return {"experiment_id": identifier, "smiles_precursor": "[Zn+2]",
                "smiles_linker_1": "CCO", "smiles_modulator": "",
                "solvent_1": "WATER", "solvent_1_volume_ml": 2.0,
                "solvent_1_fraction": 1.0, "solvent_2_fraction": 0.0,
                "solvent_3_fraction": 0.0, "total_solvent_volume_ml": 2.0,
                "temperature_k": 323.0, "reaction_hours": 72.0,
                "equivalents": 0.0, "metal_over_linker_ratio": 1.0,
                "linker_conc": 5.0, "pxrd_score": score}

    def test_fractional_nonfinite_and_out_of_range_scores_are_rejected(self):
        from app.services import data_writer
        for score in (2.9, np.nan, np.inf, -1, 10):
            with self.subTest(score=score), self.assertRaises(data_writer.WriteError):
                data_writer._validate_row(self.row(score=score))

    def test_duplicate_append_leaves_workbook_bytes_unchanged(self):
        from app.services import data_writer, bo_runner
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiments.xlsx"
            pd.DataFrame([self.row()]).to_excel(path, index=False)
            before = path.read_bytes()
            with patch.object(data_writer, "DATA_FILE", str(path)), \
                 patch.object(data_writer, "LOCK_PATH", str(path) + ".lock"), \
                 patch.object(bo_runner, "compute_state_guard", return_value=contextlib.nullcontext()):
                with self.assertRaisesRegex(data_writer.WriteError, "unique"):
                    data_writer.append_row(self.row())
            self.assertEqual(path.read_bytes(), before)

    def test_invalid_mixture_and_absent_modulator_dose_are_rejected(self):
        from app.services import data_writer
        for changed in ({"solvent_1_fraction": 0.7}, {"equivalents": 3.0}):
            with self.subTest(changed=changed), self.assertRaises(data_writer.WriteError):
                data_writer._validate_row({**self.row(), **changed})


class RecommendationContractTests(unittest.TestCase):
    def test_preview_scores_the_exported_recipe_and_repeated_requests_keep_seed(self):
        import main
        import bo_core
        import bo_featurize
        import cosmo_features
        from app.services.bo_runner import _default_args
        names = ["linker_fp_0000", "precursor_fp_0000", "proc_raw:temperature_k"]
        schema = {"schema_version": "synthetic", "feature_names": names,
                  "feature_groups": ["Linker Morgan FP", "Precursor Ligand FP", "Process Variables (raw)"],
                  "discrete_mask": [True, True, False], "process_columns": ["temperature_k"]}
        frame = pd.DataFrame({"experiment_id": [f"synthetic-{i}" for i in range(20)],
                              "smiles_precursor": "[Zn+2]", "smiles_linker_1": "CCO",
                              "smiles_linker_2": None, "smiles_modulator": "",
                              "temperature_k": np.arange(310, 330), "pxrd_score": np.arange(20) % 10,
                              "equivalents": 0.0, "linker_conc": 1.0,
                              "metal_over_linker_ratio": 2.5, "solvent_1_fraction": 1.0})
        X = np.column_stack([np.ones(20), np.ones(20), frame["temperature_k"]])
        seeds = []
        calibration_calls = []

        class Search:
            def __init__(self, **kwargs):
                self.bounds = {"temperature_k": (300, 400), "equivalents": (0, 20),
                               "linker_conc": (1, 10), "phi_1": (0, 1)}
                self.solvent_pairs = [{"solvent_1": "WATER", "solvent_2": ""}]

            def generate_lhs_candidates(self, *, seed, override_bounds):
                seeds.append(seed)
                return pd.DataFrame({"temperature_k": [323.49, 324.51, 326.49, 330.49],
                                     "equivalents": 3.3, "linker_conc": 1.234,
                                     "phi_1": 0.6, "solvent_1": ["WATER"] * 3 + ["METHANOL"],
                                     "solvent_2": ""})

        class Target:
            def __init__(self, *args, **kwargs):
                self.identity_quality_ = {}
                self.warnings_ = []

            def __call__(self, recipes):
                return np.column_stack([np.ones(len(recipes)), np.ones(len(recipes)), recipes["temperature_k"]])

        class Candidate:
            def __init__(self, *args, recipe_featurizer=None, **kwargs):
                self.featurize = recipe_featurizer

            def lazy(self, recipes):
                return self.featurize(recipes)

        class Surrogate:
            calibration_ = {"status": "unavailable", "reason": "synthetic"}

            def fit(self, X, y, *, groups, calibrate):
                calibration_calls.append(calibrate)
                return self

            def predict(self, X):
                return np.where(X[:, 2] > 323.25, 9.0, 0.0), np.ones(len(X))

        def acquisition(name, surrogate, X, y, candidates, *, metadata, predictions, **kwargs):
            metadata.update(requested_method=name, effective_method=name, representation="surrogate",
                            formula_version="synthetic-contract", fallback_reason=None)
            return predictions[0]

        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / "synthetic-input.txt"
            data_path.write_text("synthetic input identity")
            args = _default_args(data=str(data_path), bo_precursor="[Zn+2]", bo_linker="CCO",
                                 bo_acquisition="lfbo", bo_batch_strategy="diverse_greedy", bo_batch_size=2,
                                 bo_preview=True, bo_reaction_hours=7.5, bo_total_volume_ml=3.0,
                                 bo_metal_over_linker=2.5)
            prior_cwd = os.getcwd()
            try:
                os.chdir(directory)
                with patch.object(main, "_featurize_fresh", return_value=(X, frame["pxrd_score"].to_numpy(), None, frame, np.ones(20, dtype=bool), ["temperature_k"])), \
                     patch.object(main, "_load", side_effect=lambda path: {"schema": schema, "df_inventory": pd.DataFrame()} if str(path).endswith("feature_schema.pkl") else None), \
                     patch.object(main, "_resolve_surrogate", return_value=Surrogate()), \
                     patch.object(main, "_log_recommend_phase"), patch.object(main, "_shap_for_batch", return_value=None), \
                     patch.object(bo_core, "SearchSpace", Search), patch.object(bo_core, "CandidateFeaturizer", Candidate), \
                     patch.object(bo_core, "_compute_acquisition", side_effect=acquisition), \
                     patch.object(bo_featurize, "TargetRecipeFeaturizer", Target), \
                     patch.object(cosmo_features, "CosmoMixer", return_value=SimpleNamespace()):
                    first = main._run_recommend(args)
                    second = main._run_recommend(args)
                exported = pd.read_csv(first["csv_path"])
                self.assertEqual(seeds, [42, 42])
                self.assertEqual(calibration_calls, [False, False])
                self.assertIs(first["meta"]["interactive_spread_calibration"], False)
                self.assertEqual(first["meta"]["calibration"]["quantity"], "ensemble_spread")
                np.testing.assert_array_equal(exported["pxrd_predicted"], np.where(exported["temperature_k"] > 323.25, 9.0, 0.0))
                self.assertEqual(exported.loc[exported["temperature_k"] == 323, "pxrd_predicted"].iloc[0], 0.0)
                self.assertTrue((exported["reaction_hours"] == 7.5).all())
                self.assertTrue((exported["total_solvent_volume_ml"] == 3.0).all())
                self.assertTrue((exported["metal_over_linker_ratio"] == 2.5).all())
                self.assertTrue((exported["equivalents"] == 0.0).all())
                self.assertEqual(set(exported["solvent_1"]), {"WATER"})
                self.assertEqual(first["meta"]["feasibility"]["excluded_recipes"], 1)
                self.assertTrue(first["meta"]["feasibility"]["solvent_domain_enforced"])
                history = bo_core.BOCheckpointer().load("recommend_state")
                saved_request = history["recommendations"][0]
                domain = saved_request["settings"]["search_domain"]
                self.assertEqual(domain["solvents"], ["WATER"])
                self.assertEqual(domain["bounds"]["temperature_k"], [300.0, 400.0])
                weights = saved_request["settings"]["score_weight_policy"]
                self.assertEqual(weights, {"enabled": False, "effective_alpha": 0.0,
                    "configured_alpha": .5, "threshold": 7.0, "min_frequency": .001})
                lfbo_policy = saved_request["settings"]["lfbo_policy"]
                self.assertEqual(lfbo_policy, {"gamma": .15, "adaptive_gamma": False,
                    "zero_utility_policy": "equal_priority"})
                self.assertEqual(first["meta"]["score_weight_policy"], weights)
                self.assertEqual(first["meta"]["lfbo_policy"], lfbo_policy)
                identity_settings = {k: v for k, v in saved_request["settings"].items() if k != "candidate_seed"}
                identity, _ = campaign_identity(saved_request["target"], policy=identity_settings)
                self.assertEqual(identity, saved_request["campaign_id"])
                for changed in ({"score_weight_policy": {**weights, "enabled": True, "effective_alpha": .5}},
                                {"lfbo_policy": {**lfbo_policy, "gamma": .33}}):
                    different, _ = campaign_identity(saved_request["target"],
                        policy={**identity_settings, **changed})
                    self.assertNotEqual(different, identity)
                self.assertEqual(first["meta"]["campaign_id"], second["meta"]["campaign_id"])
                self.assertFalse(list(Path("checkpoints/bo").glob("campaign_*.pkl")))
                self.assertNotEqual(first["csv_path"], second["csv_path"])
            finally:
                os.chdir(prior_cwd)


if __name__ == "__main__":
    unittest.main()
