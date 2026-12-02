"""Held-out spread validation checks on synthetic outcomes only."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import publication_validation as validation


class FrozenSurrogate:
    model_type = "rf"

    def __init__(self, mean, spread, scale=2., reason=None):
        self.mean, self.spread = np.asarray(mean, float), np.asarray(spread, float)
        self.sigma_scale_ = scale
        self.calibration_ = {"status": "estimated" if scale is not None else "unavailable",
                             "scale": scale, "reason": reason,
                             "diagnostics_role": "calibration_fit_not_independent_validation"}
        self.fit = Mock(side_effect=AssertionError("Outer-test data must never fit the model"))

    def predict(self, X):
        return self.mean.copy(), self.spread.copy() * (self.sigma_scale_ if self.sigma_scale_ is not None else 1.)


class HeldOutSpreadTests(unittest.TestCase):
    def test_zero_width_errors_remain_in_raw_and_scaled_denominators(self):
        y = np.r_[np.ones(95), np.zeros(5)]
        surrogate = FrozenSurrogate(np.zeros(100), np.r_[np.zeros(95), np.ones(5)], scale=5.)
        report, predictions = validation._outer_spread_diagnostics(surrogate, np.zeros((100, 1)), y)
        for name, width in (("raw_spread", .1), ("scaled_spread", .5)):
            row = report[name]
            self.assertEqual(row["rows"], 100)
            self.assertEqual(row["zero_spread_rows"], 95)
            self.assertEqual(row["zero_spread_errors"], 95)
            self.assertEqual(row["metrics"]["coverage_1_spread"], .05)
            self.assertEqual(row["metrics"]["coverage_2_spread"], .05)
            self.assertEqual(row["metrics"]["bias"], .95)
            self.assertAlmostEqual(row["metrics"]["mean_width_1_spread"], width)
        np.testing.assert_array_equal(predictions["scaled_ensemble_spread"], surrogate.spread * 5.)
        self.assertEqual(surrogate.sigma_scale_, 5.)
        self.assertFalse(report["coverage_guarantee"])
        self.assertEqual(report["diagnostics_role"], "untouched_outer_test_validation")

    def test_changing_test_outcomes_changes_only_diagnostics_not_scale_or_predictions(self):
        surrogate = FrozenSurrogate([1., 2., 3.], [.3, .4, .5], scale=1.7)
        before = copy.deepcopy(surrogate.calibration_)
        first, a = validation._outer_spread_diagnostics(surrogate, np.zeros((3, 1)), [0., 0., 0.])
        second, b = validation._outer_spread_diagnostics(surrogate, np.zeros((3, 1)), [9., 9., 9.])
        for key in a: np.testing.assert_array_equal(a[key], b[key])
        self.assertEqual(surrogate.calibration_, before)
        self.assertEqual(surrogate.sigma_scale_, 1.7)
        surrogate.fit.assert_not_called()
        self.assertNotEqual(first["scaled_spread"]["metrics"]["bias"], second["scaled_spread"]["metrics"]["bias"])

    def test_unavailable_calibration_never_relabels_raw_spread_as_scaled(self):
        surrogate = FrozenSurrogate([1., 2.], [.3, .4], scale=None, reason="calibration_fold_failure")
        report, predictions = validation._outer_spread_diagnostics(surrogate, np.zeros((2, 1)), [1., 3.])
        self.assertEqual(report["raw_spread"]["status"], "evaluated")
        self.assertEqual(report["scaled_spread"]["status"], "unavailable")
        self.assertEqual(report["scaled_spread"]["calibration_reason"], "calibration_fold_failure")
        self.assertEqual(report["scaled_spread"]["metrics"], {})
        self.assertNotIn("scaled_ensemble_spread", predictions)

    def test_invalid_prediction_rows_are_not_dropped_and_failure_restores_scale(self):
        surrogate = FrozenSurrogate([1., np.nan], [1., 1.])
        report, _ = validation._outer_spread_diagnostics(surrogate, np.zeros((2, 1)), [1., 2.])
        self.assertEqual(report["raw_spread"]["status"], "unavailable")
        self.assertEqual(report["raw_spread"]["rows"], 2)
        self.assertEqual(report["raw_spread"]["invalid_rows"], 1)
        self.assertEqual(report["raw_spread"]["metrics"], {})
        surrogate.predict = Mock(side_effect=RuntimeError("synthetic prediction failure"))
        report, predictions = validation._outer_spread_diagnostics(surrogate, np.zeros((2, 1)), [1., 2.])
        self.assertEqual(report["raw_spread"]["reason"], "outer_test_prediction_failed")
        self.assertEqual(report["scaled_spread"]["reason"], "outer_test_prediction_failed")
        self.assertEqual(predictions, {})
        self.assertEqual(surrogate.sigma_scale_, 2.)

    def test_partial_fold_summary_retains_missing_fold_and_row_counts(self):
        good, _ = validation._outer_spread_diagnostics(FrozenSurrogate([0., 0.], [1., 1.]),
            np.zeros((2, 1)), [1., 2.])
        missing, _ = validation._outer_spread_diagnostics(FrozenSurrogate([0.] * 4, [1.] * 4,
            scale=None, reason="insufficient_calibration_rows"), np.zeros((4, 1)), [1.] * 4)
        summary = validation._aggregate_spread_diagnostics([good, missing])
        self.assertEqual(summary["raw_spread"]["status"], "complete")
        scaled = summary["scaled_spread"]
        self.assertEqual(summary["status"], "incomplete")
        self.assertEqual(scaled["status"], "incomplete")
        self.assertEqual(scaled["evaluated_folds"], 1)
        self.assertEqual(scaled["total_folds"], 2)
        self.assertEqual(scaled["evaluated_rows"], 2)
        self.assertEqual(scaled["total_rows"], 6)
        self.assertEqual(scaled["metrics"]["coverage_1_spread"]["estimable_folds"], 1)
        self.assertEqual(scaled["metrics"]["coverage_1_spread"]["total_folds"], 2)
        self.assertEqual(scaled["unavailable_reasons"], {"insufficient_calibration_rows": 1})
        self.assertEqual(summary["aggregation"], "unweighted_outer_fold_mean_and_sample_sd")

    def fixture(self):
        rng = np.random.default_rng(122)
        groups = np.repeat(np.arange(18), 3)
        y = np.tile([0., 4., 8.], 18)
        X = np.column_stack([np.arange(54), rng.normal(size=(54, 3))])
        schema = {"feature_names": ["proc_raw:id", "proc_raw:a", "proc_raw:b", "proc_raw:c"],
                  "discrete_mask": np.zeros(4, dtype=bool)}
        return X, y, groups, schema

    def test_real_nested_regression_keeps_all_scale_fits_inside_outer_training(self):
        X, y, groups, schema = self.fixture()
        grid = ({"n_estimators": 8, "max_depth": 3, "min_samples_leaf": 2,
                 "min_samples_split": 4, "max_features": "sqrt"},)
        real_fit = validation._fit_outer_regression
        real_diagnostics = validation._outer_spread_diagnostics
        fits, held_out = [], []
        from models import ScientificFeatureTransformer
        original_transform_fit = ScientificFeatureTransformer.fit
        def fit_outer(pipeline, train, target, train_groups, *args):
            allowed = set(train[:, 0].astype(int))
            local_fits = []
            def fit_transform(transformer, rows, labels):
                row_ids = set(np.asarray(rows)[:, 0].astype(int))
                self.assertTrue(row_ids <= allowed)
                local_fits.append(row_ids)
                return original_transform_fit(transformer, rows, labels)
            with patch.object(ScientificFeatureTransformer, "fit", new=fit_transform):
                surrogate = real_fit(pipeline, train, target, train_groups, *args)
            self.assertGreaterEqual(len(local_fits), 2)
            self.assertTrue(all(fold["overlapping_groups"] == 0 for fold in surrogate.calibration_.get("folds", [])))
            fits.append(allowed)
            return surrogate
        def diagnose(surrogate, test, target):
            withheld = set(test[:, 0].astype(int))
            self.assertFalse(fits[-1] & withheld)
            self.assertEqual(fits[-1] | withheld, set(range(len(X))))
            held_out.append(withheld)
            return real_diagnostics(surrogate, test, target)
        with tempfile.TemporaryDirectory() as directory, patch("config.PUBLICATION_RF_SETTINGS", grid), \
             patch.object(validation, "_fit_outer_regression", side_effect=fit_outer), \
             patch.object(validation, "_outer_spread_diagnostics", side_effect=diagnose):
            result = validation.run_nested_validation(X, y, groups, schema, directory,
                families=("rf",), representations=("mi",), include_process_baseline=False,
                task="raw_score", outer_splits=3, inner_splits=2, select_serving_parameters=False)
            self.assertEqual(result["serving_parameters"], {})
            self.assertEqual(len(fits), 3)
            self.assertEqual(set.union(*held_out), set(range(len(X))))
            summary = result["uncertainty_metrics"]["rf_mi"]
            self.assertEqual(summary["raw_spread"]["evaluated_folds"], 3)
            self.assertEqual(summary["raw_spread"]["total_rows"], len(X))
            self.assertEqual(summary["validation_population"], "withheld_canonical_precursor_linker_groups")
            files = sorted(Path(directory).glob("private_rf_mi_raw_score_fold_*_predictions.json"))
            self.assertEqual(len(files), 3)
            for file in files:
                values = json.loads(file.read_text())
                self.assertEqual(len(values["raw_ensemble_spread"]), len(values["row_indices"]))

    def test_real_xgb_spread_uses_bootstrap_models_and_selected_representation(self):
        X, y, groups, schema = self.fixture()
        grid = ({"n_estimators": 4, "max_depth": 2, "learning_rate": .05,
                 "subsample": .8, "colsample_bytree": .8, "min_child_weight": 1},)
        with tempfile.TemporaryDirectory() as directory, patch("config.PUBLICATION_XGB_SETTINGS", grid), \
             patch.dict(validation.SPREAD_VALIDATION, {"xgb_bootstrap_models": 3, "calibration_max_folds": 2}):
            pipeline = validation._make_pipeline("xgb", "mi", "raw_score", 0, schema, 19, directory)
            surrogate = validation._fit_outer_regression(pipeline, X[:36], y[:36], groups[:36], "xgb", 0, 19)
            self.assertEqual(len(surrogate.bootstrap_ensemble.models), 3)
            self.assertTrue(all(model.get_params()["n_jobs"] == 1 for model in surrogate.bootstrap_ensemble.models))
            report, predictions = validation._outer_spread_diagnostics(surrogate, X[36:], y[36:])
            self.assertEqual(report["raw_spread"]["status"], "evaluated")
            self.assertEqual(report["prediction_source"], "bootstrap_regressor_mean_conditional_on_fitted_representation")
            self.assertEqual(predictions["ensemble_mean"].shape, (18,))


if __name__ == "__main__":
    unittest.main()
