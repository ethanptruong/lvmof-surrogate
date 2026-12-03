"""Synthetic parity for omitting unused spread calibration in published LFBO.

These tests exercise the real RF+MI pipeline and acquisition/batch code. They
establish numerical policy parity on a small fixture, not predictive accuracy
or laboratory success. The reported ensemble spread intentionally changes.
"""
from __future__ import annotations

from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bo_core
from models import make_rf_regressor_pipe
from recipe_contract import physical_recipe_keys


class LFBOInteractiveCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.RandomState(814)
        cls.X = rng.normal(size=(40, 6))
        cls.X[:, 2] = rng.randint(0, 2, len(cls.X))
        cls.X[:, 4] = rng.randint(0, 2, len(cls.X))
        cls.X[::7, 1] = np.nan
        cls.y = rng.permutation(np.tile(np.arange(10, dtype=float), 4))
        cls.groups = np.repeat(np.arange(5), 8)
        cls.candidates = rng.normal(size=(17, 6))
        cls.candidates[:, 2] = rng.randint(0, 2, len(cls.candidates))
        cls.candidates[:, 4] = rng.randint(0, 2, len(cls.candidates))
        cls.candidates[::5, 1] = np.nan
        cls.recipes = pd.DataFrame({
            "solvent_1": ["DMF"] * 17,
            "solvent_2": ["Water"] * 17,
            "phi_1": np.resize([.25, .5, .75], 17),
            "temperature_k": np.arange(17, dtype=float) + 330.,
            "reaction_hours": np.full(17, 72.),
            "equivalents": np.zeros(17),
            "linker_conc": np.linspace(5., 12., 17),
            "metal_over_linker_ratio": np.full(17, 1.),
            "total_solvent_volume_ml": np.full(17, 2.),
        })

        def predictor():
            pipeline = make_rf_regressor_pipe(
                {"n_estimators": 17, "max_depth": 3,
                 "min_samples_split": 5, "min_samples_leaf": 2,
                 "max_features": "sqrt"},
                with_cl=False,
                discrete_mask=np.array([False, False, True, False, True, False]),
                target_mode="raw_score", seed=42,
            )
            result = bo_core.RegressionSurrogate(
                pipeline, model_type="rf", calibration_mode="group",
                calibration_folds=5,
            )
            # Isolate calibration from the separate opt-in regression weighting.
            result.use_tail_weights = False
            return result

        cls.calibrated = predictor()
        cls.uncalibrated = predictor()
        with redirect_stdout(io.StringIO()):
            with mock.patch.object(bo_core, "clone", wraps=bo_core.clone) as cloning:
                cls.calibrated.fit(cls.X, cls.y, groups=cls.groups, calibrate=True)
                cls.calibration_clone_count = cloning.call_count
            with mock.patch.object(bo_core, "clone", wraps=bo_core.clone) as cloning:
                cls.uncalibrated.fit(cls.X, cls.y, groups=cls.groups, calibrate=False)
                cls.skipped_clone_count = cloning.call_count
        cls.calibrated_prediction = cls.calibrated.predict(cls.candidates)
        cls.uncalibrated_prediction = cls.uncalibrated.predict(cls.candidates)

    def test_five_clone_fits_are_removed_without_changing_rf_mi_or_mean(self):
        self.assertEqual(self.calibration_clone_count, 5)
        self.assertEqual(self.skipped_clone_count, 0)
        self.assertEqual(self.calibrated.calibration_["status"], "estimated")
        self.assertEqual(len(self.calibrated.calibration_["folds"]), 5)
        self.assertTrue(all(fold["overlapping_groups"] == 0
                            for fold in self.calibrated.calibration_["folds"]))
        self.assertIsNone(self.uncalibrated.sigma_scale_)
        self.assertEqual(self.uncalibrated.calibration_["reason"], "calibration_disabled")
        self.assertEqual(self.uncalibrated.calibration_["quantity"], "ensemble_spread")
        self.assertIs(self.uncalibrated.calibration_["coverage_guarantee"], False)

        for X in (self.X, self.candidates):
            np.testing.assert_array_equal(
                self.calibrated._transform_features(X),
                self.uncalibrated._transform_features(X),
            )
        for attribute in ("mi_scores_",):
            np.testing.assert_array_equal(
                getattr(self.calibrated.pipeline.steps[0][1].selector_, attribute),
                getattr(self.uncalibrated.pipeline.steps[0][1].selector_, attribute),
            )
        for before, after in zip(self.calibrated._get_regressor().estimators_,
                                 self.uncalibrated._get_regressor().estimators_):
            for attribute in ("feature", "threshold", "value"):
                np.testing.assert_array_equal(getattr(before.tree_, attribute),
                                              getattr(after.tree_, attribute))
        mean_before, spread_before = self.calibrated_prediction
        mean_after, spread_after = self.uncalibrated_prediction
        np.testing.assert_array_equal(mean_before, mean_after)
        self.assertTrue(np.any(spread_after > 0))
        self.assertFalse(np.array_equal(spread_before, spread_after))
        np.testing.assert_array_equal(
            spread_before, spread_after * self.calibrated.sigma_scale_,
        )

    def test_published_lfbo_priorities_and_distinct_diverse_batch_are_identical(self):
        for y, expected_status in ((self.y, "fitted"),
                                   (np.full_like(self.y, 9.), "degenerate")):
            with self.subTest(status=expected_status):
                results = []
                for predictor, predictions in (
                    (self.calibrated, self.calibrated_prediction),
                    (self.uncalibrated, self.uncalibrated_prediction),
                ):
                    metadata = {}
                    with redirect_stdout(io.StringIO()):
                        priorities = bo_core._compute_acquisition(
                            "lfbo", predictor, self.X, y, self.candidates,
                            predictions=predictions, gamma=.15, random_state=42,
                            lfbo_adaptive_gamma=False, representation="surrogate",
                            metadata=metadata,
                        )
                    batch, combined = bo_core.BatchSelector.diverse_greedy(
                        predictor, self.X, y, self.candidates, self.recipes,
                        "lfbo", 3, diversity_lambda=.3, acq_vals=priorities,
                        random_state=42,
                    )
                    self.assertEqual(metadata["status"], expected_status)
                    self.assertEqual(metadata["effective_method"], "lfbo")
                    self.assertEqual(metadata["zero_utility_policy"], "equal_priority")
                    self.assertIsNone(metadata["fallback_reason"])
                    self.assertEqual(len(set(physical_recipe_keys(
                        self.recipes.iloc[batch]))), 3)
                    results.append((priorities, batch, combined, metadata))
                np.testing.assert_array_equal(results[0][0], results[1][0])
                self.assertEqual(results[0][1], results[1][1])
                np.testing.assert_array_equal(results[0][2], results[1][2])
                self.assertEqual(results[0][3], results[1][3])
                if expected_status == "fitted":
                    self.assertGreater(float(np.ptp(results[0][0])), 0.)
                else:
                    np.testing.assert_array_equal(results[0][0], np.zeros(17))

    def test_lfbo_fantasy_batches_use_unchanged_means_and_skip_fantasy_calibration(self):
        keys = physical_recipe_keys(self.recipes)
        for strategy in ("constant_liar", "kriging_believer"):
            with self.subTest(strategy=strategy):
                selections = []
                traces = []
                for predictor in (self.calibrated, self.uncalibrated):
                    trace = []
                    with redirect_stdout(io.StringIO()), mock.patch.object(
                        bo_core.RegressionSurrogate, "_calibrate_sigma",
                        side_effect=AssertionError("Fantasy fitting must skip calibration"),
                    ):
                        selections.append(getattr(bo_core.BatchSelector, strategy)(
                            predictor, self.X, self.y, self.candidates, None,
                            "lfbo", 3, gamma=.15, random_state=42,
                            lfbo_adaptive_gamma=False, representation="surrogate",
                            recipe_keys=keys, batch_metadata=trace,
                        ))
                    traces.append(trace)
                self.assertEqual(selections[0], selections[1])
                self.assertEqual(traces[0], traces[1])
                self.assertTrue(all(step["fantasy_calibration_disabled"]
                                    for step in traces[0]))
                self.assertEqual(len(set(keys[selections[0]])), 3)
        # Fantasy fits leave the original displayed models and spreads intact.
        for predictor, expected in (
            (self.calibrated, self.calibrated_prediction),
            (self.uncalibrated, self.uncalibrated_prediction),
        ):
            actual = predictor.predict(self.candidates)
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])

    def test_ei_depends_on_spread_and_is_outside_the_skip_policy(self):
        priorities = [bo_core._compute_acquisition(
            "ei", predictor, self.X, self.y, self.candidates,
            predictions=prediction,
        ) for predictor, prediction in (
            (self.calibrated, self.calibrated_prediction),
            (self.uncalibrated, self.uncalibrated_prediction),
        )]
        self.assertFalse(np.array_equal(priorities[0], priorities[1]))


if __name__ == "__main__":
    unittest.main()
