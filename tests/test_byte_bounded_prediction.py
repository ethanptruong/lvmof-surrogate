"""Raw-byte batching parity against the previous 256-row inference policy.

Wide inputs use zero-stride synthetic rows. Real small forests exercise the
prediction, LFBO classifier design, priorities and selected order without a
large chemistry fit or a full raw candidate allocation.
"""
import math
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from test_lazy_candidate_features import namespace


WIDTH = 152866


def compact_values(values):
    values = np.asarray(values)
    return np.column_stack([values, values ** 2, np.sin(values * 2.1),
        np.cos(values * .7), (values > .2).astype(float),
        np.where(values < -.5, np.nan, values * .3), np.floor(values * 3.)])


def wide_fixture(count=641):
    ns = namespace()
    rng = np.random.RandomState(103)
    train_values = rng.normal(size=109)
    targets = np.resize(np.arange(10, dtype=float), len(train_values))
    observed = np.broadcast_to(train_values[:, None], (len(train_values), WIDTH))
    recipes = pd.DataFrame({"value": rng.normal(size=count), "solvent_1": "DMF",
        "solvent_2": "DCM", "phi_1": .5,
        "temperature_k": 300 + np.arange(count) % 80,
        "linker_conc": 1 + np.arange(count) / 1000})
    names = [f"feature_{i}" for i in range(WIDTH)]
    seen = []

    class Builder:
        feature_names = names

        def __call__(self, block):
            seen.append(len(block))
            return np.broadcast_to(block["value"].to_numpy()[:, None], (len(block), WIDTH))

    pipe = Pipeline([("impute", SimpleImputer()), ("scale", StandardScaler()),
        ("rf", RandomForestRegressor(n_estimators=13, max_depth=6, random_state=41,
                                      n_jobs=1))]).fit(compact_values(train_values), targets)
    surrogate = ns["RegressionSurrogate"](pipe, calibration_mode="disabled")
    surrogate.sigma_scale_ = 1.73
    surrogate._transform_features = lambda rows: pipe[:-1].transform(compact_values(np.asarray(rows)[:, 0]))
    featurizer = ns["CandidateFeaturizer"](np.zeros(WIDTH), names, observed, [],
                                           recipe_featurizer=Builder())
    return ns, surrogate, observed, targets, recipes, featurizer.lazy(recipes), seen


class RawBytePolicyTests(unittest.TestCase):
    def test_width_and_float64_conversion_bound_without_implicit_materialization(self):
        policy = namespace()["_raw_feature_batch_rows"]

        class DeclaredRows:
            def __init__(self, rows, width, dtype):
                self.shape = rows, width
                self.dtype = np.dtype(dtype)

            def __len__(self):
                return self.shape[0]

            def __array__(self, *args, **kwargs):
                raise AssertionError("Raw input was materialized to choose its block size")

        cases = [(641, WIDTH, np.float64, 54), (641, WIDTH, np.float32, 54),
                 (641, 7, np.float64, 256), (31, WIDTH, np.float64, 256),
                 (0, WIDTH, np.float64, 256), (641, 32768, np.float64, 256),
                 (641, 32769, np.float64, 255)]
        for rows, width, dtype, expected in cases:
            with self.subTest(rows=rows, width=width, dtype=dtype):
                actual = policy(DeclaredRows(rows, width, dtype))
                self.assertEqual(actual, expected)
                self.assertLessEqual(min(rows, actual) * width * 8, 64 * 1024 * 1024)
        with self.assertRaisesRegex(MemoryError, "complete raw feature row"):
            policy(DeclaredRows(1, 64 * 1024 * 1024 // 8 + 1, np.float64))

    def test_empty_predictions_and_invalid_feature_errors_match_legacy_policy(self):
        ns = namespace()
        train = np.arange(60, dtype=float).reshape(15, 4)
        pipe = Pipeline([("scale", StandardScaler()),
            ("rf", RandomForestRegressor(n_estimators=3, random_state=9))]).fit(train, train[:, 0])
        surrogate = ns["RegressionSurrogate"](pipe, calibration_mode="disabled")
        original = surrogate._transform_features
        surrogate._transform_features = Mock(wraps=original)
        expected = surrogate.predict(np.empty((0, 4)))
        self.assertEqual(tuple(item.shape for item in expected), ((0,), (0,)))
        surrogate._transform_features.assert_not_called()
        for values in (np.empty((2, 0)), np.zeros(7), np.zeros((2, 2, 2)),
                       np.full((2, 4), "invalid"), np.zeros((2, 3))):
            for operation in (surrogate.predict,
                              lambda data: ns["_transform_candidate_matrix"](surrogate, data)):
                failures = []
                for legacy in (True, False):
                    with patch.dict(ns, {"_raw_feature_batch_rows": lambda data: 256}) if legacy else patch.dict(ns, {}):
                        try:
                            operation(values)
                        except Exception as error:
                            failures.append((type(error), str(error)))
                        else:
                            self.fail("Invalid feature input was accepted")
                self.assertEqual(failures[0], failures[1])
        transform = Mock(side_effect=ValueError("empty transform rejected by fitted pipeline"))
        with self.assertRaisesRegex(ValueError, "empty transform rejected"):
            ns["_transform_candidate_matrix"](types.SimpleNamespace(_transform_features=transform),
                                                np.empty((0, WIDTH)))
        transform.assert_called_once()
        self.assertEqual(transform.call_args.args[0].shape, (0, WIDTH))


class WideInferenceParityTests(unittest.TestCase):
    def test_rf_means_spreads_lfbo_design_priorities_and_selected_order_are_exact(self):
        ns, surrogate, observed, targets, recipes, candidates, seen = wide_fixture()
        before = recipes.copy(deep=True)
        baseline = ns["LFBOAcquisition"](gamma=.15, random_state=42)
        revised = ns["LFBOAcquisition"](gamma=.15, random_state=42)
        with patch.dict(ns, {"_raw_feature_batch_rows": lambda data: 256}), \
             patch.object(baseline.clf, "fit", wraps=baseline.clf.fit) as old_fit:
            expected_mu, expected_sigma = surrogate.predict(candidates)
            expected_priorities = baseline.score(observed, targets, candidates, surrogate=surrogate)
            expected_batch, expected_combined = ns["BatchSelector"].diverse_greedy(
                surrogate, observed, targets, candidates, recipes, "lfbo", 3,
                acq_vals=expected_priorities, diversity_lambda=.3, random_state=42)
        self.assertEqual(max(seen), 256)
        old_design, old_labels = [np.array(value, copy=True) for value in old_fit.call_args.args]
        old_weights = np.array(old_fit.call_args.kwargs["sample_weight"], copy=True)
        seen.clear()
        with patch.object(revised.clf, "fit", wraps=revised.clf.fit) as new_fit, \
             patch.object(revised.clf, "predict_proba", wraps=revised.clf.predict_proba) as classifier_predict:
            actual_mu, actual_sigma = surrogate.predict(candidates)
            actual_priorities = revised.score(observed, targets, candidates, surrogate=surrogate)
            actual_batch, actual_combined = ns["BatchSelector"].diverse_greedy(
                surrogate, observed, targets, candidates, recipes, "lfbo", 3,
                acq_vals=actual_priorities, diversity_lambda=.3, random_state=42)
        for actual, expected in ((actual_mu, expected_mu), (actual_sigma, expected_sigma),
                                 (actual_priorities, expected_priorities), (actual_combined, expected_combined)):
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual_batch, expected_batch)
        self.assertEqual(revised.metadata_, baseline.metadata_)
        self.assertEqual(revised.metadata_["status"], "fitted")
        np.testing.assert_array_equal(new_fit.call_args.args[0], old_design)
        np.testing.assert_array_equal(new_fit.call_args.args[1], old_labels)
        np.testing.assert_array_equal(new_fit.call_args.kwargs["sample_weight"], old_weights)
        for left, right in zip(baseline.clf.estimators_, revised.clf.estimators_):
            for field in ("feature", "threshold", "value", "weighted_n_node_samples"):
                np.testing.assert_array_equal(getattr(left.tree_, field), getattr(right.tree_, field))
        self.assertEqual(max(seen), 54)
        self.assertTrue(all(rows * WIDTH * 8 <= 64 * 1024 * 1024 for rows in seen))
        self.assertEqual(len(seen), 2 * math.ceil(len(candidates) / 54))
        self.assertEqual(sum(seen), 2 * len(candidates))
        self.assertEqual([len(call.args[0]) for call in classifier_predict.call_args_list], [256, 256, 129])
        pd.testing.assert_frame_equal(recipes, before)

    def test_wide_float32_bootstrap_output_preserves_dtype_and_calibration(self):
        ns, _, _, _, _, candidates, seen = wide_fixture(count=301)
        surrogate = ns["RegressionSurrogate"](None, model_type="xgb")
        surrogate._get_regressor = lambda: object()
        surrogate._transform_features = lambda rows: np.asarray(rows)[:, :3].astype(np.float32)
        surrogate.bootstrap_ensemble = types.SimpleNamespace(
            predict=lambda rows: (rows.mean(axis=1), rows.std(axis=1)))
        surrogate.sigma_scale_ = 1.73
        with patch.dict(ns, {"_raw_feature_batch_rows": lambda data: 256}):
            expected = surrogate.predict(candidates)
        seen.clear()
        actual = surrogate.predict(candidates)
        for left, right in zip(actual, expected):
            self.assertEqual(left.dtype, np.dtype(np.float32))
            self.assertEqual(left.dtype, right.dtype)
            np.testing.assert_array_equal(left, right)
        self.assertEqual(max(seen), 54)

    def test_frozen_cl_encoder_preserves_rows_with_float32_tolerance(self):
        import torch
        from models import TripletTrainer, _TripletEncoder

        ns = namespace()
        values = np.random.RandomState(71).normal(size=641)
        compact = np.nan_to_num(compact_values(values))
        wide = np.broadcast_to(values[:, None], (len(values), WIDTH))
        encoder = TripletTrainer(concat_original=False, device="cpu")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(37)
            encoder.encoder_ = _TripletEncoder(compact.shape[1], 17, 5)
        encoder.encoder_.eval()
        encoder.n_features_in_ = compact.shape[1]
        encoder.scaler_ = StandardScaler().fit(compact)
        state = {name: tensor.clone() for name, tensor in encoder.encoder_.state_dict().items()}
        surrogate = types.SimpleNamespace(_transform_features=lambda rows:
            encoder.transform(np.nan_to_num(compact_values(np.asarray(rows)[:, 0]))))
        with patch.dict(ns, {"_raw_feature_batch_rows": lambda data: 256}):
            expected = ns["_transform_candidate_matrix"](surrogate, wide)
        actual = ns["_transform_candidate_matrix"](surrogate, wide)
        # Different GEMM batch shapes need not be bitwise identical in a
        # float32 neural encoder. This is a numerical, not accuracy, check.
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=3e-7)
        self.assertEqual(actual.dtype, expected.dtype)
        for name, tensor in encoder.encoder_.state_dict().items():
            self.assertTrue(torch.equal(tensor, state[name]))


if __name__ == "__main__":
    unittest.main()
