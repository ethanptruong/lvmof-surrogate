"""Serving parity for bounded raw candidate rows, with synthetic fixtures.

No scientific labels or model artifacts are read. Real small forests verify
exact prediction and acquisition parity. The full-width stress fixture is a
logical raw matrix with cheap deterministic row features, not a chemical run.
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

from test_bounded_candidate_memory import COMMON_DEFINITIONS, BOUNDED_DEFINITIONS, base_namespace
from test_recommend_memory import load_definitions


def namespace():
    values = base_namespace()
    values.update(_MATRIX_RAM_LIMIT_BYTES=64*1024*1024,
                  XGBRegressor=type("UnusedXGBRegressor", (), {}))
    return load_definitions("bo_core.py", COMMON_DEFINITIONS | BOUNDED_DEFINITIONS |
                            {"CandidateFeatureRows", "RegressionSurrogate", "_compute_tail_weights"}, values)


def fixture(rows=777):
    ns = namespace()
    rng = np.random.RandomState(908)
    observed = rng.normal(size=(81, 7))
    targets = np.resize(np.arange(10, dtype=float), len(observed))
    raw = rng.normal(size=(rows, 7))
    raw[::17, 5] = np.nan
    names = [f"feature_{i}" for i in range(raw.shape[1])]
    recipes = pd.DataFrame(raw, columns=names)
    recipes["solvent_1"], recipes["solvent_2"], recipes["phi_1"] = "DMF", "DCM", .5
    recipes["temperature_k"] = 300 + np.arange(rows) % 80
    recipes["linker_conc"] = 1 + np.arange(rows)/1000
    seen = []

    class Builder:
        feature_names = names

        def __call__(self, block):
            seen.append(len(block))
            return block[names].to_numpy()

    featurizer = ns["CandidateFeaturizer"](np.zeros(7), names, observed, [],
                                           recipe_featurizer=Builder())
    pipeline = Pipeline([("impute", SimpleImputer()), ("scale", StandardScaler()),
                         ("rf", RandomForestRegressor(n_estimators=19, max_depth=5,
                                                       random_state=42, n_jobs=1))]).fit(observed, targets)
    surrogate = ns["RegressionSurrogate"](pipeline, calibration_mode="disabled")
    surrogate.sigma_scale_ = 1.73
    return ns, observed, targets, recipes, featurizer, surrogate, seen


class LazyCandidateTests(unittest.TestCase):
    def test_exact_values_missingness_indices_and_frozen_recipe_frame(self):
        ns, observed, targets, recipes, featurizer, surrogate, seen = fixture()
        expected = featurizer.featurize(recipes)
        lazy = featurizer.lazy(recipes)
        self.assertEqual(lazy.shape, expected.shape)
        self.assertEqual(lazy.dtype, expected.dtype)
        recipes.loc[:, "feature_0"] = -9999
        for selection in [slice(0, 256), slice(256, 512), slice(512, 768), slice(768, 777), [776, 7, 500, 7], -1]:
            np.testing.assert_array_equal(lazy[selection], expected[selection])
        np.testing.assert_array_equal(lazy[[776, 1], [0, 2]], expected[[776, 1]][:, [0, 2]])
        self.assertEqual(lazy[:0].shape, (0, 7))
        self.assertEqual(lazy[[]].shape, (0, 7))
        with self.assertRaisesRegex(TypeError, "full materialization"):
            np.asarray(lazy)
        with self.assertRaisesRegex(ValueError, "limited to 256"):
            lazy[:257]

    def test_real_forest_means_scaled_spreads_and_row_order_match_eager(self):
        ns, observed, targets, recipes, featurizer, surrogate, seen = fixture()
        eager = featurizer.featurize(recipes)
        expected = surrogate.predict(eager)
        seen.clear()
        actual = surrogate.predict(featurizer.lazy(recipes))
        self.assertEqual(seen, [256, 256, 256, 9])
        for got, reference in zip(actual, expected):
            np.testing.assert_array_equal(got, reference)
            self.assertEqual(got.dtype, reference.dtype)

    def test_nondegenerate_lfbo_priorities_tree_fits_and_final_batch_match(self):
        ns, observed, targets, recipes, featurizer, surrogate, seen = fixture()
        eager = featurizer.featurize(recipes)
        lazy = featurizer.lazy(recipes)
        old = ns["LFBOAcquisition"](gamma=.15, random_state=42)
        new = ns["LFBOAcquisition"](gamma=.15, random_state=42)
        expected = old.score(observed, targets, eager, surrogate=surrogate)
        seen.clear()
        actual = new.score(observed, targets, lazy, surrogate=surrogate)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(seen, [256, 256, 256, 9])
        self.assertEqual(new.metadata_, old.metadata_)
        self.assertEqual(new.metadata_["status"], "fitted")
        for left, right in zip(old.clf.estimators_, new.clf.estimators_):
            for attribute in ("feature", "threshold", "value", "weighted_n_node_samples"):
                np.testing.assert_array_equal(getattr(left.tree_, attribute), getattr(right.tree_, attribute))
        reference_batch, reference_scores = ns["BatchSelector"].diverse_greedy(
            surrogate, observed, targets, eager, recipes, "lfbo", 3,
            acq_vals=expected, diversity_lambda=.3, random_state=42)
        batch, scores = ns["BatchSelector"].diverse_greedy(
            surrogate, observed, targets, lazy, recipes, "lfbo", 3,
            acq_vals=actual, diversity_lambda=.3, random_state=42)
        self.assertEqual(batch, reference_batch)
        np.testing.assert_array_equal(scores, reference_scores)

    def test_equal_utility_and_diversity_ties_need_no_candidate_features(self):
        ns, observed, targets, recipes, featurizer, surrogate, seen = fixture()
        eager = featurizer.featurize(recipes)
        lazy = featurizer.lazy(recipes)
        targets = np.full(len(targets), 8.)
        acquisition = ns["LFBOAcquisition"](gamma=.15, random_state=42)
        seen.clear()
        values = acquisition.score(observed, targets, lazy)
        self.assertEqual(acquisition.metadata_["degeneracy_reason"], "no_positive_utility")
        np.testing.assert_array_equal(values, np.zeros(len(lazy)))
        chosen, scores = ns["BatchSelector"].diverse_greedy(None, observed, targets, lazy,
            recipes, "lfbo", 3, acq_vals=values, diversity_lambda=.3, random_state=42)
        reference, reference_scores = ns["BatchSelector"].diverse_greedy(None, observed, targets, eager,
            recipes, "lfbo", 3, acq_vals=values, diversity_lambda=.3, random_state=42)
        self.assertEqual(chosen, reference)
        self.assertEqual(chosen[0], np.random.RandomState(42).choice(len(lazy)))
        np.testing.assert_array_equal(scores, reference_scores)
        self.assertEqual(seen, [])

    def test_thompson_tree_priority_parity(self):
        ns, observed, targets, recipes, featurizer, surrogate, seen = fixture()
        eager = featurizer.featurize(recipes)
        expected = ns["ThompsonSamplingAcquisition"](random_state=71).score(surrogate, eager)
        seen.clear()
        actual = ns["ThompsonSamplingAcquisition"](random_state=71).score(surrogate, featurizer.lazy(recipes))
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(seen, [256, 256, 256, 9])

    def test_fantasy_batches_preserve_selection_and_original_model(self):
        ns, observed, targets, recipes, featurizer, surrogate, seen = fixture(rows=333)
        eager = featurizer.featurize(recipes)
        lazy = featurizer.lazy(recipes)
        original = surrogate.predict(eager)
        for method in ("constant_liar", "kriging_believer"):
            with self.subTest(method=method):
                left, right = [], []
                kwargs = dict(random_state=42, recipe_keys=np.arange(len(recipes)))
                selector = getattr(ns["BatchSelector"], method)
                expected = selector(surrogate, observed, targets, eager, None, "ei", 3,
                                    batch_metadata=left, **kwargs)
                actual = selector(surrogate, observed, targets, lazy, None, "ei", 3,
                                  batch_metadata=right, **kwargs)
                self.assertEqual(actual, expected)
                self.assertEqual(left, right)
                for got, reference in zip(surrogate.predict(eager), original):
                    np.testing.assert_array_equal(got, reference)
                self.assertEqual(surrogate.sigma_scale_, 1.73)

    def test_shap_builds_only_selected_raw_rows_in_order(self):
        ns, observed, targets, recipes, featurizer, surrogate, seen = fixture()
        chosen = [776, 7, 500]
        eager_selected = featurizer.featurize(recipes)[chosen]
        names = featurizer.X_names
        shap_module = types.SimpleNamespace(TreeExplainer=lambda _: types.SimpleNamespace(shap_values=lambda rows: rows*.5))
        xgb_module = types.SimpleNamespace(XGBRegressor=type("UnusedXGBRegressor", (), {}))
        scope = load_definitions("main.py", {"_shap_for_batch"}, {
            "np": np, "_trace_feature_names_through_pipeline": lambda *args: names,
            "_patch_xgb_base_score_for_shap": lambda _: None})
        transform = Mock(wraps=surrogate._transform_features)
        surrogate._transform_features = transform
        seen.clear()
        with patch.dict("sys.modules", {"shap": shap_module, "xgboost": xgb_module}):
            result = scope["_shap_for_batch"](surrogate, featurizer.lazy(recipes), chosen, names, recipes)
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 3)
        self.assertEqual(seen, [3])
        np.testing.assert_array_equal(transform.call_args.args[0], eager_selected)

    def test_full_width_32500_row_prediction_and_lfbo_stress_without_raw_pool(self):
        ns = namespace()
        count, width = 32500, 152866
        recipes = pd.DataFrame({"value": np.arange(count, dtype=float)/10000})
        names = [f"feature_{i}" for i in range(width)]
        seen = []

        class Builder:
            feature_names = names

            def __call__(self, block):
                seen.append(len(block))
                # Logical full-width view with only O(block rows) backing storage.
                # This isolates slicing/allocation behavior from chemical cost.
                return np.broadcast_to(block["value"].to_numpy()[:, None], (len(block), width))

        train_values = np.linspace(0, 3.25, 81)
        observed = np.broadcast_to(train_values[:, None], (81, width))
        compact_train = observed[:, :3].copy()
        compact_candidates = np.repeat(recipes["value"].to_numpy()[:, None], 3, axis=1)
        targets = np.resize(np.arange(10, dtype=float), 81)
        pipeline = Pipeline([("rf", RandomForestRegressor(n_estimators=7, max_depth=5,
                                                           random_state=42, n_jobs=1))]).fit(compact_train, targets)
        surrogate = ns["RegressionSurrogate"](pipeline, calibration_mode="disabled")
        surrogate._transform_features = lambda rows: np.asarray(rows)[:, :3]
        featurizer = ns["CandidateFeaturizer"](np.zeros(width), names, observed, [], recipe_featurizer=Builder())
        lazy = featurizer.lazy(recipes)
        self.assertEqual(lazy.shape, (count, width))
        self.assertEqual(count*width*lazy.dtype.itemsize, 39745160000)
        original_allocator = ns["_bounded_empty"]
        allocations = []

        def tracked_allocator(shape, dtype=float):
            allocations.append(tuple(shape))
            self.assertLessEqual(shape[1], 3)
            return original_allocator(shape, dtype)

        ns["_bounded_empty"] = tracked_allocator
        actual_mu, actual_sigma = surrogate.predict(lazy)
        expected_mu, expected_sigma = surrogate.predict(compact_candidates)
        np.testing.assert_array_equal(actual_mu, expected_mu)
        np.testing.assert_array_equal(actual_sigma, expected_sigma)
        acquisition = ns["LFBOAcquisition"](random_state=42)
        values = acquisition.score(observed, targets, lazy, surrogate=surrogate)
        reference = ns["LFBOAcquisition"](random_state=42).score(compact_train, targets,
            compact_candidates, surrogate=surrogate)
        np.testing.assert_array_equal(values, reference)
        self.assertTrue(allocations)
        raw_batch_rows = ns["_raw_feature_batch_rows"](lazy)
        self.assertEqual(raw_batch_rows, 54)
        self.assertEqual(max(seen), raw_batch_rows)
        self.assertEqual(len(seen), 2*math.ceil(count/raw_batch_rows))
        self.assertEqual(sum(seen), 2*count)
        self.assertEqual(acquisition.metadata_["classifier_columns"], 3)
        with self.assertRaisesRegex(TypeError, "full materialization"):
            np.asarray(lazy)


if __name__ == "__main__":
    unittest.main()
