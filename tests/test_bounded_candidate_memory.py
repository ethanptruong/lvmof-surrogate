"""Storage and inference parity against an unchanged source snapshot.

Set COMPASS_BASELINE_SOURCE_DIR to the pre-repair source directory to run the
reference parity cases. All inputs below are synthetic; no lab data is read.
"""

import ast
import errno
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from test_recommend_memory import ROOT, load_definitions


COMMON_DEFINITIONS = {
    "OrdinalBOObjective", "EIAcquisition", "LFBOAcquisition",
    "LFBOSSLAcquisition", "ThompsonSamplingAcquisition", "CandidateFeaturizer",
    "_compute_acquisition", "_consensus_acquisition", "BatchSelector",
}
BOUNDED_DEFINITIONS = {
    "_bounded_empty", "_row_slice", "_predict_positive_probability",
    "_transform_candidate_matrix", "_raw_feature_batch_rows",
    "_log_acquisition_phase",
    "_log_acquisition_labels",
}


def base_namespace():
    values = runpy.run_path(str(ROOT / "config.py"))
    values.update({
        "np": np, "pd": pd, "os": os, "errno": errno, "shutil": shutil,
        "tempfile": tempfile, "norm": norm,
        "RandomForestClassifier": RandomForestClassifier,
        "RandomForestRegressor": RandomForestRegressor,
        "RankingRegressionSurrogate": type("UnusedRankingSurrogate", (), {}),
        "_MATRIX_RAM_LIMIT_BYTES": 4096,
        "_PREDICTION_BATCH_ROWS": 256,
        "_RAW_FEATURE_BATCH_BYTES": 64 * 1024 * 1024,
    })
    return values


def repaired_namespace():
    return load_definitions(
        "bo_core.py", COMMON_DEFINITIONS | BOUNDED_DEFINITIONS,
        base_namespace(),
    )




class StorageTests(unittest.TestCase):
    def test_small_arrays_stay_in_memory_and_large_arrays_are_anonymous(self):
        namespace = repaired_namespace()
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"COMPASS_SCRATCH_DIR": directory}):
                small = namespace["_bounded_empty"]((2, 3), np.float64)
                self.assertNotIsInstance(small, np.memmap)
                self.assertTrue(small.flags.c_contiguous)
                large = namespace["_bounded_empty"]((300, 10), np.float64)
                self.assertIsInstance(large, np.memmap)
                self.assertTrue(large.flags.c_contiguous)
                large[:] = np.arange(3000).reshape(300, 10) / 7.0
                large.flush()
                np.testing.assert_array_equal(
                    large, np.arange(3000).reshape(300, 10) / 7.0,
                )
                self.assertEqual(os.listdir(directory), [])
                large._mmap.close()

    def test_insufficient_disk_fails_before_allocating_a_mapping(self):
        namespace = repaired_namespace()
        with patch.object(shutil, "disk_usage", return_value=types.SimpleNamespace(free=1)):
            with patch.object(tempfile, "TemporaryFile") as temporary:
                with self.assertRaisesRegex(OSError, "Insufficient temporary disk space"):
                    namespace["_bounded_empty"]((300, 10), np.float64)
                temporary.assert_not_called()

    @unittest.skipUnless(hasattr(os, "posix_fallocate"), "Requires POSIX allocation")
    def test_disk_reservation_failure_is_propagated_without_ram_fallback(self):
        namespace = repaired_namespace()
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"COMPASS_SCRATCH_DIR": directory}):
                with patch.object(os, "posix_fallocate", side_effect=OSError(errno.ENOSPC, "disk full")):
                    with self.assertRaises(OSError) as caught:
                        namespace["_bounded_empty"]((300, 10), np.float64)
                    self.assertEqual(caught.exception.errno, errno.ENOSPC)
                self.assertEqual(os.listdir(directory), [])







class CandidateBoundedTests(unittest.TestCase):
    def test_exact_recipe_builder_uses_bounded_blocks_and_preserves_missingness(self):
        namespace = repaired_namespace()
        names = [f"linker_fp_{i:04d}" for i in range(7)] + ["inventory_modulator_count"]
        rows = pd.DataFrame({"dose": np.arange(777, dtype=float) / 7.0})
        seen = []

        class RecipeBuilder:
            feature_names = names

            def __call__(self, block):
                seen.append(len(block))
                X = np.column_stack([block["dose"].to_numpy() * (i+1) for i in range(len(names))])
                X[np.asarray(block.index) % 17 == 0, -1] = np.nan
                return X

        builder = RecipeBuilder()
        featurizer = namespace["CandidateFeaturizer"](
            np.zeros(len(names)), names, np.zeros((2, len(names))), [],
            schema={"feature_names": names}, recipe_featurizer=builder)
        expected = builder(rows)
        seen.clear()
        actual = featurizer.featurize(rows)
        self.assertIsInstance(actual, np.memmap)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(seen, [256, 256, 256, 9])
        actual._mmap.close()


class AcquisitionBoundedTests(unittest.TestCase):
    def setUp(self):
        self.new = repaired_namespace()
        rng = np.random.RandomState(908)
        self.observed = rng.normal(size=(61, 41))
        self.targets = np.resize(np.arange(10, dtype=float), len(self.observed))
        self.candidates = rng.normal(size=(777, 41))
        self.predictions = (4.5 + 2 * np.tanh(self.candidates[:, 0]),
                            0.3 + np.abs(self.candidates[:, 1]))

    def test_published_lfbo_matches_full_design_with_bounded_transforms_and_prediction(self):
        from lfbo_reference import published_lfbo_design
        scaler = StandardScaler().fit(self.observed)
        seen = []
        def transform(rows):
            seen.append(len(rows))
            return scaler.transform(rows)
        surrogate = types.SimpleNamespace(_transform_features=transform,
            predict=Mock(side_effect=AssertionError("Unexpected surrogate prediction")))
        repaired = self.new["LFBOAcquisition"](gamma=.25, random_state=42, adaptive_gamma=False)
        repaired.clf.set_params(n_estimators=17)
        indices, labels, weights, _ = published_lfbo_design(self.targets, .25)
        expected_model = RandomForestClassifier(n_estimators=17, max_depth=5, random_state=42, n_jobs=1)
        expected_model.fit(scaler.transform(self.observed)[indices].astype(np.float32), labels, sample_weight=weights)
        expected = expected_model.predict_proba(scaler.transform(self.candidates))[:, 1]
        fit = repaired.clf.fit
        fitted = []
        def tracked_fit(X, *args, **kwargs):
            fitted.append((type(X), X.dtype, X.shape))
            return fit(X, *args, **kwargs)
        repaired.clf.fit = tracked_fit
        with patch.object(repaired.clf, "predict_proba", wraps=repaired.clf.predict_proba) as probability:
            actual = repaired.score(self.observed, self.targets, self.candidates, surrogate=surrogate)
        self.assertEqual(fitted, [(np.memmap, np.dtype(np.float32), (len(indices), 41))])
        self.assertEqual(seen, [61, 256, 256, 256, 9])
        self.assertEqual([len(call.args[0]) for call in probability.call_args_list], [256, 256, 256, 9])
        surrogate.predict.assert_not_called()
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(repaired.metadata_["representation"], "fitted_surrogate_feature_pipeline")
        for left, right in zip(expected_model.estimators_, repaired.clf.estimators_):
            for attribute in ("feature", "threshold", "value", "weighted_n_node_samples"):
                np.testing.assert_array_equal(getattr(left.tree_, attribute), getattr(right.tree_, attribute))

    def test_zero_utility_stays_equal_priority_without_allocating_or_predicting(self):
        acquisition = self.new["LFBOAcquisition"]()
        self.new["_bounded_empty"] = Mock(side_effect=AssertionError("Unexpected allocation"))
        acquisition.clf.fit = Mock(side_effect=AssertionError("Unexpected fit"))
        scores = acquisition.score(self.observed, np.full(len(self.targets), 9.), self.candidates)
        np.testing.assert_array_equal(scores, np.zeros(len(self.candidates)))
        self.new["_bounded_empty"].assert_not_called()
        self.assertIsNone(acquisition.fallback_reason_)
        self.assertEqual(acquisition.effective_method_, "lfbo")

    def test_dispatch_reuses_predictions_and_fantasy_refits_only_a_clone(self):
        events = []
        class ChangingSurrogate:
            def __init__(self): self.version = 0
            def predict(self, X):
                events.append(("predict", self.version, len(X)))
                return 4 + np.sin(np.asarray(X)[:, 0] + self.version), np.full(len(X), .8)
            def predict_mean(self, X): return self.predict(X)[0]
            def fit(self, X, y, *, calibrate=True):
                events.append(("fit", calibrate, len(X)))
                self.version += 1
                return self
        surrogate = ChangingSurrogate()
        self.new["_compute_acquisition"]("ei", surrogate, self.observed, self.targets,
            self.candidates, predictions=self.predictions)
        self.assertEqual(events, [])
        selected = self.new["BatchSelector"].kriging_believer(surrogate, self.observed,
            self.targets, self.candidates, None, "ei", 3, predictions=self.predictions)
        self.assertEqual(len(set(selected)), 3)
        self.assertEqual(surrogate.version, 0)
        self.assertEqual([event[1] for event in events if event[0] == "predict"], [0, 0, 1, 1, 2, 2])
        self.assertEqual([event[1] for event in events if event[0] == "fit"], [False, False])

    def test_random_tree_uses_seeded_uniform_choice_and_bounded_transform(self):
        for constant in (False, True):
            with self.subTest(constant_trees=constant):
                y = np.full(len(self.observed), 3.) if constant else self.targets
                pipeline = Pipeline([("scale", StandardScaler()),
                    ("rf", RandomForestRegressor(n_estimators=7, random_state=3, n_jobs=1))]).fit(self.observed, y)
                seen = []
                def transform(X):
                    seen.append(len(X))
                    return pipeline[0].transform(X)
                surrogate = types.SimpleNamespace(_transform_features=transform, _get_regressor=lambda:pipeline[-1],
                    predict=Mock(side_effect=AssertionError("Unexpected Gaussian fallback")))
                acquisition = self.new["ThompsonSamplingAcquisition"](random_state=71)
                index = np.random.RandomState(71).randint(7)
                expected = pipeline[-1].estimators_[index].predict(pipeline[0].transform(self.candidates))
                actual = acquisition.score(surrogate, self.candidates, predictions=self.predictions)
                self.assertEqual(acquisition.tree_index_, index)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(seen, [256, 256, 256, 9])
                surrogate.predict.assert_not_called()

if __name__ == "__main__":
    unittest.main()
