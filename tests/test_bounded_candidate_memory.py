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
    "_transform_candidate_matrix",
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
    })
    return values


def repaired_namespace():
    return load_definitions(
        "bo_core.py", COMMON_DEFINITIONS | BOUNDED_DEFINITIONS,
        base_namespace(),
    )


def reference_namespace():
    directory = os.environ.get("COMPASS_BASELINE_SOURCE_DIR")
    if directory:
        path = Path(directory) / "bo_core.py"
        source = path.read_text(encoding="utf-8")
    else:
        # The default reference is the repository's original PUBLIC source.
        path = "public-original:bo_core.py"
        try:
            source = subprocess.check_output(
                ["git", "show", "178d8e3bd2de1b90d1d57acd50e505accd0ba0de:bo_core.py"],
                cwd=ROOT, text=True, stderr=subprocess.PIPE,
            )
        except (OSError, subprocess.CalledProcessError):
            raise unittest.SkipTest("Supply an unchanged public baseline source directory")
    tree = ast.parse(source)
    selected = [node for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                and node.name in COMMON_DEFINITIONS]
    if len(selected) != len(COMMON_DEFINITIONS):
        raise AssertionError("The baseline lacks an expected BO definition")
    namespace = base_namespace()
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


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


class CandidateParityTests(unittest.TestCase):
    def test_full_candidate_values_equal_baseline_across_multiple_batches(self):
        old = reference_namespace()
        new = repaired_namespace()
        columns = [
            "temperature_k", "linker_conc", "metal_over_linker_ratio",
            "equivalents", "reaction_hours", "total_solvent_volume_ml",
            "solvent_1_fraction", "solvent_2_fraction", "metal_conc",
            "mod_conc", "total_conc", "umol_metal_precursor", "umol_linker",
            "umol_modulator", "Mix_test",
        ]
        names = [f"chem:{i}" for i in range(7)]
        names += [f"{prefix}:{col}" for col in columns for prefix in ("proc_raw", "proc")]
        names += [f"proc_int:{col}" for col in (
            "temp_x_metal_ratio", "temp_x_rxn_hours", "metal_ratio_x_rxn_hours",
            "temp_sq", "metal_ratio_sq", "hightemp_flag",
        )]
        rng = np.random.RandomState(71)
        training = rng.normal(size=(19, len(names)))
        template = training[2].copy()
        n = 777
        candidates = pd.DataFrame({
            "temperature_k": np.linspace(260.0, 460.0, n),
            "linker_conc": np.linspace(1.0, 70.0, n),
            "metal_over_linker_ratio": np.resize([-1.0, 0.0, 0.5, 2.0], n),
            "equivalents": np.linspace(0.0, 12.0, n),
            "reaction_hours": np.linspace(1.0, 72.0, n),
            "phi_1": np.linspace(-0.4, 1.4, n),
            "solvent_1": np.resize(["a", "b"], n),
            "solvent_2": np.resize(["", "b", None, np.nan, "NA"], n),
        }, index=np.arange(n) * 3 + 4)

        def mixer():
            return types.SimpleNamespace(compute=Mock(side_effect=lambda s1, s2, phi: {
                "Mix_test": float(phi) * (1 if s1 == "a" else 2),
                "ignored": np.nan,
            }))

        original = old["CandidateFeaturizer"](template, names, training, columns, mixer(), 2.0)
        repaired = new["CandidateFeaturizer"](template, names, training, columns, mixer(), 2.0)
        expected = original.featurize(candidates)
        rows_seen = []
        original_rows = repaired._featurize_rows

        def tracked_rows(rows):
            rows_seen.append(len(rows))
            return original_rows(rows)

        repaired._featurize_rows = tracked_rows
        actual = repaired.featurize(candidates)
        self.assertIsInstance(actual, np.memmap)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(rows_seen, [256, 256, 256, 9])
        self.assertEqual(original.cosmo_mixer.compute.call_args_list,
                         repaired.cosmo_mixer.compute.call_args_list)
        np.testing.assert_array_equal(repaired.template_row, template)
        actual._mmap.close()


class AcquisitionParityTests(unittest.TestCase):
    def setUp(self):
        self.old = reference_namespace()
        self.new = repaired_namespace()
        rng = np.random.RandomState(908)
        self.observed = rng.normal(size=(61, 41))
        self.targets = np.resize(np.arange(10, dtype=float), len(self.observed))
        self.candidates = rng.normal(size=(777, 41))
        self.predictions = (
            4.5 + 2 * np.tanh(self.candidates[:, 0]),
            0.3 + np.abs(self.candidates[:, 1]),
        )

    def acquisition(self, namespace, name):
        obj = namespace[name](gamma=0.25, random_state=42, adaptive_gamma=True)
        obj.clf.set_params(n_estimators=17, n_jobs=1)
        return obj

    def assert_forest_identical(self, expected, actual):
        np.testing.assert_array_equal(expected.classes_, actual.classes_)
        for old_tree, new_tree in zip(expected.estimators_, actual.estimators_):
            for attr in ("feature", "threshold", "value", "weighted_n_node_samples"):
                np.testing.assert_array_equal(getattr(old_tree.tree_, attr),
                                              getattr(new_tree.tree_, attr))

    def test_ssl_float32_mapped_fit_preserves_trees_and_exact_probabilities(self):
        original = self.acquisition(self.old, "LFBOSSLAcquisition")
        repaired = self.acquisition(self.new, "LFBOSSLAcquisition")
        expected = original.score(
            self.observed, self.targets, self.candidates,
            surrogate=types.SimpleNamespace(predict=lambda _: self.predictions),
        )
        predict = Mock(side_effect=AssertionError("Predictions should be reused"))
        fit = repaired.clf.fit
        seen = []

        def tracked_fit(X, *args, **kwargs):
            seen.append((type(X), X.dtype, X.shape))
            return fit(X, *args, **kwargs)

        repaired.clf.fit = tracked_fit
        with patch.object(repaired.clf, "predict_proba", wraps=repaired.clf.predict_proba) as probability:
            actual = repaired.score(
                self.observed, self.targets, self.candidates,
                surrogate=types.SimpleNamespace(predict=predict), predictions=self.predictions,
            )
        predict.assert_not_called()
        self.assertEqual(seen, [(np.memmap, np.dtype(np.float32), (838, 41))])
        self.assertEqual([len(call.args[0]) for call in probability.call_args_list], [256, 256, 256, 9])
        np.testing.assert_array_equal(actual, expected)
        self.assert_forest_identical(original.clf, repaired.clf)
        self.assertEqual(original.last_diagnostics, repaired.last_diagnostics)

    def test_plain_lfbo_probabilities_and_degenerate_fallback_match(self):
        for targets in (self.targets, np.full(len(self.targets), 9.0)):
            with self.subTest(degenerate=bool(np.ptp(targets) == 0)):
                original = self.acquisition(self.old, "LFBOAcquisition")
                repaired = self.acquisition(self.new, "LFBOAcquisition")
                expected = original.score(
                    self.observed, targets, self.candidates,
                    surrogate=types.SimpleNamespace(predict=lambda _: self.predictions),
                )
                predict = Mock(side_effect=AssertionError("Predictions should be reused"))
                actual = repaired.score(
                    self.observed, targets, self.candidates,
                    surrogate=types.SimpleNamespace(predict=predict), predictions=self.predictions,
                )
                np.testing.assert_array_equal(actual, expected)
                predict.assert_not_called()

    def test_dispatch_reuses_predictions_but_refit_batches_compute_fresh_scores(self):
        class ChangingSurrogate:
            def __init__(self):
                self.version = 0
                self.predict_versions = []

            def predict(self, X):
                self.predict_versions.append(self.version)
                mu = 4 + np.sin(np.asarray(X)[:, 0] + self.version)
                return mu, np.full(len(X), 0.8)

            def predict_mean(self, X):
                return self.predict(X)[0]

            def fit(self, X, y):
                self.version += 1
                return self

        surrogate = ChangingSurrogate()
        self.new["_compute_acquisition"](
            "ei", surrogate, self.observed, self.targets, self.candidates,
            predictions=self.predictions,
        )
        self.assertEqual(surrogate.predict_versions, [])
        old_surrogate = ChangingSurrogate()
        args = (self.observed, self.targets, self.candidates, None, "ei", 3)
        expected = self.old["BatchSelector"].kriging_believer(old_surrogate, *args)
        actual = self.new["BatchSelector"].kriging_believer(surrogate, *args)
        self.assertEqual(actual, expected)
        self.assertEqual(surrogate.predict_versions, [0, 0, 1, 1, 2, 2])

    def test_thompson_preserves_seeded_tree_and_noise_fallback(self):
        for constant in (False, True):
            with self.subTest(constant_trees=constant):
                y = np.full(len(self.observed), 3.0) if constant else self.targets
                pipe = Pipeline([
                    ("scale", StandardScaler()),
                    ("rf", RandomForestRegressor(n_estimators=7, random_state=3, n_jobs=1)),
                ]).fit(self.observed, y)
                surrogate = types.SimpleNamespace(
                    _transform_features=lambda X: pipe[0].transform(X),
                    _get_regressor=lambda: pipe[-1],
                    predict=Mock(return_value=self.predictions),
                )
                original = self.old["ThompsonSamplingAcquisition"](random_state=71)
                repaired = self.new["ThompsonSamplingAcquisition"](random_state=71)
                expected = original.score(surrogate, self.candidates)
                surrogate.predict.reset_mock()
                actual = repaired.score(surrogate, self.candidates, predictions=self.predictions)
                np.testing.assert_array_equal(actual, expected)
                surrogate.predict.assert_not_called()
                np.testing.assert_array_equal(repaired.rng.get_state()[1], original.rng.get_state()[1])
                self.assertEqual(repaired.rng.get_state()[2:], original.rng.get_state()[2:])


if __name__ == "__main__":
    unittest.main()
