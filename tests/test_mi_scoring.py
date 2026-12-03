"""Exact MI parity against the pinned sklearn implementation, using public fixtures.

The source loader avoids importing torch and unrelated chemistry dependencies.
Run with NumPy 2.0.2 and scikit-learn 1.8.0 for the deployed-stack comparison.
"""

import ast
from contextlib import redirect_stdout
import io
import math
import os
from pathlib import Path
import unittest
import warnings

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import mutual_info_score
from sklearn.utils import check_random_state
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


ROOT = Path(__file__).resolve().parents[1]


def load_mi_definitions(source=None):
    """Load the selector and its source-local helper dependencies only."""
    source = Path(source or os.environ.get("COMPASS_MI_SOURCE", ROOT / "models.py"))
    tree = ast.parse(source.read_text())
    definitions = {node.name: node for node in tree.body
                   if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    wanted = {"_mutual_info_classif_exact", "AdaptiveSelectKBest"}
    missing = wanted - definitions.keys()
    if missing:
        raise AssertionError(f"Missing MI definitions: {sorted(missing)}")
    while True:
        referenced = {node.id for name in wanted for node in ast.walk(definitions[name])
                      if isinstance(node, ast.Name)}
        expanded = wanted | (referenced & definitions.keys())
        if expanded == wanted:
            break
        wanted = expanded
    namespace = {
        "np": np, "math": math, "warnings": warnings,
        "BaseEstimator": BaseEstimator, "TransformerMixin": TransformerMixin,
        "SelectKBest": SelectKBest, "mutual_info_classif": mutual_info_classif,
        "mutual_info_score": mutual_info_score, "check_random_state": check_random_state,
        "check_classification_targets": check_classification_targets,
        "check_X_y": check_X_y, "check_array": check_array,
        "check_is_fitted": check_is_fitted,
    }
    selected = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                and node.name in wanted]
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


def synthetic_features(n_rows=129, seed=38):
    rng = np.random.RandomState(seed)
    y = rng.randint(0, 4, size=n_rows)
    y[-1] = 7  # Includes a singleton target class.
    bit = rng.randint(0, 2, size=n_rows)
    discrete = np.column_stack([
        np.zeros(n_rows), np.ones(n_rows), bit, bit, 1 - bit,
        rng.choice([-3, 0, 2, 11], size=n_rows),
        rng.choice([-1.25, 0., .2, 1.35], size=n_rows),
        np.arange(n_rows) * .125, y, rng.randint(-5, 6, size=n_rows),
    ])
    continuous = np.column_stack([
        rng.normal(size=n_rows), rng.normal(size=n_rows).round(1),
        np.arange(n_rows) / n_rows, np.ones(n_rows),
    ])
    X = np.column_stack([discrete, continuous])
    mask = np.r_[np.ones(discrete.shape[1], dtype=bool),
                 np.zeros(continuous.shape[1], dtype=bool)]
    order = np.array([0, 10, 2, 11, 4, 12, 6, 13, 8, 1, 3, 5, 7, 9])
    return X[:, order], y, mask[order]


class MutualInformationParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.namespace = load_mi_definitions()
        cls.score = staticmethod(cls.namespace["_mutual_info_classif_exact"])

    def assert_scores_equal(self, X, y, discrete, random_state=42):
        before = X.copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            expected = mutual_info_classif(X, y, discrete_features=discrete, random_state=random_state)
            actual = self.score(X, y, discrete_features=discrete, random_state=random_state)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(X, before)
        return actual

    def test_mixed_features_match_for_both_float_dtypes_and_memory_layouts(self):
        X, y, mask = synthetic_features()
        for dtype in (np.float32, np.float64):
            for layout in ("C", "F", "strided"):
                with self.subTest(dtype=str(dtype), layout=layout):
                    data = np.array(X, dtype=dtype, order="F" if layout == "F" else "C")
                    labels, discrete = y, mask
                    if layout == "strided":
                        data, labels, discrete = data[::2, ::-1], y[::2], mask[::-1]
                    data.setflags(write=False)
                    self.assert_scores_equal(data, labels, discrete)

    def test_discrete_binary_multiclass_high_cardinality_and_string_targets(self):
        X, y, _ = synthetic_features()
        for labels in (y, np.array([f"class_{value}" for value in y]), np.zeros(len(y), dtype=int)):
            with self.subTest(target_dtype=str(labels.dtype), classes=len(np.unique(labels))):
                self.assert_scores_equal(X, labels, True)
        self.assert_scores_equal(X[:, :6].astype(np.int64), y, True)

    def test_mixed_large_integer_categories_follow_sklearn_float64_cast(self):
        rng = np.random.RandomState(23)
        X = np.column_stack([
            rng.randint(0, 4, size=127).astype(np.int64) + 2 ** 53,
            rng.randint(0, 4, size=127).astype(np.int64) - 2 ** 53,
            rng.randint(-100, 100, size=127),
        ])
        y = np.arange(127) % 3
        self.assert_scores_equal(X, y, True)
        self.assert_scores_equal(X, y, np.array([True, True, False]))

    def test_multiple_discrete_blocks_preserve_column_order_and_index_masks(self):
        rng = np.random.RandomState(68)
        X = rng.randint(0, 2, size=(67, 777)).astype(np.float64)
        X[:, ::5] = rng.randint(-3, 8, size=X[:, ::5].shape)
        X[:, ::11] = rng.normal(size=X[:, ::11].shape)
        y = rng.randint(0, 5, size=len(X))
        mask = np.arange(X.shape[1]) % 257 != 0
        self.assert_scores_equal(X, y, True)
        self.assert_scores_equal(X, y, np.flatnonzero(mask))

    def test_sparse_fallback_and_auto_mask_match_sklearn(self):
        rng = np.random.RandomState(69)
        X = rng.randint(0, 3, size=(73, 19)).astype(np.float64)
        y = rng.randint(0, 4, size=len(X))
        for constructor in (sparse.csc_matrix, sparse.csr_matrix):
            for mask in (True, "auto", np.arange(X.shape[1])):
                with self.subTest(format=constructor.__name__, mask=str(mask)):
                    data = constructor(X)
                    before = data.copy()
                    expected = mutual_info_classif(data, y, discrete_features=mask, random_state=42)
                    actual = self.score(data, y, discrete_features=mask, random_state=42)
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual((data != before).nnz, 0)
        self.assert_scores_equal(X, y, "auto")

    def test_continuous_rng_state_and_order_are_identical(self):
        X, y, mixed_mask = synthetic_features()
        original_global_state = np.random.get_state()
        try:
            for mask in (mixed_mask, False, True):
                for kind in ("instance", "global"):
                    with self.subTest(mask=str(mask), random_state=kind):
                        old_rng = np.random.RandomState(71) if kind == "instance" else None
                        new_rng = np.random.RandomState(71) if kind == "instance" else None
                        np.random.seed(71)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", UserWarning)
                            expected = mutual_info_classif(X, y, discrete_features=mask, random_state=old_rng)
                            expected_state = old_rng.get_state() if old_rng is not None else np.random.get_state()
                            np.random.seed(71)
                            actual = self.score(X, y, discrete_features=mask, random_state=new_rng)
                            actual_state = new_rng.get_state() if new_rng is not None else np.random.get_state()
                        np.testing.assert_array_equal(actual, expected)
                        self.assertEqual(actual_state[0], expected_state[0])
                        np.testing.assert_array_equal(actual_state[1], expected_state[1])
                        self.assertEqual(actual_state[2:], expected_state[2:])
        finally:
            np.random.set_state(original_global_state)

    def test_invalid_inputs_raise_the_same_exception_class(self):
        X, y, mask = synthetic_features(33)
        invalid = [(X.copy(), y[:-1]), (X.copy(), np.linspace(0., 1., len(y))),
                   (np.empty((0, X.shape[1])), y[:0])]
        nan = X.copy()
        nan[0, 0] = np.nan
        invalid.append((nan, y))
        for data, target in invalid:
            with self.subTest(shape=data.shape, target_shape=target.shape):
                with self.assertRaises(Exception) as reference:
                    mutual_info_classif(data, target, discrete_features=mask, random_state=42)
                with self.assertRaises(type(reference.exception)):
                    self.score(data, target, discrete_features=mask, random_state=42)

    def test_selector_scores_ties_budgets_and_transform_match_reference(self):
        X, y, mask = synthetic_features(129)
        X = np.tile(X, (1, 6))
        mask = np.tile(mask, 6)
        scenarios = [
            {"k": 13, "base_discrete_mask": mask},
            {"k": 8, "k_continuous": 7, "base_discrete_mask": mask},
            {"k": "auto", "base_discrete_mask": mask},
            {"k": 9, "with_cl": True, "embedding_dim": 4,
             "base_discrete_mask": mask[:-4], "k_continuous": 6},
        ]
        for kwargs in scenarios:
            with self.subTest(selection=kwargs):
                candidate_namespace = load_mi_definitions()
                reference_namespace = load_mi_definitions()
                reference_namespace["_mutual_info_classif_exact"] = mutual_info_classif
                actual = candidate_namespace["AdaptiveSelectKBest"](random_state=42, **kwargs)
                expected = reference_namespace["AdaptiveSelectKBest"](random_state=42, **kwargs)
                with warnings.catch_warnings(), redirect_stdout(io.StringIO()):
                    warnings.simplefilter("ignore", UserWarning)
                    actual.fit(X, y)
                    expected.fit(X, y)
                np.testing.assert_array_equal(actual.mi_scores_, expected.mi_scores_)
                np.testing.assert_array_equal(actual.get_support(), expected.get_support())
                np.testing.assert_array_equal(actual.get_support(indices=True), expected.get_support(indices=True))
                np.testing.assert_array_equal(actual.transform(X), expected.transform(X))
                self.assertEqual(actual.k_effective_, expected.k_effective_)

    def test_selector_rejects_missing_explicit_feature_types(self):
        X, y, _ = synthetic_features(33)
        selector = self.namespace["AdaptiveSelectKBest"](k=13, random_state=42)
        with self.assertRaisesRegex(ValueError, "explicit, transformed discrete mask"):
            selector.fit(X, y)



if __name__ == "__main__":
    unittest.main()
