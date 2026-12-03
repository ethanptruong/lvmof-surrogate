"""Bounded preprocessing must preserve the frozen dense scientific behavior."""
from __future__ import annotations

import contextlib
import io
import math
from pathlib import Path
import pickle
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

import scientific_preprocessing as preprocessing
from scientific_preprocessing import FoldPreprocessor


# Frozen pre-blocking implementation. The oracle must not call the replacement.
class ReferenceFoldPreprocessor(TransformerMixin, BaseEstimator):
    def __init__(self, discrete_mask, *, add_missing_indicators=True, scale=True):
        self.discrete_mask = discrete_mask
        self.add_missing_indicators = add_missing_indicators
        self.scale = scale

    @staticmethod
    def _array(X):
        result = np.array(X, dtype=float, copy=True)
        if result.ndim != 2:
            raise ValueError('Feature matrix must be two-dimensional.')
        result[~np.isfinite(result)] = np.nan
        return result

    def fit(self, X, y=None):
        X = self._array(X)
        self.n_features_in_ = X.shape[1]
        if self.discrete_mask is None:
            raise ValueError('An explicit feature-type mask is required.')
        mask = np.asarray(self.discrete_mask)
        if mask.dtype != bool or mask.shape != (self.n_features_in_,):
            raise ValueError('Feature-type mask must contain one boolean per input column.')
        self.input_discrete_mask_ = mask.copy()
        self.statistics_ = np.zeros(self.n_features_in_, dtype=float)
        self.all_missing_ = np.zeros(self.n_features_in_, dtype=bool)
        for j in range(self.n_features_in_):
            available = X[np.isfinite(X[:, j]), j]
            if not len(available):
                self.all_missing_[j] = True
            elif mask[j]:
                values, counts = np.unique(available, return_counts=True)
                self.statistics_[j] = values[np.argmax(counts)]
            else:
                self.statistics_[j] = np.median(available)
        self.indicator_indices_ = np.flatnonzero(np.isnan(X).any(axis=0)) if self.add_missing_indicators else np.array([], dtype=int)
        imputed = self._impute(X)
        augmented_mask = np.r_[mask, np.ones(len(self.indicator_indices_), dtype=bool)]
        variances = np.var(imputed, axis=0)
        self.support_ = np.isfinite(variances) & (variances > 0)
        if not self.support_.any():
            raise ValueError('Training fold contains no varying features.')
        self.discrete_mask_ = augmented_mask[self.support_]
        self.source_indices_ = np.r_[np.arange(self.n_features_in_), self.indicator_indices_][self.support_]
        kept = imputed[:, self.support_]
        self.scaler_ = StandardScaler().fit(kept[:, ~self.discrete_mask_]) if self.scale and (~self.discrete_mask_).any() else None
        return self

    def _impute(self, X):
        missing = np.isnan(X)
        result = np.where(missing, self.statistics_, X)
        if len(self.indicator_indices_):
            result = np.column_stack([result, missing[:, self.indicator_indices_].astype(float)])
        return result

    def transform(self, X):
        check_is_fitted(self, ['support_', 'statistics_', 'discrete_mask_'])
        X = self._array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Feature schema width changed after fit.')
        result = self._impute(X)[:, self.support_]
        if self.scaler_ is not None:
            result[:, ~self.discrete_mask_] = self.scaler_.transform(result[:, ~self.discrete_mask_])
        if not np.isfinite(result).all():
            raise ValueError('Preprocessing produced nonfinite values.')
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'support_')
        names = np.asarray(input_features if input_features is not None else [f'x{i}' for i in range(self.n_features_in_)], dtype=object)
        if len(names) != self.n_features_in_:
            raise ValueError('Feature names do not match the fitted schema.')
        names = np.r_[names, [f'{names[i]}__missing' for i in self.indicator_indices_]]
        return names[self.support_]



def fixture(rows=129, columns=513, order="C"):
    rng = np.random.RandomState(271)
    X = rng.normal(size=(rows, columns))
    discrete = np.arange(columns) % 5 == 0
    X[:, discrete] = rng.choice([-2.5, 0., 2.], size=(rows, int(discrete.sum())))
    X[:, 0] = 0.
    X[:, 1] = .1  # Nonzero constants expose layout-dependent variance rounding.
    X[:, 2] = np.nan
    X[:, 3] = np.nan
    X[0, 3] = 1.
    X[:, 4] = np.nan
    X[:80, 4] = np.tile([2., 1.], 40)  # Equal counts choose the smaller category.
    discrete[4] = True
    X[::7, 6] = np.inf
    X[::11, 6] = -np.inf
    X[:, 7] = 1e9 + np.spacing(1e9) * rng.randint(-2, 3, size=rows)
    X[:, 8] = rng.normal(size=rows) * 1e-250
    X[:, 11] = 1e100 + rng.normal(size=rows) * 1e90
    X[:, -1] = .1
    discrete[-1] = False
    return np.array(X, order=order), discrete


class BoundedPreprocessingTests(unittest.TestCase):
    def assert_equivalent(self, X, discrete, *, indicators=True, scale=True):
        before = np.array(X, copy=True)
        options = dict(add_missing_indicators=indicators, scale=scale)
        expected = ReferenceFoldPreprocessor(discrete, **options).fit(X)
        actual = clone(FoldPreprocessor(discrete, **options)).fit(X)
        self.assertEqual(actual.n_features_in_, expected.n_features_in_)
        for name in ("statistics_", "all_missing_", "indicator_indices_", "support_",
                     "input_discrete_mask_", "discrete_mask_", "source_indices_"):
            np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), err_msg=name)
        self.assertEqual(actual.scaler_ is None, expected.scaler_ is None)
        if actual.scaler_ is not None:
            self.assertEqual(actual.scaler_.n_features_in_, expected.scaler_.n_features_in_)
            np.testing.assert_array_equal(actual.scaler_.n_samples_seen_, expected.scaler_.n_samples_seen_)
            for name in ("mean_", "var_", "scale_"):
                np.testing.assert_allclose(getattr(actual.scaler_, name), getattr(expected.scaler_, name),
                                           rtol=1e-13, atol=0., err_msg=name)
        names = [f"synthetic_{i}" for i in range(X.shape[1])]
        np.testing.assert_array_equal(actual.get_feature_names_out(names), expected.get_feature_names_out(names))
        holdout = np.array(X[:19], copy=True)
        holdout[0, 9] = np.nan  # Missing only after fitting: no new indicator.
        holdout[1, 6] = 1e5
        holdout[2, 2] = 23.
        holdout[3, 3] = np.inf
        for values in (X, holdout):
            observed = actual.transform(values)
            np.testing.assert_allclose(observed, expected.transform(values), rtol=1e-13, atol=1e-14)
            self.assertEqual(observed.dtype, np.float64)
            self.assertTrue(observed.flags.f_contiguous)
        np.testing.assert_array_equal(X, before)
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(actual)).transform(holdout), actual.transform(holdout))
        self.assertEqual(actual.statistics_[4], 1.)
        return actual, expected

    def test_bounded_allocations_with_readonly_wide_memmap(self):
        # 8 MiB of raw synthetic inputs, mostly discarded constants. A dense
        # raw copy alone exceeds the bound; the retained output is only 32 cols.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.npy"
            matrix = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64,
                                              shape=(129, 8193), fortran_order=False)
            matrix[:] = 0.
            matrix[:, :32] = np.random.RandomState(13).normal(size=(129, 32))
            matrix.flush()
            del matrix
            source = np.load(path, mmap_mode="r")
            discrete = np.zeros(source.shape[1], dtype=bool)
            tracemalloc.start()
            try:
                fitted = FoldPreprocessor(discrete).fit(source)
                output = fitted.transform(source)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertEqual(output.shape, (129, 32))
            self.assertLess(peak, source.nbytes // 2,
                            f"Heap peak {peak} should stay below half the raw matrix ({source.nbytes}).")
            self.assertFalse(source.flags.writeable)
            np.testing.assert_array_equal(source[:, 32:], 0.)

    def test_constant_and_near_constant_columns_preserve_c_and_f_support(self):
        for order in ("C", "F"):
            for block_columns in (1, 7, 256):
                with self.subTest(order=order, block_columns=block_columns), \
                     patch.object(preprocessing, "_BLOCK_COLUMNS", block_columns):
                    X, discrete = fixture(rows=751, columns=17, order=order)
                    self.assert_equivalent(X, discrete)

    def test_downstream_mi_rf_and_published_lfbo_decisions_match(self):
        from sklearn.ensemble import RandomForestRegressor
        from models import AdaptiveSelectKBest
        from bo_core import LFBOAcquisition
        X, discrete = fixture(rows=129, columns=41)
        y = np.tile(np.arange(10., dtype=float), math.ceil(len(X) / 10))[:len(X)]
        actual, expected = self.assert_equivalent(X, discrete)
        features = []
        selectors = []
        with contextlib.redirect_stdout(io.StringIO()):
            for processor in (actual, expected):
                transformed = processor.transform(X)
                selector = AdaptiveSelectKBest(k=6, k_continuous=12,
                    base_discrete_mask=processor.discrete_mask_, random_state=42,
                    target_mode="raw_score").fit(transformed, y)
                features.append(selector.transform(transformed))
                selectors.append(selector)
        np.testing.assert_array_equal(selectors[0].get_support(), selectors[1].get_support())
        np.testing.assert_array_equal(selectors[0].mi_scores_, selectors[1].mi_scores_)
        forecasts = [RandomForestRegressor(n_estimators=9, max_depth=4, min_samples_leaf=3,
                     random_state=42, n_jobs=1).fit(values, y).predict(values[:23])
                     for values in features]
        np.testing.assert_array_equal(forecasts[0], forecasts[1])

        class Representation:
            def __init__(self, processor, selector):
                self.processor, self.selector = processor, selector
            def _transform_features(self, rows):
                return self.selector.transform(self.processor.transform(rows))

        priorities, metadata = [], []
        with contextlib.redirect_stdout(io.StringIO()):
            for processor, selector in zip((actual, expected), selectors):
                acquisition = LFBOAcquisition(gamma=.15, random_state=42, adaptive_gamma=False)
                priorities.append(acquisition.score(X, y, X[:23], Representation(processor, selector)))
                metadata.append(acquisition.metadata_)
        np.testing.assert_array_equal(priorities[0], priorities[1])
        np.testing.assert_array_equal(np.argsort(-priorities[0], kind="stable")[:3],
                                      np.argsort(-priorities[1], kind="stable")[:3])
        self.assertEqual(metadata[0], metadata[1])
        self.assertEqual(metadata[0]["status"], "fitted")

    def test_fold_local_state_ignores_changed_holdout_and_rejects_invalid_schema(self):
        X, discrete = fixture(columns=17)
        actual, _ = self.assert_equivalent(X, discrete)
        before = pickle.dumps(actual)
        actual.transform(np.nan_to_num(X[:5], nan=20., posinf=30., neginf=-30.) * 3)
        self.assertEqual(pickle.dumps(actual), before)
        for invalid in (None, np.ones(17, dtype=int), np.ones(16, dtype=bool)):
            with self.subTest(mask=invalid), self.assertRaises(ValueError):
                FoldPreprocessor(invalid).fit(X)
        with self.assertRaisesRegex(ValueError, "schema width"):
            actual.transform(X[:, :-1])
        for processor in (FoldPreprocessor, ReferenceFoldPreprocessor):
            with self.subTest(processor=processor.__name__), self.assertRaisesRegex(ValueError, "no varying"):
                processor(np.array([False, True])).fit(np.zeros((7, 2)))

    def test_layouts_flags_nonfinite_values_and_last_single_column_block(self):
        for order in ("C", "F"):
            for indicators, scale in ((True, True), (True, False), (False, True), (False, False)):
                with self.subTest(order=order, indicators=indicators, scale=scale):
                    X, discrete = fixture(order=order)
                    self.assert_equivalent(X, discrete, indicators=indicators, scale=scale)

    def test_readonly_fortran_memmap_and_strided_views_match(self):
        X, discrete = fixture(columns=33, order="F")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.npy"
            np.save(path, X)
            source = np.load(path, mmap_mode="r")
            self.assertTrue(source.flags.f_contiguous)
            self.assert_equivalent(source, discrete)
        for values in (X[::-1], X[::2], np.array(X, order="C")[::-1]):
            with self.subTest(strides=values.strides):
                # Preserve the mode-tie fixture for this generic helper.
                expected = ReferenceFoldPreprocessor(discrete).fit(values)
                actual = FoldPreprocessor(discrete).fit(values)
                np.testing.assert_array_equal(actual.support_, expected.support_)
                np.testing.assert_allclose(actual.transform(values), expected.transform(values), rtol=1e-13, atol=1e-14)

    def test_single_input_column_and_empty_transform_match_reference(self):
        for values in (np.array([.1, .2, np.nan, .1, .2])[:, None],
                       np.arange(7., dtype=float)[:, None]):
            for indicators in (False, True):
                actual = FoldPreprocessor(np.array([False]), add_missing_indicators=indicators).fit(values)
                expected = ReferenceFoldPreprocessor(np.array([False]), add_missing_indicators=indicators).fit(values)
                np.testing.assert_array_equal(actual.support_, expected.support_)
                np.testing.assert_allclose(actual.transform(values), expected.transform(values), rtol=1e-13, atol=1e-14)
                with self.assertRaises(ValueError):
                    actual.transform(values[:0])


if __name__ == "__main__":
    unittest.main()
