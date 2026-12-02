"""Fold-local numeric preprocessing with an explicit, conserved feature schema."""
from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


class FoldPreprocessor(TransformerMixin, BaseEstimator):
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
