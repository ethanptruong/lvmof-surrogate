"""Fold-local numeric preprocessing with an explicit, conserved feature schema."""
from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


# Columns are independent during imputation, variance filtering and scaling.
# This is a memory workset limit, not a feature-selection parameter.
_BLOCK_COLUMNS = 256


class FoldPreprocessor(TransformerMixin, BaseEstimator):
    def __init__(self, discrete_mask, *, add_missing_indicators=True, scale=True):
        self.discrete_mask = discrete_mask
        self.add_missing_indicators = add_missing_indicators
        self.scale = scale

    @staticmethod
    def _array(X):
        # Preserve a read-only/memory-mapped input. Numeric conversion and
        # nonfinite normalization happen only inside bounded owned blocks.
        result = np.asarray(X)
        if result.ndim != 2:
            raise ValueError('Feature matrix must be two-dimensional.')
        return result

    @staticmethod
    def _memory_order(X):
        if X.flags.c_contiguous:
            return 'C'
        if X.flags.f_contiguous:
            return 'F'
        # Match NumPy's order='K' copy for strided or reversed dense views,
        # without creating a full-size copy just to inspect its layout.
        probe = np.empty_like(X, shape=(2, 2), dtype=float, order='K', subok=False)
        return 'F' if probe.flags.f_contiguous else 'C'

    @staticmethod
    def _copy_block(X, start, stop, order):
        block = np.array(X[:, start:stop], dtype=float, copy=True, order=order)
        missing = ~np.isfinite(block)
        block[missing] = np.nan
        return block, missing

    @staticmethod
    def _column_variances(values, order, multiple_columns):
        # For a C-order matrix NumPy reduces a strided axis. A final one-column
        # block would instead use its contiguous-axis summation. Keep a dummy
        # adjacent column so rounded constants retain the reference support
        # decision under the existing strict variance > 0 rule.
        if order == 'C' and multiple_columns and values.shape[1] == 1:
            padded = np.empty((len(values), 2), dtype=float)
            padded[:, 0] = values[:, 0]
            padded[:, 1] = 0.0
            return np.var(padded, axis=0)[:1]
        return np.var(values, axis=0)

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
        has_missing = np.zeros(self.n_features_in_, dtype=bool)
        base_variances = np.empty(self.n_features_in_, dtype=float)
        indicator_variances = np.zeros(self.n_features_in_, dtype=float)
        order = self._memory_order(X)
        scaler_parts = []
        self.scaler_ = None
        for start in range(0, self.n_features_in_, _BLOCK_COLUMNS):
            stop = min(start + _BLOCK_COLUMNS, self.n_features_in_)
            block, missing = self._copy_block(X, start, stop, order)
            for local, j in enumerate(range(start, stop)):
                available = block[~missing[:, local], local]
                if not len(available):
                    self.all_missing_[j] = True
                elif mask[j]:
                    values, counts = np.unique(available, return_counts=True)
                    self.statistics_[j] = values[np.argmax(counts)]
                else:
                    self.statistics_[j] = np.median(available)
            has_missing[start:stop] = missing.any(axis=0)
            np.copyto(block, self.statistics_[start:stop], where=missing)
            multiple = self.n_features_in_ > 1 or (
                self.add_missing_indicators and has_missing[start:stop].any())
            variances = self._column_variances(block, order, multiple)
            base_variances[start:stop] = variances
            if self.add_missing_indicators and has_missing[start:stop].any():
                positions = np.flatnonzero(has_missing[start:stop])
                indicators = np.array(missing[:, positions], dtype=float, order=order)
                indicator_variances[start + positions] = self._column_variances(
                    indicators, order, multiple)
            continuous = np.isfinite(variances) & (variances > 0) & ~mask[start:stop]
            if self.scale and continuous.any():
                # The reference selects columns twice, yielding F-order data.
                # Each scaler sees every training row in unchanged order; no
                # row-wise partial_fit or changed summation is introduced.
                scaler = StandardScaler().fit(block[:, continuous])
                if self.scaler_ is None:
                    self.scaler_ = scaler
                scaler_parts.append((scaler.mean_, scaler.var_, scaler.scale_))
        self.indicator_indices_ = np.flatnonzero(has_missing) if self.add_missing_indicators else np.array([], dtype=int)
        augmented_mask = np.r_[mask, np.ones(len(self.indicator_indices_), dtype=bool)]
        variances = np.r_[base_variances, indicator_variances[self.indicator_indices_]]
        self.support_ = np.isfinite(variances) & (variances > 0)
        if not self.support_.any():
            raise ValueError('Training fold contains no varying features.')
        self.discrete_mask_ = augmented_mask[self.support_]
        self.source_indices_ = np.r_[np.arange(self.n_features_in_), self.indicator_indices_][self.support_]
        if self.scaler_ is not None:
            self.scaler_.mean_ = np.concatenate([part[0] for part in scaler_parts])
            self.scaler_.var_ = np.concatenate([part[1] for part in scaler_parts])
            self.scaler_.scale_ = np.concatenate([part[2] for part in scaler_parts])
            self.scaler_.n_features_in_ = len(self.scaler_.mean_)
        return self

    def transform(self, X):
        check_is_fitted(self, ['support_', 'statistics_', 'discrete_mask_'])
        X = self._array(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Feature schema width changed after fit.')
        if self.scaler_ is not None and not len(X):
            # Preserve the scaler's existing zero-row validation contract.
            self.scaler_.transform(np.empty((0, self.scaler_.n_features_in_)))
        retained = np.flatnonzero(self.support_[:self.n_features_in_])
        indicators = self.indicator_indices_[self.support_[self.n_features_in_:]]
        continuous_positions = np.flatnonzero(~self.discrete_mask_)
        # Advanced column indexing in the reference returns F-order output.
        result = np.empty((len(X), int(self.support_.sum())), dtype=float, order='F')
        order = self._memory_order(X)
        for start in range(0, self.n_features_in_, _BLOCK_COLUMNS):
            stop = min(start + _BLOCK_COLUMNS, self.n_features_in_)
            block, missing = self._copy_block(X, start, stop, order)
            np.copyto(block, self.statistics_[start:stop], where=missing)
            left, right = np.searchsorted(retained, [start, stop])
            if right > left:
                values = block[:, retained[left:right] - start]
                if self.scaler_ is not None:
                    local_continuous = ~self.discrete_mask_[left:right]
                    if local_continuous.any():
                        output_positions = np.arange(left, right)[local_continuous]
                        scale_positions = np.searchsorted(continuous_positions, output_positions)
                        scaled = values[:, local_continuous]
                        scaled -= self.scaler_.mean_[scale_positions]
                        scaled /= self.scaler_.scale_[scale_positions]
                        values[:, local_continuous] = scaled
                if not np.isfinite(values).all():
                    raise ValueError('Preprocessing produced nonfinite values.')
                result[:, left:right] = values
            left, right = np.searchsorted(indicators, [start, stop])
            if right > left:
                result[:, len(retained) + left:len(retained) + right] = missing[:, indicators[left:right] - start]
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'support_')
        names = np.asarray(input_features if input_features is not None else [f'x{i}' for i in range(self.n_features_in_)], dtype=object)
        if len(names) != self.n_features_in_:
            raise ValueError('Feature names do not match the fitted schema.')
        names = np.r_[names, [f'{names[i]}__missing' for i in self.indicator_indices_]]
        return names[self.support_]
