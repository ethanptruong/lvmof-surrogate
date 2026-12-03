"""Diagnostics for rescaling ensemble spread using out-of-fold residuals.

No coverage guarantee is implied. These data estimate a spread correction;
reported in-sample calibration diagnostics are not an untouched validation.
"""
from __future__ import annotations

import numpy as np


def summarize_spread_calibration(y, mean, spread, *, split_kind, failed_folds=0, expected_rows=None):
    y, mean, spread = (np.asarray(a, dtype=float).reshape(-1) for a in (y, mean, spread))
    result = {
        "status": "unavailable", "reason": None,
        "quantity": "rescaled_ensemble_spread", "coverage_guarantee": False,
        "split_kind": str(split_kind), "diagnostics_role": "calibration_fit_not_independent_validation",
        "failed_folds": int(failed_folds), "n_calibration": int(len(y)), "scale": None,
    }
    if len(y) != len(mean) or len(y) != len(spread):
        raise ValueError("Calibration arrays must have equal lengths.")
    if failed_folds:
        result["reason"] = "calibration_fold_failure"
        return result
    if expected_rows is not None and len(y) != int(expected_rows):
        result["reason"] = "incomplete_out_of_fold_predictions"
        return result
    if len(y) < 10:
        result["reason"] = "insufficient_calibration_rows"
        return result
    if not (np.isfinite(y).all() and np.isfinite(mean).all() and np.isfinite(spread).all()) or (spread < 0).any():
        result["reason"] = "invalid_calibration_predictions"
        return result
    residual = y - mean
    zero = spread <= 1e-10
    result.update({
        "mean_residual": float(residual.mean()),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "zero_spread_rows": int(zero.sum()),
        "zero_spread_errors": int(np.sum(zero & (np.abs(residual) > 1e-10))),
        "raw_coverage_1_spread": float(np.mean(np.abs(residual) <= spread)),
        "raw_coverage_2_spread": float(np.mean(np.abs(residual) <= 2.0 * spread)),
    })
    if result["zero_spread_errors"]:
        result["reason"] = "zero_spread_prediction_errors_not_correctable_by_scaling"
        return result
    positive = ~zero
    if positive.sum() < 10:
        result["reason"] = "insufficient_positive_spread_rows"
        return result
    z = residual[positive] / spread[positive]
    # RMS preserves mean prediction bias; std(z) silently removes that bias.
    scale = float(np.sqrt(np.mean(z ** 2)))
    if not np.isfinite(scale) or scale <= 0.0:
        result["reason"] = "nonpositive_or_nonfinite_scale"
        return result
    calibrated = spread * scale
    result.update({
        "status": "estimated", "reason": None, "scale": scale,
        "mean_standardized_residual": float(z.mean()),
        "coverage_1_spread": float(np.mean(np.abs(residual) <= calibrated)),
        "coverage_2_spread": float(np.mean(np.abs(residual) <= 2.0 * calibrated)),
    })
    return result
