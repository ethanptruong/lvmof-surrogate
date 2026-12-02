"""Isolated historical-acquisition comparators for retrospective evaluation.

These formulas are not published LFBO and are not serving defaults. Features
must be a supplied, frozen representation. The caller owns its training-only
fitting and data/split provenance. Historical SSL keeps its uncapped pseudo
mass solely to identify/re-evaluate that historical algorithm honestly.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier


def score_legacy_lfbo(
    X_observed, y_observed, X_pool, *, ssl=False, predictions=None,
    gamma=.15, pseudo_weight=.3, use_sigma=True, random_state=42,
):
    """Return (priority, metadata) using the explicitly historical formulas."""
    X = np.asarray(X_observed)
    pool = np.asarray(X_pool)
    y = np.asarray(y_observed, dtype=float)
    if X.ndim != 2 or pool.ndim != 2 or X.shape[1] != pool.shape[1] or len(X) != len(y):
        raise ValueError("Legacy comparator requires aligned frozen feature arrays.")
    if not len(y) or not np.isfinite(y).all() or not np.isfinite(X).all() or not np.isfinite(pool).all():
        raise ValueError("Legacy comparator requires finite outcomes and transformed features.")
    if not 0 < float(gamma) < 1 or not np.isfinite(pseudo_weight) or pseudo_weight < 0:
        raise ValueError("Invalid historical acquisition parameters.")
    tau = float(np.quantile(y, 1.0-float(gamma)))
    labels = (y >= tau).astype(int)
    weights = np.where(labels == 1, np.maximum(y-tau, 1e-6), 1.0)
    if labels.sum():
        weights = np.where(labels == 1, weights / weights[labels == 1].mean(), 1.0)
    name = "legacy_lfbo_ssl" if ssl else "legacy_lfbo"
    metadata = {
        "requested_method": name, "effective_method": name,
        "formula_version": "historical-exclusive-negatives-epsilon-ties-v1",
        "representation": "caller_supplied_frozen_features", "random_seed": int(random_state),
        "gamma": float(gamma), "threshold": tau, "observed_rows": int(len(y)),
        "positive_rows": int(labels.sum()), "observed_weight_total": float(weights.sum()),
        "fallback_reason": None, "status": "retrospective_comparator_only",
        "classifier": {"n_estimators": 100, "max_depth": 5},
    }
    if predictions is not None:
        mean, spread = (np.asarray(a, dtype=float) for a in predictions)
        if mean.shape != (len(pool),) or spread.shape != mean.shape or not np.isfinite(mean).all() or not np.isfinite(spread).all() or (spread < 0).any():
            raise ValueError("Historical comparator predictions are invalid.")
    if len(np.unique(labels)) < 2:
        if predictions is None:
            raise ValueError("Historical single-class EI fallback requires explicit frozen predictions.")
        # Reproduce the deployed historical EI small-spread branch exactly.
        improvement = mean - y.max() - .01
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(spread > 1e-10, improvement / spread, 0.0)
            values = np.where(spread > 1e-10,
                              improvement * norm.cdf(z) + spread * norm.pdf(z),
                              np.maximum(improvement, 0.0))
        metadata.update(effective_method="historical_ei", fallback_reason="single_class_labels")
        return np.maximum(values, 0.0), metadata
    if ssl:
        if predictions is None:
            raise ValueError("Historical SSL requires frozen surrogate means and spreads.")
        pseudo_labels = (mean >= tau).astype(int)
        pseudo_weights = np.full(len(pool), float(pseudo_weight))
        median = float(np.median(spread)) if len(pool) else 1.0
        if use_sigma and median > 1e-10:
            pseudo_weights /= 1.0 + spread / median
        positive = pseudo_labels == 1
        if positive.any():
            improvement = np.maximum(mean[positive]-tau, 1e-6)
            observed_positive_mean = float(weights[labels == 1].mean()) if (labels == 1).any() else 1.0
            pseudo_weights[positive] *= improvement / max(float(improvement.mean()), 1e-6) * observed_positive_mean
        metadata.update(pseudo_rows=int(len(pool)), pseudo_positive_rows=int(positive.sum()),
                        pseudo_weight_total=float(pseudo_weights.sum()),
                        pseudo_to_observed_mass=float(pseudo_weights.sum()/weights.sum()),
                        pseudo_mass_policy="historical_uncapped_pool_mass")
        # Retrospective input pools are bounded/frozen by the caller. This
        # module does not generate or modify candidate or experimental records.
        X = np.concatenate([X.astype(np.float32, copy=False), pool.astype(np.float32, copy=False)])
        labels = np.concatenate([labels, pseudo_labels])
        weights = np.concatenate([weights, pseudo_weights])
    classifier = RandomForestClassifier(n_estimators=100, max_depth=5,
                                        random_state=int(random_state), n_jobs=1)
    classifier.fit(X, labels, sample_weight=weights)
    values = np.empty(len(pool), dtype=float)
    positive_index = list(classifier.classes_).index(1)
    for start in range(0, len(pool), 256):
        stop = min(start+256, len(pool))
        values[start:stop] = classifier.predict_proba(pool[start:stop])[:, positive_index]
    return values, metadata
