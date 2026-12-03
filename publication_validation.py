"""Reproducible, grouped validation and finite-pool BO replay.

This module never imports the application entry point. Raw records and per-row
outputs stay in the caller's private output directory. Public summaries contain
aggregate metrics. Every claim is bound to its input, schema, code and protocol.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import tempfile
import time
import warnings

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, average_precision_score,
    cohen_kappa_score, mean_absolute_error, mean_squared_error, r2_score,
    roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

from scientific_contracts import validate_pxrd_scores
from scientific_provenance import (atomic_json, code_identity, digest_json,
    environment_identity, file_digest, native)


PROTOCOL_VERSION = "compass-publication-corrections-v4"
ACQUISITION_CLASSIFIER_SETTINGS = {"n_estimators": 100, "max_depth": 5}
AUXILIARY_REGRESSOR_SETTINGS = {"n_estimators": 128, "max_depth": 6,
    "min_samples_leaf": 3, "min_samples_split": 5, "max_features": "sqrt"}
UNTUNED_BASELINES = {
    "ordinal": "training_category_frequencies; majority_decision; lowest_category_tie",
    "raw_score": "training_raw_score_median",
}
SIGNFLIP_INFERENCE = {
    "test": "two_sided_exact_paired_signflip_of_mean_enrichment_difference",
    "null": "joint_paired_differences_invariant_under_independent_sign_changes",
    "assumption": "paired_method_outcomes_exchangeable_within_seed; symmetric_differences_under_null",
    "scope": "computational_seed_variation_conditional_on_the_frozen_record_pool",
    "not_implied": "zero_mean_alone_is_insufficient; not_randomized_laboratory_treatment_assignment",
}
SPREAD_VALIDATION = {
    "population": "withheld_canonical_precursor_linker_groups",
    "calibration_split": "GroupKFold_within_outer_training_partition",
    "calibration_max_folds": 5,
    "scale_estimator": "root_mean_square_standardized_residual",
    "rf_spread": "standard_deviation_across_trees",
    "xgb_spread": "bootstrap_final_regressor_conditional_on_fitted_representation",
    "xgb_bootstrap_models": 50,
    "tail_weighting": False,
    "coverage_multipliers": [1.0, 2.0],
    "coverage_guarantee": False,
    "serving_scale_updated": False,
}
CONTRASTIVE_POLICY = {
    "hidden_units": 128, "embedding_dimensions": 64, "epochs": 8,
    "target_batch_size": 128, "learning_rate": .001, "weight_decay": .0001,
    "dropout": .4, "margin": 1., "normalization": "BatchNorm_hidden;L2_embedding",
    "raw_score_categories": {"0": [0, 2], "1": [3, 5], "2": [6, 9]},
    "anchor_positive_category": 2, "negative_category": 1,
    "sampling": "inverse_category_frequency_with_replacement",
    "singleton_batch_policy": "merge_final_singleton_into_previous_batch_without_resampling",
    "mi_budgets": {"discrete": 100, "continuous": 1000},
    "cl_mi_features": "processed_original_features_plus_embedding_then_MI",
    "cl_only_features": "normalized_embedding_only",
    "scope": "targeted_category_2_versus_category_1_triplets_not_all_category_contrastive_loss",
}
NESTED_REPRESENTATION_COMPARISON = {
    "left_representation": "cl_mi", "right_representation": "mi",
    "metrics": {"ordinal": "qwk", "raw_score": "mae"},
    "pairing": "same_outer_test_groups_and_inner_split_definitions",
    "difference_definition": "cl_mi_minus_mi",
    "direction": {"qwk": "positive_favors_cl_mi", "mae": "negative_favors_cl_mi"},
    "aggregation": "unweighted_matched_outer_fold_mean_and_sample_sd",
    "inference_scope": "descriptive_only;overlapping_training_folds_not_independent;no_p_value",
}
REPRESENTATION_SIGNFLIP_INFERENCE = {
    **SIGNFLIP_INFERENCE,
    "assumption": "paired_representation_outcomes_exchangeable_within_seed;symmetric_differences_under_null",
}
REPLAY_REPRESENTATION_COMPARISON = {
    "left_representation": "cl_mi", "right_representation": "mi",
    "method": "published_lfbo", "metric": "enrichment",
    "difference_definition": "cl_mi_minus_mi", "direction": "positive_favors_cl_mi",
    "pairing": "same_seed_and_same_initial_pool",
    "multiplicity_family": "representation_effect_under_published_lfbo",
    "multiplicity_adjustment": "Holm", "comparison_count": 1,
    "paired_inference": REPRESENTATION_SIGNFLIP_INFERENCE,
    "nonsignificance": "does_not_establish_equivalence",
}


def validate_protocol(protocol):
    """Reject unsupported declarations before descriptors or outcomes are fitted."""
    required = {"protocol_version", "prespecified_utc", "source_data_sha256",
                "curation_status", "nested_validation", "pool_replay",
                "adaptive_target_information", "laboratory_scope", "contrastive_learning"}
    if not isinstance(protocol, dict) or not required <= set(protocol) or set(protocol) - required - {"amendment"}:
        raise ValueError("Unsupported publication protocol fields.")
    if protocol["protocol_version"] != PROTOCOL_VERSION:
        raise ValueError("Unknown frozen publication protocol.")
    source_hash = protocol["source_data_sha256"]
    if not isinstance(source_hash, str) or len(source_hash) != 64 or any(c not in "0123456789abcdef" for c in source_hash):
        raise ValueError("Publication protocol requires a frozen source-data hash.")
    if not isinstance(protocol["prespecified_utc"], str):
        raise ValueError("Publication protocol requires an amendment timestamp.")
    try:
        timestamp = datetime.fromisoformat(protocol["prespecified_utc"].replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("Publication protocol timestamp is invalid.") from error
    if timestamp.tzinfo is None:
        raise ValueError("Publication protocol timestamp requires a timezone.")

    def exact_fields(actual, expected, dynamic):
        if not isinstance(actual, dict) or set(actual) != set(expected) | set(dynamic):
            raise ValueError("Unsupported publication policy fields.")
        if any(actual[key] != value for key, value in expected.items()):
            raise ValueError("Publication policy differs from the implemented scientific contract.")

    def choices(value, allowed):
        if not isinstance(value, list) or not value or any(not isinstance(item, str) or item not in allowed for item in value) or len(set(value)) != len(value):
            raise ValueError("Invalid declared publication methods or representations.")

    def integer(value, minimum):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError("Publication sizes and seeds require bounded integers.")

    exact_fields(protocol["contrastive_learning"], CONTRASTIVE_POLICY, set())
    from config import CL_EMB_DIM, CL_MARGIN, CL_NEGATIVE_CLASS, MI_K, MI_K_CONTINUOUS
    if (CL_EMB_DIM, CL_MARGIN, CL_NEGATIVE_CLASS, MI_K, MI_K_CONTINUOUS) != (64, 1., 1, 100, 1000):
        raise ValueError("Contrastive or MI settings differ from the frozen publication policy.")

    nested = protocol["nested_validation"]
    exact_fields(nested, {
        "selection_metric_classification": "quadratic_weighted_kappa_on_three_categories",
        "selection_metric_regression": "negative_raw_score_mean_absolute_error",
        "grouping": "canonical_precursor_and_unordered_two_linker_multiset",
        "baseline_definition": "balanced_multiclass_RF; no_SMOTE",
        "untuned_baselines": UNTUNED_BASELINES,
        "held_out_spread_diagnostics": SPREAD_VALIDATION,
        "representation_comparison": NESTED_REPRESENTATION_COMPARISON,
        "held_out_claim_scope": "previously_withheld_precursor_linker_combinations",
        "duration_availability": "unverified_for_historical_records; separate_duration_exclusion_sensitivity_required_for_strict_prospective_claims",
    }, {"seed", "outer_splits", "inner_splits", "families", "representations",
        "settings_per_family", "include_process_only_rf_baseline"})
    choices(nested["families"], {"rf", "xgb"})
    choices(nested["representations"], {"mi", "cl_mi", "cl_only"})
    if not {"mi", "cl_mi"} <= set(nested["representations"]):
        raise ValueError("The declared nested representation comparison requires MI and CL+MI.")
    integer(nested["seed"], 0)
    integer(nested["outer_splits"], 2)
    integer(nested["inner_splits"], 2)
    integer(nested["settings_per_family"], 1)
    if nested["seed"] >= 2 ** 32 - 1000000:
        raise ValueError("Publication seed leaves no range for deterministic fold seeds.")
    if not isinstance(nested["include_process_only_rf_baseline"], bool):
        raise ValueError("The process-only baseline flag must be boolean.")
    if any(len(_settings(family)) != nested["settings_per_family"] for family in nested["families"]):
        raise ValueError("Declared publication grid size differs from implemented settings.")

    replay = protocol["pool_replay"]
    from lfbo_reference import LFBO_SOURCE_URL
    exact_fields(replay, {
        "published_source_commit": LFBO_SOURCE_URL.split("/blob/")[1].split("/")[0],
        "acquisition_classifier": ACQUISITION_CLASSIFIER_SETTINGS,
        "auxiliary_regressor": AUXILIARY_REGRESSOR_SETTINGS,
        "representation": "fit_ordinal_three_category_transform_on_initial_observations_only_then_freeze",
        "hit_threshold": 7,
        "empty_utility_policy": "equal_priority_with_seeded_random_ties",
        "ties": "seeded_uniform_among_exact_maxima",
        "primary_comparison_family": "published_LFBO_vs_random_for_MI_and_CL_MI_Holm_adjusted",
        "other_contrasts": "exploratory_separate_Holm_family",
        "paired_inference": SIGNFLIP_INFERENCE,
        "representation_comparison": REPLAY_REPRESENTATION_COMPARISON,
        "nonsignificance": "does_not_establish_equivalence",
        "candidate_unit": "historical_record;identical_recipes_retained;physical_independence_requires_run_provenance",
    }, {"seeds", "initial_size", "selections", "representations", "methods", "gamma"})
    choices(replay["representations"], {"mi", "cl_mi"})
    choices(replay["methods"], {"published_lfbo", "ei", "thompson_tree", "random", "legacy_lfbo", "legacy_lfbo_ssl"})
    if not {"mi", "cl_mi"} <= set(replay["representations"]) or "published_lfbo" not in replay["methods"]:
        raise ValueError("The declared replay representation comparison requires both representations and published LFBO.")
    integer(replay["initial_size"], 2)
    integer(replay["selections"], 1)
    seeds = replay["seeds"]
    if not isinstance(seeds, list) or not 1 <= len(seeds) <= 20:
        raise ValueError("The exact paired test supports one to twenty declared seeds.")
    for seed in seeds:
        integer(seed, 0)
        if seed >= 2 ** 32 - replay["selections"] - 1:
            raise ValueError("Replay seed leaves no range for acquisition seeds.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Replay seeds must be distinct.")
    if isinstance(replay["gamma"], bool) or not isinstance(replay["gamma"], (int, float)) or not np.isfinite(replay["gamma"]) or not 0 < replay["gamma"] < 1:
        raise ValueError("The declared LFBO quantile must lie strictly between zero and one.")
    adaptive = protocol["adaptive_target_information"]
    if not isinstance(adaptive, dict) or set(adaptive) != {"status", "reason"} or adaptive["status"] != "not_reproduced" or not isinstance(adaptive["reason"], str) or not adaptive["reason"]:
        raise ValueError("No adaptive-target evaluation is implemented in this protocol.")
    return protocol


def score_categories(values):
    values = validate_pxrd_scores(values, allow_missing=False)
    return np.where(values <= 2, 0, np.where(values <= 5, 1, 2)).astype(int)


def _inputs(X, y, groups, schema):
    X = np.asarray(X, dtype=float)
    y = np.asarray(validate_pxrd_scores(y, allow_missing=False), dtype=float)
    groups = np.asarray(groups)
    names = list(schema["feature_names"])
    mask = np.asarray(schema["discrete_mask"])
    if X.ndim != 2 or len(X) != len(y) or groups.shape != y.shape:
        raise ValueError("Validation input dimensions disagree.")
    if len(names) != X.shape[1] or len(set(names)) != len(names):
        raise ValueError("Raw feature names must be unique and complete.")
    if mask.dtype != bool or mask.shape != (X.shape[1],):
        raise ValueError("Raw feature types must be explicit boolean values.")
    if not len(X) or np.isinf(X).any():
        raise ValueError("Validation requires nonempty raw features without infinity.")
    return X, y, groups


def _matrix_identity(X, y, groups):
    h = hashlib.sha256()
    for array in (np.asarray(X, dtype="<f8"), np.asarray(y, dtype="<f8")):
        h.update(str(array.shape).encode())
        h.update(np.ascontiguousarray(array).tobytes())
    h.update(digest_json(np.asarray(groups).tolist()).encode())
    return h.hexdigest()


def _atomic_binary(path, writer):
    """Install a complete private binary artifact, preserving an older file on error."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _safe_qwk(y, pred):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        value = cohen_kappa_score(y, pred, labels=[0, 1, 2], weights="quadratic")
    return float(value) if np.isfinite(value) else None


def classification_metrics(y, pred, probabilities, *, tie_seed=42):
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    probabilities = np.asarray(probabilities, float)
    if probabilities.shape != (len(y), 3) or not np.isfinite(probabilities).all():
        raise ValueError("Three aligned finite class probabilities are required.")
    if not np.allclose(probabilities.sum(axis=1), 1., atol=1e-6):
        raise ValueError("Class probabilities do not sum to one.")
    top = (y == 2).astype(int)
    rng = np.random.default_rng(tie_seed)
    ordering = np.lexsort((rng.random(len(y)), -probabilities[:, 2]))
    k = max(1, int(math.ceil(.1 * len(y))))
    both_classes = len(np.unique(top)) == 2
    return {
        "qwk": _safe_qwk(y, pred),
        "accuracy": float(accuracy_score(y, pred)),
        "within_one_category": float(np.mean(np.abs(y - pred) <= 1)),
        "category_2_auc": float(roc_auc_score(top, probabilities[:, 2])) if both_classes else None,
        "category_2_average_precision": float(average_precision_score(top, probabilities[:, 2])) if both_classes else None,
        "category_2_auc_status": "estimable" if both_classes else "undefined_single_class",
        "top_decile_category_2_precision": float(top[ordering[:k]].mean()),
        "top_decile_count": k,
        "rows": len(y),
    }


def _aligned_probabilities(pipeline, X):
    raw = np.asarray(pipeline.predict_proba(X), dtype=float)
    classes = np.asarray(pipeline.classes_, dtype=int)
    result = np.zeros((len(X), 3), dtype=float)
    result[:, classes] = raw
    return result


def _split_indices(y_class, groups, n_splits, seed):
    if len(np.unique(groups)) < n_splits:
        raise ValueError("Too few independent chemistry groups for grouped validation.")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    splits = list(splitter.split(np.zeros((len(y_class), 1)), y_class, groups))
    for train, test in splits:
        if not len(train) or not len(test) or set(groups[train]) & set(groups[test]):
            raise ValueError("Grouped split is empty or leaks a chemistry group.")
    return splits


def _aggregate_metrics(folds):
    result = {}
    numeric = sorted({key for row in folds for key, value in row.items()
                      if key not in {"rows", "top_decile_count"} and
                      (isinstance(value, (int, float)) or value is None)})
    for key in numeric:
        values = [float(row[key]) for row in folds if row.get(key) is not None and np.isfinite(row[key])]
        result[key] = {"mean": float(np.mean(values)) if values else None,
                       "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                       "estimable_folds": len(values), "total_folds": len(folds)}
    return result


def _untuned_predictions(training_scores, test_rows, task):
    """Estimate an untuned reference using training outcomes only."""
    training = np.asarray(validate_pxrd_scores(training_scores, allow_missing=False), dtype=float)
    if not len(training) or isinstance(test_rows, bool) or not isinstance(test_rows, (int, np.integer)) or test_rows < 1:
        raise ValueError("Untuned baselines require training outcomes and nonempty test rows.")
    if task == "ordinal":
        counts = np.bincount(score_categories(training), minlength=3)
        prior = counts / counts.sum()
        majority = int(np.argmax(counts))  # Declared lowest-category tie rule.
        return np.full(test_rows, majority, dtype=int), np.tile(prior, (test_rows, 1)), {
            "name": "training_prior", "definition": UNTUNED_BASELINES[task],
            "training_rows": len(training), "training_category_counts": counts,
            "training_category_probabilities": prior, "predicted_category": majority}
    if task == "raw_score":
        median = float(np.median(training))
        return np.full(test_rows, median, dtype=float), None, {
            "name": "training_median", "definition": UNTUNED_BASELINES[task],
            "training_rows": len(training), "training_median": median}
    raise ValueError("Unsupported untuned baseline task.")


def _evaluate_untuned_baseline(y, outer, task, directory, identity, seed):
    """Save matched held-out predictions separately from all tuned models."""
    name = "training_prior" if task == "ordinal" else "training_median"
    result_file = directory / f"{name}_{task}.json"
    if result_file.exists():
        saved = json.loads(result_file.read_text())
        if saved.get("identity_sha256") != digest_json(identity):
            raise ValueError("Cached untuned baseline has different scientific provenance.")
        return name, saved
    folds = []
    for fold, (train, test) in enumerate(outer):
        pred, probabilities, fitted = _untuned_predictions(y[train], len(test), task)
        if task == "ordinal":
            labels = score_categories(y[test])
            metrics = classification_metrics(labels, pred, probabilities, tie_seed=seed + fold)
            private_predictions = {"row_indices": test, "actual_raw": y[test],
                "actual_category": labels, "predicted_category": pred,
                "class_probabilities": probabilities}
        else:
            metrics = {"mae": float(mean_absolute_error(y[test], pred)),
                "rmse": float(np.sqrt(mean_squared_error(y[test], pred))),
                "r2": float(r2_score(y[test], pred)), "rows": len(test)}
            private_predictions = {"row_indices": test, "actual_raw": y[test],
                                   "predicted_raw": pred}
        atomic_json(directory / f"private_{name}_{task}_fold_{fold}_predictions.json", private_predictions)
        folds.append({"outer_fold": fold, "train_rows": len(train), "test_rows": len(test),
                      "fitted_training_summary": fitted, "metrics": metrics})
    saved = {"identity_sha256": digest_json(identity), "baseline_definition": UNTUNED_BASELINES[task],
             "untuned": True, "folds": folds, "metrics": _aggregate_metrics([row["metrics"] for row in folds])}
    atomic_json(result_file, saved)
    return name, saved


def _settings(family):
    from config import PUBLICATION_RF_SETTINGS, PUBLICATION_XGB_SETTINGS
    return PUBLICATION_RF_SETTINGS if family == "rf" else PUBLICATION_XGB_SETTINGS


def _make_pipeline(family, representation, task, setting, schema, seed, cache):
    from models import build_publication_pipeline
    pipeline = build_publication_pipeline(family, representation, task, setting, schema,
                                          random_state=int(seed))
    # Reuse only identical training-fold transformations. joblib hashes X, y,
    # transformer parameters and schema. No held-out outcomes enter this cache.
    pipeline.memory = str(cache)
    return pipeline


def _select_setting(X, y_raw, groups, schema, family, representation, splits, seed,
                    cache, *, task="ordinal"):
    labels = score_categories(y_raw)
    target = labels if task == "ordinal" else y_raw
    choices = []
    for setting in range(len(_settings(family))):
        values = []
        for fold, (train, validation) in enumerate(splits):
            atomic_json(Path(cache).parent / "progress.json", {
                "phase": "inner_setting_selection", "task": task,
                "model": f"{family}_{representation}", "setting": setting,
                "inner_fold": fold + 1, "inner_folds": len(splits)})
            pipeline = _make_pipeline(family, representation, task, setting, schema,
                                      seed + fold, cache)
            pipeline.fit(X[train], target[train])
            pred = pipeline.predict(X[validation])
            value = _safe_qwk(labels[validation], pred) if task == "ordinal" else -float(mean_absolute_error(y_raw[validation], pred))
            values.append(value)
        usable = [v for v in values if v is not None and np.isfinite(v)]
        # Comparing configurations on different subsets of folds is invalid.
        mean = float(np.mean(usable)) if len(usable) == len(splits) else None
        choices.append({"setting_index": setting, "parameters": dict(_settings(family)[setting]),
                        "fold_selection_scores": values, "mean_selection_score": mean})
    usable = [row for row in choices if row["mean_selection_score"] is not None]
    if not usable:
        raise ValueError("All prespecified settings have undefined inner-fold selection scores.")
    best = max(usable, key=lambda row: (row["mean_selection_score"], -row["setting_index"]))
    return best["setting_index"], choices


def _fit_outer_regression(pipeline, X_train, y_train, groups_train, family, setting, seed):
    """Fit one outer-training model and its training-only spread correction."""
    from bo_core import RegressionSurrogate, XGBoostBootstrapEnsemble
    surrogate = RegressionSurrogate(pipeline, model_type=family, calibration_mode="group",
        calibration_folds=SPREAD_VALIDATION["calibration_max_folds"])
    # These are the unweighted publication regressors. Their diagnostics must
    # not be presented as validation of the separately weighted serving policy.
    surrogate.use_tail_weights = False
    if family == "xgb":
        surrogate.bootstrap_ensemble = XGBoostBootstrapEnsemble(
            {**_settings(family)[setting], "n_jobs": 1, "objective": "reg:squarederror"},
            M=SPREAD_VALIDATION["xgb_bootstrap_models"], random_state=int(seed))
    surrogate.fit(X_train, y_train, groups=groups_train)
    return surrogate


def _spread_diagnostics(y, mean, spread):
    """Describe every held-out row; zero-width errors stay in the denominator."""
    arrays = [np.asarray(value, dtype=float) for value in (y, mean, spread)]
    if any(value.ndim != 1 for value in arrays) or len({value.shape for value in arrays}) != 1:
        raise ValueError("Held-out outcomes, means and spreads must be aligned vectors.")
    y, mean, spread = arrays
    base = {"status": "unavailable", "reason": None, "rows": int(len(y)),
            "quantity": "ensemble_spread_in_raw_pxrd_score_units", "coverage_guarantee": False,
            "interval_definition": "ensemble_mean_plus_or_minus_multiplier_times_spread",
            "residual_sign": "observed_minus_predicted", "metrics": {}}
    if not len(y):
        return {**base, "reason": "empty_outer_test_partition"}
    valid = np.isfinite(y) & np.isfinite(mean) & np.isfinite(spread) & (spread >= 0)
    if not valid.all():
        return {**base, "reason": "invalid_outer_test_predictions", "invalid_rows": int((~valid).sum())}
    residual = y - mean
    absolute = np.abs(residual)
    zero = spread == 0.0
    metrics = {"bias": float(residual.mean()), "mae": float(absolute.mean()),
               "rmse": float(np.sqrt(np.mean(residual ** 2))),
               "coverage_1_spread": float(np.mean(absolute <= spread)),
               "coverage_2_spread": float(np.mean(absolute <= 2.0 * spread)),
               "mean_width_1_spread": float(np.mean(2.0 * spread)),
               "mean_width_2_spread": float(np.mean(4.0 * spread))}
    if not all(np.isfinite(value) for value in metrics.values()):
        return {**base, "reason": "nonfinite_outer_test_diagnostics"}
    return {**base, "status": "evaluated", "invalid_rows": 0,
            "zero_spread_rows": int(zero.sum()), "zero_spread_errors": int(np.sum(zero & (absolute > 0))),
            "metrics": metrics}


def _outer_spread_diagnostics(surrogate, X_test, y_test):
    """Evaluate a frozen outer-training fit without fitting on test outcomes."""
    import copy
    calibration = copy.deepcopy(surrogate.calibration_)
    result = {"validation_population": SPREAD_VALIDATION["population"],
              "diagnostics_role": "untouched_outer_test_validation",
              "coverage_guarantee": False, "serving_scale_updated": False,
              "model_scope": "unweighted_publication_regressor_not_current_serving_model",
              "prediction_source": "tree_mean" if surrogate.model_type == "rf" else
                  "bootstrap_regressor_mean_conditional_on_fitted_representation",
              "calibration_fit": calibration}
    scale = surrogate.sigma_scale_
    try:
        # Read the unscaled spread from this isolated evaluation model, then
        # restore its fitted state even if prediction fails.
        surrogate.sigma_scale_ = None
        mean, raw_spread = surrogate.predict(X_test)
    except Exception as error:
        unavailable = {"status": "unavailable", "reason": "outer_test_prediction_failed",
                       "error_type": type(error).__name__, "rows": int(len(y_test)), "metrics": {}}
        result.update(raw_spread=unavailable, scaled_spread=dict(unavailable))
        return result, {}
    finally:
        surrogate.sigma_scale_ = scale
    raw = _spread_diagnostics(y_test, mean, raw_spread)
    result["raw_spread"] = raw
    predictions = {"ensemble_mean": np.asarray(mean), "raw_ensemble_spread": np.asarray(raw_spread)}
    if (calibration.get("status") != "estimated" or scale is None
            or not np.isfinite(scale) or scale <= 0
            or calibration.get("scale") != scale):
        result["scaled_spread"] = {"status": "unavailable", "reason": "spread_scale_unavailable",
            "calibration_reason": calibration.get("reason"), "rows": int(len(y_test)), "metrics": {}}
    else:
        scaled = np.asarray(raw_spread) * float(scale)
        result["scaled_spread"] = _spread_diagnostics(y_test, mean, scaled)
        result["scaled_spread"]["scale"] = float(scale)
        predictions["scaled_ensemble_spread"] = scaled
    return result, predictions


def _aggregate_spread_diagnostics(folds):
    result = {"validation_population": SPREAD_VALIDATION["population"],
              "diagnostics_role": "untouched_outer_test_validation",
              "coverage_guarantee": False, "serving_scale_updated": False,
              "model_scope": "unweighted_publication_regressor_not_current_serving_model",
              "aggregation": "unweighted_outer_fold_mean_and_sample_sd",
              "missing_fold_scope": "metrics_describe_evaluated_folds_only; total_counts_include_unavailable_folds",
              "total_folds": len(folds)}
    for name in ("raw_spread", "scaled_spread"):
        rows = [fold[name] for fold in folds]
        evaluated = [row for row in rows if row.get("status") == "evaluated"]
        reasons = {}
        for row in rows:
            if row.get("status") != "evaluated":
                reason = row.get("calibration_reason") or row.get("reason") or "unspecified_failure"
                reasons[reason] = reasons.get(reason, 0) + 1
        result[name] = {
            "status": "complete" if len(evaluated) == len(rows) and rows else "incomplete" if evaluated else "unavailable",
            "evaluated_folds": len(evaluated), "total_folds": len(rows),
            "evaluated_rows": sum(row["rows"] for row in evaluated),
            "total_rows": sum(row["rows"] for row in rows),
            "zero_spread_rows": sum(row.get("zero_spread_rows", 0) for row in evaluated),
            "zero_spread_errors": sum(row.get("zero_spread_errors", 0) for row in evaluated),
            "metrics": _aggregate_metrics([row.get("metrics", {}) for row in rows]),
            "unavailable_reasons": reasons,
        }
    result["status"] = "complete" if all(result[name]["status"] == "complete" for name in ("raw_spread", "scaled_spread")) else "incomplete"
    return result


def _fitted_representation_diagnostics(pipeline, X_train, raw_training_scores):
    """Inspect one fitted fold without fitting or publishing row-level values."""
    stage = pipeline.named_steps["features"]
    preprocessor = stage.preprocessor_
    preprocessed_width = int(np.count_nonzero(preprocessor.support_))
    trainer, selector = stage.cl_, stage.selector_
    before_selection = preprocessed_width
    cl_start, cl_width = before_selection, 0
    if trainer is not None:
        cl_width = int(trainer.embedding_dim)
        cl_start = preprocessed_width if trainer.concat_original else 0
        before_selection = cl_start + cl_width
    support = np.ones(before_selection, bool) if selector is None else np.asarray(selector.get_support())
    if support.dtype != bool or support.shape != (before_selection,):
        raise ValueError("Fitted representation diagnostics found inconsistent selection support.")
    output_width = int(np.asarray(pipeline[:-1].transform(X_train[:1])).shape[1])
    if output_width != int(np.count_nonzero(support)):
        raise ValueError("Fitted representation width differs from its selection support.")
    labels = score_categories(raw_training_scores)
    if len(labels) != len(X_train):
        raise ValueError("Representation diagnostic rows and targets do not align.")
    return {
        "scope": "private_outer_training_fold_diagnostics_not_performance_metrics",
        "input_width": int(np.asarray(X_train).shape[1]),
        "preprocessor_input_width": int(preprocessor.n_features_in_),
        "preprocessed_width": preprocessed_width, "output_width": output_width,
        "retained_cl_columns": int(np.count_nonzero(support[cl_start:cl_start + cl_width])),
        "optimizer_updates": int(trainer.n_training_updates_) if trainer is not None else 0,
        "contrastive_status": "trained" if trainer is not None else "not_requested",
        "contrastive_target_mode": trainer.target_mode if trainer is not None else None,
        "singleton_batch_policy": trainer.batch_policy_ if trainer is not None else None,
        "training_rows": len(labels),
        "training_category_counts": {str(category): int(np.count_nonzero(labels == category)) for category in (0, 1, 2)},
        "category_count_basis": "observed_outer_training_rows_before_balanced_sampling",
    }


def _nested_representation_comparisons(fold_results, task, total_folds):
    """Describe matched outer-fold differences without independent-fold inference."""
    metric = NESTED_REPRESENTATION_COMPARISON["metrics"][task]
    result = []
    for family in ("rf", "xgb"):
        names = [f"{family}_{representation}" for representation in ("cl_mi", "mi")]
        if not all(name in fold_results for name in names):
            continue
        paired = []
        for name in names:
            rows = fold_results[name]
            by_fold = {row["outer_fold"]: row for row in rows}
            if len(by_fold) != len(rows) or set(by_fold) != set(range(total_folds)):
                raise ValueError("Nested representation comparison has incomplete or duplicate fold records.")
            paired.append(by_fold)
        differences = []
        for fold in range(total_folds):
            left, right = paired[0][fold], paired[1][fold]
            if any(left[key] != right[key] for key in ("train_rows", "test_rows")):
                raise ValueError("Nested representation comparison uses unmatched fold populations.")
            a, b = left["metrics"].get(metric), right["metrics"].get(metric)
            if a is not None and b is not None and np.isfinite(a) and np.isfinite(b):
                differences.append(float(a) - float(b))
        result.append({
            "model_family": family, "left_representation": "cl_mi", "right_representation": "mi",
            "metric": metric, "difference_definition": "cl_mi_minus_mi",
            "direction": NESTED_REPRESENTATION_COMPARISON["direction"][metric],
            "pairing": NESTED_REPRESENTATION_COMPARISON["pairing"],
            "paired_folds": len(differences), "total_folds": total_folds,
            "status": "complete" if len(differences) == total_folds else "incomplete" if differences else "unavailable",
            "mean_difference": float(np.mean(differences)) if differences else None,
            "sd_difference": float(np.std(differences, ddof=1)) if len(differences) > 1 else None,
            "aggregation": NESTED_REPRESENTATION_COMPARISON["aggregation"],
            "inference_scope": NESTED_REPRESENTATION_COMPARISON["inference_scope"],
            "missing_fold_scope": "differences_describe_folds_with_both_metrics_available",
        })
    return result


def run_nested_validation(X_raw, y_raw, groups, schema, output_dir, *, seed=42,
                          outer_splits=3, inner_splits=3,
                          families=("rf", "xgb"),
                          representations=("mi", "cl_mi", "cl_only"),
                          include_process_baseline=True, task="ordinal", select_serving_parameters=True):
    """Evaluate every model on untouched groups, then choose serving settings.

    Setting selection uses mean QWK for three-category prediction and negative
    raw-score MAE for regression. Test-fold metrics never choose a setting.
    Outer-fold SD describes split sensitivity, not independent laboratory trials.
    """
    X, y, groups = _inputs(X_raw, y_raw, groups, schema)
    if task not in {"ordinal", "raw_score"}:
        raise ValueError("Unsupported validation task.")
    if type(select_serving_parameters) is not bool:
        raise ValueError("Serving selection must be explicitly enabled or disabled.")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    y_class = score_categories(y)
    outer = _split_indices(y_class, groups, outer_splits, seed)
    inner = [_split_indices(y_class[train], groups[train], inner_splits, seed + 1000 + i)
             for i, (train, _) in enumerate(outer)]
    full_inner = _split_indices(y_class, groups, inner_splits, seed + 2000)
    identity = {"protocol_version": PROTOCOL_VERSION, "task": task,
                "matrix_sha256": _matrix_identity(X, y, groups),
                "schema_sha256": digest_json(schema),
                "code_sha256": digest_json(code_identity()),
                "code_files": code_identity(), "environment": environment_identity(),
                "seed": seed, "outer_splits": outer_splits, "inner_splits": inner_splits,
                "families": list(families), "representations": list(representations),
                "include_process_baseline": include_process_baseline,
                "select_serving_parameters": select_serving_parameters,
                "contrastive_learning": CONTRASTIVE_POLICY,
                "representation_comparison": NESTED_REPRESENTATION_COMPARISON,
                "held_out_spread_diagnostics": SPREAD_VALIDATION if task == "raw_score" else None}
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old.get("identity") != native(identity):
            raise ValueError("Validation output directory belongs to different inputs or code.")
    manifest = {"status": "running", "identity": identity,
                "schema_sha256": identity["schema_sha256"], "code_sha256": identity["code_sha256"],
                "validation_population": "withheld_canonical_precursor_linker_groups",
                "split_protocol": "nested_stratified_grouped",
                "selection_metric": "qwk" if task == "ordinal" else "negative_mae",
                "category_rule": {"0": [0, 2], "1": [3, 5], "2": [6, 9]},
                "row_count": len(y), "chemistry_group_count": len(np.unique(groups)),
                "fitted_preprocessing": "training_partition_only",
                "descriptor_vocabulary": "outcome_independent_frozen_input_catalog",
                "duration_availability": "historical_prospective_availability_unverified",
                "uncertainty_scope": "held_out_ensemble_spread_diagnostics_no_coverage_guarantee" if task == "raw_score" else "not_evaluated_for_ordinal_classification",
                "outer_variability": "sample_sd_across_three_dependent_training_splits",
                "created_utc": datetime.now(timezone.utc).isoformat()}
    atomic_json(manifest_path, manifest)
    private_splits = {"outer": [{"train": tr, "test": te,
                        "inner": [{"train": tr[a], "validation": tr[b]} for a, b in inner[i]]}
                        for i, (tr, te) in enumerate(outer)],
                      "serving_selection": [{"train": tr, "validation": te} for tr, te in full_inner]}
    atomic_json(directory / "private_split_indices.json", private_splits)
    baseline_name, baseline = _evaluate_untuned_baseline(y, outer, task, directory, identity, seed)
    baseline_metrics = {baseline_name: baseline["metrics"]}
    baseline_fold_results = {baseline_name: baseline["folds"]}
    tasks = [(family, rep) for rep in representations for family in families]
    if include_process_baseline:
        tasks.append(("rf", "process_only"))
    cache = directory / "private_transform_cache"
    model_metrics, fold_results, serving_parameters, uncertainty_metrics = {}, {}, {}, {}
    for family, representation in tasks:
        name = f"{family}_{representation}"
        model_file = directory / f"{name}_{task}.json"
        if model_file.exists():
            saved = json.loads(model_file.read_text())
            if saved.get("identity_sha256") != digest_json(identity):
                raise ValueError("Cached model result has different scientific provenance.")
        else:
            fold_rows = []
            for fold, (train, test) in enumerate(outer):
                started = time.monotonic()
                chosen, grid = _select_setting(X[train], y[train], groups[train], schema,
                    family, representation, inner[fold], seed + 1000 + fold * 100,
                    cache, task=task)
                pipeline = _make_pipeline(family, representation, task, chosen, schema,
                    seed + 3000 + fold, cache)
                uncertainty = None
                if task == "raw_score":
                    surrogate = _fit_outer_regression(pipeline, X[train], y[train], groups[train],
                        family, chosen, seed + 3000 + fold)
                    pipeline = surrogate.pipeline
                else:
                    pipeline.fit(X[train], y_class[train])
                pred = pipeline.predict(X[test])
                if task == "ordinal":
                    probabilities = _aligned_probabilities(pipeline, X[test])
                    metrics = classification_metrics(y_class[test], pred, probabilities,
                                                     tie_seed=seed + fold)
                    private_predictions = {"row_indices": test, "actual_raw": y[test],
                        "actual_category": y_class[test], "predicted_category": pred,
                        "class_probabilities": probabilities}
                else:
                    metrics = {"mae": float(mean_absolute_error(y[test], pred)),
                        "rmse": float(np.sqrt(mean_squared_error(y[test], pred))),
                        "r2": float(r2_score(y[test], pred)), "rows": len(test)}
                    private_predictions = {"row_indices": test, "actual_raw": y[test],
                                           "predicted_raw": pred}
                    uncertainty, ensemble_predictions = _outer_spread_diagnostics(surrogate, X[test], y[test])
                    private_predictions.update(ensemble_predictions)
                atomic_json(directory / f"private_{name}_{task}_fold_{fold}_predictions.json",
                            private_predictions)
                fold_rows.append({"outer_fold": fold, "train_rows": len(train), "test_rows": len(test),
                    "selected_setting": chosen, "inner_grid": grid, "metrics": metrics,
                    "representation_diagnostics": _fitted_representation_diagnostics(pipeline, X[train], y[train]),
                    "elapsed_seconds": time.monotonic() - started})
                if uncertainty is not None:
                    fold_rows[-1]["uncertainty"] = uncertainty
                atomic_json(directory / "progress.json", {"phase": "nested_validation",
                    "task": task, "model": name, "finished_fold": fold + 1,
                    "outer_folds": outer_splits})
            # The website ranks raw PXRD outcomes. Its regressor settings are
            # selected for raw-score MAE even when this outer evaluation reports
            # three-category classification. Classification QWK never silently
            # selects a different serving objective.
            if select_serving_parameters:
                serving_choice, serving_grid = _select_setting(X, y, groups, schema, family,
                    representation, full_inner, seed + 4000, cache, task="raw_score")
                serving = dict(_settings(family)[serving_choice])
            else:
                serving_choice, serving_grid, serving = None, [], None
            saved = {"identity_sha256": digest_json(identity), "folds": fold_rows,
                "metrics": _aggregate_metrics([row["metrics"] for row in fold_rows]),
                "serving_setting": serving_choice, "serving_grid": serving_grid,
                "serving_parameters": serving,
                "serving_selection_scope": "full_data_raw_score_mae_tuning_not_independent_test_performance" if select_serving_parameters else "not_requested"}
            if task == "raw_score":
                saved["uncertainty_metrics"] = _aggregate_spread_diagnostics([row["uncertainty"] for row in fold_rows])
            atomic_json(model_file, saved)
        model_metrics[name] = saved["metrics"]
        fold_results[name] = saved["folds"]
        if task == "raw_score":
            uncertainty_metrics[name] = saved["uncertainty_metrics"]
        if representation != "process_only" and select_serving_parameters:
            serving_parameters[f"best_{name}_params"] = saved["serving_parameters"]
    representation_comparisons = _nested_representation_comparisons(fold_results, task, outer_splits)
    result = {"status": "completed", "protocol_version": PROTOCOL_VERSION,
        "task": task, "model_metrics": model_metrics, "fold_results": fold_results,
        "representation_comparisons": representation_comparisons,
        "baseline_metrics": baseline_metrics, "baseline_fold_results": baseline_fold_results,
        "uncertainty_metrics": uncertainty_metrics,
        "serving_parameters": serving_parameters,
        "serving_selection_scope": "full_data_raw_score_mae_tuning_not_independent_test_performance" if select_serving_parameters else "not_requested",
        "schema_sha256": identity["schema_sha256"], "code_sha256": identity["code_sha256"],
        "validation_population": manifest["validation_population"],
        "split_protocol": manifest["split_protocol"]}
    atomic_json(directory / "results.json", result)
    manifest["status"] = "completed"
    manifest["model_metrics"] = model_metrics
    manifest["baseline_metrics"] = baseline_metrics
    manifest["uncertainty_metrics"] = uncertainty_metrics
    manifest["representation_comparisons"] = representation_comparisons
    atomic_json(manifest_path, manifest)
    return native(result)


def exact_paired_signflip(differences):
    """Enumerate paired sign flips under a sign-exchangeable null.

    Exactness requires the joint differences to be invariant under independent
    sign changes, as with exchangeable paired method outcomes under the null.
    Zero mean alone is insufficient. This is a conditional computational-seed
    comparison on one frozen pool, not randomized laboratory treatment evidence.
    """
    values = np.asarray(differences, float)
    if values.ndim != 1 or not 0 < len(values) <= 20 or not np.isfinite(values).all():
        raise ValueError("Exact paired sign-flip test requires 1 to 20 finite pairs.")
    observed = abs(float(values.mean()))
    extreme = sum(abs(float(np.mean(np.asarray(signs) * values))) >= observed - 1e-12
                  for signs in itertools.product((-1, 1), repeat=len(values)))
    return float(extreme / 2 ** len(values))


def holm_adjust(p_values):
    p = np.asarray(p_values, float)
    if p.ndim != 1 or np.any((p < 0) | (p > 1)) or not np.isfinite(p).all():
        raise ValueError("Holm adjustment requires finite probabilities.")
    order = np.argsort(p, kind="stable")
    adjusted = np.minimum(1., np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    output = np.empty_like(adjusted)
    output[order] = adjusted
    return output.tolist()


def paired_bootstrap_interval(differences, *, seed=42, draws=100000):
    values = np.asarray(differences, float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Bootstrap requires finite matched differences.")
    rng = np.random.default_rng(seed)
    estimates = np.empty(draws)
    for start in range(0, draws, 10000):
        size = min(10000, draws - start)
        estimates[start:start + size] = values[rng.integers(0, len(values), (size, len(values)))].mean(axis=1)
    return np.quantile(estimates, [.025, .975]).tolist()


def _regressor(seed):
    return RandomForestRegressor(**AUXILIARY_REGRESSOR_SETTINGS,
        bootstrap=True, n_jobs=1, random_state=seed)


def _published_scores(Z, y, pool, seed, gamma):
    from lfbo_reference import published_lfbo_design
    indices, labels, weights, metadata = published_lfbo_design(y, gamma)
    if metadata["positive_rows"] == 0:
        return np.zeros(len(pool)), {**metadata, "status": "degenerate_equal_priority"}
    model = RandomForestClassifier(**ACQUISITION_CLASSIFIER_SETTINGS, n_jobs=1,
                                   random_state=int(seed))
    model.fit(Z[indices], labels, sample_weight=weights)
    return model.predict_proba(pool)[:, 1], {**metadata, "status": "published_lfbo"}


def _acquire(method, Z, y, pool, *, seed, gamma, rng):
    if method == "random":
        return rng.random(len(pool)), {"status": "uniform_random"}
    if method == "published_lfbo":
        return _published_scores(Z, y, pool, seed, gamma)
    model = _regressor(seed).fit(Z, y)
    tree_predictions = np.asarray([tree.predict(pool) for tree in model.estimators_])
    mu, spread = tree_predictions.mean(axis=0), tree_predictions.std(axis=0)
    if method == "ei":
        improvement = mu - np.max(y) - .01
        values = np.maximum(improvement, 0.)
        nonzero = spread > 0
        z = improvement[nonzero] / spread[nonzero]
        values[nonzero] = improvement[nonzero] * norm.cdf(z) + spread[nonzero] * norm.pdf(z)
        return values, {"status": "gaussian_ei_ensemble_spread_heuristic", "xi": .01}
    if method == "thompson_tree":
        tree = int(rng.integers(len(tree_predictions)))
        return tree_predictions[tree], {"status": "uniform_tree_draw_heuristic", "tree_index": tree}
    if method in {"legacy_lfbo", "legacy_lfbo_ssl"}:
        from legacy_lfbo_comparator import score_legacy_lfbo
        return score_legacy_lfbo(Z, y, pool, ssl=method == "legacy_lfbo_ssl",
            predictions=(mu, spread), gamma=gamma, pseudo_weight=.3, random_state=seed)
    raise ValueError("Unknown prespecified replay acquisition method.")


def _replay_representation_comparisons(records, seeds, representations, methods):
    """Compare CL+MI and MI under one fixed acquisition and matched initial pools."""
    if not {"cl_mi", "mi"} <= set(representations) or "published_lfbo" not in methods:
        return []
    by_representation = {}
    for representation in ("cl_mi", "mi"):
        rows = [row for row in records if row["representation"] == representation
                and row["method"] == "published_lfbo"]
        by_seed = {row["seed"]: row for row in rows}
        if len(by_seed) != len(rows) or set(by_seed) != set(seeds):
            raise ValueError("Representation replay comparison has missing or duplicate seed records.")
        by_representation[representation] = by_seed
    differences = []
    for seed in seeds:
        left, right = by_representation["cl_mi"][seed], by_representation["mi"][seed]
        pool_hash = left.get("initial_pool_sha256")
        if (not isinstance(pool_hash, str) or len(pool_hash) != 64
                or any(c not in "0123456789abcdef" for c in pool_hash)
                or pool_hash != right.get("initial_pool_sha256")):
            raise ValueError("Representation replay comparison has unmatched initial pools.")
        if any(left[key] != right[key] for key in ("hidden_hit_count", "hidden_pool_size")):
            raise ValueError("Representation replay comparison has unmatched hidden populations.")
        a, b = left["enrichment"], right["enrichment"]
        if a is not None and b is not None and np.isfinite(a) and np.isfinite(b):
            differences.append(float(a) - float(b))
    p_value = exact_paired_signflip(differences) if differences else None
    # This is a separate one-comparison family. Existing method-comparison
    # families retain their original membership and Holm adjustments.
    adjusted = holm_adjust([p_value])[0] if p_value is not None else None
    return [{
        "left_representation": "cl_mi", "right_representation": "mi", "method": "published_lfbo",
        "metric": "enrichment", "difference_definition": "cl_mi_minus_mi",
        "direction": "positive_favors_cl_mi", "pairing": "same_seed_and_same_initial_pool",
        "family": REPLAY_REPRESENTATION_COMPARISON["multiplicity_family"],
        "family_comparisons": 1, "multiplicity_adjustment": "Holm",
        "pairs": len(differences), "total_seeds": len(seeds),
        "status": "complete" if len(differences) == len(seeds) else "incomplete" if differences else "unavailable",
        "mean_enrichment_difference": float(np.mean(differences)) if differences else None,
        "exact_two_sided_signflip_p": p_value, "holm_adjusted_p": adjusted,
        "descriptive_paired_bootstrap_95_interval": paired_bootstrap_interval(differences) if differences else None,
        "inference_contract": dict(REPRESENTATION_SIGNFLIP_INFERENCE),
        "interpretation": "nonsignificance_does_not_establish_equivalence",
        "missing_pair_scope": "differences_describe_seeds_with_both_enrichments_available",
    }]


def run_pool_replay(X_raw, y_raw, groups, schema, output_dir, *,
                    seeds=tuple(42 + 111*i for i in range(10)), initial_size=233,
                    selections=50, representations=("mi", "cl_mi"),
                    methods=("published_lfbo", "ei", "thompson_tree", "random",
                             "legacy_lfbo", "legacy_lfbo_ssl"), gamma=.15):
    """Matched, adaptive finite-pool replay with initial-only representations."""
    X, y, groups = _inputs(X_raw, y_raw, groups, schema)
    if not 2 <= initial_size < len(y) or not 1 <= selections <= len(y) - initial_size:
        raise ValueError("Replay sizes exceed the observed finite pool.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Replay seeds must be distinct.")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(directory, 0o700)
    identity = {"protocol_version": PROTOCOL_VERSION, "matrix_sha256": _matrix_identity(X, y, groups),
        "schema_sha256": digest_json(schema), "code_sha256": digest_json(code_identity()),
        "environment": environment_identity(),
        "contrastive_learning": CONTRASTIVE_POLICY,
        "representation_comparison": REPLAY_REPRESENTATION_COMPARISON,
        "seeds": list(seeds), "initial_size": initial_size, "selections": selections,
        "representations": list(representations), "methods": list(methods), "gamma": gamma,
        "hit_rule": "raw_pxrd_score_greater_than_or_equal_to_7",
        "representation_policy": "fit_initial_observations_then_frozen",
        "candidate_policy": "record_level_without_replacement",
        "replicate_scope": "historical_rows_may_include_replicate_recipes",
        "fallback": "zero_positive_utility_equal_priority",
        "initialization": "numpy_default_rng_choice_without_replacement"}
    manifest_file = directory / "manifest.json"
    if manifest_file.exists() and json.loads(manifest_file.read_text()).get("identity") != native(identity):
        raise ValueError("Replay output directory belongs to different inputs or code.")
    atomic_json(manifest_file, {"status": "running", "identity": identity,
        "environment": environment_identity(), "code_files": code_identity()})
    records = []
    for seed_index, seed in enumerate(seeds):
        initial = np.random.default_rng(seed).choice(len(y), initial_size, replace=False)
        initial_pool_sha256 = digest_json(initial)
        hidden = np.setdiff1d(np.arange(len(y)), initial)
        hidden_hits = int(np.count_nonzero(y[hidden] >= 7))
        prevalence = hidden_hits / len(hidden)
        atomic_json(directory / f"private_initial_{seed}.json", {"initial": initial,
                    "hidden": hidden, "hidden_hits": hidden_hits})
        for representation in representations:
            representation_path = directory / f"private_representation_{representation}_{seed}.npy"
            if representation_path.exists():
                Z = np.load(representation_path, allow_pickle=False)
            else:
                # Class categories define triplets/MI, matching the SI's frozen
                # ordinal representation. Continuous scores drive acquisitions.
                pipeline = _make_pipeline("rf", representation, "ordinal", 0, schema, seed,
                                          directory / "private_transform_cache")
                transform = pipeline[:-1]
                transform.fit(X[initial], score_categories(y[initial]))
                Z = np.asarray(transform.transform(X), dtype=np.float32)
                _atomic_binary(representation_path, lambda stream: np.save(stream, Z, allow_pickle=False))
            if len(Z) != len(X) or not np.isfinite(Z).all():
                raise ValueError("Frozen replay representation is invalid.")
            for method in methods:
                path = directory / f"private_replay_{representation}_{method}_{seed}.json"
                if path.exists():
                    row = json.loads(path.read_text())
                    if row.get("identity_sha256") != digest_json(identity):
                        raise ValueError("Cached replay has mismatched provenance.")
                    if row.get("initial_pool_sha256") != initial_pool_sha256:
                        raise ValueError("Cached replay has a different initial pool.")
                    records.append(row)
                    continue
                observed, remaining = initial.tolist(), hidden.tolist()
                rng = np.random.default_rng(seed + 100000)
                selected, running_hits, diagnostics = [], [], []
                for step in range(selections):
                    priorities, diagnostic = _acquire(method, Z[observed], y[observed], Z[remaining],
                        seed=seed + step, gamma=gamma, rng=rng)
                    priorities = np.asarray(priorities, dtype=float)
                    if priorities.shape != (len(remaining),) or not np.isfinite(priorities).all():
                        raise ValueError("Replay acquisition returned invalid priorities.")
                    tied = np.flatnonzero(priorities == np.max(priorities))
                    choice = int(rng.choice(tied))
                    chosen = remaining.pop(choice)
                    observed.append(chosen)
                    selected.append(chosen)
                    running_hits.append(int(np.count_nonzero(y[selected] >= 7)))
                    diagnostics.append({**diagnostic, "tie_count": len(tied)})
                hits = running_hits[-1]
                row = {"identity_sha256": digest_json(identity), "seed": seed,
                    "initial_pool_sha256": initial_pool_sha256,
                    "representation": representation, "method": method, "selected_indices": selected,
                    "running_hits": running_hits, "hits": hits,
                    "enrichment": float((hits / selections) / prevalence) if prevalence > 0 else None,
                    "exact_random_expected_hits": selections * prevalence,
                    "hidden_hit_count": hidden_hits, "hidden_pool_size": len(hidden),
                    "diagnostics": diagnostics}
                atomic_json(path, row)
                records.append(row)
                atomic_json(directory / "progress.json", {"phase": "pool_replay", "seed_index": seed_index,
                    "seeds": len(seeds), "representation": representation, "method": method})
    summaries = {}
    for representation in representations:
        summaries[representation] = {}
        for method in methods:
            subset = sorted([r for r in records if r["representation"] == representation and r["method"] == method], key=lambda r:r["seed"])
            hits = np.asarray([r["hits"] for r in subset], float)
            enrichment = [r["enrichment"] for r in subset if r["enrichment"] is not None]
            curves = np.asarray([r["running_hits"] for r in subset], float)
            summaries[representation][method] = {
                "replicates": len(subset), "hits_mean": float(hits.mean()),
                "hits_sd": float(hits.std(ddof=1)) if len(hits) > 1 else None,
                "enrichment_mean": float(np.mean(enrichment)) if enrichment else None,
                "enrichment_sd": float(np.std(enrichment, ddof=1)) if len(enrichment) > 1 else None,
                "exact_random_expected_hits_mean": float(np.mean([r["exact_random_expected_hits"] for r in subset])),
                "running_hits_mean": curves.mean(axis=0).tolist(),
                "running_hits_sd": curves.std(axis=0, ddof=1).tolist() if len(curves) > 1 else None,
                "degenerate_equal_priority_steps": sum(d.get("status") == "degenerate_equal_priority" for r in subset for d in r["diagnostics"])}
    comparisons = []
    # Prespecified primary superiority family: published LFBO versus observed
    # random replay, once for each representation. All other contrasts exploratory.
    pairs = [(rep, "published_lfbo", "random", "primary") for rep in representations
             if {"published_lfbo", "random"} <= set(methods)]
    pairs += [(rep, left, right, "exploratory") for rep in representations
              for left, right in [("published_lfbo", "ei"), ("published_lfbo", "thompson_tree"),
                                  ("published_lfbo", "legacy_lfbo"),
                                  ("published_lfbo", "legacy_lfbo_ssl"),
                                  ("legacy_lfbo_ssl", "legacy_lfbo")]
              if {left, right} <= set(methods)]
    for rep, left, right, family in pairs:
        a = {r["seed"]: r["enrichment"] for r in records if r["representation"] == rep and r["method"] == left}
        b = {r["seed"]: r["enrichment"] for r in records if r["representation"] == rep and r["method"] == right}
        matched = [seed for seed in seeds if a.get(seed) is not None and b.get(seed) is not None]
        differences = np.asarray([a[seed] - b[seed] for seed in matched])
        comparisons.append({"representation": rep, "left": left, "right": right, "family": family,
            "pairs": len(matched), "mean_enrichment_difference": float(differences.mean()) if len(differences) else None,
            "exact_two_sided_signflip_p": exact_paired_signflip(differences) if len(differences) else None,
            "descriptive_paired_bootstrap_95_interval": paired_bootstrap_interval(differences) if len(differences) else None,
            "inference_contract": dict(SIGNFLIP_INFERENCE),
            "interpretation": "nonsignificance_does_not_establish_equivalence"})
    for family in ("primary", "exploratory"):
        subset = [r for r in comparisons if r["family"] == family and r["exact_two_sided_signflip_p"] is not None]
        for row, adjusted in zip(subset, holm_adjust([r["exact_two_sided_signflip_p"] for r in subset])):
            row["holm_adjusted_p"] = adjusted
    representation_comparisons = _replay_representation_comparisons(records, seeds, representations, methods)
    result = {"status": "completed", "identity": identity, "summaries": summaries,
        "representation_comparisons": representation_comparisons,
        "comparisons": comparisons, "scope": "adaptive_replay_of_historical_records_not_prospective_laboratory_validation",
        "inference_contract": dict(SIGNFLIP_INFERENCE),
        "bootstrap_scope": "descriptive_pair_resampling_not_multiplicity_adjusted",
        "uncertainty_scope": "replicate_variation_not_prediction_intervals"}
    atomic_json(directory / "results.json", result)
    atomic_json(manifest_file, {"status": "completed", "identity": identity,
        "environment": environment_identity(), "code_files": code_identity()})
    return native(result)


def _validate_prepared_analysis_receipt(payload, identity):
    """Bind validation rows to the same documented input policies as serving."""
    from training_eligibility import TRAINING_ELIGIBILITY_POLICY_VERSION
    from data_processing import SOLVENT_FRACTION_PRECISION_POLICY

    receipt = payload.get("analysis_receipt")
    manifest = payload.get("input_manifest", {})
    merged = payload["df_merged"]
    if (not isinstance(receipt, dict) or receipt.get("schema_version") != 1
            or receipt.get("source_data_sha256") != identity.get("data_sha256")
            or payload.get("analysis_receipt_sha256") != digest_json(receipt)
            or manifest.get("analysis_receipt_sha256") != digest_json(receipt)
            or receipt.get("analysis_records") != len(merged)
            or receipt.get("scored_records") != len(payload["y"])
            or receipt.get("analysis_record_ids_sha256") != digest_json(merged["experiment_id"].astype(str).tolist())):
        raise ValueError("Validation input analysis receipt is inconsistent.")
    eligibility = receipt.get("training_eligibility", {})
    counts = [eligibility.get(key) for key in ("source_records", "eligible_records", "excluded_records")]
    unscored = manifest.get("unscored_rows_excluded")
    if (any(type(value) is not int or value < 0 for value in counts)
            or type(unscored) is not int or unscored < 0
            or counts[0] != counts[1] + counts[2] or counts[1] - unscored != len(merged)
            or eligibility.get("policy_version") != TRAINING_ELIGIBILITY_POLICY_VERSION
            or eligibility.get("selection_used_outcomes") is not False
            or eligibility.get("raw_records_preserved") is not True
            or manifest.get("source_records") != counts[0]
            or manifest.get("eligible_records") != counts[1]):
        raise ValueError("Validation input training eligibility is inconsistent.")
    precision = receipt.get("solvent_fraction_precision")
    if (not isinstance(precision, dict)
            or precision.get("policy") != SOLVENT_FRACTION_PRECISION_POLICY
            or precision.get("rows_examined") != len(merged)
            or precision.get("source_records_modified") is not False):
        raise ValueError("Validation input solvent precision receipt is inconsistent.")
    expected_scores = validate_pxrd_scores(merged["pxrd_score"], allow_missing=False)
    if not np.array_equal(expected_scores, payload["y"]):
        raise ValueError("Validation input outcomes disagree with recorded analysis rows.")


def prepare_validation_inputs(data_file, output_dir):
    """Build outcome-independent descriptors once; fit no learned transform."""
    from data_processing import load_data, add_solvent_cosmo_features, build_inventory, merge_data, fix_missingness
    from feature_assembly import assemble_features
    from scientific_contracts import canonical_chemistry_groups
    from scientific_provenance import input_identity, completed_input_identity
    from training_eligibility import training_eligibility_view
    import joblib
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    identity = input_identity(data_file)
    cache = directory / "private_raw_inputs.joblib"
    if cache.exists():
        payload = joblib.load(cache)
        if payload.get("identity") == identity:
            _inputs(payload["X"], payload["y"], payload["groups"], payload["schema"])
            saved_manifest = payload.get("input_manifest")
            if not isinstance(saved_manifest, dict):
                raise ValueError("Cached validation input lacks its recoverable manifest.")
            if (saved_manifest.get("schema_sha256") != digest_json(payload["schema"])
                    or saved_manifest.get("records") != len(payload["y"])
                    or saved_manifest.get("features") != payload["X"].shape[1]):
                raise ValueError("Cached validation input manifest disagrees with its raw matrix or schema.")
            _validate_prepared_analysis_receipt(payload, identity)
            manifest_path = directory / "input_manifest.json"
            if manifest_path.exists() and json.loads(manifest_path.read_text()) != native(saved_manifest):
                raise ValueError("Validation input manifest disagrees with its private cache.")
            atomic_json(directory / "private_feature_schema.json", payload["schema"])
            atomic_json(directory / "private_analysis_receipt.json", payload["analysis_receipt"])
            atomic_json(manifest_path, saved_manifest)
            return payload
        raise ValueError("Existing validation input cache belongs to different data or code.")
    source = load_data(data_file)
    df, eligibility_receipt = training_eligibility_view(source)
    valid = np.isfinite(np.asarray(validate_pxrd_scores(df["pxrd_score"], allow_missing=True), float))
    raw_scored = df.loc[valid].reset_index(drop=True)
    with_cosmo = add_solvent_cosmo_features(raw_scored)
    precision_receipt = with_cosmo.attrs.get("solvent_fraction_precision")
    inventory = build_inventory(with_cosmo)
    merged = fix_missingness(merge_data(with_cosmo, inventory))
    assembled, schema = assemble_features(merged, inventory, return_metadata=True)
    X, merged = assembled[:2]
    y = np.asarray(validate_pxrd_scores(merged["pxrd_score"], allow_missing=False), float)
    groups, keys = canonical_chemistry_groups(merged)
    _inputs(X, y, groups, schema)
    identity = completed_input_identity(data_file, identity)
    analysis_receipt = {
        "schema_version": 1, "source_data_sha256": identity["data_sha256"],
        "training_eligibility": eligibility_receipt,
        "solvent_fraction_precision": precision_receipt,
        "analysis_records": len(merged), "scored_records": len(y),
        "analysis_record_ids_sha256": digest_json(merged["experiment_id"].astype(str).tolist()),
    }
    input_manifest = {**identity, "schema_sha256": digest_json(schema),
        "records": len(y), "features": X.shape[1], "groups": len(keys),
        "source_records": len(source), "eligible_records": len(df),
        "unscored_rows_excluded": int((~valid).sum()),
        "analysis_receipt_sha256": digest_json(analysis_receipt),
        "raw_score_histogram": {str(i): int((y == i).sum()) for i in range(10)}}
    payload = {"identity": identity, "X": X, "y": y, "groups": groups, "schema": schema,
               "df_merged": merged, "group_keys": keys, "df_inventory": inventory,
               "input_manifest": input_manifest,
               "analysis_receipt": analysis_receipt,
               "analysis_receipt_sha256": digest_json(analysis_receipt)}
    _validate_prepared_analysis_receipt(payload, identity)
    _atomic_binary(cache, lambda stream: joblib.dump(payload, stream))
    atomic_json(directory / "private_feature_schema.json", schema)
    atomic_json(directory / "private_analysis_receipt.json", analysis_receipt)
    atomic_json(directory / "input_manifest.json", input_manifest)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--mode", choices=["features", "classification", "regression", "replay", "all"], default="all")
    args = parser.parse_args(argv)
    protocol = json.loads(Path(args.protocol).read_text())
    validate_protocol(protocol)
    if protocol.get("source_data_sha256") and file_digest(args.data_file) != protocol["source_data_sha256"]:
        raise ValueError("Publication input does not match the frozen source identity.")
    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    protocol_copy = directory / "protocol.json"
    if protocol_copy.exists() and json.loads(protocol_copy.read_text()) != protocol:
        raise ValueError("Output directory has another frozen protocol.")
    atomic_json(protocol_copy, protocol)
    payload = prepare_validation_inputs(args.data_file, directory)
    X, y, groups, schema = (payload[k] for k in ("X", "y", "groups", "schema"))
    results = {"input": json.loads((directory / "input_manifest.json").read_text())}
    for mode, task in (("classification", "ordinal"), ("regression", "raw_score")):
        if args.mode in {mode, "all"}:
            specification = protocol["nested_validation"]
            results[mode] = run_nested_validation(X, y, groups, schema, directory / mode,
                seed=specification["seed"], outer_splits=specification["outer_splits"],
                inner_splits=specification["inner_splits"],
                families=tuple(specification["families"]),
                representations=tuple(specification["representations"]),
                include_process_baseline=specification["include_process_only_rf_baseline"], task=task,
                select_serving_parameters=task == "raw_score")
    if args.mode in {"replay", "all"}:
        specification = protocol["pool_replay"]
        results["replay"] = run_pool_replay(X, y, groups, schema, directory / "replay",
            seeds=tuple(specification["seeds"]), initial_size=specification["initial_size"],
            selections=specification["selections"], representations=tuple(specification["representations"]),
            methods=tuple(specification["methods"]), gamma=specification["gamma"])
    atomic_json(directory / f"{args.mode}_summary.json", results)
    atomic_json(directory / "job_status.json", {"status": "completed", "mode": args.mode})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
