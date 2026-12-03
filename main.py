"""
LVMOF-Surrogate: MOF Synthesis Prediction Pipeline
Entry point - orchestrates data loading, featurization, dimensionality reduction,
model training, evaluation, and Bayesian Optimization.

Usage:
    python main.py                          # classification pipeline (with Optuna tuning)
    python main.py --skip-tuning            # re-evaluate with existing hyperparams, no Optuna
    python main.py --bo --bo-mode simulate  # BO simulation
    python main.py --bo --bo-mode recommend --bo-precursor SMILES --bo-linker SMILES
"""

import argparse
import os
import joblib
import numpy as np
import optuna

import pandas as pd


from config import (COLMAP, N_CLUSTERS, RANDOM_STATE, XGB_TUNED_KEYS,
                    BO_N_ITERATIONS, BO_BATCH_SIZE, BO_DIVERSITY_LAMBDA, BO_INIT_FRACTION,
                    BO_LFBO_GAMMA, BO_CHECKPOINT_DIR, BO_DEFAULT_SURROGATE,
                    BO_DEFAULT_ACQUISITION, BO_CONTROLLABLE_PARAMS,
                    BO_HIT_THRESHOLD, BO_TAIL_WEIGHT_ENABLED, BO_TAIL_WEIGHT_ALPHA,
                    BO_TAIL_WEIGHT_THRESHOLD, BO_TAIL_WEIGHT_MIN_FREQ,
                    TARGET_METALS, METAL_BLOCK_DIM, COLIGAND_BLOCK_DIM,
                    COMPLEX_BLOCK_DIM, TOTAL_VOLUME_ML,
                    BO_LFBO_ADAPTIVE_GAMMA, BO_LINKER_UMOL_BOUNDS,
                    BO_EI_XI)

from data_processing import (load_data, build_inventory, merge_data,
                              run_process_variable_audit, fix_missingness,
                              add_solvent_cosmo_features)
from feature_assembly import (assemble_features, build_feature_catalog,
                               build_discrete_mask,
                               build_chemberta_block, build_g14_features,
                               build_ttp_features, build_linker_extra_features,
                               build_halide_block, build_drfp_block,
                               build_soap_block, build_mordred_rac_features,
                               build_precursor_full_block,
                               build_physicochem_features, build_tep_features,
                               build_steric_features)
from featurization import get_metal_descriptors, lookup_metal_descriptors
from dimensionality import (prepare_labels, remap_score, apply_variance_threshold,
                             apply_variance_threshold_no_kmeans,
                             build_umap_embedding, select_kmeans_groups,
                             run_mi_diagnostic, plot_mi_cliff,
                             build_process_interactions,
                             assemble_cv_matrix, remove_correlated_features,
                             RepeatedStratifiedGroupKFold)
from models import (scoring_ordinal, FrankHallOrdinalClassifier,
                    make_rf_pipe, make_xgb_pipe,
                    make_rf_pipe_cl_only, make_xgb_pipe_cl_only)
from pipeline import (objective_xgb, objective_rf, progress_callback,
                      objective_xgb_cl_mi, objective_rf_cl_mi,
                      objective_xgb_cl_only, objective_rf_cl_only,
                      eval_pipe)
from evaluation import (plot_roc_prc, plot_learning_curves,
                         plot_confusion_matrices, plot_top_k_precision,
                         run_shap_featurized,
                         _patch_xgb_base_score_for_shap)
import random
import torch

# -- Global reproducibility seed ---
SEED = RANDOM_STATE
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("CUDA available :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU            :", torch.cuda.get_device_name(0))
# ---

CHECKPOINT_DIR = "checkpoints"
DATA_CKPT      = os.path.join(CHECKPOINT_DIR, "data.pkl")
PARAMS_CKPT    = os.path.join(CHECKPOINT_DIR, "best_params.pkl")
FEATURES_CKPT  = os.path.join(CHECKPOINT_DIR, "features.pkl")
OPTUNA_DB      = f"sqlite:///{CHECKPOINT_DIR}/optuna.db"


def _trace_feature_names_through_pipeline(pipeline, X_names):
    """Best-effort trace of which X_names survive preprocessing before the tree.

    Mirrors VT / MI support masks. TripletTrainer embedding columns (when
    concat_original=True) are appended with generic ``CL_emb_{i}`` labels;
    cl-only pipelines produce pure ``CL_emb_{i}`` labels. Returns a list of
    length equal to the tree's input feature count, or None if tracing fails.
    """
    try:
        names = list(X_names)
        for step_name, step in pipeline.steps:
            cls = type(step).__name__
            if cls in ("RandomForestRegressor", "XGBRegressor"):
                break
            if hasattr(step, "get_support"):
                mask = step.get_support()
                if len(mask) == len(names):
                    names = [n for n, k in zip(names, mask) if bool(k)]
            elif cls == "TripletTrainer":
                emb_dim = getattr(step, "embedding_dim", 0) or 0
                if getattr(step, "concat_original", True):
                    names = list(names) + [f"CL_emb_{i}" for i in range(emb_dim)]
                else:
                    names = [f"CL_emb_{i}" for i in range(emb_dim)]
        return names
    except Exception:
        return None


def _shap_for_batch(surrogate, X_candidates, batch_indices, X_names,
                     candidates_df, top_n=6):
    """Compute SHAP feature attributions for the selected batch rows.

    Returns a list of dicts {rank, pxrd_predicted, contributions:[{name,
    shap_value, feature_value}, ...]} or None if SHAP isn't available / fails.
    """
    try:
        import shap
        from sklearn.ensemble import RandomForestRegressor
        from xgboost import XGBRegressor
    except Exception:
        return None

    try:
        pipeline = surrogate.pipeline
        batch_idx = list(batch_indices)
        selected_rows = (X_candidates.iloc[batch_idx] if hasattr(X_candidates, "iloc")
                         else X_candidates[batch_idx])
        X_raw_batch = np.asarray(selected_rows)
        Xt_batch = surrogate._transform_features(X_raw_batch)
        reg = None
        for _, step in pipeline.steps:
            if isinstance(step, (RandomForestRegressor, XGBRegressor)):
                reg = step
                break
        if reg is None:
            return None

        traced = _trace_feature_names_through_pipeline(pipeline, X_names)
        if traced is None or len(traced) != Xt_batch.shape[1]:
            traced = [f"feat_{i}" for i in range(Xt_batch.shape[1])]

        _patch_xgb_base_score_for_shap(reg)
        explainer = shap.TreeExplainer(reg)
        sv = explainer.shap_values(Xt_batch)
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[..., -1]

        out = []
        for row_i, cand_i in enumerate(batch_idx):
            contribs = np.asarray(sv[row_i], dtype=float)
            order = np.argsort(-np.abs(contribs))[:top_n]
            entries = []
            for j in order:
                name = traced[j] if j < len(traced) else f"feat_{j}"
                raw_val = None
                # Only the original X_names slots have a meaningful raw value;
                # post-MI traced columns that map to an original slot do, others
                # (CL embeddings, synthetic) leave raw_val=None.
                if name in X_names:
                    try:
                        col = X_names.index(name)
                        raw_val = float(X_raw_batch[row_i, col])
                    except Exception:
                        raw_val = None
                entries.append({
                    "name":          str(name),
                    "shap_value":    float(contribs[j]),
                    "feature_value": raw_val,
                })
            # Resolve human-friendly row descriptor from the candidates DataFrame.
            row_desc = {}
            if candidates_df is not None:
                for c in ("temperature_k", "equivalents", "linker_conc",
                          "metal_over_linker_ratio", "phi_1",
                          "solvent_1", "solvent_2"):
                    if c in candidates_df.columns:
                        try:
                            row_desc[c] = candidates_df.iloc[cand_i][c]
                        except Exception:
                            pass
            out.append({
                "rank":          row_i + 1,
                "contributions": entries,
                "row_descriptor": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else str(v))
                                    for k, v in row_desc.items()},
            })
        return out
    except Exception as e:
        print(f"  [SHAP] Skipped batch explanation: {type(e).__name__}: {e}")
        return None


def _feature_layout_hash(X_names, X_groups, n_features):
    """Stable hash of (X_names, X_groups, n_features) for checkpoint consistency.

    Any change in feature ordering or count invalidates the positional
    assumptions that NeighborhoodTemplateSelector and CandidateFeaturizer rely
    on; compare this hash across checkpoints to detect the mismatch explicitly
    instead of silently falling back to a positional chemistry/process split.
    """
    import hashlib
    payload = "|".join([
        str(int(n_features)),
        ",".join(map(str, X_names or [])),
        ",".join(map(str, X_groups or [])),
    ])
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _load(path, *, mmap_mode=None):
    if os.path.exists(path):
        print(f"[checkpoint] loading {path}")
        return joblib.load(path) if mmap_mode is None else joblib.load(path, mmap_mode=mmap_mode)
    return None


def _prepare_scored_raw_features(merged, raw_features, *, block_bytes=16 * 1024 * 1024):
    """Filter scored rows without a raw-width in-memory copy; preserve C order."""
    import mmap
    from bo_core import _bounded_empty
    from scientific_contracts import validate_pxrd_scores

    X = np.asarray(raw_features, dtype=float)
    scores = validate_pxrd_scores(merged["pxrd_score"], allow_missing=True)
    if X.ndim != 2 or len(X) != len(scores):
        raise ValueError("Feature rows and target rows differ.")
    mask = np.isfinite(scores)
    if not mask.any():
        raise ValueError("No scored records are available for training.")
    if mask.all() and X.flags.c_contiguous:
        # Every row is already eligible and in the required reduction order.
        # Keep the existing float64 storage, including a read-only memmap.
        return X, scores.astype(int), mask
    result = _bounded_empty((int(mask.sum()), X.shape[1]), dtype=float)
    columns = max(1, int(block_bytes) // max(len(X) * np.dtype(float).itemsize, 1))
    written = 0
    for start in range(0, X.shape[1], columns):
        stop = min(start + columns, X.shape[1])
        result[:, start:stop] = X[:, start:stop][mask]
        written += len(result) * (stop - start) * result.dtype.itemsize
        if isinstance(result, np.memmap) and written >= 64 * 1024 * 1024:
            result.flush()
            if hasattr(result._mmap, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
                result._mmap.madvise(mmap.MADV_DONTNEED)
            written = 0
    if isinstance(result, np.memmap):
        result.flush()
        if hasattr(result._mmap, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
            result._mmap.madvise(mmap.MADV_DONTNEED)
    if not result.flags.c_contiguous:
        raise RuntimeError("Scored raw feature matrix must preserve C row order.")
    return result, scores[mask].astype(int), mask


def _neighborhood_similarity_max(selector, template_row, training, chemistry_mask):
    """Reuse the selector's exact full-population cosine maximum when present."""
    value = getattr(selector, "metadata_", {}).get("max_feature_similarity")
    if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
        return float(value)
    # Older selector implementations and independent test doubles lack this
    # diagnostic. Preserve the established full-population calculation.
    from bo_featurize import chemistry_similarity_to_training
    return chemistry_similarity_to_training(template_row, training, chemistry_mask=chemistry_mask)


def _log_recommend_phase(phase, matrix=None):
    """Emit numeric resource diagnostics without chemistry or dataset values."""
    import time
    try:
        import resource
        peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        with open("/proc/self/statm", encoding="ascii") as fh:
            resident_pages = int(fh.read().split()[1])
        rss_mib = resident_pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 ** 2)
        usage = f" rss_mib={rss_mib:.1f} peak_mib={peak_mib:.1f}"
    except (ImportError, OSError, ValueError, IndexError):
        usage = ""
    dimensions = (f" rows={matrix.shape[0]} columns={matrix.shape[1]}"
                  if matrix is not None else "")
    print(f"[recommend_resource] time={time.time():.3f} phase={phase}"
          f"{usage}{dimensions}", flush=True)


def _featurize_data(data_path=None):
    """Compatibility view of raw data with outcome-independent chemistry groups."""
    from data_processing import canonical_chemistry_groups
    X, y_raw, y, merged, mask, _ = _featurize_fresh(data_path)
    cached_schema = _load(os.path.join(CHECKPOINT_DIR, "feature_schema.pkl"))
    schema = cached_schema["schema"]
    groups, _ = canonical_chemistry_groups(merged.loc[mask].reset_index(drop=True))
    # Cross-validation is constructed by publication_validation inside each
    # outer training split, never by globally supervised grouping.
    return (X, y, groups, None, None, schema["feature_names"], schema["feature_groups"],
            np.asarray(schema["discrete_mask"], dtype=bool),
            np.asarray(schema["discrete_mask"], dtype=bool), None)


def main(data_path=None, skip_tuning=False):
    """Refresh raw inputs or run fresh nested validation and serving selection.

    Historical nonnested figures are not regenerated or promoted as validation
    of the corrected scientific implementation.
    """
    from datetime import datetime, timezone
    import uuid
    from data_processing import canonical_chemistry_groups
    from scientific_provenance import SCIENCE_VERSION, digest_json, atomic_json, atomic_joblib
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    X, y_raw, y_class, merged, mask, _ = _featurize_fresh(data_path)
    prepared = _load(os.path.join(CHECKPOINT_DIR, "feature_schema.pkl"))
    schema, provenance = prepared["schema"], prepared["provenance"]
    groups, group_keys = canonical_chemistry_groups(merged.loc[mask].reset_index(drop=True))
    atomic_joblib(DATA_CKPT, {"schema_version": SCIENCE_VERSION, "provenance": provenance,
                 "X_cv": X, "y": y_class, "y_raw": y_raw, "groups": groups,
                 "X_names": schema["feature_names"], "X_groups": schema["feature_groups"],
                 "discrete_mask": schema["discrete_mask"], "feature_schema": schema,
                 "feature_layout_hash": digest_json(schema)})
    if skip_tuning:
        print("Raw features refreshed. Recommendation models fit current data per request.")
        print("No independent validation claim or legacy evaluation plot was generated.")
        return {"status": "features_refreshed", "validation_status": "not_run", "provenance": provenance}
    from publication_validation import run_nested_validation, PROTOCOL_VERSION
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:12]
    output_dir = os.path.join("docs", "validation", run_id)
    classification = run_nested_validation(X, y_raw, groups, schema,
        os.path.join(output_dir, "classification"), seed=RANDOM_STATE,
        task="ordinal", select_serving_parameters=False)
    regression = run_nested_validation(X, y_raw, groups, schema,
        os.path.join(output_dir, "regression"), seed=RANDOM_STATE,
        task="raw_score", select_serving_parameters=True)
    result = {**classification, "protocol_version": PROTOCOL_VERSION,
              "regression_metrics": regression.get("model_metrics", {}),
              "regression_representation_comparisons": regression.get("representation_comparisons", []),
              "uncertainty_metrics": regression.get("uncertainty_metrics", {}),
              "regression_baseline_metrics": regression.get("baseline_metrics", {}),
              "serving_parameters": regression.get("serving_parameters", {}),
              "serving_selection_scope": regression.get("serving_selection_scope")}
    atomic_json(os.path.join(output_dir, "app_validation_summary.json"), {
        "status": "completed", "protocol_version": PROTOCOL_VERSION,
        "provenance": provenance, "schema_sha256": digest_json(schema),
        "model_metrics": result.get("model_metrics", {}),
        "regression_metrics": result["regression_metrics"],
        "representation_comparisons": classification.get("representation_comparisons", []),
        "regression_representation_comparisons": result["regression_representation_comparisons"],
        "uncertainty_metrics": result["uncertainty_metrics"],
        "baseline_metrics": classification.get("baseline_metrics", {}),
        "regression_baseline_metrics": result["regression_baseline_metrics"],
        "validation_population": "withheld_canonical_precursor_linker_groups",
        "split_protocol": "nested_grouped_3_outer_3_inner", "seed": RANDOM_STATE,
        "scope": "Archived unweighted-model diagnostics; no automatic serving interval guarantee.",
    })
    serving = regression.get("serving_parameters")
    if serving:
        atomic_joblib(PARAMS_CKPT, {**serving, "provenance": provenance, "schema_sha256": digest_json(schema),
                     "science_version": SCIENCE_VERSION, "selection_run": run_id})
    atomic_json(os.path.join(output_dir, "serving_source.json"),
                {"provenance": provenance, "schema_sha256": digest_json(schema),
                 "serving_parameters_saved": bool(serving), "validation_run": run_id})
    print(f"Fresh nested evaluation saved to {output_dir}.")
    return result

# -- Bayesian Optimization ---

def _load_bo_data(data_path=None):
    """Load featurized data for BO simulate/batch modes.

    Always reflects the current data file - new experiments are picked up
    automatically.  Results are cached in checkpoints/features.pkl and only
    recomputed when the data file changes.
    """
    X_cv, y_raw, y_remapped, df_merged, mask, _ = _featurize_fresh(data_path)
    return X_cv, y_raw, y_remapped, df_merged, mask


def _load_n_chem_features():
    """Legacy compatibility: corrected pipelines receive an explicit raw schema."""
    return None


def _data_file_fingerprint(data_path):
    """Content fingerprint; changes are detected even with identical stat metadata."""
    from scientific_provenance import file_digest
    return file_digest(data_path)


def _featurize_fresh(data_path=None):
    """Return verified raw features and regenerate their disposable schema views."""
    from config import DATA_FILE_PATH
    from scientific_provenance import (input_identity, completed_input_identity, SCIENCE_VERSION,
                                       digest_json, atomic_json, atomic_joblib, validated_feature_bundle,
                                       archive_legacy_feature_cache)
    from feature_assembly import assemble_raw_features_bounded
    from training_eligibility import training_eligibility_view
    import gc

    def publish_companions(bundle):
        atomic_joblib(os.path.join(CHECKPOINT_DIR, "feature_schema.pkl"), {
            "schema": bundle["feature_schema"], "df_inventory": bundle["df_inventory"],
            "provenance": bundle["provenance"], "bundle_version": bundle["bundle_version"],
            "feature_schema_sha256": bundle["feature_schema_sha256"],
            "analysis_receipt": bundle.get("analysis_receipt"),
            "analysis_receipt_sha256": bundle.get("analysis_receipt_sha256")})
        atomic_json(os.path.join(CHECKPOINT_DIR, "feature_schema.json"), bundle["feature_schema"])

    def result(bundle):
        return (bundle["X_cv"], bundle["y_raw"], bundle["y_remapped"],
                bundle["df_merged"], bundle["mask"], bundle["feature_schema"]["process_columns"])

    resolved_path = data_path or DATA_FILE_PATH
    identity = input_identity(resolved_path)
    cached = _load(FEATURES_CKPT, mmap_mode="r")
    if isinstance(cached, dict) and cached.get("schema") == "v2_no_kmeans":
        archive_legacy_feature_cache(FEATURES_CKPT, cached)
        print("[features] Preserved legacy feature cache; regenerating verified raw features.")
        del cached
        cached = None
        gc.collect()
    if cached is not None and (not isinstance(cached, dict)
            or not isinstance(cached.get("schema"), str)
            or not isinstance(cached.get("provenance"), dict)):
        raise ValueError("Raw feature cache is not an identifiable scientific bundle.")
    if (cached is not None and cached.get("schema") == SCIENCE_VERSION
            and cached.get("provenance") == identity):
        validated_feature_bundle(cached, provenance=identity)
        publish_companions(cached)
        return result(cached)
    del cached
    gc.collect()
    df = load_data(resolved_path)
    df, eligibility_receipt = training_eligibility_view(df)
    print(f"[features] Training eligibility: source={eligibility_receipt['source_records']} "
          f"eligible={eligibility_receipt['eligible_records']} "
          f"excluded={eligibility_receipt['excluded_records']}; source records preserved.")
    df = add_solvent_cosmo_features(df)
    precision_receipt = df.attrs.get("solvent_fraction_precision")
    inventory = build_inventory(df)
    merged = fix_missingness(merge_data(df, inventory))
    X_final, merged, schema = assemble_raw_features_bounded(merged, inventory)
    X_raw, y_raw, mask = _prepare_scored_raw_features(merged, X_final)
    # The assembly mapping is no longer needed once the scored C-order view
    # exists. If both views share storage, X_raw retains the required owner.
    del X_final
    y_raw = np.asarray(y_raw, dtype=float)
    schema = dict(schema)
    names = list(schema["feature_names"])
    groups = list(schema["feature_groups"])
    discrete = np.asarray(schema["discrete_mask"])
    if (not (len(names) == len(groups) == len(discrete) == X_raw.shape[1])
            or len(set(names)) != len(names) or discrete.dtype != bool):
        raise ValueError("Raw feature schema must contain unique ordered names and aligned boolean types.")
    schema["feature_names"], schema["feature_groups"], schema["discrete_mask"] = names, groups, discrete
    y_remapped = np.array([remap_score(score) for score in y_raw])
    identity = completed_input_identity(resolved_path, identity)
    analysis_receipt = {
        "schema_version": 1, "source_data_sha256": identity["data_sha256"],
        "training_eligibility": eligibility_receipt,
        "solvent_fraction_precision": precision_receipt,
        "analysis_records": len(merged), "scored_records": len(y_raw),
        "analysis_record_ids_sha256": digest_json(merged["experiment_id"].astype(str).tolist()),
    }
    payload = {"schema": SCIENCE_VERSION, "bundle_version": 1, "provenance": identity,
               "X_cv": X_raw, "y_raw": y_raw, "y_remapped": y_remapped,
               "df_merged": merged, "mask": mask, "feature_schema": schema,
               "feature_schema_sha256": digest_json(schema), "df_inventory": inventory,
               "analysis_receipt": analysis_receipt,
               "analysis_receipt_sha256": digest_json(analysis_receipt),
               "process_cols_present": list(schema["process_columns"])}
    validated_feature_bundle(payload, provenance=identity)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    from smiles_cache import get_smiles_cache
    get_smiles_cache().flush()
    # This complete bundle is authoritative. An interruption while writing a
    # companion is recovered from this verified payload on the next request.
    atomic_joblib(FEATURES_CKPT, payload)
    publish_companions(payload)
    print(f"[features] Raw matrix: {X_raw.shape}; train-only transforms are in each pipeline.")
    del payload, X_raw
    gc.collect()
    cached = _load(FEATURES_CKPT, mmap_mode="r")
    validated_feature_bundle(cached, provenance=identity)
    return result(cached)


def _resolve_surrogate(surrogate_name, params, ranking_target=False,
                       n_chem_features=None, *, discrete_mask=None, seed=RANDOM_STATE):
    """Create a RegressionSurrogate from surrogate name + hyperparams.

    Uses fresh raw-score MAE tuning only when its data, code, dependency and
    raw-schema identities match. Otherwise the declared default settings apply.
    All learned preprocessing remains inside the fitted pipeline.
    """
    metadata = _load(os.path.join(CHECKPOINT_DIR, "feature_schema.pkl")) or {}
    if discrete_mask is None:
        if not metadata or "schema" not in metadata:
            raise ValueError("An explicit raw feature schema is required to build a surrogate.")
        discrete_mask = np.asarray(metadata["schema"]["discrete_mask"], dtype=bool)
    from scientific_provenance import validated_parameter_checkpoint, SURROGATE_PARAMETER_KEYS
    params, parameter_selection = validated_parameter_checkpoint(
        params, schema=metadata.get("schema"), provenance=metadata.get("provenance"),
        surrogate_name=surrogate_name)
    target_mode = "rank" if ranking_target else "raw_score"
    from models import (make_rf_regressor_pipe, make_xgb_regressor_pipe,
                        make_rf_regressor_pipe_cl_only, make_xgb_regressor_pipe_cl_only)
    from bo_core import (RegressionSurrogate, XGBoostBootstrapEnsemble,
                         RankingRegressionSurrogate)

    _RF_FALLBACK = {"n_estimators": 300, "max_depth": 10,
                    "min_samples_split": 5, "min_samples_leaf": 3, "max_features": "sqrt"}
    _XGB_FALLBACK = {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05,
                     "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5,
                     "gamma": 0.1, "reg_alpha": 1.0, "reg_lambda": 5.0}

    # Pick the right hyperparams checkpoint key for each variant
    param_key = SURROGATE_PARAMETER_KEYS.get(surrogate_name)
    is_rf = surrogate_name.startswith("rf")
    fallback = _RF_FALLBACK if is_rf else _XGB_FALLBACK
    hp = params.get(param_key, fallback) if param_key else fallback

    cl_only = surrogate_name.endswith("cl_only")
    with_cl = "cl_mi" in surrogate_name

    SurrClass = RankingRegressionSurrogate if ranking_target else RegressionSurrogate
    if is_rf:
        if cl_only:
            pipe = make_rf_regressor_pipe_cl_only(hp,
                                                  n_chem_features=n_chem_features, discrete_mask=discrete_mask,
                                                  target_mode=target_mode, seed=seed)
        else:
            pipe = make_rf_regressor_pipe(hp, with_cl=with_cl,
                                          n_chem_features=n_chem_features, discrete_mask=discrete_mask,
                                                  target_mode=target_mode, seed=seed)
        surr = SurrClass(pipe, model_type="rf")
        surr.parameter_selection_ = parameter_selection
        return surr
    else:
        if cl_only:
            pipe = make_xgb_regressor_pipe_cl_only(hp,
                                                   n_chem_features=n_chem_features, discrete_mask=discrete_mask,
                                                  target_mode=target_mode, seed=seed)
        else:
            pipe = make_xgb_regressor_pipe(hp, with_cl=with_cl,
                                           n_chem_features=n_chem_features, discrete_mask=discrete_mask,
                                                  target_mode=target_mode, seed=seed)
        surr = SurrClass(pipe, model_type="xgb")
        surr.bootstrap_ensemble = XGBoostBootstrapEnsemble(hp, random_state=seed)
        surr.parameter_selection_ = parameter_selection
        return surr










def run_bo(args):
    """Run Bayesian Optimization in the specified mode."""
    from bo_core import BOLoop, BOCheckpointer, RegressionSurrogate
    from bo_metrics import (SimulationMetrics, plot_convergence, plot_average_score,
                            plot_topk_curves, plot_af_ef_comparison,
                            save_simulation_results, save_full_history,
                            plot_simple_regret, compute_surrogate_calibration,
                            plot_calibration)

    from config import BO_OPTIONAL_PARAMS

    print("\n" + "=" * 70)
    print("  BAYESIAN OPTIMIZATION")
    print("=" * 70)

    controllable = list(BO_CONTROLLABLE_PARAMS.keys())
    if args.bo_include_mlr:
        controllable += list(BO_OPTIONAL_PARAMS.keys())
    print(f"  Controllable params: {controllable}")

    X_cv, y_raw, y_remapped, df_merged, mask = _load_bo_data(args.data)

    ck_params = _load(PARAMS_CKPT) or {}
    surrogate = _resolve_surrogate(args.bo_surrogate, ck_params,
                                   ranking_target=args.bo_ranking_target)

    bo = BOLoop(
        surrogate=surrogate,
        acquisition_name=args.bo_acquisition,
        batch_strategy=args.bo_batch_strategy,
        batch_size=args.bo_batch_size,
        n_iterations=args.bo_iterations,
        random_state=RANDOM_STATE,
        lfbo_adaptive_gamma=BO_LFBO_ADAPTIVE_GAMMA,
    )

    checkpointer = BOCheckpointer()

    from bo_core import compute_chemistry_groups
    groups, group_names = compute_chemistry_groups(df_merged.loc[mask].reset_index(drop=True))

    if args.bo_mode == "simulate":
        print(f"\n── Simulation: {args.bo_acquisition} | {args.bo_surrogate} "
              f"| {args.bo_iterations} iters ──")
        history = bo.run_simulation(X_cv, y_raw, init_fraction=BO_INIT_FRACTION,
                                    groups=groups)
        metrics = SimulationMetrics(y_raw)
        summary = metrics.summary(history)

        # Hit rate vs baseline
        y_sel = y_raw[history["selected_indices"]]
        hit_rate = float((y_sel >= BO_HIT_THRESHOLD).mean()) if len(y_sel) > 0 else 0.0
        baseline_hit = float((y_raw >= BO_HIT_THRESHOLD).mean())

        af_s = "n/a (no hits in pool)" if np.isnan(summary["AF"]) else f"{summary['AF']:.2f}"
        ef_s = "n/a (no hits in pool)" if np.isnan(summary["EF"]) else f"{summary['EF']:.2f}"
        print(f"\n── Results (hit threshold = score >= {BO_HIT_THRESHOLD:.0f}) ──")
        print(f"  AF:           {af_s}")
        print(f"  EF:           {ef_s}")
        print(f"  Hit rate:     {hit_rate*100:.1f}%  (baseline: {baseline_hit*100:.1f}%)")
        print(f"  Best score:   {summary['best_score_final']:.0f}")
        print(f"  Simple regret (final): {summary['simple_regret_final']:.2f}")

        label = f"{args.bo_acquisition}_{args.bo_surrogate}"
        checkpointer.save(f"sim_{label}", history)
        save_full_history(history, label)
        plot_convergence([history], [label], y_raw)
        plot_average_score([history], [label],
                           save_path=f"docs/bo_avg_score_{label}.png")
        plot_topk_curves([history], [label], y_raw)
        plot_simple_regret([history], [label], y_raw,
                           save_path=f"docs/bo_simple_regret_{label}.png")

        # ── Surrogate calibration check ──────────────────────────────────────
        # Refit surrogate on the initial training split, then evaluate calibration
        # on the held-out pool.  This is a clean snapshot of how well sigma
        # estimates the actual prediction error before any BO queries are made.
        print(f"\n── Surrogate Calibration ({args.bo_surrogate}) ──")
        init_idx = np.array(history["init_indices"])
        pool_idx = np.array(history["pool_indices"])
        surrogate.fit(X_cv[init_idx], y_raw[init_idx], groups=groups[init_idx])
        cal = compute_surrogate_calibration(surrogate, X_cv[pool_idx], y_raw[pool_idx],
                                            validation_population="within_represented_chemistry_families")

        if "error" in cal:
            print(f"  WARNING: {cal['error']}")
        else:
            print(f"  n_test={cal['n_valid']}, n_zero_sigma={cal['n_zero_sigma']}")
            print(f"  z-score mean: {cal['mean_z']:+.3f}  (ideal:  0.000)")
            print(f"  z-score std:  {cal['std_z']:.3f}   (ideal:  1.000)")
            print(f"  Coverage within 1σ: {cal['fraction_within_1sigma']*100:.1f}%  "
                  f"(expected: 68.3%)")
            print(f"  Coverage within 2σ: {cal['fraction_within_2sigma']*100:.1f}%  "
                  f"(expected: 95.4%)")
            print(f"  Mean calibration error: {cal['calibration_error']:.4f}  "
                  f"(0 = perfect)")
            print("  Coverage is a diagnostic for the declared held-out population, not a target reliability certificate.")
        plot_calibration(cal, surrogate_name=args.bo_surrogate,
                         save_path=f"docs/bo_calibration_{label}.png")

    elif args.bo_mode == "batch":
        print(f"\n── Batch simulation: {args.bo_acquisition} | {args.bo_surrogate} "
              f"| batch_size={args.bo_batch_size} | {args.bo_batch_strategy} ──")
        history = bo.run_batch(X_cv, y_raw, init_fraction=BO_INIT_FRACTION, groups=groups)
        metrics = SimulationMetrics(y_raw)
        summary = metrics.summary(history)

        y_sel = y_raw[history["selected_indices"]]
        hit_rate = float((y_sel >= BO_HIT_THRESHOLD).mean()) if len(y_sel) > 0 else 0.0
        baseline_hit = float((y_raw >= BO_HIT_THRESHOLD).mean())

        af_s = "n/a (no hits in pool)" if np.isnan(summary["AF"]) else f"{summary['AF']:.2f}"
        ef_s = "n/a (no hits in pool)" if np.isnan(summary["EF"]) else f"{summary['EF']:.2f}"
        print(f"\n── Results (hit threshold = score >= {BO_HIT_THRESHOLD:.0f}) ──")
        print(f"  AF:          {af_s}")
        print(f"  EF:          {ef_s}")
        print(f"  Hit rate:    {hit_rate*100:.1f}%  (baseline: {baseline_hit*100:.1f}%)")
        print(f"  Best score:   {summary['best_score_final']:.0f}")

        label = f"batch_{args.bo_acquisition}_{args.bo_surrogate}_{args.bo_batch_strategy}"
        checkpointer.save(f"batch_{label}", history)
        save_full_history(history, label)

    elif args.bo_mode == "recommend":
        _run_recommend(args)
        return

    elif args.bo_mode == "evaluate":
        _run_evaluate(args)
        return

    elif args.bo_mode == "loco":
        _run_loco(args)
        return

    elif args.bo_mode == "loco-evaluate":
        _run_loco_evaluate(args)
        return

    elif args.bo_mode == "learning-curve":
        _run_learning_curve(args)
        return

    else:
        raise ValueError(f"Unknown --bo-mode: {args.bo_mode}")


def _run_evaluate(args):
    """Multi-seed per-cluster BO evaluation.

    Runs the BO simulation with N different random seeds, computing per-cluster
    threshold-based AF / EF / Hit% for each run. Reports mean ± std across
    seeds per cluster and aggregate, and generates grouped bar charts.
    """
    from bo_core import BOLoop
    from bo_metrics import (SimulationMetrics, plot_per_cluster_bar,
                            plot_evaluate_hit_rate, save_simulation_results,
                            plot_convergence, plot_average_score,
                            plot_topk_curves, plot_simple_regret,
                            save_full_history, compute_surrogate_calibration,
                            plot_calibration)

    print("\n" + "=" * 70)
    print("  BO EVALUATION (multi-seed, per-cluster)")
    print("=" * 70)

    X_cv, y_raw, y_remapped, df_merged, mask = _load_bo_data(args.data)
    ck_params = _load(PARAMS_CKPT) or {}
    from bo_core import compute_chemistry_groups
    groups, group_names = compute_chemistry_groups(df_merged.loc[mask].reset_index(drop=True))
    n_clusters = int(groups.max()) + 1

    seeds = [42 + i * 111 for i in range(args.bo_eval_seeds)]
    print(f"  Seeds: {seeds}")
    print(f"  Clusters: {n_clusters}")
    print(f"  Acquisition: {args.bo_acquisition} | Surrogate: {args.bo_surrogate}")

    all_cluster_stats = []   # list of per_cluster_summary dicts
    all_summaries = []       # list of aggregate summary dicts
    all_histories = []       # for convergence plots
    first_surrogate = None   # for calibration (first seed only)

    for i_seed, seed in enumerate(seeds):
        print(f"\n── Seed {seed} ──")
        surrogate = _resolve_surrogate(args.bo_surrogate, ck_params,
                                       ranking_target=args.bo_ranking_target)

        bo = BOLoop(
            surrogate=surrogate,
            acquisition_name=args.bo_acquisition,
            n_iterations=args.bo_iterations,
            random_state=seed,
            lfbo_adaptive_gamma=BO_LFBO_ADAPTIVE_GAMMA,
        )
        history = bo.run_simulation(X_cv, y_raw, groups=groups)

        metrics = SimulationMetrics(y_raw)
        summary = metrics.summary(history)
        cluster_stats = metrics.per_cluster_summary(history, groups)

        all_summaries.append(summary)
        all_cluster_stats.append(cluster_stats)
        all_histories.append(history)
        if i_seed == 0:
            first_surrogate = surrogate

        # Hit rate for per-seed printout
        y_sel = y_raw[history["selected_indices"]]
        hit = float((y_sel >= BO_HIT_THRESHOLD).mean()) if len(y_sel) > 0 else 0.0
        baseline = float((y_raw >= BO_HIT_THRESHOLD).mean())
        af_s = "n/a" if np.isnan(summary["AF"]) else f"{summary['AF']:.2f}"
        ef_s = "n/a" if np.isnan(summary["EF"]) else f"{summary['EF']:.2f}"
        print(f"  AF={af_s}  EF={ef_s}  "
              f"Hit={hit*100:.1f}% (base={baseline*100:.1f}%)")

    # ── Aggregate results ──────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"  EVALUATION SUMMARY (mean ± std across seeds)  "
          f"hit threshold = score >= {BO_HIT_THRESHOLD:.0f}")
    print("=" * 70)

    def _fmt(vals, scale=1.0, width=5, prec=2):
        valid = [v for v in vals if v is not None and not np.isnan(v)]
        if not valid:
            return f"{'  n/a':>{width*2 + 1}}"
        m = np.mean(valid) * scale
        s = np.std(valid)  * scale
        return f"{m:>{width}.{prec}f}±{s:<{width}.{prec}f}"

    # Per-cluster table
    header = (f"{'Cluster':>8}  {'AF':>12}  {'EF':>12}  "
              f"{'Hit%':>12}  {'Base%':>8}  {'n_pool':>6}  {'n_hits':>6}")
    print(header)
    print("-" * len(header))

    for cid in range(n_clusters):
        afs   = [s[cid]["AF"]           for s in all_cluster_stats if cid in s]
        efs   = [s[cid]["EF"]           for s in all_cluster_stats if cid in s]
        hits  = [s[cid]["hit_rate"]     for s in all_cluster_stats if cid in s]
        bases = [s[cid]["baseline_hit"] for s in all_cluster_stats if cid in s]
        n_pool   = all_cluster_stats[0][cid]["n_pool"]      if cid in all_cluster_stats[0] else 0
        n_hits_p = all_cluster_stats[0][cid].get("n_pool_hits", 0) \
            if cid in all_cluster_stats[0] else 0
        print(f"{'C' + str(cid):>8}  "
              f"{_fmt(afs)}  "
              f"{_fmt(efs)}  "
              f"{_fmt(hits, scale=100, prec=1)}%  "
              f"{np.mean(bases)*100:>6.1f}%  "
              f"{n_pool:>6d}  {n_hits_p:>6d}")

    agg_afs  = [s["AF"] for s in all_summaries]
    agg_efs  = [s["EF"] for s in all_summaries]
    agg_hits = [s["hit_rate"] for s in all_summaries]
    agg_base = [s["baseline_hit_rate"] for s in all_summaries]
    print("-" * len(header))
    print(f"{'Agg':>8}  "
          f"{_fmt(agg_afs)}  "
          f"{_fmt(agg_efs)}  "
          f"{_fmt(agg_hits, scale=100, prec=1)}%  "
          f"{np.mean(agg_base)*100:>6.1f}%")

    # ── Per-cluster bar charts ───────────────────────────────────────────
    for metric in ["AF", "EF"]:
        plot_per_cluster_bar(all_cluster_stats, metric=metric)
    plot_evaluate_hit_rate(all_cluster_stats)

    # ── Convergence & diagnostic plots (all seeds overlaid) ───────────
    label = f"{args.bo_acquisition}_{args.bo_surrogate}"
    seed_labels = [f"seed_{s}" for s in seeds]
    plot_convergence(all_histories, seed_labels, y_raw,
                     save_path=f"docs/bo_convergence_{label}.png")
    plot_average_score(all_histories, seed_labels,
                       save_path=f"docs/bo_avg_score_{label}.png")
    plot_topk_curves(all_histories, seed_labels, y_raw,
                     save_path=f"docs/bo_topk_{label}.png")
    plot_simple_regret(all_histories, seed_labels, y_raw,
                       save_path=f"docs/bo_simple_regret_{label}.png")
    save_full_history(all_histories[0], label)

    # ── Surrogate calibration (first seed's init/pool split) ──────────
    print(f"\n── Surrogate Calibration ({args.bo_surrogate}) ──")
    init_idx = np.array(all_histories[0]["init_indices"])
    pool_idx = np.array(all_histories[0]["pool_indices"])
    first_surrogate.fit(X_cv[init_idx], y_raw[init_idx], groups=groups[init_idx])
    cal = compute_surrogate_calibration(first_surrogate, X_cv[pool_idx], y_raw[pool_idx],
                                            validation_population="within_represented_chemistry_families")

    if "error" in cal:
        print(f"  WARNING: {cal['error']}")
    else:
        print(f"  n_test={cal['n_valid']}, n_zero_sigma={cal['n_zero_sigma']}")
        print(f"  z-score mean: {cal['mean_z']:+.3f}  (ideal:  0.000)")
        print(f"  z-score std:  {cal['std_z']:.3f}   (ideal:  1.000)")
        print(f"  Coverage within 1σ: {cal['fraction_within_1sigma']*100:.1f}%  "
              f"(expected: 68.3%)")
        print(f"  Coverage within 2σ: {cal['fraction_within_2sigma']*100:.1f}%  "
              f"(expected: 95.4%)")
        print(f"  Mean calibration error: {cal['calibration_error']:.4f}  "
              f"(0 = perfect)")
        print("  Coverage is a diagnostic for the declared held-out population, not a target reliability certificate.")
    plot_calibration(cal, surrogate_name=args.bo_surrogate,
                     save_path=f"docs/bo_calibration_{label}.png")


def _run_loco(args):
    """Leave-one-cluster-out BO evaluation.

    For each cluster: train on ALL other clusters, use the held-out cluster
    as the pool.  Tests pure generalization to unseen chemistry.
    """
    from bo_core import BOLoop
    from bo_metrics import SimulationMetrics, plot_loco_bar, plot_loco_hit_rate

    print("\n" + "=" * 70)
    print("  BO LEAVE-ONE-CLUSTER-OUT (LOCO) EVALUATION")
    print("=" * 70)

    X_cv, y_raw, y_remapped, df_merged, mask = _load_bo_data(args.data)
    ck_params = _load(PARAMS_CKPT) or {}
    from bo_core import compute_chemistry_groups
    groups, group_names = compute_chemistry_groups(df_merged.loc[mask].reset_index(drop=True))
    n_clusters = int(groups.max()) + 1

    print(f"  Acquisition: {args.bo_acquisition} | Surrogate: {args.bo_surrogate}")
    print(f"  Clusters: {n_clusters}")

    MIN_POOL_LOCO = 20  # skip clusters too small for meaningful evaluation
    loco_results = {}

    for cid in range(n_clusters):
        pool_idx = np.where(groups == cid)[0]
        if len(pool_idx) < MIN_POOL_LOCO:
            print(f"\n── Held-out cluster {cid} ── SKIPPED (pool={len(pool_idx)} < {MIN_POOL_LOCO})")
            continue

        print(f"\n── Held-out cluster {cid} ──")
        surrogate = _resolve_surrogate(args.bo_surrogate, ck_params,
                                       ranking_target=args.bo_ranking_target)

        bo = BOLoop(
            surrogate=surrogate,
            acquisition_name=args.bo_acquisition,
            n_iterations=args.bo_iterations,
            random_state=RANDOM_STATE,
            lfbo_adaptive_gamma=BO_LFBO_ADAPTIVE_GAMMA,
        )
        history = bo.run_simulation_loco(X_cv, y_raw, groups, held_out_cluster=cid)

        # Compute metrics on the held-out cluster only
        y_cluster = y_raw[pool_idx]
        cluster_metrics = SimulationMetrics(y_cluster)

        # Remap global selected indices → local indices within held-out cluster
        global_to_local = {g: l for l, g in enumerate(pool_idx)}
        local_selected = [global_to_local[idx] for idx in history["selected_indices"]
                          if idx in global_to_local]
        y_sel = np.array([float(y_raw[idx]) for idx in history["selected_indices"]
                          if idx in global_to_local])
        local_history = {
            "selected_indices": local_selected,
            "y_selected": y_sel.tolist(),
            "best_so_far": history["best_so_far"],
            "init_indices": [],   # no init within this cluster
        }
        summary = cluster_metrics.summary(local_history)

        # Hit rate: fraction of BO selections with score >= 7 (crystalline)
        hit_rate = float((y_sel >= BO_HIT_THRESHOLD).mean()) if len(y_sel) > 0 else 0.0
        # Baseline hit rate: fraction of cluster with score >= 7
        baseline_hit = float((y_cluster >= BO_HIT_THRESHOLD).mean())

        loco_results[cid] = {
            "AF": summary["AF"],
            "EF": summary["EF"],
            "hit_discovery_rate": summary["hit_discovery_rate"],
            "hit_rate": hit_rate,
            "baseline_hit": baseline_hit,
            "n_pool": len(pool_idx),
            "n_selected": len(local_selected),
            "best_score": summary["best_score_final"],
        }
        af_str = "n/a" if np.isnan(summary["AF"]) else f"{summary['AF']:.2f}"
        ef_str = "n/a" if np.isnan(summary["EF"]) else f"{summary['EF']:.2f}"
        print(f"  AF={af_str}  EF={ef_str}  "
              f"HitDisc={summary['hit_discovery_rate']*100:.1f}%  "
              f"hit_rate={hit_rate*100:.0f}% (baseline={baseline_hit*100:.0f}%)  "
              f"pool={len(pool_idx)}  selected={len(local_selected)}")

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  LOCO SUMMARY")
    print("=" * 70)

    evaluated_cids = sorted(loco_results.keys())
    skipped = n_clusters - len(evaluated_cids)
    if skipped:
        print(f"  ({skipped} cluster(s) skipped: pool < {MIN_POOL_LOCO})")

    print(f"  hit threshold = score >= {BO_HIT_THRESHOLD:.0f}\n")
    header = (f"{'Cluster':>8}  {'AF':>8}  {'EF':>8}  {'HitDisc%':>9}  "
              f"{'Hit%':>6}  {'Base%':>6}  {'n_pool':>6}  {'selected':>8}")
    print(header)
    print("-" * len(header))
    for cid in evaluated_cids:
        r = loco_results[cid]
        name = group_names[cid] if cid < len(group_names) else f"C{cid}"
        af_s = "    n/a" if np.isnan(r["AF"]) else f"{r['AF']:>8.2f}"
        ef_s = "    n/a" if np.isnan(r["EF"]) else f"{r['EF']:>8.2f}"
        print(f"{name[:8]:>8}  {af_s}  {ef_s}  "
              f"{r['hit_discovery_rate']*100:>8.1f}%  "
              f"{r['hit_rate']*100:>5.0f}%  {r['baseline_hit']*100:>5.0f}%  "
              f"{r['n_pool']:>6d}  {r['n_selected']:>8d}")

    # Pool-size weighted mean across clusters with defined metrics
    def _weighted(key):
        pairs = [(loco_results[c][key], loco_results[c]["n_pool"])
                 for c in evaluated_cids
                 if not (isinstance(loco_results[c][key], float)
                         and np.isnan(loco_results[c][key]))]
        if not pairs:
            return float("nan")
        total = sum(w for _, w in pairs)
        return sum(v * w for v, w in pairs) / max(total, 1)

    w_af   = _weighted("AF")
    w_ef   = _weighted("EF")
    w_disc = _weighted("hit_discovery_rate")
    w_hit  = _weighted("hit_rate")
    w_base = _weighted("baseline_hit")
    af_s = "    n/a" if np.isnan(w_af) else f"{w_af:>8.2f}"
    ef_s = "    n/a" if np.isnan(w_ef) else f"{w_ef:>8.2f}"
    print("-" * len(header))
    print(f"{'W.Mean':>8}  {af_s}  {ef_s}  "
          f"{w_disc*100:>8.1f}%  {w_hit*100:>5.0f}%  {w_base*100:>5.0f}%")

    # Plots
    label = f"{args.bo_acquisition}_{args.bo_surrogate}"
    for metric in ["AF", "EF"]:
        plot_loco_bar(loco_results, metric=metric,
                      save_path=f"docs/bo_loco_{metric}_{label}.png")
    plot_loco_hit_rate(loco_results,
                       save_path=f"docs/bo_loco_hit_rate_{label}.png")


def _run_loco_evaluate(args):
    """Multi-seed leave-one-cluster-out BO evaluation.

    Runs the LOCO simulation across N random seeds and reports per-cluster
    AF / EF / Hit% as mean ± std, plus a pool-size weighted aggregate.
    Produces error-bar bar charts so cross-acquisition / cross-surrogate
    comparisons can be made with uncertainty taken into account.

    Mirrors the structure of _run_evaluate, but with the LOCO train/pool
    split (train on all-other-clusters, pool = held-out cluster) instead
    of the random init/pool split.
    """
    from bo_core import BOLoop
    from bo_metrics import (SimulationMetrics,
                            plot_loco_bar_multiseed,
                            plot_loco_hit_rate_multiseed)

    print("\n" + "=" * 70)
    print("  BO LOCO EVALUATION (multi-seed, per-cluster, with error bars)")
    print("=" * 70)

    X_cv, y_raw, y_remapped, df_merged, mask = _load_bo_data(args.data)
    ck_params = _load(PARAMS_CKPT) or {}
    from bo_core import compute_chemistry_groups
    groups, group_names = compute_chemistry_groups(df_merged.loc[mask].reset_index(drop=True))
    n_clusters = int(groups.max()) + 1

    seeds = [42 + i * 111 for i in range(args.bo_eval_seeds)]
    print(f"  Seeds: {seeds}")
    print(f"  Clusters: {n_clusters}")
    print(f"  Acquisition: {args.bo_acquisition} | Surrogate: {args.bo_surrogate}")

    MIN_POOL_LOCO = 20
    loco_results_by_seed = []   # list[dict[cid -> per-cluster results]]

    for i_seed, seed in enumerate(seeds):
        print(f"\n── Seed {seed} ──")
        seed_results = {}

        for cid in range(n_clusters):
            pool_idx = np.where(groups == cid)[0]
            if len(pool_idx) < MIN_POOL_LOCO:
                if i_seed == 0:
                    print(f"  Cluster {cid} SKIPPED "
                          f"(pool={len(pool_idx)} < {MIN_POOL_LOCO})")
                continue

            surrogate = _resolve_surrogate(args.bo_surrogate, ck_params,
                                           ranking_target=args.bo_ranking_target)
            bo = BOLoop(
                surrogate=surrogate,
                acquisition_name=args.bo_acquisition,
                n_iterations=args.bo_iterations,
                random_state=seed,
                lfbo_adaptive_gamma=BO_LFBO_ADAPTIVE_GAMMA,
            )
            history = bo.run_simulation_loco(X_cv, y_raw, groups,
                                             held_out_cluster=cid)

            y_cluster = y_raw[pool_idx]
            cluster_metrics = SimulationMetrics(y_cluster)

            # Remap global selected indices → local indices within the pool.
            global_to_local = {g: l for l, g in enumerate(pool_idx)}
            local_selected = [global_to_local[idx]
                              for idx in history["selected_indices"]
                              if idx in global_to_local]
            y_sel = np.array([float(y_raw[idx])
                              for idx in history["selected_indices"]
                              if idx in global_to_local])
            local_history = {
                "selected_indices": local_selected,
                "y_selected": y_sel.tolist(),
                "best_so_far": history["best_so_far"],
                "init_indices": [],
            }
            summary = cluster_metrics.summary(local_history)
            hit_rate = float((y_sel >= BO_HIT_THRESHOLD).mean()) \
                if len(y_sel) > 0 else 0.0
            baseline_hit = float((y_cluster >= BO_HIT_THRESHOLD).mean())

            seed_results[cid] = {
                "AF": summary["AF"],
                "EF": summary["EF"],
                "hit_discovery_rate": summary["hit_discovery_rate"],
                "hit_rate": hit_rate,
                "baseline_hit": baseline_hit,
                "n_pool": len(pool_idx),
                "n_selected": len(local_selected),
                "best_score": summary["best_score_final"],
            }
            af_s = "n/a" if np.isnan(summary["AF"]) else f"{summary['AF']:.2f}"
            ef_s = "n/a" if np.isnan(summary["EF"]) else f"{summary['EF']:.2f}"
            print(f"  C{cid}: AF={af_s}  EF={ef_s}  "
                  f"Hit={hit_rate*100:.0f}% (base={baseline_hit*100:.0f}%)  "
                  f"pool={len(pool_idx)} sel={len(local_selected)}")

        loco_results_by_seed.append(seed_results)

    # ── Aggregate across seeds ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"  LOCO EVALUATION SUMMARY (mean ± std across "
          f"{len(seeds)} seeds)  hit threshold = score >= "
          f"{BO_HIT_THRESHOLD:.0f}")
    print("=" * 70)

    def _fmt(vals, scale=1.0, width=5, prec=2):
        valid = [v for v in vals if v is not None and not np.isnan(v)]
        if not valid:
            return f"{'  n/a':>{width*2 + 1}}"
        m = np.mean(valid) * scale
        s = np.std(valid)  * scale
        return f"{m:>{width}.{prec}f}±{s:<{width}.{prec}f}"

    evaluated_cids = sorted({cid for r in loco_results_by_seed
                             for cid in r.keys()})
    skipped = n_clusters - len(evaluated_cids)
    if skipped:
        print(f"  ({skipped} cluster(s) skipped: pool < {MIN_POOL_LOCO})\n")

    header = (f"{'Cluster':>8}  {'AF':>12}  {'EF':>12}  "
              f"{'Hit%':>12}  {'Base%':>8}  {'n_pool':>6}")
    print(header)
    print("-" * len(header))

    for cid in evaluated_cids:
        afs   = [r[cid]["AF"]           for r in loco_results_by_seed if cid in r]
        efs   = [r[cid]["EF"]           for r in loco_results_by_seed if cid in r]
        hits  = [r[cid]["hit_rate"]     for r in loco_results_by_seed if cid in r]
        bases = [r[cid]["baseline_hit"] for r in loco_results_by_seed if cid in r]
        n_pool = next((r[cid]["n_pool"] for r in loco_results_by_seed
                       if cid in r), 0)
        print(f"{'C' + str(cid):>8}  "
              f"{_fmt(afs)}  "
              f"{_fmt(efs)}  "
              f"{_fmt(hits, scale=100, prec=1)}%  "
              f"{np.mean(bases)*100:>6.1f}%  "
              f"{n_pool:>6d}")

    # Pool-size weighted aggregate per seed → mean ± std across seeds.
    def _weighted_per_seed(seed_results, key):
        pairs = [(r[key], r["n_pool"]) for r in seed_results.values()
                 if key in r and not (isinstance(r[key], float)
                                      and np.isnan(r[key]))]
        if not pairs:
            return float("nan")
        total = sum(w for _, w in pairs)
        return sum(v * w for v, w in pairs) / max(total, 1)

    agg_afs = [_weighted_per_seed(r, "AF")  for r in loco_results_by_seed]
    agg_efs = [_weighted_per_seed(r, "EF")  for r in loco_results_by_seed]
    agg_hits = [_weighted_per_seed(r, "hit_rate") for r in loco_results_by_seed]
    agg_base = [_weighted_per_seed(r, "baseline_hit") for r in loco_results_by_seed]

    print("-" * len(header))
    print(f"{'W.Mean':>8}  "
          f"{_fmt(agg_afs)}  "
          f"{_fmt(agg_efs)}  "
          f"{_fmt(agg_hits, scale=100, prec=1)}%  "
          f"{np.mean([b for b in agg_base if not np.isnan(b)])*100:>6.1f}%")

    # ── Plots ───────────────────────────────────────────────────────────────
    label = f"{args.bo_acquisition}_{args.bo_surrogate}"
    for metric in ["AF", "EF"]:
        plot_loco_bar_multiseed(
            loco_results_by_seed, metric=metric,
            save_path=f"docs/bo_loco_{metric}_{label}_multiseed.png")
    plot_loco_hit_rate_multiseed(
        loco_results_by_seed,
        save_path=f"docs/bo_loco_hit_rate_{label}_multiseed.png")


def _run_learning_curve(args):
    """BO learning curve: sweep init_fraction to find the cold-start budget.

    For each init fraction (5% to 50%), runs multi-seed BO simulation and
    measures threshold-based AF / EF / Hit%. The resulting plot shows how
    many initial experiments are needed before the BO becomes useful
    (AF > ~2 over the y >= BO_HIT_THRESHOLD criterion).
    """
    from bo_core import BOLoop
    from bo_metrics import SimulationMetrics, plot_learning_curve

    print("\n" + "=" * 70)
    print("  BO LEARNING CURVE (hit rate vs number of initial experiments)")
    print("=" * 70)

    X_cv, y_raw, y_remapped, df_merged, mask = _load_bo_data(args.data)
    ck_params = _load(PARAMS_CKPT) or {}
    from bo_core import compute_chemistry_groups
    groups, group_names = compute_chemistry_groups(df_merged.loc[mask].reset_index(drop=True))

    # Baseline hit rate: fraction of entire pool with score >= 7 (random guessing)
    baseline_hit = float((y_raw >= BO_HIT_THRESHOLD).mean())
    print(f"  Global baseline hit rate (score≥7): {baseline_hit*100:.1f}%")

    init_fractions = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    seeds = [42 + i * 111 for i in range(args.bo_eval_seeds)]

    print(f"  Acquisition: {args.bo_acquisition} | Surrogate: {args.bo_surrogate}")
    print(f"  Seeds: {len(seeds)} | Fractions: {init_fractions}")

    lc_results = []

    for frac in init_fractions:
        seed_afs, seed_efs, seed_hits, seed_ninits = [], [], [], []

        for seed in seeds:
            surrogate = _resolve_surrogate(args.bo_surrogate, ck_params,
                                           ranking_target=args.bo_ranking_target)
            bo = BOLoop(
                surrogate=surrogate,
                acquisition_name=args.bo_acquisition,
                n_iterations=args.bo_iterations,
                random_state=seed,
                lfbo_adaptive_gamma=BO_LFBO_ADAPTIVE_GAMMA,
            )
            history = bo.run_simulation(X_cv, y_raw, init_fraction=frac,
                                        groups=groups)
            metrics = SimulationMetrics(y_raw)
            summary = metrics.summary(history)

            # Hit rate of BO selections
            y_sel = y_raw[history["selected_indices"]]
            hit = float((y_sel >= BO_HIT_THRESHOLD).mean()) if len(y_sel) > 0 else 0.0

            seed_afs.append(summary["AF"])
            seed_efs.append(summary["EF"])
            seed_hits.append(hit)
            seed_ninits.append(len(history["init_indices"]))

        result = {
            "init_frac":     frac,
            "n_init_mean":   np.mean(seed_ninits),
            "AF_mean":       np.mean(seed_afs),
            "AF_std":        np.std(seed_afs),
            "EF_mean":       np.mean(seed_efs),
            "EF_std":        np.std(seed_efs),
            "hit_mean":      np.mean(seed_hits),
            "hit_std":       np.std(seed_hits),
            "baseline_hit":  baseline_hit,
        }
        lc_results.append(result)

        print(f"  init={frac:.0%} ({result['n_init_mean']:.0f} expts) | "
              f"AF={result['AF_mean']:.2f}±{result['AF_std']:.2f}  "
              f"EF={result['EF_mean']:.2f}±{result['EF_std']:.2f}  "
              f"Hit={result['hit_mean']*100:.1f}±{result['hit_std']*100:.1f}% "
              f"(base={baseline_hit*100:.1f}%)")

    # ── Summary table ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  LEARNING CURVE SUMMARY")
    print("=" * 70)
    header = (f"{'Frac':>6}  {'n_init':>6}  {'AF':>12}  "
              f"{'EF':>12}  {'Hit%':>12}  {'Base%':>6}")
    print(header)
    print("-" * len(header))
    for r in lc_results:
        print(f"{r['init_frac']:>5.0%}  {r['n_init_mean']:>6.0f}  "
              f"{r['AF_mean']:>5.2f}±{r['AF_std']:<5.2f}  "
              f"{r['EF_mean']:>5.2f}±{r['EF_std']:<5.2f}  "
              f"{r['hit_mean']*100:>5.1f}±{r['hit_std']*100:<4.1f}%  "
              f"{r['baseline_hit']*100:>5.1f}%")

    # Find the knee — smallest fraction where hit rate > 1.5× baseline
    for r in lc_results:
        if r["hit_mean"] > 1.5 * r["baseline_hit"]:
            print(f"\n  → Recommendation: ~{r['n_init_mean']:.0f} initial experiments "
                  f"({r['init_frac']:.0%}) needed for hit rate > 1.5× baseline")
            break
    else:
        print("\n  → Hit rate never reached 1.5× baseline in this sweep. "
              "Consider increasing --bo-iterations or trying different surrogates.")

    plot_learning_curve(lc_results)


def _run_recommend(args):
    """Score immutable, canonical recipes and assimilate only linked lab outcomes."""
    import copy
    import uuid
    from datetime import datetime, timezone
    from bo_core import (BOCheckpointer, SearchSpace, CandidateFeaturizer,
                         _compute_acquisition, NeighborhoodTemplateSelector,
                         TrustRegion, FeasibilityScorer, BatchSelector)
    from bo_featurize import TargetRecipeFeaturizer, chemistry_feature_mask
    from recipe_contract import canonicalize_recipes
    from campaign_state import (canonical_target, campaign_identity, new_campaign,
                                assimilate_completed_results, search_domain_descriptor,
                                validate_region_domain, matches_solvent_domain)
    from scientific_provenance import (SCIENCE_VERSION, native, atomic_json,
                                       provenance_for_request, digest_json, file_digest)
    from config import BO_OPTIONAL_PARAMS, DATA_FILE_PATH
    from cosmo_features import CosmoMixer

    target = canonical_target(args.bo_precursor, args.bo_linker, args.bo_modulator)
    preview = bool(getattr(args, "bo_preview", False))
    duration = float(getattr(args, "bo_reaction_hours", 72.0))
    volume = float(getattr(args, "bo_total_volume_ml", 2.0))
    fixed_ratio = float(getattr(args, "bo_metal_over_linker", 1.0))
    if not all(np.isfinite(v) and v > 0 for v in (duration, volume, fixed_ratio)):
        raise ValueError("Reaction duration, solvent volume and fixed metal:linker ratio must be finite and positive.")
    if getattr(args, "bo_ranking_target", False):
        raise ValueError("Rank-target recommendation mode is unavailable until its utility units and validation are defined.")
    if args.bo_acquisition == "lfbo_ssl":
        raise ValueError("LFBO-SSL is disabled pending a separately validated scientific specification.")
    request_id = uuid.uuid4().hex
    meta = {"science_version": SCIENCE_VERSION, "request_id": request_id,
            "validation_status": "unvalidated_current_serving_model", "preview": preview,
            "similarity": None, "calibration": None, "layout": {"ok": True},
            "refeaturize": {"used": True, "warnings": []}, "warnings": [], "shap_batch": None}

    _log_recommend_phase("load_features")
    X_cv, y_raw, _, df_merged, mask, process_columns = _featurize_fresh(args.data)
    training = df_merged.loc[mask].reset_index(drop=True)
    catalog = _load(os.path.join(CHECKPOINT_DIR, "feature_schema.pkl"))
    if not catalog or "schema" not in catalog:
        raise ValueError("The exact training feature schema is unavailable.")
    schema, inventory = catalog["schema"], catalog["df_inventory"]
    meta["analysis_receipt"] = copy.deepcopy(catalog.get("analysis_receipt"))
    meta["analysis_receipt_sha256"] = catalog.get("analysis_receipt_sha256")
    X_names, X_groups = list(schema["feature_names"]), list(schema["feature_groups"])
    if len(X_names) != X_cv.shape[1] or len(X_groups) != X_cv.shape[1]:
        raise ValueError("Feature identity mismatch; positional substitution is not permitted.")
    _log_recommend_phase("features_ready", X_cv)

    mixer = CosmoMixer(index_path=os.path.join("data", "VT-2005_Sigma_Profile_Database_Index_v2.xlsx"),
                       cosmo_folder=os.path.join("data", "solvent_cosmo"))
    search = SearchSpace(train_df=training, solvent_mixer=mixer,
                         extra_params=BO_OPTIONAL_PARAMS if args.bo_include_mlr else None,
                         observed_pairs_only=args.bo_observed_pairs,
                         linker_umol_bounds=BO_LINKER_UMOL_BOUNDS, total_volume_ml=volume)
    _log_recommend_phase("search_space_ready")
    domain = search_domain_descriptor(search.bounds, search.solvent_pairs)

    settings = {"surrogate": args.bo_surrogate, "acquisition": args.bo_acquisition,
                "acquisition_representation": "surrogate", "batch_strategy": args.bo_batch_strategy,
                "batch_size": int(args.bo_batch_size), "diversity_lambda": float(args.bo_diversity_lambda),
                "interactive_spread_calibration": args.bo_acquisition != "lfbo",
                "score_weight_policy": {
                    "enabled": bool(BO_TAIL_WEIGHT_ENABLED and BO_TAIL_WEIGHT_ALPHA > 0),
                    "effective_alpha": float(BO_TAIL_WEIGHT_ALPHA) if (BO_TAIL_WEIGHT_ENABLED and BO_TAIL_WEIGHT_ALPHA > 0) else 0.0,
                    "configured_alpha": float(BO_TAIL_WEIGHT_ALPHA),
                    "threshold": float(BO_TAIL_WEIGHT_THRESHOLD),
                    "min_frequency": float(BO_TAIL_WEIGHT_MIN_FREQ)},
                "lfbo_policy": {"gamma": float(BO_LFBO_GAMMA),
                    "adaptive_gamma": bool(BO_LFBO_ADAPTIVE_GAMMA),
                    "zero_utility_policy": "equal_priority"},
                "include_metal_ratio": bool(args.bo_include_mlr), "metal_over_linker": fixed_ratio,
                "reaction_hours": duration, "total_volume_ml": volume,
                "observed_solvent_pairs": bool(args.bo_observed_pairs),
                "constraints": "declared_process_bounds", "base_seed": RANDOM_STATE,
                "feature_schema_sha256": digest_json(schema), "science_version": SCIENCE_VERSION,
                "search_domain": domain}
    campaign_id, descriptor = campaign_identity(target,
        campaign_name=getattr(args, "bo_campaign", "default"), policy=settings)
    meta["campaign_id"] = campaign_id
    meta["score_weight_policy"] = copy.deepcopy(settings["score_weight_policy"])
    meta["lfbo_policy"] = copy.deepcopy(settings["lfbo_policy"])
    checkpointer = BOCheckpointer()
    history = checkpointer.load("recommend_state") or {"iteration": 0, "recommendations": [], "n_data_at_each_iter": []}
    campaign = checkpointer.load("campaign_" + campaign_id) or new_campaign(campaign_id, descriptor)
    if campaign.get("descriptor") != descriptor:
        raise ValueError("Campaign policy does not match its saved identity.")
    iteration = int(history.get("iteration", 0))

    _log_recommend_phase("fit_surrogate")
    surrogate = _resolve_surrogate(args.bo_surrogate, _load(PARAMS_CKPT) or {},
                                   discrete_mask=schema["discrete_mask"], seed=RANDOM_STATE)
    from data_processing import canonical_chemistry_groups
    training_groups, _ = canonical_chemistry_groups(training)
    # Published LFBO uses the fitted representation and utility classifier,
    # not calibrated regression spread. Keep the five diagnostic refits in
    # explicit validation workflows instead of repeating them on every click.
    calibrate_spread = settings["interactive_spread_calibration"]
    surrogate.fit(X_cv, y_raw, groups=training_groups, calibrate=calibrate_spread)
    meta["interactive_spread_calibration"] = calibrate_spread
    meta["parameter_selection"] = getattr(surrogate, "parameter_selection_", {"source": "unspecified"})
    _log_recommend_phase("surrogate_ready")
    calibration = copy.deepcopy(getattr(surrogate, "calibration_", None))
    if not isinstance(calibration, dict):
        calibration = {"status": "unvalidated", "reason": "No independent coverage evidence is attached to this fitted model."}
    calibration["quantity"] = "rescaled_ensemble_spread" if calibrate_spread else "ensemble_spread"
    if not calibrate_spread:
        calibration["reason"] = "Published LFBO does not use regression spread; calibration is an explicit validation task."
    calibration["coverage_validation"] = "unvalidated_current_serving_model"
    meta["calibration"] = calibration

    process_values = {name: float((lo + hi) / 2) for name, (lo, hi) in search.bounds.items()}
    process_values.update(reaction_hours=duration, total_solvent_volume_ml=volume,
                          metal_over_linker_ratio=fixed_ratio)
    reference = dict(search.solvent_pairs[0])
    reference.update(process_values)
    reference = canonicalize_recipes(pd.DataFrame([reference]),
        modulator_present=bool(target["smiles_modulator"]), reaction_hours=duration,
        metal_over_linker_ratio=fixed_ratio, total_volume_ml=volume)
    recipe_featurizer = TargetRecipeFeaturizer(
        target["smiles_precursor"], target["smiles_linker_1"], target["smiles_modulator"],
        training, inventory, schema=schema, process_values=process_values, cosmo_mixer=mixer,
        cache_rows=256, cache_bytes=64 * 1024 * 1024)
    _log_recommend_phase("target_featurization")
    template_row = np.asarray(recipe_featurizer(reference))[0]
    if template_row.shape != (X_cv.shape[1],):
        raise ValueError("Target feature schema differs from the training schema.")
    meta["molecular_identity_quality"] = getattr(recipe_featurizer, "identity_quality_", {})
    meta["refeaturize"]["warnings"] = list(getattr(recipe_featurizer, "warnings_", []))
    _log_recommend_phase("target_features_ready")

    chem_mask = chemistry_feature_mask(schema)
    selector = NeighborhoodTemplateSelector(training, X_cv, X_groups=X_groups,
        X_names=X_names, chemistry_mask=chem_mask, linker_col=COLMAP["linker1"], precursor_col=COLMAP["precursor"],
        modulator_col=COLMAP["modulator"])
    center, spread, neighbors, _ = selector.select(
        target["smiles_linker_1"], target["smiles_precursor"], search.bounds,
        target_modulator_smiles=target["smiles_modulator"] or None,
        target_features=template_row)
    _log_recommend_phase("neighborhood_ready")
    max_similarity = _neighborhood_similarity_max(selector, template_row, X_cv, chem_mask)
    meta["similarity"] = {"metric": "fixed_feature_cosine", "max_sim": max_similarity,
                          "status": "descriptive_unvalidated", "neighbors": 0 if neighbors is None else len(neighbors),
                          "interpretation": "Representation similarity, not predictive reliability or synthesis probability."}
    fingerprint = getattr(selector, "metadata_", {}).get("fingerprint")
    if isinstance(fingerprint, dict):
        meta["similarity"]["fingerprint"] = copy.deepcopy(fingerprint)
    if neighbors is not None:
        meta["similarity"]["nearest_fingerprint_similarity"] = float(neighbors["fp_sim"].max())
    positions = [] if neighbors is None else neighbors.index.tolist()
    if len(positions) >= 8 and np.ptp(y_raw[positions]) > 0:
        X_train_acq, y_train_acq = X_cv[positions], y_raw[positions]
        scope = "chemistry_neighborhood"
    else:
        X_train_acq, y_train_acq, scope = X_cv, y_raw, "all_observations"
    meta["acq_scope"] = {"scope": scope, "n": len(y_train_acq), "f_best": float(np.max(y_train_acq)),
                         "representation": "selected_regression_pipeline", "validation_status": "unvalidated"}

    if campaign.get("trust_region") is not None:
        region = TrustRegion.from_dict(campaign["trust_region"])
        validate_region_domain(region, domain)
    else:
        initial_center = center or {p: float((lo + hi) / 2) for p, (lo, hi) in search.bounds.items()}
        region = TrustRegion(initial_center, search.bounds, length=0.8)
    campaign, events = assimilate_completed_results(campaign, training,
        history.get("recommendations", []), region, preview=preview)
    meta["campaign"] = {"completed_results_assimilated": len(events),
                        "consumed_result_count": len(campaign.get("consumed_results", {})),
                        "preview_state_neutral": preview, "events": events,
                        "excluded_result_links": campaign.get("excluded_result_links", [])}
    seed = RANDOM_STATE + len(campaign.get("consumed_results", {}))
    settings["candidate_seed"] = seed
    _log_recommend_phase("sample_candidates")
    pool = search.generate_lhs_candidates(seed=seed, override_bounds=region.get_bounds())
    for column, value in target.items():
        pool[column] = value
    pool = canonicalize_recipes(pool, modulator_present=bool(target["smiles_modulator"]),
        reaction_hours=duration, metal_over_linker_ratio=None if args.bo_include_mlr else fixed_ratio,
        total_volume_ml=volume, deduplicate=True).reset_index(drop=True)
    if len(pool) < args.bo_batch_size:
        raise ValueError("Fewer distinct canonical recipes satisfy the search constraints than the requested batch size.")
    # Enforce declared bounds after bench rounding. Solvent ordering changes
    # the meaning of phi_1, so only its physical full interval is checked here.
    declared_bounds = dict(search.bounds)
    if "phi_1" in declared_bounds:
        declared_bounds["phi_1"] = (0.0, 1.0)
    scorer = FeasibilityScorer(approved_process_bounds=declared_bounds,
                               allowed_solvents=domain["solvents"])
    constraint_weights = scorer.score(pool)
    composition_mask = np.asarray([matches_solvent_domain(row, domain)
                                   for row in pool.to_dict("records")], dtype=bool)
    constraint_weights *= composition_mask
    kept = np.asarray(constraint_weights) > 0
    excluded_by_constraints = int((~kept).sum())
    pool = pool.loc[kept].reset_index(drop=True)
    if len(pool) < args.bo_batch_size:
        raise ValueError("Too few canonical recipes satisfy the declared process bounds.")
    meta["candidate_pool_sha256"] = digest_json(pool["recipe_id"].tolist())
    meta["feasibility"] = {**scorer.metadata_, "excluded_recipes": excluded_by_constraints,
                           "solvent_domain_enforced": True,
                           "physical_validation": "not_established"}
    featurizer = CandidateFeaturizer(template_row, X_names, X_cv, process_columns,
        cosmo_mixer=mixer, total_volume_ml=volume, schema=schema,
        recipe_featurizer=recipe_featurizer, process_bounds=search.bounds)
    _log_recommend_phase("candidate_featurization")
    X_candidates = featurizer.lazy(pool)
    _log_recommend_phase("candidate_features_ready", X_candidates)
    mu, sigma = surrogate.predict(X_candidates)
    if not (np.isfinite(mu).all() and np.isfinite(sigma).all() and np.all(sigma >= 0)):
        raise ValueError("The regression predictor returned invalid values.")
    _log_recommend_phase("surrogate_predictions_ready")
    acquisition = {}
    acq_kwargs = {"f_best": float(np.max(y_train_acq)), "gamma": BO_LFBO_GAMMA,
                  "random_state": seed, "lfbo_adaptive_gamma": BO_LFBO_ADAPTIVE_GAMMA,
                  "representation": "surrogate"}
    priorities = _compute_acquisition(args.bo_acquisition, surrogate,
        X_train_acq, y_train_acq, X_candidates, predictions=(mu, sigma), metadata=acquisition, **acq_kwargs)
    _log_recommend_phase("acquisition_ready")
    meta["acquisition"] = acquisition
    meta["acq_fallback"] = {"triggered": bool(acquisition.get("fallback_reason")),
                            "primary": acquisition.get("requested_method", args.bo_acquisition),
                            "final": acquisition.get("effective_method", args.bo_acquisition),
                            "reason": acquisition.get("fallback_reason")}
    effective = acquisition.get("effective_method", args.bo_acquisition)
    batch_metadata = []
    acq_kwargs.update(recipe_keys=pool["recipe_id"].tolist(),
                      feasible_mask=np.ones(len(pool), dtype=bool),
                      feasibility_weights=np.ones(len(pool)), batch_metadata=batch_metadata)
    if args.bo_batch_strategy == "diverse_greedy":
        batch, combined = BatchSelector.diverse_greedy(surrogate, X_train_acq, y_train_acq,
            X_candidates, pool, effective, args.bo_batch_size,
            diversity_lambda=args.bo_diversity_lambda, acq_vals=priorities, **acq_kwargs)
    elif args.bo_batch_strategy in {"constant_liar", "kriging_believer"}:
        selector_method = getattr(BatchSelector, args.bo_batch_strategy)
        batch = selector_method(surrogate, X_train_acq, y_train_acq, X_candidates,
                                None, effective, args.bo_batch_size, **acq_kwargs)
        combined = None
    else:
        raise ValueError("Unknown batch selection strategy.")
    meta["batch_scoring"] = batch_metadata
    batch = list(map(int, batch))
    if len(batch) != args.bo_batch_size or len(set(batch)) != len(batch):
        raise ValueError("Batch selection did not return the requested distinct recipes.")
    results = pool.copy()
    results["pxrd_predicted"], results["uncertainty"] = mu, sigma
    results["acquisition_value"] = priorities
    results["request_id"], results["campaign_id"] = request_id, campaign_id
    if combined is not None:
        results["diversity_combined_score"] = combined
    selected = results.iloc[batch].copy()
    selected["batch_rank"] = range(1, len(batch) + 1)
    remainder = results.drop(index=batch).sort_values("acquisition_value", ascending=False, kind="stable")
    results = pd.concat([selected, remainder], ignore_index=True)
    # No recipe transformations occur after scoring. Proposed recipes stay immutable.
    os.makedirs("docs", exist_ok=True)
    out_path = os.path.abspath(f"docs/bo_recommendations_iter{iteration}_{request_id[:12]}.csv")
    results.head(max(100, len(batch))).to_csv(out_path, index=False)
    shap_rows = _shap_for_batch(surrogate, X_candidates, batch, X_names, pool, top_n=6)
    if shap_rows is not None:
        meta["shap_batch"] = {"rows": shap_rows, "interpretation": "Regression attribution; not a causal mechanism or acquisition explanation."}
    data_path = args.data or DATA_FILE_PATH
    meta["provenance"] = provenance_for_request(data_path, schema, settings,
        training_ids=training["experiment_id"].tolist(),
        analysis_receipt=meta["analysis_receipt"])
    meta["provenance"]["result_csv_sha256"] = file_digest(out_path)
    meta["recipe_count"] = len(pool)
    meta = native(meta)
    atomic_json(out_path.replace(".csv", "_meta.json"), meta)
    record = {"request_id": request_id, "campaign_id": campaign_id, "iteration": iteration,
              "created_at": datetime.now(timezone.utc).isoformat(), "preview": preview,
              "target": target, "settings": settings, "n_data": len(y_raw), "f_best": float(np.max(y_raw)),
              "top_candidates": native(selected.to_dict("records")), "csv_path": out_path,
              "provenance": meta["provenance"], "acquisition": acquisition,
              "trust_region_active": True}
    history.setdefault("recommendations", []).append(record)
    history.setdefault("n_data_at_each_iter", []).append(len(y_raw))
    history.update(iteration=iteration + 1, surrogate_name=args.bo_surrogate,
                   acquisition_name=args.bo_acquisition, scientific_state_scope="campaign", trust_region=None)
    # The request log is operational history. Preview requests never mutate the
    # campaign's scientific state or become eligible result links.
    if not preview:
        campaign["trust_region"] = region.to_dict()
        checkpointer.save("campaign_" + campaign_id, campaign)
    checkpointer.save("recommend_state", history)
    print(f"Saved {len(batch)} canonical recommendations; assimilated {len(events)} new completed results.")
    return {"csv_path": out_path, "meta": meta}


def run_bo_ablation(args):
    """Replay sensitivity study with a fresh complete model per method and seed.

    Published LFBO uses the selected regression representation and is therefore
    surrogate-sensitive. Only uniform random priority is model-agnostic.
    This known-family replay is distinct from nested prediction validation.
    """
    from bo_core import BOLoop
    from bo_metrics import (SimulationMetrics, plot_convergence, plot_average_score,
                            plot_topk_curves, plot_af_ef_comparison,
                            plot_seed_aggregated_comparison, plot_sensitive_heatmap,
                            plot_seed_averaged_convergence,
                            save_simulation_results, plot_batch_comparison,
                            save_full_history, plot_simple_regret,
                            compute_surrogate_calibration, plot_calibration)

    print("\n" + "=" * 70)
    print("  BO ABLATION STUDY")
    print("=" * 70)

    X_cv, y_raw, y_remapped, df_merged, mask = _load_bo_data(args.data)
    ck_params = _load(PARAMS_CKPT) or {}
    from bo_core import compute_chemistry_groups
    groups, group_names = compute_chemistry_groups(df_merged.loc[mask].reset_index(drop=True))

    # Acquisitions that do not use regression surrogate mu/sigma for scoring.
    SURROGATE_AGNOSTIC = ["random"]
    # Acquisitions that consume surrogate mu/sigma — cross with all surrogates.
    # lfbo_ssl uses surrogate (mu, sigma) to pseudo-label the pool, so it is
    # surrogate-sensitive even though its scoring head is a classifier.
    SURROGATE_SENSITIVE = ["lfbo", "ei", "thompson", "consensus"]

    surrogates = ["rf_mi", "xgb_mi", "rf_cl_mi", "xgb_cl_mi",
                  "rf_cl_only", "xgb_cl_only"]

    methods_filter = getattr(args, "bo_ablation_methods", None)
    if methods_filter:
        SURROGATE_AGNOSTIC = [a for a in SURROGATE_AGNOSTIC if a in methods_filter]
        SURROGATE_SENSITIVE = [a for a in SURROGATE_SENSITIVE if a in methods_filter]
        if not SURROGATE_AGNOSTIC and not SURROGATE_SENSITIVE:
            raise ValueError(
                f"--bo-ablation-methods {methods_filter} matched no known "
                f"acquisitions. Choose from lfbo, random, ei, thompson, "
                f"consensus, lfbo_ssl."
            )
        print(f"  [filter] Restricted methods: agnostic={SURROGATE_AGNOSTIC}, "
              f"sensitive={SURROGATE_SENSITIVE}")

    surrogates_filter = getattr(args, "bo_ablation_surrogates", None)
    if surrogates_filter:
        surrogates = [s for s in surrogates if s in surrogates_filter]
        if not surrogates:
            raise ValueError(
                f"--bo-ablation-surrogates {surrogates_filter} matched no known "
                f"surrogates."
            )
        print(f"  [filter] Restricted surrogates: {surrogates}")
    from bo_core import VALID_BATCH_STRATEGIES
    # Seed count is configurable so a defensible Wilcoxon test (n>=10) is
    # possible.  Default 3 preserves prior ablation behaviour.
    n_seeds = getattr(args, "bo_ablation_n_seeds", 3)
    seeds = [42 + i * 111 for i in range(n_seeds)]

    all_histories = []
    all_labels = []
    all_summaries = []

    # ── 1. Surrogate-agnostic acquisitions ────────────────────────────────────
    print(f"\n── Surrogate-agnostic acquisitions (fixed surrogate: {args.bo_surrogate}) ──")

    for acq in SURROGATE_AGNOSTIC:
        for seed in seeds:
            surrogate = _resolve_surrogate(args.bo_surrogate, ck_params, seed=seed)
            label = f"{acq}|seed={seed}"
            print(f"\n── {label} ──")
            bo = BOLoop(
                surrogate=surrogate,
                acquisition_name=acq,
                n_iterations=args.bo_iterations,
                random_state=seed,
                lfbo_adaptive_gamma=BO_LFBO_ADAPTIVE_GAMMA,
            )
            history = bo.run_simulation(X_cv, y_raw, groups=groups)
            metrics = SimulationMetrics(y_raw)
            summary = metrics.summary(history)
            all_histories.append(history)
            all_labels.append(label)
            all_summaries.append((label, summary))
            af_s = "n/a" if np.isnan(summary["AF"]) else f"{summary['AF']:.2f}"
            ef_s = "n/a" if np.isnan(summary["EF"]) else f"{summary['EF']:.2f}"
            print(f"  AF={af_s}  EF={ef_s}  "
                  f"HitDisc={summary['hit_discovery_rate']*100:.1f}%  "
                  f"Hit={summary['hit_rate']*100:.1f}%")

    # ── 2. Surrogate-sensitive acquisitions ───────────────────────────────────
    print(f"\n── Surrogate-sensitive acquisitions (EI / Thompson) ──")

    # Track one history per surrogate (seed=42, ei) for calibration later
    calibration_histories = {}

    for acq in SURROGATE_SENSITIVE:
        for surr_name in surrogates:
            for seed in seeds:
                surrogate = _resolve_surrogate(surr_name, ck_params, seed=seed)
                label = f"{acq}|{surr_name}|seed={seed}"
                print(f"\n── {label} ──")
                bo = BOLoop(
                    surrogate=surrogate,
                    acquisition_name=acq,
                    n_iterations=args.bo_iterations,
                    random_state=seed,
                    lfbo_adaptive_gamma=BO_LFBO_ADAPTIVE_GAMMA,
                )
                history = bo.run_simulation(X_cv, y_raw, groups=groups)
                metrics = SimulationMetrics(y_raw)
                summary = metrics.summary(history)
                all_histories.append(history)
                all_labels.append(label)
                all_summaries.append((label, summary))
                af_s = "n/a" if np.isnan(summary["AF"]) else f"{summary['AF']:.2f}"
                ef_s = "n/a" if np.isnan(summary["EF"]) else f"{summary['EF']:.2f}"
                print(f"  AF={af_s}  EF={ef_s}  "
                      f"HitDisc={summary['hit_discovery_rate']*100:.1f}%  "
                      f"Hit={summary['hit_rate']*100:.1f}%")

                # Keep seed=42 EI run per surrogate for calibration reference
                if acq == "ei" and seed == 42:
                    calibration_histories[surr_name] = history

    # ── 3. Batch strategy comparison ──────────────────────────────────────────
    # Pick best acquisition by mean AF across seeds (from agnostic + sensitive)
    print("\n── Batch strategy comparison ──")
    acq_af = {}
    for label, summary in all_summaries:
        acq_name = label.split("|")[0]
        if not np.isnan(summary["AF"]):
            acq_af.setdefault(acq_name, []).append(summary["AF"])
    if not acq_af:
        print("  [skip] No non-NaN AF values — skipping batch comparison.")
        batch_strategies = []
        best_acq = None
    else:
        best_acq = max(acq_af, key=lambda a: np.mean(acq_af[a]))
        print(f"  Best acquisition by mean AF: {best_acq}")
        # For batch, use args.bo_surrogate — only valid strategies for best_acq
        batch_strategies = VALID_BATCH_STRATEGIES.get(best_acq, ["diverse_greedy"])
    for strat in batch_strategies:
        surrogate = _resolve_surrogate(args.bo_surrogate, ck_params)
        bo = BOLoop(
            surrogate=surrogate,
            acquisition_name=best_acq,
            batch_strategy=strat,
            batch_size=args.bo_batch_size,
            n_iterations=args.bo_iterations,
            random_state=RANDOM_STATE,
            lfbo_adaptive_gamma=BO_LFBO_ADAPTIVE_GAMMA,
        )
        history = bo.run_batch(X_cv, y_raw, groups=groups)
        label = f"batch|{best_acq}|{strat}"
        all_histories.append(history)
        all_labels.append(label)
        metrics = SimulationMetrics(y_raw)
        all_summaries.append((label, metrics.summary(history)))

    # ── 4. Plots ──────────────────────────────────────────────────────────────
    # Split into agnostic / sensitive subsets for per-group raw plots
    agnostic_mask  = [l.split("|")[0] in SURROGATE_AGNOSTIC  for l in all_labels]
    sensitive_mask = [l.split("|")[0] in SURROGATE_SENSITIVE for l in all_labels]

    h_agnostic  = [h for h, m in zip(all_histories, agnostic_mask)  if m]
    l_agnostic  = [l for l, m in zip(all_labels,   agnostic_mask)  if m]
    h_sensitive = [h for h, m in zip(all_histories, sensitive_mask) if m]
    l_sensitive = [l for l, m in zip(all_labels,   sensitive_mask) if m]

    # ── Primary comparison figures (seed-aggregated, readable) ────────────────
    # 1. Mean ± std AF / EF / HitDisc% per method — the main summary chart
    plot_seed_aggregated_comparison(
        all_summaries,
        save_path="docs/bo_ablation_seed_aggregated.png",
    )

    # 2. Heatmap: acquisition × surrogate mean AF and EF
    if SURROGATE_SENSITIVE:
        plot_sensitive_heatmap(
            all_summaries, sensitive_acquisitions=SURROGATE_SENSITIVE,
            metric="AF", save_path="docs/bo_ablation_heatmap_AF.png",
        )
        plot_sensitive_heatmap(
            all_summaries, sensitive_acquisitions=SURROGATE_SENSITIVE,
            metric="EF", save_path="docs/bo_ablation_heatmap_EF.png",
        )
    else:
        print("  [skip] No surrogate-sensitive methods selected — skipping heatmaps.")

    # 3. Seed-averaged convergence bands — one shaded line per unique method
    plot_seed_averaged_convergence(
        all_histories, all_labels, y_raw, metric="avg_score",
        save_path="docs/bo_ablation_convergence_bands.png",
    )
    plot_seed_averaged_convergence(
        all_histories, all_labels, y_raw, metric="simple_regret",
        save_path="docs/bo_ablation_regret_bands.png",
    )

    # ── Per-group raw plots (all individual seed runs) ─────────────────────────
    if h_agnostic:
        plot_topk_curves(h_agnostic, l_agnostic, y_raw,
                         save_path="docs/bo_ablation_topk_agnostic.png")
    if h_sensitive:
        plot_topk_curves(h_sensitive, l_sensitive, y_raw,
                         save_path="docs/bo_ablation_topk_sensitive.png")

    # ── Results CSV ───────────────────────────────────────────────────────────
    results_df = save_simulation_results(all_histories, all_labels, y_raw,
                                         save_path="docs/bo_ablation_results.csv")
    print(f"\n── Ablation complete. {len(all_summaries)} runs. ──")
    print(results_df.to_string(index=False))

    # ── 5. Surrogate calibration ───────────────────────────────────────────────
    # Evaluate each surrogate using its seed=42 EI init split — EI is the most
    # relevant reference since it directly relies on sigma.
    print("\n── Surrogate Calibration Summary ──")
    for surr_name in surrogates:
        surrogate = _resolve_surrogate(surr_name, ck_params)
        ref_history = calibration_histories.get(surr_name)
        if ref_history is None:
            print(f"  {surr_name}: no reference history found, skipping")
            continue
        init_idx = np.array(ref_history["init_indices"])
        pool_idx = np.array(ref_history["pool_indices"])
        surrogate.fit(X_cv[init_idx], y_raw[init_idx], groups=groups[init_idx])
        cal = compute_surrogate_calibration(surrogate, X_cv[pool_idx], y_raw[pool_idx],
                                            validation_population="within_represented_chemistry_families")
        if "error" in cal:
            print(f"  {surr_name}: {cal['error']}")
        else:
            print(
                f"  {surr_name}: z_mean={cal['mean_z']:+.2f}  z_std={cal['std_z']:.2f}  "
                f"1σ_cov={cal['fraction_within_1sigma']*100:.0f}%  "
                f"2σ_cov={cal['fraction_within_2sigma']*100:.0f}%  "
                f"cal_err={cal['calibration_error']:.3f}"
            )
            plot_calibration(cal, surrogate_name=surr_name,
                             save_path=f"docs/bo_ablation_calibration_{surr_name}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LVMOF-Surrogate: MOF Synthesis Prediction + Bayesian Optimization"
    )
    parser.add_argument("--data", type=str, default=None,
                        help="Path to experiment data Excel file")

    # BO arguments
    parser.add_argument("--bo", action="store_true",
                        help="Run Bayesian Optimization instead of classification pipeline")
    parser.add_argument("--bo-mode", type=str, default="simulate",
                        choices=["simulate", "recommend", "batch",
                                 "evaluate", "loco", "loco-evaluate",
                                 "learning-curve"],
                        help="BO operating mode. evaluate=multi-seed per-cluster "
                             "metrics; loco=leave-one-cluster-out generalization; "
                             "loco-evaluate=multi-seed LOCO with mean±std error "
                             "bars; learning-curve=AF vs init fraction sweep")
    parser.add_argument("--bo-surrogate", type=str, default=BO_DEFAULT_SURROGATE,
                        choices=["rf_mi", "xgb_mi", "rf_cl_mi", "xgb_cl_mi",
                                 "rf_cl_only", "xgb_cl_only"],
                        help="BO regression surrogate (matches classification pipeline variants)")
    parser.add_argument("--bo-acquisition", type=str, default=BO_DEFAULT_ACQUISITION,
                        choices=["lfbo", "lfbo_ssl", "ei", "thompson", "random",
                                 "consensus"],
                        help="Acquisition function. "
                             "lfbo=LFBO-EI weighted classifier (Song et al. ICML 2022, recovers EI). "
                             "lfbo_ssl=LFBO-EI augmented with surrogate pseudo-labels on the pool. "
                             "consensus=EI∩LFBO rank-intersection, falls back to LFBO.")
    parser.add_argument("--bo-batch-strategy", type=str, default=None,
                        choices=["constant_liar", "kriging_believer", "diverse_greedy"],
                        help="Batch selection strategy (auto-selected if omitted). "
                             "EI supports constant_liar (pessimistic, more diverse) "
                             "and kriging_believer (optimistic, more exploitative). "
                             "LFBO/thompson/random use diverse_greedy automatically.")
    parser.add_argument("--bo-diversity-lambda", type=float, default=BO_DIVERSITY_LAMBDA,
                        help="Diversity weight for diverse_greedy batch selection "
                             "(0=pure quality, 1=pure diversity; default 0.3).")
    parser.add_argument("--bo-batch-size", type=int, default=BO_BATCH_SIZE,
                        help="Batch size for batch BO mode")
    parser.add_argument("--bo-iterations", type=int, default=BO_N_ITERATIONS,
                        help="Number of BO iterations")
    parser.add_argument("--bo-ablation", action="store_true",
                        help="Run full BO ablation study")
    parser.add_argument("--bo-ablation-n-seeds", type=int, default=3,
                        help="Number of seeds for --bo-ablation (default 3). "
                             "Additional seeds improve replication; paired tests are reported "
                             "via bo_paired_compare.py.")
    parser.add_argument("--bo-ablation-methods", type=str, nargs="+", default=None,
                        choices=["lfbo", "random", "ei", "thompson",
                                 "consensus"],
                        help="Restrict --bo-ablation to a subset of acquisitions "
                             "(default: supported acquisitions). Example: "
                             "`--bo-ablation-methods lfbo ei` for a focused comparison.")
    parser.add_argument("--bo-ablation-surrogates", type=str, nargs="+", default=None,
                        choices=["rf_mi", "xgb_mi", "rf_cl_mi", "xgb_cl_mi",
                                 "rf_cl_only", "xgb_cl_only"],
                        help="Restrict the surrogate sweep for surrogate-sensitive "
                             "acquisitions in --bo-ablation (default: all six).")
    parser.add_argument("--bo-include-mlr", action="store_true",
                        help="Include metal_over_linker_ratio as a controllable BO parameter (off by default)")
    parser.add_argument("--bo-ranking-target", action="store_true",
                        help="Experimental rank-normalised target for archived replay only. "
                             "Unavailable for recommendation until utility units and validation are defined.")
    parser.add_argument("--bo-feasibility", action="store_true",
                        help="Compatibility flag. Declared numerical process bounds are always enforced; "
                             "no chemical compatibility or vessel safety inference is made.")
    parser.add_argument("--bo-eval-seeds", type=int, default=5,
                        help="Number of random seeds for --bo-mode evaluate / "
                             "loco-evaluate / learning-curve (default 5)")

    # Classification pipeline options
    parser.add_argument("--skip-tuning", action="store_true",
                        help="Refresh raw features without running independent validation or parameter tuning.")

    # Recommendation mode args
    parser.add_argument("--bo-reaction-hours", type=float, default=72.0,
                        help="Fixed planned reaction duration in hours; used in all candidate features.")
    parser.add_argument("--bo-total-volume-ml", type=float, default=2.0)
    parser.add_argument("--bo-metal-over-linker", type=float, default=1.0,
                        help="Explicit fixed ratio when ratio search is disabled.")
    parser.add_argument("--bo-campaign", default="default")
    parser.add_argument("--bo-preview", action="store_true",
                        help="Record a preview without updating campaign state or allowing result assimilation.")
    parser.add_argument("--bo-precursor", type=str, default=None,
                        help="Precursor SMILES for recommend mode")
    parser.add_argument("--bo-linker", type=str, default=None,
                        help="Linker SMILES for recommend mode")
    parser.add_argument("--bo-modulator", type=str, default=None,
                        help="Modulator SMILES for recommend mode")
    parser.add_argument("--bo-observed-pairs", action="store_true",
                        help="Restrict solvent search space to (sol1, sol2) pairs "
                             "observed together in training data. Default: all "
                             "combinations of individually-used solvents.")
    parser.add_argument("--bo-solvent-filter", type=str, default="permissive",
                        choices=["permissive", "strict", "off"],
                        help="How to restrict the candidate solvent pool when the "
                             "exact-chemistry recenter gate fires. "
                             "'permissive' (default): pure-single candidates must use "
                             "an anchor-success solvent, but binary mixtures pass if "
                             "at least one component is an anchor solvent — allows "
                             "co-solvent exploration (e.g., DMF/DCM if DMF anchored). "
                             "'strict': both components must be in the anchor set "
                             "(conservative — pure anchor solvents and their pairwise "
                             "mixtures only). "
                             "'off': no filter; all enumerated solvent pairs eligible.")

    args = parser.parse_args()

    # Auto-resolve batch strategy based on acquisition function
    if args.bo:
        from bo_core import resolve_batch_strategy
        args.bo_batch_strategy = resolve_batch_strategy(
            args.bo_acquisition, args.bo_batch_strategy
        )

    if args.bo:
        if args.bo_ablation:
            run_bo_ablation(args)
        else:
            run_bo(args)
    else:
        main(data_path=args.data, skip_tuning=args.skip_tuning)
