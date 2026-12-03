"""Content identities for scientific inputs, schemas, code and result artifacts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import copy
import json
import math
import os
import platform
import tempfile
from pathlib import Path


SCIENCE_VERSION = "compass-science-v2"
SURROGATE_PARAMETER_KEYS = {
    "rf_mi": "best_rf_mi_params",
    "xgb_mi": "best_xgb_mi_params",
    "rf_cl_mi": "best_rf_cl_mi_params",
    "xgb_cl_mi": "best_xgb_cl_mi_params",
    "rf_cl_only": "best_rf_cl_only_params",
    "xgb_cl_only": "best_xgb_cl_only_params",
}
SCIENTIFIC_FILES = (
    "main.py", "config.py", "models.py", "featurization.py", "feature_assembly.py",
    "data_processing.py", "modulator_presence.py", "dimensionality.py", "bo_core.py", "bo_featurize.py",
    "recipe_contract.py", "campaign_state.py", "scientific_provenance.py",
    "scientific_contracts.py", "scientific_preprocessing.py", "chemistry_contract.py",
    "pipeline.py", "evaluation.py", "lfbo_reference.py", "legacy_lfbo_comparator.py",
    "uncertainty_calibration.py", "publication_validation.py", "bo_metrics.py",
    "bo_paired_compare.py", "cosmo_features.py", "smiles_cache.py", "requirements.txt",
    "training_eligibility.py",
)


def native(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(item) for item in value]
    if hasattr(value, "tolist"):
        return native(value.tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def digest_json(value):
    return hashlib.sha256(json.dumps(native(value), sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_identity(root=None):
    root = Path(root or Path(__file__).parent)
    return {name: file_digest(root / name) for name in SCIENTIFIC_FILES if (root / name).is_file()}


def environment_identity():
    versions = {"python": platform.python_version(), "architecture": platform.machine()}
    for name in ("numpy", "scipy", "scikit-learn", "pandas", "rdkit", "torch",
                 "transformers", "xgboost", "imbalanced-learn", "mordred", "mendeleev",
                 "morfeus-ml", "dscribe", "ase", "drfp", "optuna", "joblib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def external_resource_identity(root=None):
    """Hash local descriptor resources without downloads or model loading.

    Relative paths follow the working directory used by the feature pipeline.
    Missing files are recorded explicitly so synthetic tests require no assets.
    No experimental row identity or molecular input is read here.
    """
    from config import CHEMBERTA_MODEL, CHEMBERTA_REVISION, TEP_MODEL_SHA256
    root = Path(root) if root is not None else Path.cwd()

    def local_file(path):
        if not path.exists():
            return {"status": "missing", "sha256": None}
        if not path.is_file():
            return {"status": "not_a_regular_file", "sha256": None}
        return {"status": "present", "sha256": file_digest(path), "bytes": path.stat().st_size}

    profiles_dir = root / "data" / "solvent_cosmo"
    profiles = {path.name: local_file(path) for path in sorted(profiles_dir.glob("VT2005-*-PROF.txt"))}
    tep_path = Path(os.environ.get("COMPASS_TEP_MODEL_PATH", "LGBMReg_model.pkl"))
    if not tep_path.is_absolute():
        tep_path = root / tep_path
    tep = local_file(tep_path)
    tep["configured_sha256"] = TEP_MODEL_SHA256
    tep["matches_configured_sha256"] = tep["sha256"] == TEP_MODEL_SHA256 if tep["status"] == "present" else None
    return {
        "cosmo_index": local_file(root / "data" / "VT-2005_Sigma_Profile_Database_Index_v2.xlsx"),
        "cosmo_profiles": {"status": "present" if profiles else "missing", "files": profiles,
                           "catalog_sha256": digest_json(profiles)},
        "tep_model": tep,
        "chemberta": {"model": CHEMBERTA_MODEL, "revision": CHEMBERTA_REVISION,
                      "identity_basis": "frozen_remote_revision_no_network_lookup"},
    }


def input_identity(data_path):
    code = code_identity()
    return {"science_version": SCIENCE_VERSION, "data_sha256": file_digest(data_path),
            "code_sha256": digest_json(code), "code_files": code,
            "environment": environment_identity(), "external_resources": external_resource_identity()}


def completed_input_identity(data_path, initial_identity):
    """Verify stable inputs, allowing a missing pinned TEP file to be fetched."""
    current = input_identity(data_path)
    comparable = copy.deepcopy(initial_identity)
    before_tep = comparable.get("external_resources", {}).get("tep_model", {})
    after_tep = current["external_resources"]["tep_model"]
    if (before_tep.get("status") == "missing" and after_tep.get("status") == "present"
            and after_tep.get("matches_configured_sha256") is True
            and before_tep.get("configured_sha256") == after_tep.get("configured_sha256")):
        comparable["external_resources"]["tep_model"] = after_tep
    if comparable != current:
        raise ValueError("Scientific input contents changed during feature generation.")
    return current


def validated_parameter_checkpoint(checkpoint, *, schema=None, provenance=None,
                                   surrogate_name=None):
    """Reuse tuned settings only for the exact inputs and requested model.

    The optional model name preserves existing whole-checkpoint callers while
    giving inference and the status dashboard the same selected-model gate.
    A missing or invalid checkpoint continues to select declared defaults.
    """
    status = {"source": "declared_defaults", "reason": "no_tuning_checkpoint"}
    if surrogate_name is not None and (not isinstance(surrogate_name, str)
                                       or surrogate_name not in SURROGATE_PARAMETER_KEYS):
        status["reason"] = "unknown_surrogate"
        return {}, status
    if checkpoint is not None and not isinstance(checkpoint, dict):
        status["reason"] = "invalid_tuning_checkpoint"
        return {}, status
    if not checkpoint:
        return {}, status
    if checkpoint.get("science_version") != SCIENCE_VERSION:
        status["reason"] = "scientific_version_changed"
    elif schema is None or provenance is None:
        status["reason"] = "current_feature_provenance_unavailable"
    elif checkpoint.get("schema_sha256") != digest_json(schema):
        status["reason"] = "feature_schema_changed"
    elif checkpoint.get("provenance") != provenance:
        status["reason"] = "data_code_or_environment_changed"
    else:
        if surrogate_name is not None:
            key = SURROGATE_PARAMETER_KEYS[surrogate_name]
            if key not in checkpoint:
                status["reason"] = "no_parameters_for_selected_model"
                return {}, status
            parameters = checkpoint[key]
            if (not isinstance(parameters, dict) or not parameters
                    or any(not isinstance(name, str) or not name for name in parameters)):
                status["reason"] = "invalid_selected_model_parameters"
                return {}, status
        return checkpoint, {"source": "matching_tuning_checkpoint", "reason": None,
                            "selection_run": checkpoint.get("selection_run"),
                            "selection_scope": "full_data_raw_score_mae_tuning"}
    return {}, status


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(native(payload), stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_joblib(path, payload):
    """Replace a private binary checkpoint only after a complete durable write."""
    import joblib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            joblib.dump(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def archive_legacy_feature_cache(path, bundle):
    """Preserve a recognized pre-provenance cache before regenerating features.

    Legacy values never enter the corrected fit. Unknown or corrupted current
    formats still fail closed. The source workbook is not modified.
    """
    legacy_fields = {"fingerprint", "schema", "X_cv", "y_raw", "y_remapped",
                     "df_merged", "mask", "process_cols_present", "df_inventory",
                     "fitted_vt", "n_raw_features", "n_chem_features"}
    if (not isinstance(bundle, dict) or bundle.get("schema") != "v2_no_kmeans"
            or not legacy_fields <= set(bundle)):
        raise ValueError("Feature cache is not a recognized legacy schema.")
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ValueError("Legacy feature cache is not a regular file.")
    directory = source.parent / "legacy_feature_caches"
    if directory.is_symlink():
        raise ValueError("Legacy feature archive must not be a symlink.")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    digest = file_digest(source)
    target = directory / ("features-v2_no_kmeans-" + digest + ".pkl")
    if target.is_symlink():
        raise ValueError("Legacy feature archive must not be a symlink.")
    try:
        # Same-volume hard links preserve exact bytes without a second large
        # copy. A later atomic cache replacement leaves this inode intact.
        os.link(source, target)
    except FileExistsError:
        pass
    if file_digest(target) != digest:
        raise ValueError("Legacy feature cache changed during archival.")
    atomic_json(target.with_suffix(".json"), {
        "schema": "compass-legacy-feature-archive-v1",
        "legacy_schema": bundle["schema"], "sha256": digest,
        "bytes": target.stat().st_size,
        "action": "preserved_before_fresh_feature_regeneration",
        "legacy_features_reused": False,
    })
    return target


def validated_feature_bundle(bundle, *, provenance):
    """Check the authoritative raw matrix, targets, row mask, schema and inventory.

    Companion schema files are disposable views of this bundle. A matching
    provenance value alone does not establish internal row/column consistency.
    """
    import numpy as np
    import pandas as pd
    from scientific_contracts import validate_experiment_ids, validate_pxrd_scores

    required = {"schema", "bundle_version", "provenance", "X_cv", "y_raw", "y_remapped",
                "df_merged", "mask", "feature_schema", "feature_schema_sha256", "df_inventory"}
    if not isinstance(bundle, dict) or not required <= set(bundle):
        raise ValueError("Raw feature cache is incomplete; regenerate the authoritative bundle.")
    if (bundle["schema"] != SCIENCE_VERSION or type(bundle["bundle_version"]) is not int or bundle["bundle_version"] != 1
            or bundle["provenance"] != provenance):
        raise ValueError("Raw feature cache has incompatible scientific provenance.")
    schema = bundle["feature_schema"]
    if not isinstance(schema, dict) or not {"feature_names", "feature_groups", "discrete_mask", "process_columns"} <= set(schema):
        raise ValueError("Raw feature cache lacks a complete ordered schema.")
    if bundle["feature_schema_sha256"] != digest_json(schema):
        raise ValueError("Raw feature cache schema identity is inconsistent.")
    names = list(schema["feature_names"])
    groups = list(schema["feature_groups"])
    discrete = np.asarray(schema["discrete_mask"])
    X = np.asarray(bundle["X_cv"], dtype=float)
    has_infinity = X.ndim == 2 and any(np.isinf(X[start:start + 16]).any()
                                     for start in range(0, len(X), 16))
    if (X.ndim != 2 or X.shape[1] != len(names) or len(set(names)) != len(names)
            or any(not isinstance(name, str) or not name for name in names)
            or len(groups) != len(names) or discrete.dtype != bool
            or discrete.shape != (len(names),) or has_infinity):
        raise ValueError("Raw feature cache matrix and ordered schema disagree.")
    merged, inventory = bundle["df_merged"], bundle["df_inventory"]
    if not isinstance(merged, pd.DataFrame) or not isinstance(inventory, pd.DataFrame):
        raise ValueError("Raw feature cache lacks its record and inventory tables.")
    validate_experiment_ids(merged)
    validate_experiment_ids(inventory)
    if merged["experiment_id"].tolist() != inventory["experiment_id"].tolist():
        raise ValueError("Raw feature cache inventory row identities disagree.")
    scores = validate_pxrd_scores(merged["pxrd_score"], allow_missing=True)
    mask = np.asarray(bundle["mask"])
    expected_mask = np.isfinite(scores)
    if mask.dtype != bool or mask.shape != expected_mask.shape or not np.array_equal(mask, expected_mask):
        raise ValueError("Raw feature cache row mask disagrees with scored records.")
    expected_scores = scores[mask]
    targets = np.asarray(bundle["y_raw"])
    categories = np.asarray(bundle["y_remapped"])
    expected_categories = np.where(expected_scores <= 2, 0, np.where(expected_scores <= 5, 1, 2))
    if (len(X) != len(expected_scores) or targets.shape != expected_scores.shape
            or not np.array_equal(targets, expected_scores)
            or categories.shape != expected_categories.shape
            or not np.array_equal(categories, expected_categories)):
        raise ValueError("Raw feature cache outcomes and feature rows disagree.")
    receipt = bundle.get("analysis_receipt")
    receipt_required = "training_eligibility.py" in provenance.get("code_files", {})
    if receipt_required or receipt is not None:
        if (not isinstance(receipt, dict) or receipt.get("schema_version") != 1
                or bundle.get("analysis_receipt_sha256") != digest_json(receipt)
                or receipt.get("source_data_sha256") != provenance.get("data_sha256")
                or receipt.get("analysis_records") != len(merged)
                or receipt.get("scored_records") != len(expected_scores)
                or receipt.get("analysis_record_ids_sha256") != digest_json(merged["experiment_id"].astype(str).tolist())):
            raise ValueError("Raw feature cache analysis receipt is inconsistent.")
        eligibility = receipt.get("training_eligibility", {})
        from training_eligibility import TRAINING_ELIGIBILITY_POLICY_VERSION
        counts = [eligibility.get(key) for key in ("source_records", "eligible_records", "excluded_records")]
        if (any(type(value) is not int or value < 0 for value in counts)
                or counts[0] != counts[1] + counts[2] or counts[1] != len(merged)
                or eligibility.get("policy_version") != TRAINING_ELIGIBILITY_POLICY_VERSION
                or eligibility.get("selection_used_outcomes") is not False
                or eligibility.get("raw_records_preserved") is not True):
            raise ValueError("Raw feature cache training eligibility is inconsistent.")
        precision = receipt.get("solvent_fraction_precision")
        if receipt_required or precision is not None:
            from data_processing import SOLVENT_FRACTION_PRECISION_POLICY
            if not isinstance(precision, dict):
                raise ValueError("Raw feature cache solvent precision receipt is missing.")
            changes = precision.get("changes")
            precision_counts = [precision.get(key) for key in
                                ("rows_examined", "rows_reconciled", "fraction_cells_reconciled")]
            if (precision.get("policy") != SOLVENT_FRACTION_PRECISION_POLICY
                    or precision.get("source_records_modified") is not False
                    or precision.get("maximum_absolute_fraction_delta") != 0.001
                    or precision.get("maximum_absolute_fraction_sum_delta") != 0.001
                    or precision.get("floating_point_comparison_epsilon") != 1e-12
                    or any(type(value) is not int or value < 0 for value in precision_counts)
                    or precision_counts[0] != len(merged)
                    or not isinstance(changes, list) or precision_counts[1] != len(changes)
                    or precision_counts[1] > precision_counts[0]
                    or any(not isinstance(change, dict) or not isinstance(change.get("components"), list)
                           for change in changes)
                    or precision_counts[2] != sum(len(change["components"]) for change in changes)):
                raise ValueError("Raw feature cache solvent precision receipt is inconsistent.")
    return bundle


def provenance_for_request(data_path, schema, settings, *, training_ids, analysis_receipt=None):
    provenance = {**input_identity(data_path), "schema_sha256": digest_json(schema),
            "settings": native(settings), "training_ids": [str(value) for value in training_ids],
            "validation_status": "unvalidated_current_serving_model"}
    if analysis_receipt is not None:
        if analysis_receipt.get("source_data_sha256") != provenance["data_sha256"]:
            raise ValueError("Source workbook changed during recommendation; rerun with the current input.")
        provenance["analysis_receipt_sha256"] = digest_json(analysis_receipt)
    return provenance
