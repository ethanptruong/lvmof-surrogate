"""Read-only status helpers — dataset stats, BO history, model freshness.

Backs the Home page and the Model-Confidence page.  All paths are resolved
relative to the project root, which is the parent of the ``app/`` directory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import joblib
import pandas as pd

from config import BO_CHECKPOINT_DIR, BO_DEFAULT_SURROGATE, DATA_FILE_PATH

# ── Path constants ───────────────────────────────────────────────────────────
PROJECT_ROOT      = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHECKPOINT_DIR    = os.path.join(PROJECT_ROOT, "checkpoints")
# The BO loop's BOCheckpointer writes its state under ``checkpoints/bo/`` (see
# ``config.BO_CHECKPOINT_DIR``), not directly under ``checkpoints/``. Source
# the path from config so the GUI and the BO loop stay in lock-step if anyone
# ever moves the directory.
RECOMMEND_STATE   = os.path.join(PROJECT_ROOT, BO_CHECKPOINT_DIR, "recommend_state.pkl")
BEST_PARAMS       = os.path.join(CHECKPOINT_DIR, "best_params.pkl")
FEATURES_CKPT     = os.path.join(CHECKPOINT_DIR, "features.pkl")
DATA_CKPT         = os.path.join(CHECKPOINT_DIR, "data.pkl")
DATA_FILE         = os.path.join(PROJECT_ROOT, DATA_FILE_PATH)
DOCS_DIR          = os.path.join(PROJECT_ROOT, "docs")


@dataclass
class DatasetSummary:
    """Aggregate statistics derived from the source Excel file."""

    n_experiments: int
    best_score: Optional[float]
    best_experiment_id: Optional[Any]
    last_modified: Optional[datetime]
    df_path: str

    @property
    def best_score_label(self) -> str:
        if self.best_score is None:
            return "n/a"
        s = int(self.best_score)
        if s >= 6:
            return f"{s} (crystalline)"
        if s >= 3:
            return f"{s} (partial)"
        return f"{s} (amorphous)"


@dataclass
class IterationHistory:
    """Summary of the persistent BO recommend state."""

    iteration: int
    n_data_at_each_iter: list[int] = field(default_factory=list)
    surrogate_name: Optional[str] = None
    acquisition_name: Optional[str] = None
    last_run_mtime: Optional[datetime] = None
    recommendations: list[dict] = field(default_factory=list)

    @property
    def n_runs(self) -> int:
        return len(self.recommendations)


@dataclass
class ModelStatus:
    """Whether saved tuning is usable for the currently selected surrogate."""

    tuned: bool
    tuned_at: Optional[datetime]
    surrogate_name: str = BO_DEFAULT_SURROGATE
    reason: Optional[str] = None
    selection_run: Optional[str] = None

    @property
    def label(self) -> str:
        if self.tuned:
            date = f" ({self.tuned_at:%Y-%m-%d})" if self.tuned_at else ""
            return f"Tuned settings available for {self.surrogate_name}{date}"
        return f"Tuned settings unavailable for {self.surrogate_name}"

    @property
    def detail(self) -> str:
        messages = {
            "no_tuning_checkpoint": "No saved tuning is available for the selected model.",
            "unreadable_tuning_checkpoint": "The saved tuning file could not be read.",
            "invalid_tuning_checkpoint": "The saved tuning file is invalid.",
            "scientific_version_changed": "Saved tuning belongs to an earlier scientific implementation.",
            "current_inputs_unavailable": "The current scientific inputs could not be verified.",
            "current_feature_provenance_unavailable": "Current feature provenance is unavailable.",
            "missing_feature_bundle": "Verified features for the current dataset are unavailable.",
            "unreadable_feature_bundle": "The saved feature bundle could not be read.",
            "invalid_feature_bundle": "The saved feature bundle failed its integrity checks.",
            "stale_feature_bundle": "Saved features differ from the current data, code, descriptors, or software.",
            "feature_schema_changed": "The input feature schema differs from the saved tuning.",
            "data_code_or_environment_changed": "Saved tuning differs from the current data, code, descriptors, or software.",
            "no_parameters_for_selected_model": "Saved tuning has no parameter set for the selected model.",
            "invalid_selected_model_parameters": "The selected model's saved parameter set is invalid.",
            "unknown_surrogate": "The selected model is not supported.",
        }
        if self.tuned:
            return "Saved tuning matches the current scientific inputs. Predictive validation is reported separately in Model Confidence."
        return messages.get(self.reason, "Saved tuning is unavailable for the selected model.")


# ── Loaders ──────────────────────────────────────────────────────────────────

def dataset_summary() -> DatasetSummary:
    """Read the experiment Excel file and return basic stats.

    Re-reads on every call so the GUI always reflects the on-disk state
    (after a Record-result write, the chemist sees the updated count
    immediately).
    """
    if not os.path.exists(DATA_FILE):
        return DatasetSummary(
            n_experiments=0, best_score=None, best_experiment_id=None,
            last_modified=None, df_path=DATA_FILE,
        )

    # Use the canonical loader so unnamed/artifact columns are handled
    # the same way as the training pipeline.
    from data_processing import load_data
    df = load_data(DATA_FILE)

    score_col = "pxrd_score" if "pxrd_score" in df.columns else None
    best_score = None
    best_id = None
    if score_col:
        s = pd.to_numeric(df[score_col], errors="coerce")
        if s.notna().any():
            i = int(s.idxmax())
            best_score = float(s.iloc[i])
            id_col = "experiment_id" if "experiment_id" in df.columns else None
            best_id = df.iloc[i][id_col] if id_col else None

    mtime = datetime.fromtimestamp(os.path.getmtime(DATA_FILE))
    return DatasetSummary(
        n_experiments=len(df),
        best_score=best_score,
        best_experiment_id=best_id,
        last_modified=mtime,
        df_path=DATA_FILE,
    )


def iteration_history() -> IterationHistory:
    """Load the BO recommend checkpoint, returning an empty history if none."""
    if not os.path.exists(RECOMMEND_STATE):
        return IterationHistory(iteration=0)

    state = joblib.load(RECOMMEND_STATE)
    return IterationHistory(
        iteration=int(state.get("iteration", 0)),
        n_data_at_each_iter=list(state.get("n_data_at_each_iter", [])),
        surrogate_name=state.get("surrogate_name"),
        acquisition_name=state.get("acquisition_name"),
        last_run_mtime=datetime.fromtimestamp(os.path.getmtime(RECOMMEND_STATE)),
        recommendations=list(state.get("recommendations", [])),
    )


def model_status(surrogate_name: Optional[str] = None) -> ModelStatus:
    """Check tuning against current inputs without fitting or changing files.

    Validate the authoritative raw feature bundle, not its disposable schema
    companion. Inference recreates that companion from the same bundle before
    applying ``validated_parameter_checkpoint``.
    """
    from scientific_provenance import (input_identity, validated_feature_bundle,
                                       validated_parameter_checkpoint)

    selected = BO_DEFAULT_SURROGATE if surrogate_name is None else surrogate_name

    def unavailable(reason):
        return ModelStatus(tuned=False, tuned_at=None,
                           surrogate_name=selected, reason=reason)

    if not os.path.exists(BEST_PARAMS):
        return unavailable("no_tuning_checkpoint")
    try:
        parameters = joblib.load(BEST_PARAMS)
    except Exception:
        return unavailable("unreadable_tuning_checkpoint")

    # Classify malformed/legacy files before touching the feature matrix.
    _, preliminary = validated_parameter_checkpoint(parameters, surrogate_name=selected)
    if preliminary["reason"] != "current_feature_provenance_unavailable":
        return unavailable(preliminary["reason"])
    try:
        current = input_identity(DATA_FILE)
    except Exception:
        return unavailable("current_inputs_unavailable")
    if not os.path.exists(FEATURES_CKPT):
        return unavailable("missing_feature_bundle")
    try:
        bundle = joblib.load(FEATURES_CKPT)
    except Exception:
        return unavailable("unreadable_feature_bundle")
    if not isinstance(bundle, dict):
        return unavailable("invalid_feature_bundle")
    if bundle.get("provenance") != current:
        return unavailable("stale_feature_bundle")
    try:
        validated_feature_bundle(bundle, provenance=current)
    except Exception:
        return unavailable("invalid_feature_bundle")
    _, selection = validated_parameter_checkpoint(
        parameters, schema=bundle["feature_schema"], provenance=current,
        surrogate_name=selected,
    )
    if selection["source"] != "matching_tuning_checkpoint":
        return unavailable(selection["reason"])
    try:
        tuned_at = datetime.fromtimestamp(os.path.getmtime(BEST_PARAMS))
    except OSError:
        return unavailable("unreadable_tuning_checkpoint")
    return ModelStatus(
        tuned=True, tuned_at=tuned_at, surrogate_name=selected,
        selection_run=selection.get("selection_run"),
    )


def list_recommendation_csvs() -> list[str]:
    """Return absolute paths of every BO recommendation CSV in ``docs/``,
    newest first."""
    if not os.path.isdir(DOCS_DIR):
        return []
    files = [
        os.path.join(DOCS_DIR, f)
        for f in os.listdir(DOCS_DIR)
        if f.startswith("bo_recommendations_iter") and f.endswith(".csv")
    ]
    files.sort(key=os.path.getmtime, reverse=True)
    return files


def latest_recommendation_csv() -> Optional[str]:
    files = list_recommendation_csvs()
    return files[0] if files else None


def list_calibration_plots() -> list[str]:
    """All ``bo_calibration_*.png`` plots in ``docs/``, newest first."""
    if not os.path.isdir(DOCS_DIR):
        return []
    files = [
        os.path.join(DOCS_DIR, f)
        for f in os.listdir(DOCS_DIR)
        if f.startswith("bo_calibration_") and f.endswith(".png")
    ]
    files.sort(key=os.path.getmtime, reverse=True)
    return files


def list_shap_csvs() -> list[str]:
    """All ``shap_importance_*.csv`` files at the project root, newest first.

    Legacy helper kept for callers that just want raw paths. New UI code
    should prefer :func:`shap_csv_index`, which deduplicates across the
    ``shap_importance_*`` / ``shap_named_*`` naming conventions and
    returns structured (model, feature-block, path) metadata.
    """
    if not os.path.isdir(PROJECT_ROOT):
        return []
    files = [
        os.path.join(PROJECT_ROOT, f)
        for f in os.listdir(PROJECT_ROOT)
        if f.startswith("shap_importance_") and f.endswith(".csv")
    ]
    files.sort(key=os.path.getmtime, reverse=True)
    return files


@dataclass
class ShapCsvEntry:
    """One per-pipeline SHAP importance CSV, with the feature-block decoded."""

    path: str
    model_family: str   # "RF" or "XGB"
    feature_block: str  # "MI only" | "CL + MI" | "CL only (triplet)" | ...
    label: str          # human-readable, e.g. "RF · CL + MI"
    mtime: float


def shap_csv_index() -> list[ShapCsvEntry]:
    """Return one SHAP CSV per (model_family, feature_block) pipeline.

    The training pipeline has historically written SHAP importances under
    two filename conventions:

    - Legacy (``run_shap.py`` / ``evaluation.run_shap_featurized``):
      ``shap_importance_{pipe_slug}_{kind}.csv`` where ``pipe_slug`` is
      ``pipe_label.replace(" ", "_").replace("|", "-")`` and ``kind`` is
      ``aggregated`` / ``threshold_0`` / ``threshold_1``.
    - Notebook cell (current ``evaluation.py`` plotting helper):
      ``shap_named_{safe_label}.csv`` where ``safe_label`` only strips
      shell-unsafe characters from the pipe label (spaces and pipes
      survive as themselves and become ``  _``).

    Both files carry the same per-feature ``mean_abs_shap`` column. This
    function recognises both, dedupes to the **most recent CSV per
    pipeline**, and decodes the model family + feature block so the UI
    can show a friendly label instead of a slug.
    """
    if not os.path.isdir(PROJECT_ROOT):
        return []

    # Map (model_family, feature_block) → newest ShapCsvEntry seen so far.
    bucket: dict[tuple[str, str], ShapCsvEntry] = {}
    for fname in os.listdir(PROJECT_ROOT):
        if not fname.endswith(".csv"):
            continue
        if not (fname.startswith("shap_importance_")
                or fname.startswith("shap_named_")):
            continue

        # Strip prefix + ``.csv`` so we can decode the pipe label.
        if fname.startswith("shap_importance_"):
            stem = fname[len("shap_importance_"):-len(".csv")]
            # Legacy slug: "RF__-_MI_only_aggregated" — chop the kind suffix.
            for kind in ("_aggregated", "_threshold_0", "_threshold_1"):
                if stem.endswith(kind):
                    stem = stem[:-len(kind)]
                    break
            pipe_label = (stem.replace("_-_", " | ")
                              .replace("__", "  ")
                              .replace("_", " "))
        else:
            # shap_named convention: the only filename-unsafe character
            # the saver replaces is the pipe (``|`` → ``_``); spacing
            # around it is whatever the pipe label had. RF labels in
            # run_shap.py column-align with two spaces ("RF  | MI only"
            # → "RF  _ MI only"), while XGB has one ("XGB | MI only" →
            # "XGB _ MI only"). Restore the pipe with a regex that
            # tolerates either spacing.
            import re as _re
            stem = fname[len("shap_named_"):-len(".csv")]
            pipe_label = _re.sub(r"\s+_\s+", " | ", stem, count=1)

        family = "RF" if pipe_label.lstrip().startswith("RF") else (
            "XGB" if pipe_label.lstrip().startswith("XGB") else "?")
        # Everything after the first "|" is the feature-block descriptor.
        if "|" in pipe_label:
            block = pipe_label.split("|", 1)[1].strip()
        else:
            block = pipe_label.strip()

        full = os.path.join(PROJECT_ROOT, fname)
        try:
            mtime = os.path.getmtime(full)
        except OSError:
            continue

        entry = ShapCsvEntry(
            path=full,
            model_family=family,
            feature_block=block,
            label=f"{family} · {block}",
            mtime=mtime,
        )
        key = (family, block)
        existing = bucket.get(key)
        if existing is None or entry.mtime > existing.mtime:
            bucket[key] = entry

    # Stable ordering: by family then by feature block.
    _BLOCK_ORDER = ["MI only", "CL + MI", "CL only (triplet)",
                    "CL only (supcon)", "CL only"]
    def _sort_key(e: ShapCsvEntry) -> tuple[int, int]:
        fam_rank = {"RF": 0, "XGB": 1}.get(e.model_family, 9)
        try:
            blk_rank = _BLOCK_ORDER.index(e.feature_block)
        except ValueError:
            blk_rank = 99
        return (fam_rank, blk_rank)

    return sorted(bucket.values(), key=_sort_key)


def checkpoint_inventory() -> list[dict]:
    """List ``checkpoints/`` files with size + mtime for the Admin page."""
    if not os.path.isdir(CHECKPOINT_DIR):
        return []
    out = []
    for entry in sorted(os.listdir(CHECKPOINT_DIR)):
        full = os.path.join(CHECKPOINT_DIR, entry)
        try:
            st = os.stat(full)
        except OSError:
            continue
        out.append({
            "name":   entry,
            "size":   st.st_size,
            "mtime":  datetime.fromtimestamp(st.st_mtime),
            "is_dir": os.path.isdir(full),
        })
    return out
