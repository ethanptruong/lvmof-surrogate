"""Subprocess adapters for retuning and refreshing the scientific pipeline."""

from __future__ import annotations

import glob
import os
import shutil
from typing import Optional

from app.services.bo_runner import RunStatus, compute_state_guard, start_job
from config import BO_CHECKPOINT_DIR

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RECOMMEND_STATE = os.path.join(PROJECT_ROOT, BO_CHECKPOINT_DIR, "recommend_state.pkl")


def _persist_artifacts() -> None:
    """Copy root-level evaluation figures/CSVs onto the persistent volume.

    In the deployed container the project root is the ephemeral image layer:
    anything regenerated there vanishes on restart/redeploy. The entrypoint
    overlays ``$COMPASS_DATA_DIR/artifacts`` back onto the root at boot, so
    copying there makes fresh plots survive. Locally (no volume) this is a
    no-op - the project root is already persistent.
    """
    vol = os.environ.get("COMPASS_DATA_DIR", "")
    if not vol or not os.path.isdir(vol):
        return
    dest = os.path.join(vol, "artifacts")
    os.makedirs(dest, exist_ok=True)
    n = 0
    for pattern in ("*.png", "*.csv"):
        for src in glob.glob(os.path.join(PROJECT_ROOT, pattern)):
            shutil.copy2(src, dest)
            n += 1
    print(f"  Persisted {n} figures/CSVs to {dest}")


def start_retune(
    *,
    skip_tuning: bool = False,
    data_path: Optional[str] = None,
) -> RunStatus:
    """Launch a fresh nested evaluation or an explicit feature refresh.

    Parameters
    ---
    skip_tuning : if True, only re-run evaluation against the existing
                  ``best_params.pkl``.  Use this to refresh plots after a
                  small data change without paying the multi-hour Optuna cost.
    data_path   : optional override for the data file path.
    """
    return start_job("retune", {"data_path": data_path, "skip_tuning": skip_tuning})


def start_update(*, data_path: Optional[str] = None) -> RunStatus:
    """Re-featurize current data and refresh evaluations in an isolated worker."""
    return start_job("update", {"data_path": data_path})


def start_refeaturize(*, data_path: Optional[str] = None) -> RunStatus:
    """Rebuild feature/data caches in an isolated worker."""
    return start_job("refeaturize", {"data_path": data_path})


def reset_recommend_state() -> bool:
    """Archive campaign search state, preserving requests and experiment links."""
    import uuid
    from pathlib import Path
    with compute_state_guard():
        directory = Path(RECOMMEND_STATE).parent
        paths = sorted(directory.glob("campaign_*.pkl"))
        if not paths:
            return False
        archive = directory / "campaign_resets" / uuid.uuid4().hex
        archive.mkdir(parents=True)
        for path in paths:
            os.replace(path, archive / path.name)
        return True
