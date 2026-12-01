"""Durable, isolated workers for COMPASS compute jobs.

The web process never imports the scientific pipeline. Each job runs in a
separate Python process, with its request, status and output on the persistent
checkpoint volume. A browser reconnect can recover the same job by ID.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional

from config import (BO_BATCH_SIZE, BO_DEFAULT_ACQUISITION,
                    BO_DEFAULT_SURROGATE, BO_N_ITERATIONS)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Website recommendations have a separate default from CLI simulations/evaluation.
RECOMMEND_DEFAULT_ACQUISITION = "lfbo"
MAX_LOG_BYTES = 64 * 1024
MAX_LOG_LINES = 400
START_GRACE_SECONDS = 30
JOB_KINDS = {"recommend", "simulate", "evaluate", "retune", "update", "refeaturize"}
_PROCESSES: dict[str, subprocess.Popen] = {}
_COMPUTE_LOCKS: dict[str, Any] = {}
_COMPUTE_LOCKS_GUARD = threading.Lock()


class ComputeBusyError(RuntimeError):
    """A state edit conflicts with an active compute job."""


def jobs_dir() -> Path:
    """Use the existing persistent checkpoint directory by default."""
    return Path(os.environ.get("COMPASS_JOB_DIR", str(PROJECT_ROOT / "checkpoints" / "jobs")))


@contextmanager
def compute_state_guard():
    """Reject state edits during computation, without blocking the page.

    Reuse one thread-local FileLock object per path so an outer UI transaction
    can safely call a service which also acquires this guard.
    """
    from filelock import FileLock, Timeout
    directory = jobs_dir()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = str((directory / "compute.lock").resolve())
    with _COMPUTE_LOCKS_GUARD:
        if path not in _COMPUTE_LOCKS:
            _COMPUTE_LOCKS[path] = FileLock(path, timeout=0)
        lock = _COMPUTE_LOCKS[path]
    try:
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise ComputeBusyError(
            "A compute job is running. Wait for completion before editing or resetting recommendations."
        ) from exc
    try:
        yield
    finally:
        lock.release()


def job_directory(job_id: str) -> Path:
    if not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise ValueError("Invalid job ID.")
    return jobs_dir() / job_id


def _atomic_write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as fh:
            json.dump(value, fh, allow_nan=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        value = json.load(fh)
    if not isinstance(value, dict):
        raise ValueError(f"Invalid job record: {path.name}")
    return value


def _process_token(pid: int) -> str | None:
    """Linux process identity, including boot ID, to reject reused PIDs."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        fields = stat.rpartition(")")[2].split()
        if fields[0] == "Z":
            return None
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        return f"{boot}:{fields[19]}"
    except (OSError, IndexError):
        return None


def _worker_alive(state: dict) -> bool:
    pid = state.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        return time.time() - state["started_at"] < START_GRACE_SECONDS
    token = state.get("process_token")
    if token is not None:
        return _process_token(pid) == token
    # On non-Linux hosts the worker heartbeat is the portable liveness signal.
    return time.time() - state.get("heartbeat_at", state["started_at"]) < START_GRACE_SECONDS


def _tail_log(path: Path) -> list[str]:
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            start = max(0, fh.tell() - MAX_LOG_BYTES)
            fh.seek(start)
            raw = fh.read(MAX_LOG_BYTES)
        lines = raw.decode("utf-8", errors="replace").splitlines()
        if start and lines:
            lines = lines[1:]  # The first retained line may be incomplete.
        return lines[-MAX_LOG_LINES:]
    except FileNotFoundError:
        return []


def _exit_error(returncode: int | None) -> str:
    if returncode is None:
        return "The compute worker was interrupted or the server restarted. No completed result was recorded."
    if returncode < 0:
        try:
            name = signal.Signals(-returncode).name
        except ValueError:
            name = str(-returncode)
        return (f"The compute worker stopped with signal {name}. "
                "No completed result was recorded. Check server logs for the termination cause.")
    return (f"The compute worker exited with code {returncode} without a completed result. "
            "Check the run log for details.")


def _record_exit(job_id: str, returncode: int | None) -> dict:
    path = job_directory(job_id) / "status.json"
    state = _read_json(path)
    if state.get("running", False):
        state.update(running=False, phase="Failed", error=_exit_error(returncode),
                     finished_at=time.time(), result=None, exit_code=returncode)
        _atomic_write_json(path, state)
    return state


def _default_args(**overrides: Any) -> argparse.Namespace:
    base = dict(
        data=None,
        bo=True,
        bo_mode="recommend",
        bo_surrogate=BO_DEFAULT_SURROGATE,
        bo_acquisition=BO_DEFAULT_ACQUISITION,
        bo_batch_strategy=None,
        bo_diversity_lambda=0.3,
        bo_batch_size=BO_BATCH_SIZE,
        bo_iterations=BO_N_ITERATIONS,
        bo_ablation=False,
        bo_include_mlr=False,
        bo_ranking_target=False,
        bo_feasibility=False,
        bo_eval_seeds=5,
        skip_tuning=False,
        bo_precursor=None,
        bo_linker=None,
        bo_modulator=None,
        bo_observed_pairs=False,
        bo_solvent_filter="permissive",
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def _resolve_batch_strategy(args: argparse.Namespace) -> None:
    """Apply the same auto-strategy resolution that ``main.py`` does at parse
    time so the wrapper produces identical behaviour to the CLI."""
    from bo_core import resolve_batch_strategy
    args.bo_batch_strategy = resolve_batch_strategy(
        args.bo_acquisition, args.bo_batch_strategy
    )


# -- Phase parser ---
# Map characteristic substrings printed by _run_recommend → friendly phases.
# These are best-effort heuristics; the runner falls back to "Working..."
# when none match.
_RESOURCE_PHASES: dict[str, str] = {
    "load_features": "Loading features...",
    "features_ready": "Preparing surrogate...",
    "fit_surrogate": "Fitting surrogate...",
    "surrogate_ready": "Preparing candidate search...",
    "catalog_ready": "Preparing search space...",
    "search_space_ready": "Preparing target chemistry...",
    "neighborhood_select": "Finding similar chemistry...",
    "neighborhood_ready": "Preparing target features...",
    "target_features": "Featurizing target chemistry...",
    "target_features_ready": "Preparing candidate sampling...",
    "sample_candidates": "Sampling candidate conditions...",
    "candidates_ready": "Preparing candidate features...",
    "candidate_featurization": "Featurizing candidate pool...",
    "candidate_features_ready": "Scoring candidates...",
    "surrogate_predictions_ready": "Computing acquisition values...",
    "acquisition_matrix_prepare": "Preparing acquisition training data...",
    "acquisition_classifier_fit": "Training acquisition model...",
    "acquisition_classifier_predict": "Scoring acquisition values...",
    "acquisition_ready": "Selecting recommendation batch...",
}

_PHASE_PATTERNS: list[tuple[str, str]] = [
    ("[features]",                  "Loading features..."),
    ("Featurizing from data file",  "Featurizing dataset..."),
    ("Building feature name catalog","Building feature catalog..."),
    ("Fitting surrogate",           "Fitting surrogate..."),
    ("BO RECOMMENDATION",           "Starting recommendation..."),
    ("Generating",                  "Generating candidate pool..."),
    ("LHS",                         "Sampling candidate pool..."),
    ("Scoring",                     "Scoring candidates..."),
    ("Selecting batch",             "Selecting batch..."),
    ("Top recommendations",         "Finalizing recommendations..."),
    ("Calibration",                 "Computing calibration..."),
    ("Simulation",                  "Running BO simulation..."),
]


def _phase_from_line(line: str) -> Optional[str]:
    if line.startswith("[recommend_resource] "):
        marker = re.search(r"(?:^|\s)phase=([a-z_]+)(?=\s|$)", line)
        if marker:
            # New phases must not leave an earlier feature-loading label up.
            return _RESOURCE_PHASES.get(marker.group(1), "Working...")
        return None
    for needle, phase in _PHASE_PATTERNS:
        if needle in line:
            return phase
    return None


# -- Background job state ---

@dataclass
class RunStatus:
    """Small UI snapshot. Scientific objects are never stored in a session."""

    running: bool = True
    phase: str = "Starting..."
    log: list[str] = field(default_factory=list)
    error: Optional[str] = None
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    result: Optional[Any] = None
    job_id: Optional[str] = None
    kind: Optional[str] = None
    exit_code: Optional[int] = None

    @property
    def elapsed_seconds(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.time()
        return max(0.0, end - self.started_at)


def refresh_status(status: RunStatus) -> RunStatus:
    """Refresh a handle from disk without starting or rerunning any work."""
    if status.job_id is None:
        return status
    directory = job_directory(status.job_id)
    state = _read_json(directory / "status.json")
    process = _PROCESSES.get(status.job_id)
    if state.get("running", False):
        if process is not None and process.poll() is not None:
            state = _record_exit(status.job_id, process.returncode)
        elif process is None and not _worker_alive(state):
            state = _record_exit(status.job_id, None)
    for key in ("running", "phase", "error", "started_at", "finished_at", "result", "kind", "exit_code"):
        if key in state:
            setattr(status, key, state[key])
    status.log = _tail_log(directory / "output.log")
    if status.running:
        for line in reversed(status.log):
            phase = _phase_from_line(line)
            if phase:
                status.phase = phase
                break
    return status


def load_job(job_id: str) -> RunStatus | None:
    """Recover an existing job by ID, including after a browser reconnect."""
    try:
        directory = job_directory(job_id)
        if not (directory / "status.json").is_file():
            return None
        return refresh_status(RunStatus(job_id=job_id))
    except ValueError:
        return None


def _monitor(process: subprocess.Popen, status: RunStatus) -> None:
    """Keep legacy page handles current and reap the child process."""
    try:
        while process.poll() is None:
            refresh_status(status)
            time.sleep(0.5)
        _record_exit(status.job_id, process.wait())
        refresh_status(status)
    except (OSError, ValueError) as exc:
        status.running = False
        status.phase = "Failed"
        status.error = f"Unable to read compute job status: {exc}"
        status.finished_at = time.time()
        process.wait()
    finally:
        _PROCESSES.pop(status.job_id, None)


def start_job(kind: str, args: dict[str, Any]) -> RunStatus:
    """Start an isolated worker; a shared lock admits one compute job at a time."""
    if kind not in JOB_KINDS:
        raise ValueError(f"Unknown job kind: {kind}")
    job_id = uuid.uuid4().hex
    directory = job_directory(job_id)
    directory.mkdir(parents=True, mode=0o700)
    status = RunStatus(job_id=job_id, kind=kind)
    state = {"job_id": job_id, "kind": kind, "running": True,
             "phase": "Starting...", "error": None, "result": None,
             "started_at": status.started_at, "finished_at": None,
             "pid": None, "process_token": None, "exit_code": None}
    _atomic_write_json(directory / "request.json", {"kind": kind, "args": args})
    _atomic_write_json(directory / "status.json", state)
    try:
        # Append mode also preserves any startup failure emitted before the
        # worker can write its terminal status. No process-global redirection.
        with (directory / "output.log").open("ab", buffering=0) as output:
            process = subprocess.Popen(
                [sys.executable, "-u", "-m", "app.services.job_worker", job_id],
                cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL,
                stdout=output, stderr=subprocess.STDOUT,
                start_new_session=(os.name == "posix"),
                env={**os.environ, "COMPASS_JOB_DIR": str(jobs_dir().resolve())},
            )
        _PROCESSES[job_id] = process
        threading.Thread(target=_monitor, args=(process, status), daemon=True).start()
    except (OSError, ValueError) as exc:
        state.update(running=False, phase="Failed", error=f"Unable to start compute worker: {exc}",
                     finished_at=time.time())
        _atomic_write_json(directory / "status.json", state)
        refresh_status(status)
    return status


# -- Public API ---

def start_recommend(
    *,
    linker_smiles: Optional[str],
    precursor_smiles: Optional[str],
    modulator_smiles: Optional[str],
    batch_size: int,
    surrogate: str = BO_DEFAULT_SURROGATE,
    acquisition: str = RECOMMEND_DEFAULT_ACQUISITION,
    batch_strategy: Optional[str] = None,
    feasibility: bool = False,
    observed_pairs: bool = False,
    include_mlr: bool = False,
    data_path: Optional[str] = None,
) -> RunStatus:
    """Launch a Recommend job in the background. Returns the RunStatus handle."""
    args = _default_args(
        data=data_path,
        bo_mode="recommend",
        bo_surrogate=surrogate,
        bo_acquisition=acquisition,
        bo_batch_strategy=batch_strategy,
        bo_batch_size=int(batch_size),
        bo_feasibility=bool(feasibility),
        bo_observed_pairs=bool(observed_pairs),
        bo_include_mlr=bool(include_mlr),
        bo_precursor=precursor_smiles or None,
        bo_linker=linker_smiles or None,
        bo_modulator=modulator_smiles or None,
    )
    return start_job("recommend", vars(args))


def start_simulate(
    *,
    surrogate: str = BO_DEFAULT_SURROGATE,
    acquisition: str = BO_DEFAULT_ACQUISITION,
    iterations: int = BO_N_ITERATIONS,
    data_path: Optional[str] = None,
) -> RunStatus:
    """Launch a single-seed BO simulation in an isolated process."""
    args = _default_args(
        data=data_path, bo_mode="simulate", bo_surrogate=surrogate,
        bo_acquisition=acquisition, bo_iterations=int(iterations),
    )
    return start_job("simulate", vars(args))


def start_evaluate(
    *,
    surrogate: str = BO_DEFAULT_SURROGATE,
    acquisition: str = BO_DEFAULT_ACQUISITION,
    iterations: int = BO_N_ITERATIONS,
    n_seeds: int = 5,
    data_path: Optional[str] = None,
) -> RunStatus:
    """Launch a multi-seed BO evaluation in an isolated process."""
    args = _default_args(
        data=data_path, bo_mode="evaluate", bo_surrogate=surrogate,
        bo_acquisition=acquisition, bo_iterations=int(iterations),
        bo_eval_seeds=int(n_seeds),
    )
    return start_job("evaluate", vars(args))
