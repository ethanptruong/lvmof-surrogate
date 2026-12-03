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

from config import (BO_BATCH_SIZE, BO_DIVERSITY_LAMBDA, BO_DEFAULT_ACQUISITION,
                    BO_DEFAULT_SURROGATE, BO_N_ITERATIONS)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Website and CLI defaults share the same reviewed scientific configuration.
RECOMMEND_DEFAULT_ACQUISITION = BO_DEFAULT_ACQUISITION
MAX_LOG_BYTES = 64 * 1024
MAX_LOG_LINES = 400
START_GRACE_SECONDS = 30
CANCEL_GRACE_SECONDS = 5.0
CANCEL_CONTROLLER_SECONDS = 30.0
JOB_KINDS = {"recommend", "simulate", "evaluate", "retune", "update", "refeaturize"}
_PROCESSES: dict[str, subprocess.Popen] = {}
_CANCELLERS: dict[str, subprocess.Popen] = {}
_COMPUTE_LOCKS: dict[str, Any] = {}
_COMPUTE_LOCKS_GUARD = threading.Lock()


class ComputeBusyError(RuntimeError):
    """A state edit conflicts with an active compute job."""


def _file_lock(path: Path):
    from filelock import FileLock
    key = str(path.resolve())
    with _COMPUTE_LOCKS_GUARD:
        if key not in _COMPUTE_LOCKS:
            _COMPUTE_LOCKS[key] = FileLock(key, timeout=0)
        return _COMPUTE_LOCKS[key]


def _status_lock(job_id: str):
    return _file_lock(job_directory(job_id) / "status.lock")


def _cancellation_barrier(job_id: str) -> Path:
    job_directory(job_id)  # Validate before using the ID in another filename.
    return jobs_dir() / f"cancel-{job_id}.json"


def _check_admission() -> None:
    """Called while admission.lock is held; owner bypass is deployment-only."""
    marker = jobs_dir() / "deployment.json"
    if marker.exists():
        try:
            owner = _read_json(marker).get("owner")
            allowed = (isinstance(owner, str) and re.fullmatch(r"[0-9a-f]{32}", owner)
                       and os.environ.get("COMPASS_DEPLOYMENT_OWNER") == owner)
        except (OSError, ValueError):
            allowed = False
        if not allowed:
            raise ComputeBusyError("The website is being updated. Wait for the update before starting or editing a calculation.")
    if any(jobs_dir().glob("cancel-*.json")):
        resume_pending_cancellations()
        raise ComputeBusyError("A calculation is stopping. Wait for shutdown before starting or editing another calculation.")


@contextmanager
def compute_admission():
    """Serialize brief admission decisions, never the scientific calculation."""
    directory = jobs_dir()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with _file_lock(directory / "admission.lock").acquire(timeout=2):
        _check_admission()
        yield


def jobs_dir() -> Path:
    """Use the existing persistent checkpoint directory by default."""
    return Path(os.environ.get("COMPASS_JOB_DIR", str(PROJECT_ROOT / "checkpoints" / "jobs")))


@contextmanager
def compute_state_guard():
    """Reject state edits during computation, without blocking the page.

    Reuse one thread-local FileLock object per path so an outer UI transaction
    can safely call a service which also acquires this guard.
    """
    from filelock import Timeout
    directory = jobs_dir()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = _file_lock(directory / "compute.lock")
    try:
        if lock.is_locked:
            # An admitted transaction may call another guarded service after
            # a fence appears. Finish that same transaction without reopening
            # admission to another thread or process.
            lock.acquire(timeout=0)
        else:
            with compute_admission():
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
    info = _process_info(pid)
    return info["token"] if info is not None else None


def _process_info(pid: int) -> dict | None:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        fields = stat.rpartition(")")[2].split()
        if fields[0] in {"Z", "X"}:
            return None
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        return {"pid": pid, "parent": int(fields[1]), "group": int(fields[2]),
                "session": int(fields[3]), "token": f"{boot}:{fields[19]}"}
    except (OSError, IndexError, ValueError):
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
    with _status_lock(job_id).acquire(timeout=2):
        state = _read_json(path)
        if state.get("running", False):
            if (path.parent / "cancel.json").exists():
                # The controller must also verify descendants and the compute
                # lock before releasing the logical compute slot.
                state.update(cancel_requested=True, phase="Stopping calculation...",
                             exit_code=returncode)
            else:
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
        bo_diversity_lambda=BO_DIVERSITY_LAMBDA,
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
        bo_solvent_filter="off",
        bo_reaction_hours=72.0, bo_total_volume_ml=2.0, bo_metal_over_linker=1.0,
        bo_campaign="default", bo_preview=False,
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
    cancel_requested: bool = False
    cancelled: bool = False
    cancel_error: Optional[str] = None
    restarted_as: Optional[str] = None

    @property
    def elapsed_seconds(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.time()
        return max(0.0, end - self.started_at)


def _job_processes(request: dict) -> list[dict]:
    """Find the pinned worker and descendants without trusting a reused PID."""
    pid, token = request.get("worker_pid"), request.get("worker_token")
    if not isinstance(pid, int) or not isinstance(token, str):
        return []
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if token.split(":", 1)[0] != boot:
        return []  # A reboot ended every process pinned by this request.
    processes = {}
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            info = _process_info(int(path.name))
            if info is not None:
                processes[info["pid"]] = info
    leader = processes.get(pid)
    if leader is not None and leader["token"] != token:
        raise RuntimeError("Worker identity changed. No signal was sent to the replacement process.")
    known = {item["pid"]: item["token"] for item in request.get("members", [])}
    known[pid] = token
    owned = {number: info for number, info in processes.items()
             if known.get(number) == info["token"]}
    group = {number: info for number, info in processes.items()
             if info["group"] == pid and info["session"] == pid}
    if group and not owned:
        raise RuntimeError("Worker group identity is unavailable. Shutdown remains blocked for verification.")
    # A live pinned member anchors the original isolated session. Descendants
    # observed before their parent exits stay pinned even if they change group.
    if owned:
        owned.update(group)
        while True:
            children = {number: info for number, info in processes.items()
                        if number not in owned and info["parent"] in owned}
            if not children:
                break
            owned.update(children)
    return list(owned.values())


def _signal_process(info: dict, signum: int) -> None:
    """Use Linux pidfds so PID reuse between verification and signal is safe."""
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise RuntimeError("Safe process cancellation requires Linux pidfd support.")
    try:
        descriptor = os.pidfd_open(info["pid"], 0)
    except ProcessLookupError:
        return
    try:
        if _process_token(info["pid"]) == info["token"]:
            try:
                signal.pidfd_send_signal(descriptor, signum)
            except ProcessLookupError:
                pass
    finally:
        os.close(descriptor)


def _ensure_canceller(job_id: str) -> None:
    """Resume a durable stop request without blocking a Streamlit rerun."""
    from filelock import Timeout
    directory = job_directory(job_id)
    if not _cancellation_barrier(job_id).exists():
        return
    try:
        with _file_lock(directory / "cancel-launch.lock").acquire(timeout=0):
            if not (directory / "cancel.json").exists():
                recovered = _read_json(_cancellation_barrier(job_id))
                if (recovered.get("job_id") != job_id
                        or not isinstance(recovered.get("requested_at"), (float, int))
                        or get_recommend_request(job_id) is None):
                    raise ValueError("Incomplete cancellation record requires verification.")
                _atomic_write_json(directory / "cancel.json", recovered)
            request = _read_json(directory / "cancel.json")
            controller_pid = request.get("controller_pid")
            if (isinstance(controller_pid, int) and request.get("controller_token")
                    and _process_token(controller_pid) == request["controller_token"]):
                return
            process = _CANCELLERS.get(job_id)
            if process is not None and process.poll() is None:
                return
            with (directory / "cancel.log").open("ab", buffering=0) as output:
                process = subprocess.Popen(
                    [sys.executable, "-u", "-m", "app.services.job_worker", "--cancel", job_id],
                    cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL,
                    stdout=output, stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env={**os.environ, "COMPASS_JOB_DIR": str(jobs_dir().resolve())},
                )
            _CANCELLERS[job_id] = process

            def reap():
                process.wait()
                if _CANCELLERS.get(job_id) is process:
                    _CANCELLERS.pop(job_id, None)

            threading.Thread(target=reap, daemon=True).start()
    except Timeout:
        return


def resume_pending_cancellations() -> None:
    """Recover stop requests after server or machine restart, even without a URL."""
    for marker in jobs_dir().glob("cancel-*.json"):
        job_id = marker.name.removeprefix("cancel-").removesuffix(".json")
        try:
            _ensure_canceller(job_id)
        except (OSError, ValueError):
            # An incomplete record blocks admission until verified. Never
            # delete an unknown marker merely to admit another computation.
            continue


def cancel_job(job_id: str) -> RunStatus:
    """Request cancellation of this recommendation only; shutdown is async."""
    directory = job_directory(job_id)
    stale = False
    with _file_lock(jobs_dir() / "admission.lock").acquire(timeout=2):
        with _status_lock(job_id).acquire(timeout=2):
            state = _read_json(directory / "status.json")
            request = _read_json(directory / "request.json")
            if state.get("kind") != "recommend" or request.get("kind") != "recommend":
                raise ValueError("Only a recommendation calculation supports this stop action.")
            if not state.get("running", False):
                return refresh_status(RunStatus(job_id=job_id))
            cancel_path = directory / "cancel.json"
            if not cancel_path.exists():
                pid, token = state.get("pid"), state.get("process_token")
                if isinstance(pid, int):
                    info = _process_info(pid)
                    if not isinstance(token, str) or not token:
                        raise RuntimeError("The saved worker identity is unavailable. No process was signalled.")
                    if info is None or info["token"] != token:
                        stale = True
                    elif info["group"] != pid or info["session"] != pid:
                        raise RuntimeError("The worker does not have an isolated process group. No process was signalled.")
                if not stale:
                    cancel = {"job_id": job_id, "requested_at": time.time(),
                              "worker_pid": pid, "worker_token": token, "members": []}
                    cancel["members"] = _job_processes(cancel)
                    # Write the barrier first. A failure leaves admission closed
                    # instead of allowing another job during incomplete shutdown.
                    _atomic_write_json(_cancellation_barrier(job_id), cancel)
                    _atomic_write_json(cancel_path, cancel)
            if not stale:
                state.update(cancel_requested=True, cancelled=False,
                             cancel_error=None, phase="Stopping calculation...")
                _atomic_write_json(directory / "status.json", state)
    if not stale:
        _ensure_canceller(job_id)
    return refresh_status(RunStatus(job_id=job_id))


def _finish_cancellation(job_id: str, request: dict) -> bool:
    """Publish terminal cancellation only after the entire compute slot is free."""
    from filelock import Timeout
    directory = job_directory(job_id)
    try:
        with _file_lock(jobs_dir() / "admission.lock").acquire(timeout=2):
            with _file_lock(jobs_dir() / "compute.lock").acquire(timeout=0), \
                    _file_lock(directory / "execution.lock").acquire(timeout=0):
                # Check again under admission before allowing any successor.
                if _job_processes(request):
                    return False
                with _status_lock(job_id).acquire(timeout=2):
                    state = _read_json(directory / "status.json")
                    completed = (not state.get("running", False)
                                 and state.get("error") is None
                                 and state.get("result") is not None)
                    if not completed:
                        state.update(running=False, phase="Cancelled", cancelled=True,
                                     cancel_requested=True, cancel_error=None, error=None,
                                     finished_at=time.time(), result=None)
                        _atomic_write_json(directory / "status.json", state)
                    request["finished_at"] = time.time()
                    _atomic_write_json(directory / "cancel.json", request)
                    _cancellation_barrier(job_id).unlink(missing_ok=True)
        return True
    except Timeout:
        return False


def supervise_cancellation(job_id: str) -> int:
    """Detached, bounded controller; pending requests resume on reconnect."""
    from filelock import Timeout
    directory = job_directory(job_id)
    try:
        controller_lock = _file_lock(directory / "cancel.lock")
        controller_lock.acquire(timeout=0)
    except Timeout:
        return 0
    try:
        request = _read_json(directory / "cancel.json")
        if not _cancellation_barrier(job_id).exists():
            return 0
        request.update(controller_pid=os.getpid(), controller_token=_process_token(os.getpid()))
        _atomic_write_json(directory / "cancel.json", request)
        deadline = time.monotonic() + CANCEL_CONTROLLER_SECONDS
        while time.monotonic() < deadline:
            state = _read_json(directory / "status.json")
            completed = (not state.get("running", False) and state.get("error") is None
                         and state.get("result") is not None)
            if request.get("worker_pid") is None:
                pid, token = state.get("pid"), state.get("process_token")
                if isinstance(pid, int) and isinstance(token, str):
                    info = _process_info(pid)
                    if info is not None and (info["token"] != token
                                            or info["group"] != pid or info["session"] != pid):
                        raise RuntimeError("Worker identity changed before shutdown. No process was signalled.")
                    request.update(worker_pid=pid, worker_token=token)
                elif time.time() - request["requested_at"] < START_GRACE_SECONDS:
                    time.sleep(0.1)
                    continue
            members = _job_processes(request)
            # Persist pins before any signal, so a replacement controller can
            # still stop a TERM-ignoring child after the leader has exited.
            pinned = {item["pid"]: item for item in request.get("members", [])}
            pinned.update({item["pid"]: item for item in members})
            request["members"] = list(pinned.values())
            _atomic_write_json(directory / "cancel.json", request)
            if not members:
                if _finish_cancellation(job_id, request):
                    return 0
            elif not completed:
                now = time.time()
                first_signal = request.setdefault("terminate_sent_at", now)
                _atomic_write_json(directory / "cancel.json", request)
                signum = signal.SIGTERM if now - first_signal < CANCEL_GRACE_SECONDS else signal.SIGKILL
                # The leader is signalled last, allowing it to reap ordinary
                # children first. Each signal addresses a verified pidfd.
                for info in sorted(members, key=lambda item: item["pid"] == request["worker_pid"]):
                    key = f"{info['pid']}:{info['token']}"
                    sent = request.setdefault("term_signalled" if signum == signal.SIGTERM else "kill_signalled", [])
                    if key in sent:
                        continue
                    _signal_process(info, signum)
                    sent.append(key)
                _atomic_write_json(directory / "cancel.json", request)
            time.sleep(0.1)
        raise RuntimeError("Shutdown is still pending. The compute slot stays reserved while remaining processes stop.")
    except (OSError, ValueError, RuntimeError) as exc:
        with _status_lock(job_id).acquire(timeout=2):
            state = _read_json(directory / "status.json")
            state["cancel_error"] = str(exc)
            _atomic_write_json(directory / "status.json", state)
        print(f"[cancel] {type(exc).__name__}: {exc}", flush=True)
        return 1
    finally:
        controller_lock.release()


def get_recommend_request(job_id: str) -> dict | None:
    """Read saved form arguments without executing or importing the model."""
    try:
        directory = job_directory(job_id)
        request = _read_json(directory / "request.json")
        state = _read_json(directory / "status.json")
        if (request.get("kind") == state.get("kind") == "recommend"
                and isinstance(request.get("args"), dict)):
            return request["args"]
    except (OSError, ValueError):
        pass
    return None


def link_restarted_job(old_job_id: str, new_job_id: str) -> None:
    """Attach a successfully launched replacement to a stopped original job."""
    if (old_job_id == new_job_id or get_recommend_request(old_job_id) is None
            or get_recommend_request(new_job_id) is None):
        raise ValueError("The replacement must be a different recommendation job.")
    replacement = _read_json(job_directory(new_job_id) / "status.json")
    if not isinstance(replacement.get("pid"), int) or not replacement.get("process_token"):
        raise ValueError("The replacement worker has not successfully launched.")
    with _status_lock(old_job_id).acquire(timeout=2):
        path = job_directory(old_job_id) / "status.json"
        state = _read_json(path)
        if state.get("kind") != "recommend" or state.get("running") or not state.get("cancelled"):
            raise ValueError("Only a cancelled recommendation supports a replacement link.")
        if state.get("restarted_as") == new_job_id:
            return
        if _cancellation_barrier(old_job_id).exists():
            raise ValueError("The original calculation is still stopping.")
        if replacement.get("started_at", 0) < state.get("finished_at", 0):
            raise ValueError("The replacement must start after the original calculation stops.")
        if state.get("restarted_as") not in (None, new_job_id):
            raise ValueError("This calculation already has a replacement.")
        state["restarted_as"] = new_job_id
        _atomic_write_json(path, state)


def refresh_status(status: RunStatus) -> RunStatus:
    """Refresh a handle from disk without starting or rerunning any work."""
    if status.job_id is None:
        return status
    directory = job_directory(status.job_id)
    state = _read_json(directory / "status.json")
    if _cancellation_barrier(status.job_id).exists():
        _ensure_canceller(status.job_id)
    process = _PROCESSES.get(status.job_id)
    if state.get("running", False):
        if process is not None and process.poll() is not None:
            state = _record_exit(status.job_id, process.returncode)
        elif process is None and not _worker_alive(state):
            state = _record_exit(status.job_id, None)
    for key in ("running", "phase", "error", "started_at", "finished_at", "result", "kind", "exit_code",
                "cancel_requested", "cancelled", "cancel_error", "restarted_as"):
        if key in state:
            setattr(status, key, state[key])
    if status.running and (directory / "cancel.json").exists():
        status.cancel_requested = True
        status.phase = "Stopping calculation..."
    status.log = _tail_log(directory / "output.log")
    if status.running and not status.cancel_requested:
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
            try:
                refresh_status(status)
            except (OSError, ValueError):
                pass  # A transient status read must not claim the worker stopped.
            time.sleep(0.5)
        _record_exit(status.job_id, process.wait())
        refresh_status(status)
    except (OSError, ValueError):
        # Disk recovery will reconcile the exit on a later page refresh.
        process.wait()
    finally:
        _PROCESSES.pop(status.job_id, None)


def start_job(kind: str, args: dict[str, Any]) -> RunStatus:
    """Start an isolated worker; a shared lock admits one compute job at a time."""
    if kind not in JOB_KINDS:
        raise ValueError(f"Unknown job kind: {kind}")
    # Admission is checked again by the child at actual compute entry.
    with compute_admission():
        return _launch_job(kind, args)


def _launch_job(kind: str, args: dict[str, Any]) -> RunStatus:
    job_id = uuid.uuid4().hex
    directory = job_directory(job_id)
    directory.mkdir(parents=True, mode=0o700)
    status = RunStatus(job_id=job_id, kind=kind)
    state = {"job_id": job_id, "kind": kind, "running": True,
             "phase": "Starting...", "error": None, "result": None,
             "started_at": status.started_at, "finished_at": None,
             "pid": None, "process_token": None, "exit_code": None,
             "cancel_requested": False, "cancelled": False, "cancel_error": None,
             "restarted_as": None}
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
    except (OSError, ValueError) as exc:
        state.update(running=False, phase="Failed", error=f"Unable to start compute worker: {exc}",
                     finished_at=time.time())
        _atomic_write_json(directory / "status.json", state)
        refresh_status(status)
        return status
    _PROCESSES[job_id] = process
    try:
        with _status_lock(job_id).acquire(timeout=2):
            # Publish launch identity before returning a handle to the caller.
            # A fast child may already have written a terminal result.
            launched = _read_json(directory / "status.json")
            if launched.get("pid") is None:
                launched.update(pid=process.pid, process_token=_process_token(process.pid))
                _atomic_write_json(directory / "status.json", launched)
    except (OSError, ValueError):
        # The process exists. Its own status publication and the monitor still
        # run; never turn a post-launch metadata error into a false stopped job.
        pass
    finally:
        threading.Thread(target=_monitor, args=(process, status), daemon=True).start()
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
    reaction_hours: float = 72.0,
    total_volume_ml: float = 2.0,
    metal_over_linker: float = 1.0,
    campaign: str = "default",
    preview: bool = False,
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
        bo_reaction_hours=float(reaction_hours), bo_total_volume_ml=float(total_volume_ml),
        bo_metal_over_linker=float(metal_over_linker), bo_campaign=str(campaign),
        bo_preview=bool(preview),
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
