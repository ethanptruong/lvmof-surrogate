"""Subprocess entry point for one durable COMPASS compute job.

Only this process imports the scientific pipeline. The shared lock protects
the existing feature caches and recommendation history from concurrent runs.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import math
from numbers import Integral, Real
import os
from pathlib import Path
import signal
import sys
import threading
import time
import traceback

from filelock import FileLock, Timeout

from app.services.bo_runner import (
    ComputeBusyError, JOB_KINDS, PROJECT_ROOT, _atomic_write_json,
    _process_token, _read_json, _resolve_batch_strategy, _status_lock,
    compute_admission, job_directory, jobs_dir, supervise_cancellation,
)

MAX_DISK_LOG_BYTES = 8 * 1024 * 1024
PROFILE_INTERVAL_SECONDS = 30


def _write_profile_sample(profile) -> None:
    """Write passive Python-frame locations without retaining frame objects."""
    import json

    locations = []
    frames = sys._current_frames()
    frame = None
    try:
        for thread_id in list(frames)[:100]:
            frame = frames[thread_id]
            for _ in range(100):
                if frame is None:
                    break
                line = frame.f_lineno
                if type(line) is int and line > 0:
                    locations.append({"filename": frame.f_code.co_filename, "lineno": line})
                frame = frame.f_back
    finally:
        # Frames hold their locals, including large scientific arrays. Release
        # those references before writing and before waiting for the next sample.
        frame = None
        frames.clear()
    profile.write((json.dumps({"time": time.time(), "frames": locations},
                              allow_nan=False) + "\n").encode("utf-8"))


@contextmanager
def _profile_job(directory: Path):
    """Collect passive private Python frames for an explicitly profiled smoke.

    A normal Python thread records filenames and line numbers only. Sampling
    waits for Python execution to resume if native work holds the GIL.
    No signals, native stack traversal, source lines, or locals are collected.
    """
    if os.environ.get("COMPASS_PROFILE") != "1":
        yield
        return
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND
    flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(directory / "profile.log", flags, 0o600)
    stopped = threading.Event()
    with os.fdopen(fd, "ab", buffering=0) as profile:
        def sample():
            while not stopped.is_set():
                try:
                    _write_profile_sample(profile)
                except (OSError, ValueError, RuntimeError):
                    return  # Diagnostics must not interrupt the calculation.
                if stopped.wait(PROFILE_INTERVAL_SECONDS):
                    return

        sampler = threading.Thread(target=sample, name="compass-profile", daemon=True)
        sampler.start()
        print(f"[worker_profile] enabled=1 interval_seconds={PROFILE_INTERVAL_SECONDS}", flush=True)
        try:
            yield
        finally:
            stopped.set()
            sampler.join(timeout=5.0)


def _finite_metadata(value):
    """Represent unavailable optional numeric explanations as JSON null.

    Preserve finite values and text. Only the result's optional metadata
    passes through this helper; CSV contents and required fields stay strict.
    """
    if isinstance(value, dict):
        return {key: _finite_metadata(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite_metadata(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_finite_metadata(item) for item in value)
    if isinstance(value, Real) and not isinstance(value, Integral) and not math.isfinite(value):
        return None
    return value


def _trim_log(path: Path) -> None:
    """Bound diagnostic output; scientific results live in separate files."""
    try:
        if path.stat().st_size <= MAX_DISK_LOG_BYTES:
            return
        # Popen opens the log with O_APPEND, so later native/Python writes
        # continue at the new end rather than leaving a sparse-file hole.
        with path.open("r+b") as fh:
            fh.seek(-MAX_DISK_LOG_BYTES // 2, os.SEEK_END)
            tail = fh.read()
            first_newline = tail.find(b"\n")
            if first_newline >= 0:
                tail = tail[first_newline + 1:]
            fh.seek(0)
            fh.write(b"[worker] Older diagnostic output truncated.\n" + tail)
            fh.truncate()
    except OSError:
        pass  # A logging failure must not change a scientific result.


def _execute(kind: str, arguments: dict):
    """Dispatch the same handlers and arguments as the previous adapters."""
    if kind in {"recommend", "simulate", "evaluate"}:
        args = argparse.Namespace(**arguments)
        _resolve_batch_strategy(args)
        if kind == "recommend":
            from main import _run_recommend
            result = _run_recommend(args)
            if not isinstance(result, dict) or not result.get("csv_path"):
                raise RuntimeError("Recommendation engine did not return a result file.")
            result["csv_path"] = str(Path(result["csv_path"]).resolve())
            if not Path(result["csv_path"]).is_file():
                raise RuntimeError("Recommendation result file was not saved.")
            return result
        from main import run_bo
        run_bo(args)
        label = f"{args.bo_acquisition}_{args.bo_surrogate}"
        return ({"label": f"eval_{label}", "n_seeds": int(args.bo_eval_seeds)}
                if kind == "evaluate" else {"label": label})

    if kind in {"update", "refeaturize", "retune"}:
        for filename in ("features.pkl", "data.pkl", "feature_schema.pkl", "feature_schema.json"):
            path = PROJECT_ROOT / "checkpoints" / filename
            if path.exists():
                path.unlink()
                print(f"  Removed {path}", flush=True)
    if kind == "refeaturize":
        from main import _featurize_fresh
        output = _featurize_fresh(arguments.get("data_path"))
        if isinstance(output, tuple) and output:
            print(f"  Featurization done: X.shape = {getattr(output[0], 'shape', '?')}")
        return {"refeaturized": True}
    if kind in {"retune", "update"}:
        from main import main
        from app.services.trainer import _persist_artifacts
        skip_tuning = kind == "update" or bool(arguments.get("skip_tuning", False))
        main(data_path=arguments.get("data_path"), skip_tuning=skip_tuning)
        _persist_artifacts()
        return {"updated": True} if kind == "update" else {"skip_tuning": skip_tuning}
    raise ValueError(f"Unknown job kind: {kind}")


def run_job(job_id: str, executor=None) -> int:
    """Run once and persist a terminal state, including ordinary exceptions."""
    directory = job_directory(job_id)
    # Acquire before reading or changing the job's status. A duplicate launch
    # must not replace the active worker's PID, heartbeat or result with its
    # own lock-contention error.
    try:
        with FileLock(str(directory / "execution.lock"), timeout=0):
            return _run_locked_job(job_id, executor=executor)
    except Timeout:
        print(f"[worker] Job {job_id} already has an active worker.", flush=True)
        return 0


def _run_locked_job(job_id: str, executor=None) -> int:
    directory = job_directory(job_id)
    state_path = directory / "status.json"
    request = _read_json(directory / "request.json")
    if request.get("kind") not in JOB_KINDS:
        raise ValueError("Invalid compute request.")
    cancel_path = directory / "cancel.json"
    with _status_lock(job_id).acquire(timeout=2):
        state = _read_json(state_path)
        if not state.get("running", False):
            # Replaying a completed request must never repeat an experiment batch.
            return 0 if state.get("error") is None else 1
        if cancel_path.exists():
            pinned = _read_json(cancel_path).get("worker_pid")
            if pinned is not None and pinned != os.getpid():
                return 0  # Never replace the pinned identity during shutdown.
        state.update(pid=os.getpid(), process_token=_process_token(os.getpid()),
                     heartbeat_at=time.time(), phase="Starting...")
        _atomic_write_json(state_path, state)
    stopped = threading.Event()

    class JobCancelled(BaseException):
        pass

    def terminate(signum, frame):
        if cancel_path.exists():
            raise JobCancelled()
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    previous_handler = signal.signal(signal.SIGTERM, terminate)

    def heartbeat():
        while not stopped.wait(2.0):
            with _status_lock(job_id).acquire(timeout=2):
                latest = _read_json(state_path)
                if not latest.get("running", False):
                    return
                latest["heartbeat_at"] = time.time()
                if cancel_path.exists():
                    latest.update(cancel_requested=True, phase="Stopping calculation...")
                _atomic_write_json(state_path, latest)
            _trim_log(directory / "output.log")
            if os.environ.get("COMPASS_PROFILE") == "1":
                _trim_log(directory / "profile.log")

    pulse = threading.Thread(target=heartbeat, daemon=True)
    pulse.start()
    code = 0
    lock = FileLock(str(jobs_dir() / "compute.lock"), timeout=0)
    profile_context = ExitStack()
    result = None
    error = None
    try:
        if cancel_path.exists():
            raise JobCancelled()
        with compute_admission():
            lock.acquire(timeout=0)
        with _status_lock(job_id).acquire(timeout=2):
            state = _read_json(state_path)
            state["phase"] = "Loading data..."
            _atomic_write_json(state_path, state)
        print(f"[worker] Started {request['kind']} job {job_id}", flush=True)
        profile_context.enter_context(_profile_job(directory))
        result = (executor or _execute)(request["kind"], request["args"])
        if request["kind"] == "recommend" and isinstance(result, dict) and "meta" in result:
            result = {**result, "meta": _finite_metadata(result["meta"])}
        # JSON serializability is part of success. A bad result must not
        # leave an apparently successful job which cannot be recovered.
        import json
        json.dumps(result, allow_nan=False)
    except JobCancelled:
        code = 128 + signal.SIGTERM
    except (Timeout, ComputeBusyError) as exc:
        code = 1
        error = (str(exc) if isinstance(exc, ComputeBusyError) else
                 "Another compute job is already running. "
                 "Wait for that job to finish before starting another.")
        print(error, flush=True)
    except BaseException as exc:
        code = 1
        error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        try:
            stopped.set()
            pulse.join(timeout=3.0)
            profile_context.close()
            with _status_lock(job_id).acquire(timeout=2):
                state = _read_json(state_path)
                if cancel_path.exists():
                    # Only the controller declares cancellation complete after
                    # the leader and descendants exit and the slot is free.
                    state.update(cancel_requested=True, phase="Stopping calculation...",
                                 result=None, error=None, exit_code=code)
                else:
                    state.update(running=False, finished_at=time.time(), exit_code=code,
                                 result=result if code == 0 else None,
                                 error=error, phase="Done" if code == 0 else "Failed")
                _atomic_write_json(state_path, state)
            _trim_log(directory / "output.log")
        finally:
            lock.release()
            signal.signal(signal.SIGTERM, previous_handler)
    return code


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--cancel":
        raise SystemExit(supervise_cancellation(sys.argv[2]))
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m app.services.job_worker JOB_ID")
    raise SystemExit(run_job(sys.argv[1]))
