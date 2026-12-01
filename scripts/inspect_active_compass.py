"""Read-only active-job inspection. Never imports the app or changes a job."""
from __future__ import annotations

import inspect
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import urllib.request

APP = "mof-compass"
MARKER = "COMPASS_ACTIVE_INSPECTION_V1 "


def remote_probe(role="production", owner=None):
    import json
    import math
    import os
    from pathlib import Path
    import re
    import stat
    import time
    import urllib.request

    phases = {"load_features", "features_ready", "fit_surrogate", "surrogate_ready", "catalog_ready", "search_space_ready", "neighborhood_select", "neighborhood_ready", "target_features", "target_features_ready", "sample_candidates", "candidates_ready", "candidate_featurization", "candidate_features_ready", "surrogate_predictions_ready", "acquisition_matrix_prepare", "acquisition_classifier_fit", "acquisition_classifier_predict", "acquisition_ready"}
    state_phases = {"Starting...", "Loading data...", "Done", "Failed"}
    errors = {"MemoryError", "ValueError", "TypeError", "KeyError", "IndexError", "RuntimeError", "OSError", "FileNotFoundError", "ImportError", "ModuleNotFoundError", "AttributeError", "AssertionError", "TimeoutError"}
    models = {"rf_mi", "rf_cl_mi", "xgb_mi", "xgb_cl_mi", "rf_cl_only", "xgb_cl_only"}
    acquisitions = {"lfbo", "lfbo_ssl", "ei", "thompson", "consensus", "pi", "ucb", "random"}
    if role == "production" and owner is None:
        if os.environ.get("COMPASS_REPAIR_SMOKE"): raise ValueError("unexpected_smoke_machine")
        root = Path("/data/checkpoints/jobs")
    elif role == "staging" and isinstance(owner, str) and re.fullmatch(r"[a-f0-9]{16}", owner):
        if os.environ.get("COMPASS_REPAIR_SMOKE") != owner: raise ValueError("staging_owner_mismatch")
        root = Path("/data/checkpoints/repair-smoke-jobs") / owner
    else:
        raise ValueError("invalid_inspection_role")
    if root.parent.is_symlink(): raise ValueError("unsafe_job_root")
    hz = os.sysconf("SC_CLK_TCK")

    def number(value):
        return type(value) in (int, float) and math.isfinite(value) and abs(value) < 1e15

    def read(path, limit=65536, tail=False):
        try:
            path = Path(path)
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode): return b""
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            with os.fdopen(os.open(path, flags), "rb") as handle:
                if tail:
                    handle.seek(0, os.SEEK_END)
                    offset = max(0, handle.tell() - limit)
                    handle.seek(offset)
                    raw = handle.read(limit)
                    return raw.partition(b"\n")[2] if offset else raw
                raw = handle.read(limit + 1)
                return raw if len(raw) <= limit else b""
        except OSError:
            return b""

    def record(path):
        try:
            value = json.loads(read(path, 262144))
            return value if isinstance(value, dict) else {}
        except (ValueError, UnicodeError): return {}

    def tokens(path):
        return read(path).decode("ascii", errors="replace").splitlines()

    def final_acquisition(state):
        # Only terminal method names leave the machine. Thresholds, scores,
        # chemistry, paths, and every other metadata field stay private.
        result = state.get("result")
        meta = result.get("meta") if isinstance(result, dict) else None
        fallback = meta.get("acq_fallback") if isinstance(meta, dict) else None
        if not isinstance(fallback, dict): return {"available": False}
        primary, final = fallback.get("primary"), fallback.get("final")
        chain = fallback.get("chain")
        if not isinstance(primary, str) or primary not in acquisitions or not isinstance(final, str) or final not in acquisitions or type(fallback.get("triggered")) is not bool or not isinstance(chain, list) or not 1 <= len(chain) <= 8:
            return {"available": False}
        names = []
        for item in chain:
            name = item.get("name") if isinstance(item, dict) else None
            if not isinstance(name, str) or name not in acquisitions: return {"available": False}
            names.append(name)
        return {"available": True, "requested": primary, "final": final,
                "triggered": fallback["triggered"], "chain": names}

    def proc(pid, expected_token=None):
        row = {"pid": pid, "alive": False, "identity_matches": False}
        try:
            fields = read(f"/proc/{pid}/stat").decode("ascii", errors="replace").rpartition(")")[2].split()
            boot = read("/proc/sys/kernel/random/boot_id").decode("ascii").strip()
            token = boot + ":" + fields[19]
            row["identity_matches"] = expected_token is not None and token == expected_token
            row["alive"] = row["identity_matches"] and fields[0] not in {"Z", "X"}
            if not row["identity_matches"]: return row
            row.update(cpu_seconds=round((int(fields[11]) + int(fields[12])) / hz, 3),
                       minor_faults=int(fields[7]), major_faults=int(fields[9]))
            if fields[0] in {"R", "S", "D", "T", "t", "Z", "X", "I"}: row["process_state"] = fields[0]
            for line in tokens(f"/proc/{pid}/status"):
                key, _, value = line.partition(":")
                name = {"VmRSS": "rss_kib", "VmHWM": "peak_rss_kib", "Threads": "threads", "voluntary_ctxt_switches": "voluntary_context_switches", "nonvoluntary_ctxt_switches": "involuntary_context_switches"}.get(key)
                parts = value.split()
                if name and parts and parts[0].isdecimal(): row[name] = int(parts[0])
            for line in tokens(f"/proc/{pid}/io"):
                key, _, value = line.partition(":")
                if key in {"read_bytes", "write_bytes", "rchar", "wchar", "syscr", "syscw"} and value.strip().isdecimal(): row[key] = int(value)
        except (ValueError, IndexError, UnicodeError): pass
        return row

    def machine():
        row = {}
        for line in tokens("/proc/meminfo"):
            key, _, value = line.partition(":")
            if key in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree", "Dirty", "Writeback"} and value.split() and value.split()[0].isdecimal(): row[key + "_kib"] = int(value.split()[0])
        for line in tokens("/proc/stat"):
            if not line.startswith("cpu "): continue
            values = [int(value) for value in line.split()[1:9]]
            if len(values) == 8: row.update(cpu_total_seconds=sum(values) / hz, cpu_steal_seconds=values[7] / hz, cpu_iowait_seconds=values[4] / hz)
        for label, path in (("root", "/app"), ("data", "/data"), ("scratch", "/tmp")):
            try:
                value = os.statvfs(path)
                row[label + "_available_bytes"] = value.f_bavail * value.f_frsize
            except OSError: pass
        for category in ("cpu", "memory", "io"):
            for line in tokens("/proc/pressure/" + category):
                parts = line.split()
                if not parts or parts[0] not in {"some", "full"}: continue
                for part in parts[1:]:
                    key, _, value = part.partition("=")
                    if key == "total" and value.isdecimal(): row[category + "_pressure_" + parts[0] + "_usec"] = int(value)
        for line in tokens("/sys/fs/cgroup/memory.events"):
            parts = line.split()
            if len(parts) == 2 and parts[0] in {"oom", "oom_kill", "max"} and parts[1].isdecimal(): row["memory_event_" + parts[0]] = int(parts[1])
        for filename in ("/sys/fs/cgroup/memory.stat", "/sys/fs/cgroup/memory/memory.stat"):
            for line in tokens(filename):
                parts = line.split()
                if len(parts) == 2 and parts[0] in {"anon", "file", "file_mapped", "file_dirty", "file_writeback", "pgfault", "pgmajfault", "workingset_refault_file", "cache", "rss", "mapped_file"} and parts[1].isdecimal(): row["cgroup_memory_" + parts[0]] = int(parts[1])
        for filename in ("/sys/fs/cgroup/cpu.stat", "/sys/fs/cgroup/cpu/cpu.stat", "/sys/fs/cgroup/cpu,cpuacct/cpu.stat"):
            for line in tokens(filename):
                parts = line.split()
                if len(parts) == 2 and parts[0] in {"usage_usec", "nr_periods", "nr_throttled", "throttled_usec", "throttled_time"} and parts[1].isdecimal(): row["cgroup_cpu_" + parts[0]] = int(parts[1])
        row["web_health_expected"] = role == "production"
        if role == "production":
            try:
                with urllib.request.urlopen("http://127.0.0.1:8501/_stcore/health", timeout=3) as response:
                    row["web_health"] = response.status == 200
            except Exception: row["web_health"] = False
        return row

    def job(path, index, now):
        state = record(path / "status.json")
        row = {"job_index": index, "record_read": bool(state), "running": state.get("running") is True,
               "has_error": bool(state.get("error")), "has_result": state.get("result") is not None}
        for field in ("started_at", "heartbeat_at", "finished_at"):
            if number(state.get(field)): row[field.replace("_at", "_age_seconds")] = round(max(0, now - state[field]), 3)
        if state.get("phase") in state_phases: row["state_phase"] = state["phase"]
        if type(state.get("exit_code")) is int: row["exit_code"] = state["exit_code"]
        request = record(path / "request.json")
        args = request.get("args") if isinstance(request.get("args"), dict) else {}
        if args.get("bo_surrogate") in models: row["surrogate"] = args["bo_surrogate"]
        if args.get("bo_acquisition") in acquisitions: row["acquisition"] = args["bo_acquisition"]
        if type(args.get("bo_batch_size")) is int and 0 <= args["bo_batch_size"] <= 10000: row["batch_size"] = args["bo_batch_size"]
        pid = state.get("pid")
        if type(pid) is int and 0 < pid < 2**31: row["process"] = proc(pid, state.get("process_token"))
        markers = []
        for line in read(path / "output.log", 262144, tail=True).decode("utf-8", errors="replace").splitlines():
            if line.startswith("[acquisition_labels] "):
                values = dict(re.findall(r"([a-z_]+)=([A-Za-z0-9_.-]+)", line))
                if values.get("mode") in {"lfbo", "lfbo_ssl"}:
                    labels = {"mode": values["mode"]}
                    for key in ("observed_rows", "positive_rows"):
                        if re.fullmatch(r"[0-9]{1,10}", values.get(key, "")): labels[key] = int(values[key])
                    if values.get("fallback_ei") in {"0", "1"}: labels["fallback_ei"] = int(values["fallback_ei"])
                    row["acquisition_labels"] = labels
            if line.startswith("[recommend_resource] "):
                fields = dict(re.findall(r"([a-z_]+)=([A-Za-z0-9_.-]+)", line))
                if fields.get("phase") not in phases: continue
                item = {"phase": fields["phase"]}
                for key in ("rss_mib", "peak_mib", "rows", "columns"):
                    raw = fields.get(key, "")
                    if re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,3})?", raw): item[key] = float(raw) if "." in raw else int(raw)
                stamp = fields.get("time", "")
                if re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,3})?", stamp): item["age_seconds"] = round(max(0, now - float(stamp)), 3)
                markers.append(item)
            error = re.match(r"^([A-Za-z][A-Za-z0-9_]*):", line)
            if error and error[1] in errors: row["exception_type"] = error[1]
        row["resource_markers"] = markers[-20:]
        try: row["log_age_seconds"] = round(max(0, now - (path / "output.log").stat().st_mtime), 3)
        except OSError: pass
        return row

    candidates = []
    scanned = 0
    if root.is_dir() and not root.is_symlink():
        with os.scandir(root) as entries:
            for entry in entries:
                scanned += 1
                if scanned > 1000: break
                if not re.fullmatch(r"[a-f0-9]{32}", entry.name) or not entry.is_dir(follow_symlinks=False): continue
                path = Path(entry.path)
                state = record(path / "status.json")
                started = state.get("started_at", 0)
                candidates.append((state.get("running") is True, started if number(started) else 0, path))
    candidates.sort(key=lambda item: item[:2], reverse=True)
    selected = [item[2] for item in candidates[:8]]
    samples = []
    start = time.monotonic()
    terminal_watch = None
    if role == "staging":
        # The owner directory belongs to exactly one smoke run. Never switch
        # targets after choosing its sole job, and never watch production.
        if len(selected) > 1:
            terminal_watch = {"status": "ambiguous_job", "captured": False}
        else:
            watched = selected[0] if selected else None
            deadline = start + 900
            next_sample = start
            while time.monotonic() < deadline:
                if watched is None and root.is_dir() and not root.is_symlink():
                    entries = []
                    with os.scandir(root) as directory_entries:
                        for count, entry in enumerate(directory_entries, 1):
                            if count > 1000:
                                terminal_watch = {"status": "scan_limit", "captured": False}; break
                            if re.fullmatch(r"[a-f0-9]{32}", entry.name) and entry.is_dir(follow_symlinks=False):
                                entries.append(entry)
                                if len(entries) > 1: break
                    if terminal_watch is not None: break
                    if len(entries) > 1:
                        terminal_watch = {"status": "ambiguous_job", "captured": False}; break
                    if entries:
                        watched = Path(entries[0].path)
                        selected = [watched]
                if watched is not None:
                    state = record(watched / "status.json")
                    if state.get("running") is False:
                        terminal_watch = {"status": "terminal", "captured": True,
                            "waited_seconds": round(time.monotonic() - start, 3),
                            "has_error": bool(state.get("error")),
                            "has_result": state.get("result") is not None,
                            "acquisition": final_acquisition(state)}
                        if type(state.get("exit_code")) is int: terminal_watch["exit_code"] = state["exit_code"]
                        break
                now = time.monotonic()
                if now >= next_sample:
                    wall = time.time()
                    samples.append({"elapsed_seconds": round(now - start, 3), "machine": machine(),
                                    "jobs": [job(path, index, wall) for index, path in enumerate(selected)]})
                    # Preserve the first two and the six most recent samples.
                    if len(samples) > 8: samples.pop(2)
                    next_sample = now + 15
                time.sleep(1.5)
            if terminal_watch is None:
                terminal_watch = {"status": "timeout", "captured": False,
                                  "waited_seconds": round(time.monotonic() - start, 3)}
    else:
        for iteration in range(2):
            if iteration: time.sleep(15)
            now = time.time()
            samples.append({"elapsed_seconds": round(time.monotonic() - start, 3), "machine": machine(),
                            "jobs": [job(path, index, now) for index, path in enumerate(selected)]})
    # A job already complete on arrival returns its final method immediately.
    # No extra sleep, process inspection, or log read delays that capture.
    first = samples[0] if samples else {"elapsed_seconds": 0, "machine": {}, "jobs": []}
    last = samples[-1] if samples else first
    deltas = []
    for before, after in zip(first["jobs"], last["jobs"]):
        one, two = before.get("process", {}), after.get("process", {})
        row = {"job_index": before["job_index"], "same_live_process": one.get("identity_matches") is True and two.get("identity_matches") is True and one.get("pid") == two.get("pid")}
        if row["same_live_process"]:
            for key in ("cpu_seconds", "minor_faults", "major_faults", "read_bytes", "write_bytes", "rchar", "wchar", "syscr", "syscw", "voluntary_context_switches", "involuntary_context_switches"):
                if number(one.get(key)) and number(two.get(key)) and two[key] >= one[key]: row[key] = round(two[key] - one[key], 3)
        deltas.append(row)
    machine_delta = {}
    for key, value in first["machine"].items():
        later = last["machine"].get(key)
        if (key.startswith("cpu_") and key.endswith("_seconds")) or key.endswith("_usec"):
            if number(value) and number(later) and later >= value: machine_delta[key] = round(later - value, 3)
    return {"schema_version": 1, "role": role, "job_records_scanned": len(candidates), "scan_truncated": scanned > 1000,
            "reported_jobs": len(selected), "samples": samples, "process_deltas": deltas, "machine_deltas": machine_delta,
            "delta_interval_seconds": round(last["elapsed_seconds"] - first["elapsed_seconds"], 3),
            "terminal_watch": terminal_watch}


def inspect_machine(machine, role="production", owner=None):
    machine_id = machine.get("id", "")
    if not re.fullmatch(r"[a-f0-9]{6,32}", machine_id): raise ValueError("invalid_machine_id")
    program = inspect.getsource(remote_probe) + "\nimport json\nprint(" + repr(MARKER) + "+json.dumps(remote_probe(" + repr(role) + "," + repr(owner) + "),sort_keys=True))\n"
    command = ["flyctl", "ssh", "console", "-a", APP, "--machine", machine_id, "-q", "-C", "python -I -B -c " + shlex.quote(program)]
    result = subprocess.run(command, capture_output=True, timeout=960 if role == "staging" else 120, check=False)
    if len(result.stdout) > 1024 * 1024: raise ValueError("response_too_large")
    records = [line[len(MARKER):] for line in result.stdout.decode("utf-8", errors="replace").splitlines() if line.startswith(MARKER)]
    if len(records) != 1:
        raise ValueError("ssh_failed" if result.returncode else "invalid_remote_response")
    report = json.loads(records[0])
    if report.get("role") != role: raise ValueError("invalid_remote_response")
    guest = machine.get("config", {}).get("guest", {})
    report["machine_started"] = True
    report["machine_cpu_kind"] = guest.get("cpu_kind") if guest.get("cpu_kind") in {"shared", "performance"} else None
    for key in ("cpus", "memory_mb"):
        if type(guest.get(key)) is int: report["machine_" + key] = guest[key]
    print(json.dumps(report, sort_keys=True))


def select_machines(machines, run_id=None, attempt="1"):
    if not isinstance(machines, list): raise ValueError("invalid_machine_list")
    production = [m for m in machines if m.get("state") == "started" and not m.get("config", {}).get("metadata", {}).get("compass-repair-smoke") and any(v.get("path") == "/data" for v in m.get("config", {}).get("mounts", []))]
    if len(production) != 1: raise ValueError("production_selection_ambiguous")
    selected = []
    if run_id is not None:
        if not re.fullmatch(r"[0-9]{1,20}", run_id) or not re.fullmatch(r"[0-9]{1,4}", attempt): raise ValueError("invalid_workflow_identity")
        owner = hashlib.sha256((run_id + "-" + attempt).encode()).hexdigest()[:16]
        staging = [m for m in machines if m.get("state") == "started" and m.get("config", {}).get("metadata", {}).get("compass-repair-smoke") == owner]
        if len(staging) > 1: raise ValueError("staging_selection_ambiguous")
        if staging:
            config = staging[0].get("config", {})
            if config.get("env", {}).get("COMPASS_REPAIR_SMOKE") != owner or not any(v.get("path") == "/data" for v in config.get("mounts", [])):
                raise ValueError("staging_owner_mismatch")
            selected.append((staging[0], "staging", owner))
    selected.append((production[0], "production", None))
    return selected


def main():
    request = urllib.request.Request("https://api.machines.dev/v1/apps/" + APP + "/machines",
        headers={"Authorization": "Bearer " + os.environ["FLY_API_TOKEN"]})
    with urllib.request.urlopen(request, timeout=30) as response:
        machines = json.loads(response.read(4 * 1024 * 1024 + 1))
    run_id = os.environ.get("COMPASS_INSPECT_WORKFLOW_RUN")
    selected = select_machines(machines, run_id, os.environ.get("COMPASS_INSPECT_WORKFLOW_ATTEMPT", "1"))
    if run_id is not None and not any(role == "staging" for _, role, _ in selected):
        print(json.dumps({"role": "staging", "status": "not_started_or_already_removed"}))
    for machine, role, owner in selected:
        if role == "production":
            inspect_machine(machine, role, owner)
        else:
            try:
                inspect_machine(machine, role, owner)
            except Exception:
                # A staging VM may finish and be removed during the probe.
                # Production inspection must still run, with no raw exception.
                print(json.dumps({"role": "staging", "status": "inspection_unavailable"}))


if __name__ == "__main__":
    try:
        if sys.argv[1:]: raise ValueError("invalid_arguments")
        main()
    except Exception as exc:
        allowed = {"invalid_machine_list", "production_selection_ambiguous", "staging_selection_ambiguous", "staging_owner_mismatch", "invalid_workflow_identity", "invalid_machine_id", "ssh_failed", "response_too_large", "invalid_remote_response", "invalid_arguments"}
        code = str(exc) if type(exc) is ValueError and str(exc) in allowed else "inspection_failed"
        print(json.dumps({"status": "failed", "code": code, "exception_type": type(exc).__name__ if type(exc).__name__ in {"ValueError", "TimeoutExpired", "HTTPError", "URLError", "KeyError", "OSError"} else "Exception"}))
        raise SystemExit(1)
