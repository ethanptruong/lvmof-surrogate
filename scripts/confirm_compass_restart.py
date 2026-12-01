"""Read-only confirmation and terminal watch of the latest production request."""
from __future__ import annotations
import hashlib
import inspect
import json
import os
import re
import shlex
import subprocess
import sys
import urllib.request
APP = "mof-compass"
MARKER = "COMPASS_RESTART_CONFIRMATION_V1 "


def remote_probe(owner, timeout_seconds=900):
    import csv
    import hashlib
    import json
    import math
    import os
    from pathlib import Path
    import re
    import stat
    import sys
    import time
    import urllib.request
    if not isinstance(owner, str) or not re.fullmatch(r"[a-f0-9]{32}", owner): raise ValueError("invalid_owner")
    if type(timeout_seconds) is not int or not 0 <= timeout_seconds <= 1200: raise ValueError("invalid_timeout")
    if os.environ.get("COMPASS_REPAIR_SMOKE"): raise ValueError("not_production")
    role = "production"
    root = Path("/data/checkpoints/jobs")
    if root.is_symlink() or root.parent.is_symlink() or not root.is_dir(): raise ValueError("unsafe_job_root")
    hz = os.sysconf("SC_CLK_TCK")
    phases = {"load_features", "features_ready", "fit_surrogate", "surrogate_ready", "catalog_ready", "search_space_ready", "neighborhood_select", "neighborhood_ready", "target_features", "target_features_ready", "sample_candidates", "candidates_ready", "candidate_featurization", "candidate_features_ready", "surrogate_predictions_ready", "acquisition_matrix_prepare", "acquisition_classifier_fit", "acquisition_classifier_predict", "acquisition_ready"}

    state_phases = {"Starting...", "Loading data...", "Done", "Failed"}

    errors = {"MemoryError", "ValueError", "TypeError", "KeyError", "IndexError", "RuntimeError", "OSError", "FileNotFoundError", "ImportError", "ModuleNotFoundError", "AttributeError", "AssertionError", "TimeoutError"}

    models = {"rf_mi", "rf_cl_mi", "xgb_mi", "xgb_cl_mi", "rf_cl_only", "xgb_cl_only"}

    acquisitions = {"lfbo", "lfbo_ssl", "ei", "thompson", "consensus", "pi", "ucb", "random"}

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
        row["cancelled"] = state.get("cancelled") if type(state.get("cancelled")) is bool else None
        row["cancel_requested"] = state.get("cancel_requested") if type(state.get("cancel_requested")) is bool else None
        row["cancel_record_present"] = (path / "cancel.json").is_file() and not (path / "cancel.json").is_symlink()
        row["cancellation_barrier_present"] = (root / ("cancel-" + path.name + ".json")).is_file()
        row["replacement_link_present"] = isinstance(state.get("restarted_as"), str) and re.fullmatch(r"[a-f0-9]{32}", state["restarted_as"]) is not None
        request = record(path / "request.json")
        args = request.get("args") if isinstance(request.get("args"), dict) else {}
        if args.get("bo_surrogate") in models: row["surrogate"] = args["bo_surrogate"]
        if args.get("bo_acquisition") in acquisitions: row["acquisition"] = args["bo_acquisition"]
        if type(args.get("bo_batch_size")) is int and 0 <= args["bo_batch_size"] <= 10000: row["batch_size"] = args["bo_batch_size"]
        pid = state.get("pid")
        if type(pid) is int and 0 < pid < 2**31:
            row["process"] = proc(pid, state.get("process_token"))
            row["process"].pop("pid", None)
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

    def canonical(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)

    pin_path = Path("/data/backups") / ("recommend-restart-" + owner) / "operation.json"
    if pin_path.parent.is_symlink(): raise ValueError("invalid_pin")
    pin = record(pin_path)
    original, automated = pin.get("job_id"), pin.get("restarted_as")
    if pin.get("owner") != owner or pin.get("schema_version") != 1 or not all(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{32}", value) for value in (original, automated)):
        raise ValueError("invalid_pin")
    saved = pin.get("request")
    if not isinstance(saved, dict) or not isinstance(saved.get("args"), dict) or saved.get("kind") != "recommend" or hashlib.sha256(canonical(saved).encode()).hexdigest() != pin.get("request_sha256"):
        raise ValueError("invalid_pin")
    expected = {**saved, "args": {**saved["args"], "bo_acquisition": "lfbo"}}
    candidates, active, uncertain = [], [], 0
    with os.scandir(root) as entries:
        for count, entry in enumerate(entries, 1):
            if count > 1000: raise ValueError("scan_limit")
            if not re.fullmatch(r"[a-f0-9]{32}", entry.name): continue
            if not entry.is_dir(follow_symlinks=False): raise ValueError("invalid_job_record")
            path = Path(entry.path)
            state, saved_request = record(path / "status.json"), record(path / "request.json")
            if type(state.get("running")) is not bool or not number(state.get("started_at")):
                raise ValueError("invalid_job_record")
            candidate = (state["started_at"], path, state, saved_request)
            candidates.append(candidate)
            if state["running"]:
                pid = state.get("pid")
                process = proc(pid, state.get("process_token")) if type(pid) is int and 0 < pid < 2**31 else {}
                if process.get("alive") is True: active.append(candidate)
                else: uncertain += 1
    if uncertain or len(active) > 1: raise ValueError("active_job_ambiguous")
    recommendations = [value for value in candidates if value[3].get("kind") == "recommend"]
    if not recommendations: raise ValueError("recommendation_missing")
    chosen = active[0] if active else max(recommendations, key=lambda value: value[0])
    if chosen[3].get("kind") != "recommend" or chosen[3].get("args", {}).get("bo_acquisition") != "lfbo":
        raise ValueError("latest_job_not_lfbo")
    chosen_path = chosen[1]
    chosen_request = canonical(chosen[3])
    selected_id = chosen_path.name
    initial = {"schema_version": 1, "role": "production", "status": "watching" if active else "already_terminal",
               "job_records_scanned": len(candidates), "active_jobs": len(active), "uncertain_jobs": uncertain,
               "request_matches_pinned_except_acquisition": chosen_request == canonical(expected),
               "selected_is_automated_replay": selected_id == automated,
               "original_links_to_automated_replay": record(root / original / "status.json").get("restarted_as") == automated,
               "original_links_to_selected": record(root / original / "status.json").get("restarted_as") == selected_id,
               "automated_links_to_selected": record(root / automated / "status.json").get("restarted_as") == selected_id,
               "jobs": []}
    reported = sorted(candidates, key=lambda value: (0 if value[1].name == original else 1 if value[1].name == automated else 2 if value[1] == chosen_path else 3, -value[0]))[:8]
    initial["reported_job_records"] = len(reported)
    for index, (_, path, _, _) in enumerate(reported):
        value = job(path, index, time.time())
        value["job_role"] = "original" if path.name == original else "automated_replay" if path.name == automated else "selected_latest" if path == chosen_path else "other"
        initial["jobs"].append(value)
    print("COMPASS_RESTART_CONFIRMATION_V1 " + json.dumps(initial, sort_keys=True), flush=True)
    start = time.monotonic()
    deadline = start + timeout_seconds
    samples, next_sample = [], start
    while True:
        current = record(chosen_path / "status.json")
        if type(current.get("running")) is not bool or canonical(record(chosen_path / "request.json")) != chosen_request:
            raise ValueError("selected_job_changed")
        if time.monotonic() >= next_sample:
            samples.append({"watch_seconds": round(time.monotonic() - start, 2), "machine": machine(), "job": job(chosen_path, 0, time.time())})
            if len(samples) > 8: samples = samples[:2] + samples[-6:]
            next_sample = time.monotonic() + 60
        if not current["running"]: break
        if time.monotonic() >= deadline:
            return {"status": "watch_timeout", "terminal": False, "active_job_untouched": True,
                    "request_matches_pinned_except_acquisition": initial["request_matches_pinned_except_acquisition"], "samples": samples}
        time.sleep(1.5)
    report = {"status": "terminal", "terminal": True, "active_job_untouched": True,
              "request_matches_pinned_except_acquisition": initial["request_matches_pinned_except_acquisition"],
              "cancelled": current.get("cancelled") is True, "cancel_requested": current.get("cancel_requested") is True,
              "cancel_record_present": (chosen_path / "cancel.json").is_file(),
              "has_error": bool(current.get("error")), "has_result": isinstance(current.get("result"), dict),
              "watch_seconds": round(time.monotonic() - start, 2), "acquisition": final_acquisition(current), "samples": samples}
    if type(current.get("exit_code")) is int: report["exit_code"] = current["exit_code"]
    if number(current.get("finished_at")): report["elapsed_seconds"] = round(max(0, current["finished_at"] - current["started_at"]), 3)
    if report["cancelled"] or report["has_error"] or not report["has_result"]: return report
    result = current["result"]
    csv_path = Path(result.get("csv_path", ""))
    if not csv_path.is_file() or csv_path.is_symlink() or not csv_path.resolve().is_relative_to(Path("/data")):
        raise ValueError("unsafe_result_path")
    expected_batch = chosen[3]["args"].get("bo_batch_size")
    if type(expected_batch) is not int or not 1 <= expected_batch <= 10000: raise ValueError("invalid_batch_size")
    rows, ranks = 0, []
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows += 1
            if rows > 1000000: raise ValueError("result_scan_limit")
            rank = row.get("batch_rank", "").strip()
            if not rank or rank.lower() == "nan": continue
            value = float(rank)
            if not value.is_integer() or not all(math.isfinite(float(row[key])) for key in ("pxrd_predicted", "uncertainty", "acquisition_value")):
                raise ValueError("invalid_recommendation")
            ranks.append(int(value))
    report.update(csv_rows=rows, selected_recommendations=len(ranks),
                  finite_batch_verified=rows >= expected_batch and sorted(ranks) == list(range(1, expected_batch + 1)))
    with os.scandir(root) as entries:
        for count, entry in enumerate(entries, 1):
            if count > 1000:
                report.update(ui_recovery=False, ui_skipped_for_active_or_uncertain_job=True); return report
            if not re.fullmatch(r"[a-f0-9]{32}", entry.name): continue
            state = record(Path(entry.path) / "status.json")
            if state.get("running") is not False:
                report.update(ui_recovery=False, ui_skipped_for_active_or_uncertain_job=True); return report
    # A terminal-only render is isolated from every service mutation. The
    # running worker above is inspected exclusively through stdlib reads.
    before = {name: read(chosen_path / name, 262144) for name in ("status.json", "request.json")}
    saved_out, saved_err = os.dup(1), os.dup(2)
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1); os.dup2(null, 2); os.close(null)
    try:
        from contextlib import ExitStack
        from unittest.mock import patch
        os.chdir("/app"); sys.path.insert(0, "/app")
        os.environ["COMPASS_JOB_DIR"] = str(root)
        from app.services import bo_runner
        from streamlit.testing.v1 import AppTest
        def blocked(*args, **kwargs): raise RuntimeError("read_only_render")
        with ExitStack() as stack:
            stack.enter_context(patch.object(bo_runner, "resume_pending_cancellations", lambda: None))
            for name in ("start_job", "start_recommend", "cancel_job", "link_restarted_job", "_atomic_write_json", "_record_exit", "_ensure_canceller", "supervise_cancellation"):
                if hasattr(bo_runner, name): stack.enter_context(patch.object(bo_runner, name, blocked))
            page = AppTest.from_file("/app/app/pages/2_Recommend.py", default_timeout=30)
            page.query_params["job"] = selected_id
            page.run()
            report["ui_recovery"] = not bool(page.exception) and page.session_state["rec_csv"] == str(csv_path) and any(item.value == "Recommendations" for item in page.subheader)
    except Exception:
        report["ui_recovery"] = False
    finally:
        sys.stdout.flush(); sys.stderr.flush()
        os.dup2(saved_out, 1); os.dup2(saved_err, 2); os.close(saved_out); os.close(saved_err)
    report["job_records_unchanged"] = all(read(chosen_path / name, 262144) == value for name, value in before.items())
    return report


def main():
    run_id, attempt = os.environ["COMPASS_CONFIRM_RUN"], os.environ.get("COMPASS_CONFIRM_ATTEMPT", "1")
    if not re.fullmatch(r"[0-9]{1,20}", run_id) or not re.fullmatch(r"[0-9]{1,4}", attempt): raise ValueError("invalid_workflow_identity")
    owner = hashlib.sha256((run_id + "-" + attempt).encode()).hexdigest()[:32]
    request = urllib.request.Request("https://api.machines.dev/v1/apps/" + APP + "/machines",
        headers={"Authorization": "Bearer " + os.environ["FLY_API_TOKEN"]})
    with urllib.request.urlopen(request, timeout=30) as response:
        machines = json.loads(response.read(4 * 1024 * 1024 + 1))
    targets = [machine for machine in machines if machine.get("state") == "started" and not machine.get("config", {}).get("metadata", {}).get("compass-repair-smoke") and any(mount.get("path") == "/data" for mount in machine.get("config", {}).get("mounts", []))]
    if len(targets) != 1: raise ValueError("production_selection_ambiguous")
    machine_id = targets[0].get("id", "")
    if not re.fullmatch(r"[a-f0-9]{6,32}", machine_id): raise ValueError("invalid_machine_id")
    program = inspect.getsource(remote_probe) + "\nimport json\nprint(" + repr(MARKER) + "+json.dumps(remote_probe(" + repr(owner) + "),sort_keys=True))\n"
    command = ["flyctl", "ssh", "console", "-a", APP, "--machine", machine_id, "-q", "-C", "python -I -B -c " + shlex.quote(program)]
    import selectors
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    selector = selectors.DefaultSelector(); selector.register(process.stdout, selectors.EVENT_READ)
    import time
    end = time.monotonic() + 1050
    records = 0
    try:
        while time.monotonic() < end:
            if not selector.select(timeout=1):
                if process.poll() is not None: break
                continue
            line = process.stdout.readline(1024 * 1024 + 1)
            if not line: break
            if len(line) > 1024 * 1024: raise ValueError("response_too_large")
            text = line.decode("utf-8", errors="replace")
            if text.startswith(MARKER):
                report = json.loads(text[len(MARKER):]); records += 1
                if records > 2: raise ValueError("invalid_remote_response")
                print(json.dumps(report, sort_keys=True), flush=True)
        else: raise ValueError("inspection_timeout")
        if process.wait(timeout=10) or records != 2: raise ValueError("inspection_failed")
    finally:
        selector.close()
        if process.poll() is None: process.kill(); process.wait(timeout=10)
        process.stdout.close()


if __name__ == "__main__":
    try:
        if sys.argv[1:]: raise ValueError("invalid_arguments")
        main()
    except Exception:
        print(json.dumps({"status": "inspection_failed"}), flush=True)
        raise SystemExit(1)
