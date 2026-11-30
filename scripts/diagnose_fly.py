"""Read-only Fly diagnostics with an allowlist suitable for public CI logs.

Raw Fly stdout/stderr never reaches the log. The SSH probe reads source hashes,
file metadata, package versions, and numeric OS counters only. It never imports
the application, loads a pickle/workbook, starts a machine, or writes remotely.
Run --self-test to check privacy filtering and parsing without any credentials.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


APP = "mof-compass"
MARKER = "COMPASS_DIAGNOSTIC_V1 "
MAX_SSH_MACHINES = 3
SOURCE_PATHS = (
    "main.py", "config.py", "bo_core.py", "bo_featurize.py", "bo_metrics.py",
    "featurization.py", "smiles_cache.py", "feature_assembly.py",
    "cosmo_features.py", "data_processing.py", "models.py", "pipeline.py",
    "app/streamlit_app.py", "app/services/bo_runner.py",
    "app/services/job_worker.py", "app/services/trainer.py",
    "app/services/status.py", "app/pages/2_Recommend.py",
    "app/pages/5_BO_Tools.py", "app/pages/6_Retrain_Model.py",
    "Dockerfile", "docker-entrypoint.sh",
    "requirements.txt", "fly.toml", ".streamlit/config.toml",
)
DATA_PATHS = (
    ("experiment_workbook", "/data/data/Experiments_with_Calculated_Properties_no_linker.xlsx"),
    ("data_cache", "/data/checkpoints/data.pkl"),
    ("features_cache", "/data/checkpoints/features.pkl"),
    ("smiles_cache", "/data/checkpoints/smiles_cache.pkl"),
    ("best_parameters", "/data/checkpoints/best_params.pkl"),
    ("tuning_database", "/data/checkpoints/optuna.db"),
    ("recommendation_state", "/data/checkpoints/bo/recommend_state.pkl"),
)
DIRECTORY_PATHS = (
    ("lab_data", "/data/data"),
    ("checkpoints", "/data/checkpoints"),
    ("huggingface_cache", "/data/.hf_cache"),
    ("generated_docs", "/data/docs"),
)
DISTRIBUTIONS = (
    "streamlit", "tornado", "numpy", "pandas", "scipy", "scikit-learn",
    "torch", "transformers", "rdkit", "mordred", "mendeleev", "lightgbm",
    "xgboost", "joblib", "filelock", "drfp", "networkx", "dscribe",
    "morfeus-ml",
)
CGROUP_VALUES = (
    "v2_current", "v2_max", "v2_peak", "v1_current", "v1_max",
    "v1_peak", "v1_failcnt",
)
CGROUP_EVENTS = ("low", "high", "max", "oom", "oom_kill", "oom_group_kill")
MEMINFO_KEYS = ("MemTotal", "MemAvailable", "MemFree", "SwapTotal", "SwapFree")


def source_info(path):
    """Hash bounded source bytes; LF normalization replaces CRLF pairs only."""
    import hashlib
    from pathlib import Path
    import stat

    limit = 8 * 1024 * 1024
    try:
        path = Path(path)
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            return {"status": "not_regular"}
        if info.st_size > limit:
            return {"status": "too_large", "bytes": info.st_size}
        with path.open("rb") as handle:
            payload = handle.read(limit + 1)
        if len(payload) > limit:
            return {"status": "too_large", "bytes": len(payload)}
        crlf_count = payload.count(b"\r\n")
        return {
            "status": "present", "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "sha256_lf": hashlib.sha256(payload.replace(b"\r\n", b"\n")).hexdigest(),
            "crlf_count": crlf_count,
            # Count LF-only line endings separately from CRLF pairs.
            "lf_count": payload.count(b"\n") - crlf_count,
        }
    except FileNotFoundError:
        return {"status": "missing"}
    except OSError:
        return {"status": "unreadable"}


def collect_runtime(source_paths, data_paths, directory_paths, distributions):
    """Stdlib-only function sent over SSH with the source_info helper."""
    import importlib.metadata
    import json
    import os
    from pathlib import Path
    import re
    import stat
    import sys
    import time

    def file_info(path, hash_source=False):
        if hash_source:
            return source_info(path)
        try:
            p = Path(path)
            info = p.lstat()
            if not stat.S_ISREG(info.st_mode):
                return {"status": "not_regular"}
            return {"status": "present", "bytes": info.st_size}
        except FileNotFoundError:
            return {"status": "missing"}
        except OSError:
            return {"status": "unreadable"}

    def directory_info(path):
        result = {"present": Path(path).is_dir(), "regular_files": 0,
                  "logical_bytes": 0, "scanned_entries": 0,
                  "truncated": False, "unreadable": False}
        if not result["present"]:
            return result
        pending = [path]
        deadline = time.monotonic() + 1.5
        while pending:
            if result["scanned_entries"] >= 5000 or time.monotonic() > deadline:
                result["truncated"] = True
                break
            directory = pending.pop()
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        result["scanned_entries"] += 1
                        if result["scanned_entries"] > 5000 or time.monotonic() > deadline:
                            result["truncated"] = True
                            return result
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            result["regular_files"] += 1
                            result["logical_bytes"] += entry.stat(follow_symlinks=False).st_size
            except OSError:
                result["unreadable"] = True
        return result

    def bounded_text(path):
        try:
            with open(path, encoding="ascii", errors="replace") as handle:
                return handle.read(65536)
        except OSError:
            return ""

    def disk_info(path):
        try:
            info = os.statvfs(path)
            return {
                "total_bytes": info.f_frsize * info.f_blocks,
                "free_bytes": info.f_frsize * info.f_bfree,
                "available_bytes": info.f_frsize * info.f_bavail,
            }
        except OSError:
            return {}

    def counter(path):
        value = bounded_text(path).strip()
        if value == "max":
            return "max"
        return int(value) if value.isdecimal() else None

    cgroup_files = {
        "v2_current": "/sys/fs/cgroup/memory.current",
        "v2_max": "/sys/fs/cgroup/memory.max",
        "v2_peak": "/sys/fs/cgroup/memory.peak",
        "v1_current": "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        "v1_max": "/sys/fs/cgroup/memory/memory.limit_in_bytes",
        "v1_peak": "/sys/fs/cgroup/memory/memory.max_usage_in_bytes",
        "v1_failcnt": "/sys/fs/cgroup/memory/memory.failcnt",
    }
    events = {}
    for line in bounded_text("/sys/fs/cgroup/memory.events").splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[1].isdecimal():
            events[fields[0]] = int(fields[1])
    meminfo = {}
    for line in bounded_text("/proc/meminfo").splitlines():
        fields = line.replace(":", "").split()
        if len(fields) >= 2 and fields[1].isdecimal():
            meminfo[fields[0]] = int(fields[1])

    processes = []
    for path in Path("/proc").iterdir():
        if not path.name.isdecimal():
            continue
        values = dict(line.split(":", 1) for line in bounded_text(path / "status").splitlines() if ":" in line)
        name = values.get("Name", "").strip()
        if not re.fullmatch(r"python[0-9.]*|streamlit", name):
            continue
        row = {"pid": int(path.name), "kind": "streamlit" if name == "streamlit" else "python"}
        for field in ("VmRSS", "VmHWM", "Threads"):
            first = values.get(field, "").strip().split()
            row[field] = int(first[0]) if first and first[0].isdecimal() else None
        processes.append(row)
    processes.sort(key=lambda row: row.get("VmRSS") or 0, reverse=True)

    versions = {}
    for name in distributions:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None

    return {
        "sources": {name: file_info(Path("/app") / name, True) for name in source_paths},
        "data_files": {label: file_info(path) for label, path in data_paths},
        "directories": {label: directory_info(path) for label, path in directory_paths},
        "filesystems": {label: disk_info(path) for label, path in (("app", "/app"), ("data", "/data"))},
        "cgroup": {key: counter(path) for key, path in cgroup_files.items()},
        "memory_events": events,
        "meminfo_kib": meminfo,
        "python_processes": processes[:10],
        "package_versions": versions,
        "python_version": ".".join(str(x) for x in sys.version_info[:3]),
    }


def integer(value):
    return value if type(value) is int and -(2**63) <= value < 2**64 else None


def matched(value, pattern):
    return value if isinstance(value, str) and re.fullmatch(pattern, value) else None


def enum(value, choices):
    return value if isinstance(value, str) and value in choices else None


def mapping(value):
    return value if isinstance(value, dict) else {}


def sequence(value):
    return value if isinstance(value, list) else []


def timestamp(value):
    return matched(value, r"[0-9TZ:+. -]{10,40}")


def sanitize_machine(machine):
    machine = mapping(machine)
    config = mapping(machine.get("config"))
    guest = mapping(config.get("guest"))
    events = []
    for event in sequence(machine.get("events"))[:40]:
        event = mapping(event)
        request = mapping(event.get("request"))
        exit_event = mapping(mapping(request.get("MonitorEvent")).get("exit_event")) or mapping(request.get("exit_event"))
        events.append({
            "type": enum(event.get("type"), {"start", "stop", "exit", "launch", "restart", "update", "suspend", "destroy"}),
            "status": enum(event.get("status"), {"created", "starting", "started", "stopping", "stopped", "suspending", "suspended", "destroying", "destroyed", "replacing", "updating"}),
            "timestamp_ms": integer(event.get("timestamp")),
            "restart_count": integer(request.get("restart_count")),
            "exit": {
                **{key: integer(exit_event.get(key)) for key in ("exit_code", "guest_exit_code", "signal", "guest_signal")},
                **{key: exit_event.get(key) if type(exit_event.get(key)) is bool else None for key in ("oom_killed", "requested_stop", "restarting")},
                "exited_at": timestamp(exit_event.get("exited_at")),
            },
        })
    return {
        "id": matched(machine.get("id"), r"[a-f0-9]{6,32}"),
        "state": enum(machine.get("state"), {"created", "starting", "started", "stopping", "stopped", "suspending", "suspended", "destroying", "destroyed", "replacing", "updating"}),
        "region": matched(machine.get("region"), r"[a-z]{3}"),
        "host_status": enum(machine.get("host_status"), {"ok", "unknown", "unreachable"}),
        "updated_at": timestamp(machine.get("updated_at")),
        "image": matched(config.get("image"), r"registry\.fly\.io/mof-compass:[a-zA-Z0-9_.-]{1,160}"),
        "guest": {"cpu_kind": enum(guest.get("cpu_kind"), {"shared", "performance"}), "cpus": integer(guest.get("cpus")), "memory_mb": integer(guest.get("memory_mb"))},
        "mounts": [{"volume": matched(mapping(m).get("volume"), r"vol_[a-zA-Z0-9]{6,40}"), "path": enum(mapping(m).get("path"), {"/data"})} for m in sequence(config.get("mounts"))[:5]],
        "checks": [{"status": enum(mapping(c).get("status"), {"passing", "warning", "critical", "pending"}), "updated_at": timestamp(mapping(c).get("updated_at"))} for c in sequence(machine.get("checks"))[:10]],
        "events": events,
    }


def parse_json_stream(text):
    decoder = json.JSONDecoder()
    values = []
    offset = 0
    while offset < len(text):
        while offset < len(text) and text[offset].isspace():
            offset += 1
        if offset == len(text):
            break
        value, offset = decoder.raw_decode(text, offset)
        values.extend(value if isinstance(value, list) else [value])
    return values


def summarize_logs(raw):
    indicators = []
    entries = parse_json_stream(raw)
    for entry in entries:
        entry = mapping(entry)
        message = entry.get("message")
        if not isinstance(message, str):
            continue
        patterns = {
            "oom_kill": r"out of memory|oom_killed[=: ]+true|oom-kill|killed process \d+",
            "python_memory_error": r"\bMemoryError\b",
            "process_exit": r"main child exited|exit_code[=: ]+-?\d+",
            "websocket_closed": r"WebSocketClosedError",
        }
        categories = [name for name, pattern in patterns.items() if re.search(pattern, message, re.I)]
        if not categories:
            continue
        code = re.search(r"(?:exit_code|exited[^\n]{0,30}code)[=: ]+(-?\d+)", message, re.I)
        rss = re.search(r"anon-rss:(\d+)kB", message)
        indicators.append({"timestamp": timestamp(entry.get("timestamp")), "instance": matched(entry.get("instance"), r"[a-f0-9]{6,32}"), "categories": categories, "exit_code": int(code.group(1)) if code else None, "killed_process_rss_kib": int(rss.group(1)) if rss else None})
    return {"entries_examined": len(entries), "indicator_count": len(indicators), "indicators": indicators[-30:]}


def sanitize_file(value, with_hash=False):
    value = mapping(value)
    result = {"status": enum(value.get("status"), {"present", "missing", "unreadable", "not_regular", "too_large"}), "bytes": integer(value.get("bytes"))}
    if with_hash:
        result["sha256"] = matched(value.get("sha256"), r"[a-f0-9]{64}")
        result["sha256_lf"] = matched(value.get("sha256_lf"), r"[a-f0-9]{64}")
        for key in ("crlf_count", "lf_count"):
            count = integer(value.get(key))
            result[key] = count if count is not None and count >= 0 else None
    return result


def sanitize_runtime(raw):
    raw = mapping(raw)
    directories = {}
    for label, _ in DIRECTORY_PATHS:
        value = mapping(mapping(raw.get("directories")).get(label))
        directories[label] = {
            **{key: value.get(key) if type(value.get(key)) is bool else None for key in ("present", "truncated", "unreadable")},
            **{key: integer(value.get(key)) for key in ("regular_files", "logical_bytes", "scanned_entries")},
        }
    return {
        "sources": {name: sanitize_file(mapping(raw.get("sources")).get(name), True) for name in SOURCE_PATHS},
        "data_files": {label: sanitize_file(mapping(raw.get("data_files")).get(label)) for label, _ in DATA_PATHS},
        "directories": directories,
        "filesystems": {label: {key: integer(mapping(mapping(raw.get("filesystems")).get(label)).get(key)) for key in ("total_bytes", "free_bytes", "available_bytes")} for label in ("app", "data")},
        "cgroup": {key: "max" if mapping(raw.get("cgroup")).get(key) == "max" else integer(mapping(raw.get("cgroup")).get(key)) for key in CGROUP_VALUES},
        "memory_events": {key: integer(mapping(raw.get("memory_events")).get(key)) for key in CGROUP_EVENTS},
        "meminfo_kib": {key: integer(mapping(raw.get("meminfo_kib")).get(key)) for key in MEMINFO_KEYS},
        "python_processes": [{"pid": integer(mapping(p).get("pid")), "kind": enum(mapping(p).get("kind"), {"python", "streamlit"}), **{key: integer(mapping(p).get(key)) for key in ("VmRSS", "VmHWM", "Threads")}} for p in sequence(raw.get("python_processes"))[:10]],
        "package_versions": {name: matched(mapping(raw.get("package_versions")).get(name), r"[0-9][a-zA-Z0-9.+!_-]{0,79}") for name in DISTRIBUTIONS},
        "python_version": matched(raw.get("python_version"), r"[0-9]+\.[0-9]+\.[0-9]+"),
    }


def ssh_command(machine_id):
    if not matched(machine_id, r"[a-f0-9]{6,32}"):
        raise ValueError("invalid_machine_id")
    probe = inspect.getsource(source_info) + "\n" + inspect.getsource(collect_runtime)
    probe += "\nimport json\nprint(" + repr(MARKER) + "+json.dumps(collect_runtime(" + ",".join(repr(x) for x in (SOURCE_PATHS, DATA_PATHS, DIRECTORY_PATHS, DISTRIBUTIONS)) + "),separators=(',',':')))\n"
    return ["flyctl", "ssh", "console", "-a", APP, "--machine", machine_id, "-q", "-C", "python -I -B -c " + shlex.quote(probe)]


def capture(command, timeout):
    try:
        result = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return None, {"status": "timeout"}
    except OSError:
        return None, {"status": "command_unavailable"}
    if result.returncode:
        return None, {"status": "command_failed", "exit_code": result.returncode}
    if len(result.stdout) > 8 * 1024 * 1024:
        return None, {"status": "output_too_large"}
    return result.stdout, None


def checkout_sources(root):
    return {name: source_info(root / name) for name in SOURCE_PATHS}


def compare_source(local, remote):
    if not local.get("sha256") or not remote.get("sha256"):
        return "unavailable"
    if local["sha256"] == remote["sha256"]:
        return "match"
    if local.get("sha256_lf") and local["sha256_lf"] == remote.get("sha256_lf"):
        return "line_endings_only"
    return "different"


def main():
    root = Path(__file__).resolve().parents[1]
    report = {"schema_version": 1, "app": APP, "status": "partial", "checkout_sources": checkout_sources(root)}
    revision, _ = capture(["git", "-C", str(root), "rev-parse", "HEAD"], 10)
    report["checkout_commit"] = matched((revision or "").strip(), r"[a-f0-9]{40,64}")
    if not os.environ.get("FLY_API_TOKEN"):
        report["error"] = "missing_fly_api_token"
        print(json.dumps(report, indent=2))
        return 1

    raw, error = capture(["flyctl", "machine", "list", "-a", APP, "--json"], 45)
    if error:
        report["machine_read"] = error
        print(json.dumps(report, indent=2))
        return 1
    try:
        machines = json.loads(raw)
        if not isinstance(machines, list):
            raise ValueError("invalid_machine_list")
        report["machines"] = [sanitize_machine(m) for m in machines[:50]]
    except (ValueError, TypeError):
        report["machine_read"] = {"status": "invalid_json"}
        print(json.dumps(report, indent=2))
        return 1

    raw, error = capture(["flyctl", "logs", "-a", APP, "--no-tail", "--json"], 45)
    try:
        report["recent_logs"] = error or {"status": "read", **summarize_logs(raw)}
    except (ValueError, TypeError):
        report["recent_logs"] = {"status": "invalid_json"}

    probes = []
    attempted = 0
    for machine in report["machines"]:
        probe = {"machine_id": machine["id"]}
        if machine["state"] != "started" or not machine["id"]:
            probe["status"] = "skipped_not_started"
        elif attempted >= MAX_SSH_MACHINES:
            probe["status"] = "skipped_probe_limit"
        else:
            attempted += 1
            raw, error = capture(ssh_command(machine["id"]), 90)
            if error:
                probe.update(error)
            else:
                try:
                    lines = [line[len(MARKER):] for line in raw.splitlines() if line.startswith(MARKER)]
                    if len(lines) != 1:
                        raise ValueError("invalid_probe_response")
                    probe.update(status="read", runtime=sanitize_runtime(json.loads(lines[0])))
                    comparison = {}
                    for name in SOURCE_PATHS:
                        local = report["checkout_sources"][name]
                        remote = probe["runtime"]["sources"][name]
                        comparison[name] = compare_source(local, remote)
                    probe["source_comparison"] = comparison
                except (ValueError, TypeError):
                    probe["status"] = "invalid_probe_response"
        probes.append(probe)
    report["runtime_probes"] = probes
    if probes and all(p["status"] == "read" for p in probes) and report["recent_logs"].get("status") == "read":
        report["status"] = "complete"
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def self_test():
    import tempfile
    import unittest

    class DiagnosticTests(unittest.TestCase):
        def test_machine_allowlist_and_exit_events(self):
            secret = "PRIVATE_SMILES_AND_TOKEN"
            raw = {"id": "a123456789abcd", "state": "started", "config": {"env": {"SECRET": secret}, "files": [{"raw_value": secret}], "guest": {"memory_mb": 2048}}, "checks": [{"status": "passing", "output": secret}], "events": [{"timestamp": 12345, "request": {"exit_event": {"oom_killed": True, "exit_code": 137, "error": secret}}}]}
            result = sanitize_machine(raw)
            self.assertNotIn(secret, json.dumps(result))
            self.assertTrue(result["events"][0]["exit"]["oom_killed"])
            self.assertEqual(result["events"][0]["exit"]["exit_code"], 137)

        def test_pretty_json_logs_never_echo_messages(self):
            raw = json.dumps({"message": "private SMILES Out of memory: Killed process 8 (python) anon-rss:1900000kB", "meta": {"secret": "private"}}, indent=2) + "\n" + json.dumps({"message": "Main child exited normally with code: 137 private"}, indent=2)
            result = summarize_logs(raw)
            self.assertEqual(result["entries_examined"], 2)
            self.assertEqual(result["indicators"][0]["killed_process_rss_kib"], 1900000)
            self.assertEqual(result["indicators"][1]["exit_code"], 137)
            self.assertNotIn("private", json.dumps(result))

        def test_runtime_allowlist_and_counter_types(self):
            raw = {"sources": {"main.py": {"sha256": "a" * 64, "sha256_lf": "PRIVATE", "crlf_count": "PRIVATE", "lf_count": -1, "status": "present", "contents": "PRIVATE"}}, "memory_events": {"oom_kill": 3, "SECRET": "PRIVATE"}, "meminfo_kib": {"MemTotal": "PRIVATE"}, "package_versions": {"torch": "2.10.0+cpu", "other": "PRIVATE"}, "data_files": {"experiment_workbook": {"status": "present", "bytes": 20, "contents": "PRIVATE", "sha256_lf": "a" * 64, "crlf_count": 10}}}
            result = sanitize_runtime(raw)
            self.assertNotIn("PRIVATE", json.dumps(result))
            self.assertIsNone(result["sources"]["main.py"]["sha256_lf"])
            self.assertIsNone(result["sources"]["main.py"]["crlf_count"])
            self.assertIsNone(result["sources"]["main.py"]["lf_count"])
            self.assertNotIn("sha256_lf", result["data_files"]["experiment_workbook"])
            self.assertNotIn("crlf_count", result["data_files"]["experiment_workbook"])
            self.assertEqual(result["memory_events"]["oom_kill"], 3)
            self.assertIsNone(result["meminfo_kib"]["MemTotal"])
            self.assertEqual(result["package_versions"]["torch"], "2.10.0+cpu")

        def test_source_line_endings_and_content_comparison(self):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "example.py"
                payload = b"alpha\r\nbeta\ngamma\r"
                path.write_bytes(payload)
                mixed = source_info(path)
                self.assertEqual(mixed["sha256"], hashlib.sha256(payload).hexdigest())
                self.assertEqual(mixed["crlf_count"], 1)
                self.assertEqual(mixed["lf_count"], 1)
                path.write_bytes(b"alpha\nbeta\ngamma\r")
                lf = source_info(path)
                self.assertEqual(lf["crlf_count"], 0)
                self.assertEqual(lf["lf_count"], 2)
                self.assertEqual(compare_source(mixed, lf), "line_endings_only")
                self.assertEqual(compare_source(lf, lf), "match")
                self.assertEqual(sanitize_file(mixed, True), mixed)
                # Bare CR bytes are content, not normalized away.
                path.write_bytes(b"alpha\nbeta\ngamma")
                self.assertEqual(compare_source(lf, source_info(path)), "different")
                path.unlink()
                self.assertEqual(compare_source(lf, source_info(path)), "unavailable")

        def test_source_hash_bound_and_symlinks(self):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "example.py"
                with path.open("wb") as handle:
                    handle.truncate(8 * 1024 * 1024 + 1)
                self.assertEqual(source_info(path)["status"], "too_large")
                link = Path(directory) / "linked.py"
                link.symlink_to(path)
                self.assertEqual(source_info(link)["status"], "not_regular")

        def test_probe_is_literal_and_invalid_machine_is_rejected(self):
            command = ssh_command("a123456789abcd")
            remote_args = shlex.split(command[-1])
            self.assertEqual(remote_args[:3], ["python", "-I", "-B"])
            self.assertEqual(remote_args[3], "-c")
            compile(remote_args[4], "<read-only-probe>", "exec")
            with self.assertRaises(ValueError):
                ssh_command("a123456; printenv")

        def test_invalid_json_raises_without_raw_data(self):
            with self.assertRaises(ValueError):
                summarize_logs("not json PRIVATE")

    return 0 if unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(DiagnosticTests)).wasSuccessful() else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        raise SystemExit(self_test())
    if sys.argv[1:]:
        raise SystemExit("Only --self-test is accepted.")
    try:
        raise SystemExit(main())
    except Exception:
        # Never publish exception text, raw CLI responses, or tracebacks in CI.
        print(json.dumps({"schema_version": 1, "app": APP, "status": "diagnostic_failed"}))
        raise SystemExit(1)
