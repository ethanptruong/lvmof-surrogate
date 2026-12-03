"""Store COMPASS backup files only inside Fly; publish metadata only.

Source/data contents are never exported. The API client temporarily reads the
machine configuration in runner memory, then sends it to the existing /data
volume. No configuration contents enter logs or artifacts. A native volume
snapshot backs up data. Writers are not paused: consistency is crash-level,
not an application transaction checkpoint. No deployment is performed.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import inspect
import json
import os
import re
import shlex
import subprocess
import sys
import time

APP = "mof-compass"
MACHINE = "78410e9cee7928"
VOLUME = "vol_491x968wyd7y8k5r"
REGION = "sjc"
MARKER = "COMPASS_BACKUP_V1 "
CURRENT_STAGE = "initialization"
ERROR_CODES = frozenset({
    "invalid_backup_name", "configuration_too_large", "wrong_backup_target",
    "wrong_volume_mount", "data_is_not_mounted", "unsafe_source_path",
    "invalid_source_file", "source_changed_during_backup", "source_total_too_large",
    "required_source_missing", "insufficient_backup_space", "backup_readback_failed",
    "backup_command_failed", "expected_machine_not_started", "unexpected_mount",
    "unexpected_image", "invalid_snapshot_list", "invalid_backup_response",
    "unexpected_backup_name", "invalid_backup_size", "invalid_backup_hash",
    "invalid_workflow_identifier", "unexpected_volume", "machine_changed_during_backup",
    "snapshot_already_in_progress", "invalid_snapshot_retention", "snapshot_not_verified",
    "missing_token", "remote_backup_failed", "backup_directory_exists",
    "filesystem_permission_denied", "backup_path_missing", "remote_filesystem_error",
})
ERROR_TYPES = frozenset({"ValueError", "RuntimeError", "OSError", "FileNotFoundError",
    "FileExistsError", "PermissionError", "TimeoutExpired", "JSONDecodeError",
    "UnicodeDecodeError", "TimeoutError", "BrokenPipeError", "KeyError", "TypeError"})
SOURCE_PATHS = (
    ".streamlit/config.toml", "Dockerfile", "docker-entrypoint.sh", "fly.toml",
    "requirements.txt", "main.py", "config.py", "bo_core.py", "models.py",
    "bo_cluster_check.py", "bo_featurize.py", "bo_gamma_sweep.py", "bo_metrics.py",
    "bo_paired_compare.py", "bo_tail_alpha_sweep.py", "cosmo_features.py",
    "data_processing.py", "dimensionality.py", "evaluation.py",
    "feature_assembly.py", "featurization.py", "pipeline.py", "run_shap.py",
    "smiles_cache.py", "app/__init__.py", "app/streamlit_app.py",
    "app/pages/1_Home.py", "app/pages/2_Recommend.py", "app/pages/3_Record_Result.py",
    "app/pages/4_Model_Confidence.py", "app/pages/5_BO_Tools.py",
    "app/pages/6_Retrain_Model.py", "app/pages/7_Model_Documentation.py",
    "app/pages/8_Manage_Data.py", "app/services/__init__.py",
    "app/services/bo_runner.py", "app/services/data_writer.py",
    "app/services/job_worker.py", "app/services/smiles_validator.py",
    "app/services/status.py", "app/services/trainer.py", "app/ui/__init__.py",
    "app/ui/components.py", "app/ui/theme.py",
)


def write_remote_backup(request_bytes, backup_name, paths, source_root="/app", data_root="/data", require_mount=True):
    """Create source archive and store supplied configuration on the Fly volume."""
    import hashlib
    import io
    import json
    import os
    from pathlib import Path
    import re
    import stat
    import tarfile

    if not re.fullmatch(r"repair-[0-9]{8}T[0-9]{6}Z-[0-9]{1,20}-[0-9]{1,4}", backup_name):
        raise ValueError("invalid_backup_name")
    if len(request_bytes) > 2 * 1024 * 1024:
        raise ValueError("configuration_too_large")
    request = json.loads(request_bytes)
    if request.get("machine_id") != "78410e9cee7928" or request.get("volume_id") != "vol_491x968wyd7y8k5r":
        raise ValueError("wrong_backup_target")
    config = request["config"]
    if not isinstance(config, dict) or not any(m.get("volume") == request["volume_id"] and m.get("path") == "/data" for m in config.get("mounts", []) if isinstance(m, dict)):
        raise ValueError("wrong_volume_mount")
    if require_mount and not os.path.ismount(data_root):
        raise ValueError("data_is_not_mounted")

    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

    def read_source(name):
        parts = name.split("/")
        if any(part in ("", ".", "..") for part in parts):
            raise ValueError("unsafe_source_path")
        parent = os.open(source_root, directory_flags)
        try:
            for part in parts[:-1]:
                child = os.open(part, directory_flags, dir_fd=parent)
                os.close(parent)
                parent = child
            fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        finally:
            os.close(parent)
        with os.fdopen(fd, "rb") as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_size > 8 * 1024 * 1024:
                raise ValueError("invalid_source_file")
            payload = handle.read(8 * 1024 * 1024 + 1)
            after = os.fstat(handle.fileno())
        if len(payload) != before.st_size or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("source_changed_during_backup")
        return payload, stat.S_IMODE(before.st_mode)

    def add_member(archive, name, payload, mode=0o600):
        member = tarfile.TarInfo(name)
        member.size, member.mode, member.mtime = len(payload), mode, 0
        archive.addfile(member, io.BytesIO(payload))

    records, total = {}, 0
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name in paths:
            try:
                payload, mode = read_source(name)
            except FileNotFoundError:
                records[name] = {"status": "missing"}
                continue
            total += len(payload)
            if total > 16 * 1024 * 1024:
                raise ValueError("source_total_too_large")
            records[name] = {"status": "present", "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(), "original_mode": mode}
            add_member(archive, name, payload, 0o700 if mode & 0o111 else 0o600)
        for name in ("main.py", "config.py", "bo_core.py", "models.py", "app/streamlit_app.py"):
            if records.get(name, {}).get("status") != "present":
                raise ValueError("required_source_missing")
        add_member(archive, "SOURCE_MANIFEST.json", json.dumps(records, sort_keys=True).encode())
    archive_bytes = buffer.getvalue()
    config_bytes = json.dumps(config, sort_keys=True).encode()
    deployment_bytes = json.dumps({key: value for key, value in request.items() if key != "config"}, sort_keys=True).encode()
    space = os.statvfs(data_root)
    if space.f_bavail * space.f_frsize < len(archive_bytes) + len(config_bytes) + 8 * 1024 * 1024:
        raise ValueError("insufficient_backup_space")

    data_fd = os.open(data_root, directory_flags)
    try:
        try:
            os.mkdir("backups", 0o700, dir_fd=data_fd)
        except FileExistsError:
            pass
        base_fd = os.open("backups", directory_flags, dir_fd=data_fd)
        try:
            os.mkdir(backup_name, 0o700, dir_fd=base_fd)
            backup_fd = os.open(backup_name, directory_flags, dir_fd=base_fd)
        finally:
            os.close(base_fd)
    finally:
        os.close(data_fd)
    try:
        def save_verified(name, payload):
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=backup_fd)
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=backup_fd)
            with os.fdopen(fd, "rb") as handle:
                actual = hashlib.sha256()
                for chunk in iter(lambda: handle.read(65536), b""):
                    actual.update(chunk)
            expected = hashlib.sha256(payload).hexdigest()
            if actual.hexdigest() != expected:
                raise ValueError("backup_readback_failed")
            return expected

        config_hash = save_verified("machine-config.json", config_bytes)
        save_verified("deployment.json", deployment_bytes)
        archive_hash = save_verified("source.tar.gz", archive_bytes)
        result = {"backup_name": backup_name, "source_files": sum(row["status"] == "present" for row in records.values()), "source_bytes": total, "archive_bytes": len(archive_bytes), "archive_sha256": archive_hash, "config_sha256": config_hash}
        save_verified("BACKUP_COMPLETE.json", json.dumps(result, sort_keys=True).encode())
        os.fsync(backup_fd)
        os.sync()
        return result
    finally:
        os.close(backup_fd)


def capture(command, timeout=30, input_bytes=None):
    result = subprocess.run(command, input=input_bytes, capture_output=True, timeout=timeout, check=False)
    if result.returncode or len(result.stdout) > 4 * 1024 * 1024:
        raise RuntimeError("backup_command_failed")
    return result.stdout


def read_machine():
    machines = json.loads(capture(["flyctl", "machine", "list", "-a", APP, "--json"]))
    found = [m for m in machines if isinstance(m, dict) and m.get("id") == MACHINE]
    if len(found) != 1 or found[0].get("state") != "started" or found[0].get("region") != REGION:
        raise ValueError("expected_machine_not_started")
    machine = found[0]
    config = machine.get("config")
    if not isinstance(config, dict) or not any(m.get("volume") == VOLUME and m.get("path") == "/data" for m in config.get("mounts", []) if isinstance(m, dict)):
        raise ValueError("unexpected_mount")
    if not re.fullmatch(r"registry\.fly\.io/mof-compass[:@][A-Za-z0-9:._-]{1,180}", str(config.get("image", ""))):
        raise ValueError("unexpected_image")
    return machine


def read_snapshots():
    snapshots = json.loads(capture(["flyctl", "volumes", "snapshots", "list", VOLUME, "-a", APP, "--json"]))
    if not isinstance(snapshots, list) or any(not isinstance(s, dict) for s in snapshots):
        raise ValueError("invalid_snapshot_list")
    return snapshots


def safe_archive_result(raw, expected_name):
    lines = [line[len(MARKER):] for line in raw.decode("utf-8").splitlines() if line.startswith(MARKER)]
    if len(lines) != 1:
        raise ValueError("invalid_backup_response")
    result = json.loads(lines[0])
    if result.get("status") == "failed":
        code = result.get("code")
        raise RuntimeError(code if code in ERROR_CODES else "remote_backup_failed")
    if result.get("backup_name") != expected_name:
        raise ValueError("unexpected_backup_name")
    allowed = {"backup_name": expected_name}
    for key in ("source_files", "source_bytes", "archive_bytes"):
        value = result.get(key)
        if type(value) is not int or value <= 0 or value > 32 * 1024 * 1024:
            raise ValueError("invalid_backup_size")
        allowed[key] = value
    for key in ("archive_sha256", "config_sha256"):
        if not re.fullmatch(r"[a-f0-9]{64}", str(result.get(key, ""))):
            raise ValueError("invalid_backup_hash")
        allowed[key] = result[key]
    return allowed


def ssh_command(backup_name):
    program = inspect.getsource(write_remote_backup)
    program += "\nimport json, sys\ntry:\n"
    program += "    result = write_remote_backup(sys.stdin.buffer.read(2097153)," + repr(backup_name) + "," + repr(SOURCE_PATHS) + ")\n"
    program += "    print(" + repr(MARKER) + "+json.dumps(result))\n"
    program += "except Exception as exc:\n"
    program += "    code = exc.args[0] if exc.args and isinstance(exc.args[0], str) and exc.args[0] in " + repr(tuple(sorted(ERROR_CODES))) + " else 'remote_backup_failed'\n"
    program += "    code = 'backup_directory_exists' if isinstance(exc, FileExistsError) else 'filesystem_permission_denied' if isinstance(exc, PermissionError) else 'backup_path_missing' if isinstance(exc, FileNotFoundError) else 'remote_filesystem_error' if isinstance(exc, OSError) else code\n"
    program += "    print(" + repr(MARKER) + "+json.dumps({'status':'failed','code':code}))\n"
    return ["flyctl", "ssh", "console", "-a", APP, "--machine", MACHINE, "-q", "-C", "python -I -B -c " + shlex.quote(program)]


def perform_backup():
    global CURRENT_STAGE
    CURRENT_STAGE = "validate_workflow"
    run_id, attempt = os.environ.get("GITHUB_RUN_ID", ""), os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    if not re.fullmatch(r"[0-9]{1,20}", run_id) or not re.fullmatch(r"[0-9]{1,4}", attempt):
        raise ValueError("invalid_workflow_identifier")
    CURRENT_STAGE = "read_machine"
    machine = read_machine()
    CURRENT_STAGE = "read_volume"
    volume = json.loads(capture(["flyctl", "volumes", "show", VOLUME, "-a", APP, "--json"]))
    if volume.get("id") != VOLUME or volume.get("attached_machine_id") != MACHINE or volume.get("region") != REGION or volume.get("state") != "created" or volume.get("encrypted") is not True:
        raise ValueError("unexpected_volume")
    timestamp = datetime.now(timezone.utc)
    backup_name = "repair-" + timestamp.strftime("%Y%m%dT%H%M%SZ") + "-" + run_id + "-" + attempt
    request = {"machine_id": MACHINE, "volume_id": VOLUME, "region": REGION, "captured_at": timestamp.isoformat(), "config": machine["config"], "image_ref": machine.get("image_ref"), "machine_version": machine.get("version"), "volume": volume}
    CURRENT_STAGE = "write_archive"
    raw = capture(ssh_command(backup_name), timeout=90, input_bytes=json.dumps(request).encode())
    CURRENT_STAGE = "validate_archive_receipt"
    archive = safe_archive_result(raw, backup_name)
    print(json.dumps({"phase": "in_volume_archive_verified", **archive}), flush=True)
    CURRENT_STAGE = "recheck_machine"
    if read_machine().get("config") != machine["config"]:
        raise ValueError("machine_changed_during_backup")
    CURRENT_STAGE = "list_existing_snapshots"
    before = read_snapshots()
    if any(s.get("status") in ("waiting", "running") for s in before):
        raise ValueError("snapshot_already_in_progress")
    old_ids = {s.get("id") for s in before}
    requested_at = datetime.now(timezone.utc)
    CURRENT_STAGE = "create_snapshot"
    capture(["flyctl", "volumes", "snapshots", "create", VOLUME, "-a", APP])
    CURRENT_STAGE = "verify_snapshot"
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        for snapshot in read_snapshots():
            sid = snapshot.get("id")
            if sid in old_ids or snapshot.get("status") != "created" or not isinstance(sid, str) or not re.fullmatch(r"vs_[A-Za-z0-9]{8,80}", sid):
                continue
            created = datetime.fromisoformat(str(snapshot.get("created_at", "")).replace("Z", "+00:00"))
            if created.tzinfo is None or created < requested_at - timedelta(seconds=5):
                continue
            retention = snapshot.get("retention_days")
            if type(retention) is not int or not 1 <= retention <= 60:
                raise ValueError("invalid_snapshot_retention")
            return {"status": "backup_verified", "app": APP, "machine_id": MACHINE, "volume_id": VOLUME, "image": machine["config"]["image"], "backup_directory": "/data/backups/" + backup_name, "snapshot_id": sid, "snapshot_status": "created", "snapshot_created_at": created.isoformat(), "snapshot_retention_days": retention, "consistency": "crash-consistent; application writers were not paused", **archive}
        time.sleep(10)
    raise TimeoutError("snapshot_not_verified")


def self_test():
    import contextlib
    import io
    from pathlib import Path
    import stat
    import tarfile
    import tempfile
    import unittest
    from unittest.mock import patch

    class BackupTests(unittest.TestCase):
        def request(self):
            return {"machine_id": MACHINE, "volume_id": VOLUME, "config": {"mounts": [{"volume": VOLUME, "path": "/data"}], "env": {"TEST_ONLY": "PRIVATE"}}}

        def test_archive_config_permissions_and_readback(self):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source, data = root / "app", root / "data"
                source.mkdir(); data.mkdir(); (source / "app").mkdir()
                for name in ("main.py", "config.py", "bo_core.py", "models.py", "app/streamlit_app.py"):
                    (source / name).write_bytes(b"original source\r\n")
                name = "repair-20261201T000000Z-123-1"
                result = write_remote_backup(json.dumps(self.request()).encode(), name, SOURCE_PATHS, str(source), str(data), False)
                folder = data / "backups" / name
                self.assertEqual(stat.S_IMODE(folder.stat().st_mode), 0o700)
                self.assertEqual(stat.S_IMODE((folder / "machine-config.json").stat().st_mode), 0o600)
                self.assertNotIn("PRIVATE", json.dumps(result))
                with tarfile.open(folder / "source.tar.gz", "r:gz") as archive:
                    self.assertEqual(archive.extractfile("main.py").read(), b"original source\r\n")
                    self.assertTrue(all(member.mode == 0o600 for member in archive))
                with self.assertRaises(FileExistsError):
                    write_remote_backup(json.dumps(self.request()).encode(), name, SOURCE_PATHS, str(source), str(data), False)

        def test_wrong_target_and_symlinks_fail(self):
            request = self.request(); request["volume_id"] = "wrong"
            with self.assertRaises(ValueError):
                write_remote_backup(json.dumps(request).encode(), "repair-20261201T000000Z-123-1", SOURCE_PATHS)
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory); (root / "main.py").symlink_to("/etc/passwd")
                with self.assertRaises(OSError):
                    write_remote_backup(json.dumps(self.request()).encode(), "repair-20261201T000000Z-123-1", ("main.py",), str(root), str(root), False)

        def test_response_allowlist_and_generated_ssh(self):
            name = "repair-20261201T000000Z-123-1"
            result = {"backup_name": name, "source_files": 5, "source_bytes": 100, "archive_bytes": 200, "archive_sha256": "a" * 64, "config_sha256": "b" * 64, "contents": "PRIVATE"}
            self.assertNotIn("PRIVATE", json.dumps(safe_archive_result((MARKER + json.dumps(result)).encode(), name)))
            args = shlex.split(ssh_command(name)[-1])
            self.assertEqual(args[:4], ["python", "-I", "-B", "-c"])
            compile(args[4], "<backup-probe>", "exec")

        def test_native_snapshot_verification_and_archive_failure(self):
            machine = {"id": MACHINE, "state": "started", "region": REGION, "config": {"image": "registry.fly.io/mof-compass:deployment-test", "mounts": [{"volume": VOLUME, "path": "/data"}]}}
            volume = {"id": VOLUME, "attached_machine_id": MACHINE, "region": REGION, "state": "created", "encrypted": True}
            calls, lists = [], [0]
            def fake(command, timeout=30, input_bytes=None):
                calls.append(command)
                if command[1:3] == ["machine", "list"]: return json.dumps([machine]).encode()
                if command[1:3] == ["volumes", "show"]: return json.dumps(volume).encode()
                if command[1:3] == ["ssh", "console"]:
                    code = shlex.split(command[-1])[-1]
                    name = re.search(r"repair-[0-9]{8}T[0-9]{6}Z-123-1", code).group()
                    return (MARKER + json.dumps({"backup_name": name, "source_files": 5, "source_bytes": 100, "archive_bytes": 200, "archive_sha256": "a" * 64, "config_sha256": "b" * 64})).encode()
                if command[1:4] == ["volumes", "snapshots", "create"]: return b"Scheduled"
                lists[0] += 1
                return json.dumps([] if lists[0] == 1 else [{"id": "vs_abcdefgh12345678", "status": "created", "created_at": datetime.now(timezone.utc).isoformat(), "retention_days": 5}]).encode()
            with patch.dict(os.environ, {"GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "1"}), patch(__name__ + ".capture", side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(perform_backup()["snapshot_status"], "created")
            self.assertTrue(any(c[1:4] == ["volumes", "snapshots", "create"] for c in calls))
            calls.clear()
            def failing(command, timeout=30, input_bytes=None):
                if command[1:3] == ["ssh", "console"]: raise RuntimeError("PRIVATE")
                return fake(command, timeout, input_bytes)
            with patch.dict(os.environ, {"GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "1"}), patch(__name__ + ".capture", side_effect=failing):
                with self.assertRaises(RuntimeError): perform_backup()
            self.assertFalse(any(c[1:4] == ["volumes", "snapshots", "create"] for c in calls))

    return 0 if unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(BackupTests)).wasSuccessful() else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        raise SystemExit(self_test())
    if sys.argv[1:]:
        raise SystemExit("Only --self-test is accepted.")
    try:
        if not os.environ.get("FLY_API_TOKEN"):
            raise ValueError("missing_token")
        print(json.dumps(perform_backup(), sort_keys=True))
    except Exception as exc:
        error_type = type(exc).__name__
        code = exc.args[0] if exc.args and isinstance(exc.args[0], str) and exc.args[0] in ERROR_CODES else "unexpected_failure"
        print(json.dumps({"status": "backup_failed", "deployment_permitted": False,
            "stage": CURRENT_STAGE, "error_type": error_type if error_type in ERROR_TYPES else "Error", "code": code}))
        raise SystemExit(1)
