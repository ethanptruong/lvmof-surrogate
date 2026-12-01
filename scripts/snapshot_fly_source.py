"""Read fixed deployed source paths and publish only a CMS-encrypted archive.

No source, CLI output, credentials, data files, or plaintext archives are logged.
The public certificate is checked into this branch; its private key stays off CI.
The Fly machine must already be started. This script never starts or updates it.
"""

from __future__ import annotations

import base64
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
import tarfile
import tempfile


APP = "mof-compass"
MACHINE_ID = "78410e9cee7928"
MARKER = b"COMPASS_SOURCE_SNAPSHOT_V1 "
MANIFEST_NAME = "SOURCE_MANIFEST.json"
FILE_LIMIT = 8 * 1024 * 1024
TOTAL_LIMIT = 16 * 1024 * 1024
# Explicit tracked application source list, plus the new worker path.
# No globs, directory recursion, tests, data, caches, or credential paths.
SOURCE_PATHS = (
    ".streamlit/config.toml", "Dockerfile",
    "app/__init__.py", "app/pages/1_Home.py", "app/pages/2_Recommend.py",
    "app/pages/3_Record_Result.py", "app/pages/4_Model_Confidence.py",
    "app/pages/5_BO_Tools.py", "app/pages/6_Retrain_Model.py",
    "app/pages/7_Model_Documentation.py", "app/pages/8_Manage_Data.py",
    "app/services/__init__.py", "app/services/bo_runner.py",
    "app/services/data_writer.py", "app/services/job_worker.py",
    "app/services/smiles_validator.py", "app/services/status.py",
    "app/services/trainer.py", "app/streamlit_app.py", "app/ui/__init__.py",
    "app/ui/components.py", "app/ui/theme.py", "bo_cluster_check.py",
    "bo_core.py", "bo_featurize.py", "bo_gamma_sweep.py", "bo_metrics.py",
    "bo_paired_compare.py", "bo_tail_alpha_sweep.py", "config.py",
    "cosmo_features.py", "data_processing.py", "dimensionality.py",
    "docker-entrypoint.sh", "evaluation.py", "feature_assembly.py",
    "featurization.py", "fly.toml", "main.py", "models.py", "pipeline.py",
    "requirements.txt", "run_shap.py", "smiles_cache.py",
)


def collect_source_archive(root, source_paths, file_limit, total_limit, manifest_name):
    """Self-contained read-only probe; all archive members have private modes."""
    import hashlib
    import io
    import json
    import os
    import stat
    import tarfile

    def read_regular_source(name):
        parts = name.split("/")
        if any(part in ("", ".", "..") for part in parts):
            raise ValueError("invalid_source_path")
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        directory_fd = os.open(root, directory_flags)
        try:
            for part in parts[:-1]:
                next_fd = os.open(part, directory_flags, dir_fd=directory_fd)
                os.close(directory_fd)
                directory_fd = next_fd
            file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
        finally:
            os.close(directory_fd)
        with os.fdopen(file_fd, "rb") as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("source_not_regular")
            if before.st_size > file_limit:
                raise ValueError("source_too_large")
            payload = handle.read(file_limit + 1)
            after = os.fstat(handle.fileno())
        if len(payload) > file_limit:
            raise ValueError("source_too_large")
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("source_changed_during_read")
        return payload, stat.S_IMODE(before.st_mode)

    def add_file(archive, name, payload, mode):
        member = tarfile.TarInfo(name)
        member.size = len(payload)
        member.mode = mode
        member.mtime = 0
        archive.addfile(member, io.BytesIO(payload))

    records = {}
    total = 0
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=6) as archive:
        for name in source_paths:
            try:
                payload, original_mode = read_regular_source(name)
            except FileNotFoundError:
                records[name] = {"status": "missing"}
                continue
            total += len(payload)
            if total > total_limit:
                raise ValueError("source_total_too_large")
            crlf_count = payload.count(b"\r\n")
            records[name] = {
                "status": "present", "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "sha256_lf": hashlib.sha256(payload.replace(b"\r\n", b"\n")).hexdigest(),
                "crlf_count": crlf_count,
                "lf_count": payload.count(b"\n") - crlf_count,
                "original_mode": original_mode,
            }
            add_file(archive, name, payload, 0o700 if original_mode & 0o111 else 0o600)
        manifest = json.dumps({"schema_version": 1, "sources": records}, sort_keys=True).encode("utf-8")
        add_file(archive, manifest_name, manifest, 0o600)
    if not total:
        raise ValueError("no_source_bytes")
    return buffer.getvalue()


def validate_archive(payload):
    """Validate fixed member names, private modes, sizes and source checksums."""
    allowed = set(SOURCE_PATHS) | {MANIFEST_NAME}
    seen = set()
    files = {}
    total = 0
    manifest = None
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for member in archive:
            if member.name not in allowed or member.name in seen:
                raise ValueError("unexpected_archive_member")
            seen.add(member.name)
            if not member.isfile() or member.mode not in (0o600, 0o700):
                raise ValueError("invalid_archive_permissions_or_type")
            if member.size < 0 or member.size > FILE_LIMIT:
                raise ValueError("invalid_archive_size")
            total += member.size
            if total > TOTAL_LIMIT + 256 * 1024:
                raise ValueError("archive_total_too_large")
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError("missing_archive_file")
            contents = handle.read(FILE_LIMIT + 1)
            if len(contents) != member.size:
                raise ValueError("invalid_archive_size")
            if member.name == MANIFEST_NAME:
                if member.size > 256 * 1024 or member.mode != 0o600:
                    raise ValueError("invalid_manifest")
                manifest = json.loads(contents)
            else:
                files[member.name] = {
                    "bytes": len(contents),
                    "sha256": hashlib.sha256(contents).hexdigest(),
                    "sha256_lf": hashlib.sha256(contents.replace(b"\r\n", b"\n")).hexdigest(),
                }
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("invalid_manifest")
    records = manifest.get("sources")
    if not isinstance(records, dict) or set(records) != set(SOURCE_PATHS):
        raise ValueError("invalid_manifest_paths")
    for name in SOURCE_PATHS:
        record = records[name]
        if not isinstance(record, dict):
            raise ValueError("invalid_manifest_record")
        if name not in files:
            if record != {"status": "missing"}:
                raise ValueError("missing_manifest_source")
        elif record.get("status") != "present" or any(record.get(key) != value for key, value in files[name].items()):
            raise ValueError("source_checksum_mismatch")
    if not files:
        raise ValueError("no_source_files")
    return {"source_files": len(files), "source_bytes": sum(row["bytes"] for row in files.values())}


def ssh_command():
    probe = inspect.getsource(collect_source_archive)
    probe += "\nimport base64, sys\ntry:\n"
    probe += "    archive = collect_source_archive(" + ",".join(repr(value) for value in ("/app", SOURCE_PATHS, FILE_LIMIT, TOTAL_LIMIT, MANIFEST_NAME)) + ")\n"
    probe += "    sys.stdout.buffer.write(" + repr(MARKER) + "+base64.b64encode(archive)+b'\\n')\n"
    probe += "except Exception:\n    sys.stderr.write('source_snapshot_failed\\n')\n    sys.exit(1)\n"
    return ["flyctl", "ssh", "console", "-a", APP, "--machine", MACHINE_ID, "-q", "-C", "python -I -B -c " + shlex.quote(probe)]


def capture(command, timeout, limit):
    result = subprocess.run(command, capture_output=True, timeout=timeout, check=False)
    if result.returncode != 0:
        raise RuntimeError("read_command_failed")
    if len(result.stdout) > limit:
        raise ValueError("read_output_too_large")
    return result.stdout


def encrypt_archive(payload, certificate, output):
    """Send plaintext through stdin only; create ciphertext with mode 0600."""
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            result = subprocess.run(
                ["openssl", "cms", "-encrypt", "-aes256", "-binary", "-outform", "DER", str(certificate)],
                input=payload, stdout=handle, stderr=subprocess.PIPE, timeout=60, check=False,
            )
        if result.returncode != 0 or output.stat().st_size == 0:
            raise RuntimeError("encryption_failed")
    except BaseException:
        output.unlink(missing_ok=True)
        raise


def main():
    if not os.environ.get("FLY_API_TOKEN"):
        raise RuntimeError("missing_fly_api_token")
    machines = json.loads(capture(["flyctl", "machine", "list", "-a", APP, "--json"], 45, 4 * 1024 * 1024))
    if not isinstance(machines, list):
        raise ValueError("invalid_machine_list")
    selected = [machine for machine in machines if isinstance(machine, dict) and machine.get("id") == MACHINE_ID]
    if len(selected) != 1 or selected[0].get("state") != "started":
        raise RuntimeError("expected_machine_not_started")
    raw = capture(ssh_command(), 180, 24 * 1024 * 1024)
    lines = [line[len(MARKER):] for line in raw.splitlines() if line.startswith(MARKER)]
    if len(lines) != 1:
        raise ValueError("invalid_source_response")
    payload = base64.b64decode(lines[0], validate=True)
    summary = validate_archive(payload)
    output = Path(os.environ["RUNNER_TEMP"]) / "compass-live-source.cms"
    certificate = Path(__file__).with_name("compass-transfer-public.pem")
    encrypt_archive(payload, certificate, output)
    print(json.dumps({"status": "encrypted", **summary, "encrypted_bytes": output.stat().st_size}, sort_keys=True))
    return 0


def self_test():
    import unittest

    class SnapshotTests(unittest.TestCase):
        def test_archive_manifest_permissions_and_checksums(self):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "main.py").write_bytes(b"example\r\n")
                (root / "docker-entrypoint.sh").write_bytes(b"#!/bin/sh\n")
                (root / "docker-entrypoint.sh").chmod(0o755)
                payload = collect_source_archive(root, SOURCE_PATHS, FILE_LIMIT, TOTAL_LIMIT, MANIFEST_NAME)
                self.assertEqual(validate_archive(payload), {"source_files": 2, "source_bytes": 19})
                with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
                    self.assertEqual(archive.getmember("main.py").mode, 0o600)
                    self.assertEqual(archive.getmember("docker-entrypoint.sh").mode, 0o700)
                    self.assertEqual(archive.getmember(MANIFEST_NAME).mode, 0o600)
                    manifest = json.load(archive.extractfile(MANIFEST_NAME))
                    self.assertEqual(manifest["sources"]["main.py"]["crlf_count"], 1)

        def test_source_symlink_and_parent_symlink_are_rejected(self):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory) / "source"
                root.mkdir()
                target = Path(directory) / "outside"
                target.mkdir()
                (target / "main.py").write_bytes(b"outside source")
                (root / "main.py").symlink_to(target / "main.py")
                with self.assertRaises(OSError):
                    collect_source_archive(root, ("main.py",), FILE_LIMIT, TOTAL_LIMIT, MANIFEST_NAME)
                (root / "app").symlink_to(target, target_is_directory=True)
                with self.assertRaises(OSError):
                    collect_source_archive(root, ("app/main.py",), FILE_LIMIT, TOTAL_LIMIT, MANIFEST_NAME)

        def test_unexpected_member_and_public_permissions_are_rejected(self):
            for name, mode in (("../escape.py", 0o600), ("main.py", 0o644)):
                buffer = io.BytesIO()
                with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
                    member = tarfile.TarInfo(name)
                    member.mode = mode
                    archive.addfile(member, io.BytesIO())
                with self.assertRaises(ValueError):
                    validate_archive(buffer.getvalue())

        def test_probe_is_fixed_literal_python(self):
            command = ssh_command()
            self.assertIn(MACHINE_ID, command)
            remote = shlex.split(command[-1])
            self.assertEqual(remote[:4], ["python", "-I", "-B", "-c"])
            compile(remote[4], "<read-only-source-probe>", "exec")

        def test_cms_round_trip_and_private_ciphertext(self):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                certificate, key, output = root / "test-public.pem", root / "test-private.pem", root / "encrypted.cms"
                result = subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(certificate), "-days", "1", "-subj", "/CN=source-snapshot-self-test"], capture_output=True, timeout=30, check=False)
                self.assertEqual(result.returncode, 0)
                payload = b"test source bytes only"
                encrypt_archive(payload, certificate, output)
                self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)
                self.assertNotIn(payload, output.read_bytes())
                decrypted = subprocess.run(["openssl", "cms", "-decrypt", "-binary", "-inform", "DER", "-in", str(output), "-recip", str(certificate), "-inkey", str(key)], capture_output=True, timeout=30, check=False)
                self.assertEqual(decrypted.returncode, 0)
                self.assertEqual(decrypted.stdout, payload)
                with self.assertRaises(FileExistsError):
                    encrypt_archive(payload, certificate, output)

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SnapshotTests))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        raise SystemExit(self_test())
    if sys.argv[1:]:
        raise SystemExit("Only --self-test is accepted.")
    try:
        raise SystemExit(main())
    except Exception:
        # Never leak subprocess stdout/stderr, exception text, or traceback.
        print(json.dumps({"status": "source_snapshot_failed"}))
        raise SystemExit(1)
