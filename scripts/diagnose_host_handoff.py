"""Read-only diagnosis of one exact retained COMPASS validation handoff."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import time

try:
    from scripts import deploy_compass as deploy
    from scripts import migrate_compass_host as migration
except ModuleNotFoundError:
    import deploy_compass as deploy
    import migrate_compass_host as migration

RECEIPT_OWNER = "27db59ef8cdc5f09"
VALIDATED_RUN = "47199111100-1"
VALIDATED_COMMIT = "dfe6987d62779d6783867caea3f492b46b9741c2"
CANDIDATE_IMAGE = "registry.fly.io/mof-compass@sha256:4b84fcc8a49fa962b3c9512a2c536b564aa356bcd82f0e83f8bf80bd27110227"


def remote_read_validation_receipt(request):
    """Read one private receipt through no-follow directory descriptors."""
    import hashlib
    import json
    import os
    import re
    import stat

    if (not isinstance(request, dict) or set(request) != {"machine_id", "owner"}
            or request["machine_id"] != "78410e9cee7928"
            or os.environ.get("FLY_MACHINE_ID") != request["machine_id"]
            or request["owner"] != "27db59ef8cdc5f09"):
        raise ValueError("invalid_receipt_read_target")
    descriptors = []
    try:
        directory = os.open("/data", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW); descriptors.append(directory)
        for part in ("checkpoints", "deployments", request["owner"]):
            directory = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory); descriptors.append(directory)
            info = os.fstat(directory)
            if not stat.S_ISDIR(info.st_mode) or (part != "checkpoints" and (info.st_uid != os.geteuid() or info.st_mode & 0o022)):
                raise ValueError("unsafe_receipt_read_directory")
        descriptor = os.open("validated.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
        with os.fdopen(descriptor, "rb") as handle:
            before = os.fstat(handle.fileno())
            if (not stat.S_ISREG(before.st_mode) or before.st_uid != os.geteuid()
                    or stat.S_IMODE(before.st_mode) != 0o600 or before.st_nlink != 1 or before.st_size > 262144):
                raise ValueError("unsafe_receipt_read_file")
            raw = handle.read(262145)
            after = os.fstat(handle.fileno())
        if (len(raw) > 262144 or (before.st_size, before.st_mtime_ns, before.st_ctime_ns) !=
                (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
            raise ValueError("receipt_changed_during_read")
        receipt = json.loads(raw)
        if not isinstance(receipt, dict):
            raise ValueError("invalid_receipt_read_json")
        return {"receipt": receipt, "sha256": hashlib.sha256(raw).hexdigest()}
    finally:
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def resolved_image(machine):
    value = machine.get("image_ref", {})
    if (not isinstance(value, dict) or value.get("registry") != "registry.fly.io"
            or value.get("repository") != "mof-compass" or not isinstance(value.get("digest"), str)
            or not re.fullmatch(r"sha256:[a-f0-9]{64}", value["digest"])):
        return None
    return "registry.fly.io/mof-compass@" + value["digest"]


def comparisons(receipt, detail, listed, *, now):
    direct, collection = detail["config"], listed["config"]
    age = now - receipt["validated_at"]
    result = {
        "run_matches_validated_run": receipt["source_run"] == VALIDATED_RUN,
        "commit_matches_validated_commit": receipt["source_commit"] == VALIDATED_COMMIT,
        "owner_matches_validated_run": receipt["owner"] == RECEIPT_OWNER == hashlib.sha256(VALIDATED_RUN.encode()).hexdigest()[:16],
        "volume_matches_original": receipt["original_volume_id"] == migration.SOURCE_VOLUME,
        "baseline_matches_plan_image": receipt["baseline_image"] == migration.SOURCE_IMAGE,
        "baseline_matches_detail_config_image": receipt["baseline_image"] == direct.get("image"),
        "baseline_matches_list_config_image": receipt["baseline_image"] == collection.get("image"),
        "baseline_matches_detail_resolved_image": receipt["baseline_image"] == resolved_image(detail),
        "baseline_matches_list_resolved_image": receipt["baseline_image"] == resolved_image(listed),
        "detail_image_matches_plan": direct.get("image") == migration.SOURCE_IMAGE,
        "list_image_matches_plan": collection.get("image") == migration.SOURCE_IMAGE,
        "candidate_matches_validated_image": receipt["candidate_image"] == CANDIDATE_IMAGE,
        "config_digest_matches_detail": receipt["original_config_sha256"] == migration.digest(direct),
        "config_digest_matches_list": receipt["original_config_sha256"] == migration.digest(collection),
        "list_detail_configuration_equal": direct == collection,
        "list_detail_config_keys_equal": set(direct) == set(collection),
        "timestamp_not_future": age >= 0,
        "fresh_within_600_seconds": 0 <= age <= 600,
        "fresh_within_7200_seconds": 0 <= age <= 7200,
    }
    for field in ("image", "guest", "env", "services", "mounts", "metadata", "restart", "init", "dns", "checks"):
        result["list_detail_" + field + "_equal"] = direct.get(field) == collection.get(field)
    return result


def diagnose():
    if deploy.APP != "mof-compass":
        raise deploy.RepairError("unexpected_diagnostic_app")
    plan = migration.load_plan()
    detail = deploy.api("GET", "/machines/" + migration.SOURCE_MACHINE)
    migration.require_original(detail, plan)
    if detail.get("state") != "started":
        raise deploy.RepairError("read_only_diagnostic_requires_started_source")
    rows = deploy.api("GET", "/machines")
    selected = [row for row in rows if row.get("id") == migration.SOURCE_MACHINE]
    if len(selected) != 1:
        raise deploy.RepairError("source_list_identity_unproven")
    listed = selected[0]
    migration.require_original(listed, plan)
    volume = deploy.api("GET", "/volumes/" + migration.SOURCE_VOLUME)
    migration.require_original_volume(volume, plan)
    loaded = deploy.ssh(migration.SOURCE_MACHINE, remote_read_validation_receipt,
        {"machine_id": migration.SOURCE_MACHINE, "owner": RECEIPT_OWNER}, timeout=60)
    if not isinstance(loaded, dict) or set(loaded) != {"receipt", "sha256"}:
        raise deploy.RepairError("invalid_retained_receipt_response")
    receipt = loaded["receipt"]
    valid = deploy.remote_validation_receipt({"action": "validate", "owner": RECEIPT_OWNER, "receipt": receipt})
    if valid.get("receipt_sha256") != loaded["sha256"] or loaded["sha256"] != migration.digest(receipt):
        raise deploy.RepairError("retained_receipt_identity_unproven")
    deploy.emit("retained_handoff_comparison", receipt_schema_valid=True, receipt_byte_identity_valid=True,
        **comparisons(receipt, detail, listed, now=time.time()))
    probe = deploy.ssh(migration.SOURCE_MACHINE, deploy.remote_probe,
        {"paths": [row["path"] for row in receipt["source_files"]], "health": True, "check_jobs": True}, timeout=60)
    identity = deploy.ssh(migration.SOURCE_MACHINE, deploy.remote_input_identity, {}, timeout=60)
    source_matches = probe.get("hashes") == {row["path"]: row["before_sha256"] for row in receipt["source_files"]}
    jobs = probe.get("jobs") or {}
    deploy.emit("retained_handoff_live_identity", source_files_match=source_matches,
        installed_entrypoint_matches=probe.get("runtime_entrypoint_sha256") == receipt["runtime"]["installed_entrypoint_before_sha256"],
        workbook_matches=identity == receipt["input_identity"], rows_match_775=identity.get("rows") == 775,
        web_healthy=probe.get("health") is True,
        no_active_or_uncertain_jobs=jobs.get("scan_complete") is True and jobs.get("active_jobs") == 0 and jobs.get("uncertain_jobs") == 0)


def self_test():
    import copy
    import inspect
    import tempfile
    import unittest
    from unittest.mock import patch
    class DiagnosticTests(unittest.TestCase):
        def test_comparisons_are_only_booleans_and_distinguish_resolved_identity(self):
            config = {"image": migration.SOURCE_IMAGE, "env": {"PRIVATE": "SECRET"}}
            machine = {"config": config, "image_ref": {"registry": "registry.fly.io", "repository": "mof-compass", "digest": "sha256:" + "a" * 64}}
            receipt = {"source_run": VALIDATED_RUN, "source_commit": VALIDATED_COMMIT, "owner": RECEIPT_OWNER,
                "original_volume_id": migration.SOURCE_VOLUME, "baseline_image": resolved_image(machine),
                "candidate_image": CANDIDATE_IMAGE, "original_config_sha256": migration.digest(config), "validated_at": 1000}
            result = comparisons(receipt, machine, machine, now=1100)
            self.assertTrue(all(type(value) is bool for value in result.values()))
            self.assertTrue(result["baseline_matches_detail_resolved_image"])
            self.assertFalse(result["baseline_matches_plan_image"])
            self.assertNotIn("SECRET", json.dumps(result))
            changed = copy.deepcopy(machine); changed["config"]["env"]["PRIVATE"] = "changed"
            result = comparisons(receipt, changed, machine, now=2000)
            self.assertFalse(result["config_digest_matches_detail"])
            self.assertTrue(result["config_digest_matches_list"])
            self.assertFalse(result["list_detail_env_equal"])
            self.assertFalse(result["fresh_within_600_seconds"])
        def test_reader_is_standalone_and_rejects_any_other_target(self):
            namespace = {}; exec(inspect.getsource(remote_read_validation_receipt), namespace)
            with self.assertRaises(ValueError): namespace["remote_read_validation_receipt"]({})
        def test_reader_only_opens_read_only_and_preserves_file(self):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory); target = root / "checkpoints/deployments" / RECEIPT_OWNER
                target.mkdir(parents=True, mode=0o700); target.parent.chmod(0o700)
                path = target / "validated.json"; path.write_bytes(b'{"private":"SECRET"}'); path.chmod(0o600)
                original = path.read_bytes(); real_open = os.open
                def mapped_open(value, flags, *args, **kwargs):
                    self.assertFalse(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
                    return real_open(str(root) if value == "/data" else value, flags, *args, **kwargs)
                with patch.dict(os.environ, {"FLY_MACHINE_ID": migration.SOURCE_MACHINE}), patch("os.open", side_effect=mapped_open):
                    result = remote_read_validation_receipt({"machine_id": migration.SOURCE_MACHINE, "owner": RECEIPT_OWNER})
                self.assertEqual(result["sha256"], hashlib.sha256(original).hexdigest())
                self.assertEqual(path.read_bytes(), original)
                self.assertEqual(list(target.iterdir()), [path])
        def test_diagnostic_has_no_api_mutation_or_remote_writer(self):
            source = inspect.getsource(diagnose)
            self.assertNotIn('api("POST"', source); self.assertNotIn('api("DELETE"', source)
            self.assertNotIn('"action": "write"', source)
            self.assertNotIn("fresh_snapshot", source)
    return 0 if unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(DiagnosticTests)).wasSuccessful() else 1


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--self-test"]:
            raise SystemExit(self_test())
        if sys.argv[1:] != ["--run"]:
            raise deploy.RepairError("invalid_diagnostic_mode")
        def interrupted(signum, frame):
            raise deploy.RepairError("read_only_diagnostic_timeout")
        signal.signal(signal.SIGALRM, interrupted); signal.alarm(240)
        diagnose(); signal.alarm(0)
    except Exception as exc:
        code = str(exc) if type(exc) in (deploy.RepairError, migration.TransitionError) and re.fullmatch(r"[a-z_0-9]{1,80}", str(exc)) else "unexpected_failure"
        deploy.emit("retained_handoff_diagnostic_failed", code=code)
        raise SystemExit(1)
