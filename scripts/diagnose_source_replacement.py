"""Read-only identity diagnosis of the exact Fly-managed volume replacement."""
from __future__ import annotations
import copy
import inspect
import json
import re
import signal
import sys
import time
try:
    from scripts import deploy_compass as deploy
    from scripts import migrate_compass_host as migration
    from scripts import resume_compass_validation as retained
    from scripts import recover_host_transition as recovery
except ModuleNotFoundError:
    import deploy_compass as deploy
    import migrate_compass_host as migration
    import resume_compass_validation as retained
    import recover_host_transition as recovery

NEW_VOLUME = "vol_rnz0j1xm8gxgnk0r"
PHASE = "initialization"


def safe_metadata(record, fields):
    result = {}
    for name in fields:
        if name not in record: continue
        value = record[name]
        if value is None or type(value) in (bool, int, float): result[name] = value
        elif isinstance(value, str) and len(value) <= 128 and re.fullmatch(r"[A-Za-z0-9_ .:/+@-]*", value): result[name] = value
        else: result[name + "_present"] = True
    return result


def migrated_true(value, depth=0):
    if depth > 6: return False
    if isinstance(value, dict):
        return value.get("migrated") is True or any(migrated_true(child, depth + 1) for child in value.values())
    if isinstance(value, list): return any(migrated_true(child, depth + 1) for child in value[:100])
    return False


def diagnose():
    global PHASE
    PHASE = "read_machine_and_volumes"
    machine = deploy.api("GET", "/machines/" + migration.SOURCE_MACHINE)
    config = machine.get("config") or {}; mounts = config.get("mounts")
    if (machine.get("id") != migration.SOURCE_MACHINE or machine.get("region") != "sjc"
            or machine.get("state") != "started" or config.get("image") != migration.SOURCE_IMAGE
            or not isinstance(mounts, list) or len(mounts) != 1 or mounts[0].get("path") != "/data"
            or mounts[0].get("volume") != NEW_VOLUME):
        raise deploy.RepairError("unexpected_replacement_identity")
    fields = ("id", "name", "state", "size_gb", "region", "zone", "encrypted", "attached_machine_id",
        "attached_alloc_id", "created_at", "updated_at", "snapshot_retention", "auto_backup_enabled", "fstype",
        "source_volume_id", "parent_volume_id", "snapshot_id", "migrated_from", "forked_from", "migrated")
    for role, volume_id in (("original", migration.SOURCE_VOLUME), ("replacement", NEW_VOLUME)):
        try:
            volume = deploy.api("GET", "/volumes/" + volume_id)
        except deploy.RepairError as exc:
            if role != "original" or str(exc) != "api_http_404": raise
            deploy.emit("replacement_volume_metadata_unavailable", role="original", category="api_http_404")
            continue
        deploy.emit("replacement_volume_metadata", role=role, metadata=safe_metadata(volume, fields),
            additional_field_names=sorted(name for name in volume if name not in fields and re.fullmatch(r"[a-z_]{1,80}", name)))
        try:
            snapshots = deploy.api("GET", "/volumes/" + volume_id + "/snapshots")
            if not isinstance(snapshots, list): raise deploy.RepairError("unexpected_snapshot_inventory")
            deploy.emit("replacement_snapshot_metadata", role=role, count=len(snapshots),
                snapshots=[safe_metadata(row, ("id", "status", "created_at", "updated_at", "size", "size_gb", "volume_id")) for row in snapshots[:30] if isinstance(row, dict)])
        except deploy.RepairError as exc:
            if not re.fullmatch(r"api_http_[0-9]{3}", str(exc)): raise
            deploy.emit("replacement_snapshot_inventory_unavailable", role=role, category=str(exc))
    events = []
    for event in machine.get("events", [])[:30]:
        if isinstance(event, dict):
            events.append({**safe_metadata(event, ("type", "status", "source", "timestamp")), "migrated_true": migrated_true(event)})
    deploy.emit("replacement_machine_events", machine=safe_metadata(machine, ("id", "state", "region", "instance_id", "version", "created_at", "updated_at")), events=events,
        machine_migrated_true=migrated_true({key: value for key, value in machine.items() if key != "config"}))
    machines = deploy.api("GET", "/machines")
    deploy.emit("replacement_machine_inventory", current_machine_count=len(machines),
        no_failed_run_destination=not any(row.get("name") == "compass-idle-" + recovery.FAILED_OWNER or (row.get("config") or {}).get("metadata", {}).get(migration.OWNER_KEY) == recovery.FAILED_OWNER for row in machines))
    PHASE = "read_copied_validation_receipt"
    loaded = deploy.ssh(migration.SOURCE_MACHINE, retained.retained.remote_read_validation_receipt,
        {"machine_id": migration.SOURCE_MACHINE, "owner": retained.retained.RECEIPT_OWNER})
    receipt = loaded["receipt"]
    digest = retained.validate_retained_receipt(receipt, retained.retained.RECEIPT_OWNER, retained.expected_selector())
    if digest != loaded.get("sha256"):
        raise deploy.RepairError("replacement_receipt_bytes_changed")
    # Diagnostic reconstruction only. No request ever sends this configuration.
    reconstructed = copy.deepcopy(config)
    reconstructed["mounts"][0]["volume"] = migration.SOURCE_VOLUME
    deploy.emit("replacement_config_comparison", receipt_schema_and_bytes_valid=True,
        receipt_original_volume_matches=receipt["original_volume_id"] == migration.SOURCE_VOLUME,
        current_config_hash_matches_receipt=migration.digest(config) == receipt["original_config_sha256"],
        only_volume_substitution_matches_receipt=migration.digest(reconstructed) == receipt["original_config_sha256"],
        configured_image_matches_plan=config["image"] == migration.SOURCE_IMAGE,
        resolved_image_matches_receipt=retained.retained.resolved_image(machine) == receipt["baseline_image"],
        candidate_matches_validated_image=receipt["candidate_image"] == retained.retained.CANDIDATE_IMAGE,
        prior_run_commit_owner_match=True, age_within_7200=True)
    PHASE = "read_copied_prepared_record_and_fence"
    observed = deploy.ssh(migration.SOURCE_MACHINE, recovery.remote_recovery_record, {"machine_id": migration.SOURCE_MACHINE})
    expected = migration.record({"owner": recovery.FAILED_OWNER, "source_run": recovery.FAILED_RUN, "source_commit": recovery.FAILED_COMMIT,
        "validation_owner": receipt["owner"], "validation_source_run": receipt["source_run"], "validation_source_commit": receipt["source_commit"],
        "receipt_sha256": digest, "source_machine": migration.SOURCE_MACHINE, "source_volume": migration.SOURCE_VOLUME,
        "original_config": reconstructed, "candidate_image": receipt["candidate_image"], "input_identity": receipt["input_identity"]}, "prepared")
    deploy.emit("replacement_prepared_record", exact_prior_record_matches=observed.get("prepared") == expected,
        prior_fence_present=observed.get("fence_present") is True, prior_fence_absent=observed.get("fence_present") is False)
    PHASE = "verify_source_workbook_and_scientific_context"
    probe = deploy.ssh(migration.SOURCE_MACHINE, deploy.remote_probe,
        {"paths": [row["path"] for row in receipt["source_files"]], "health": True, "check_jobs": True, "runtime_version": True})
    identity = deploy.ssh(migration.SOURCE_MACHINE, deploy.remote_input_identity, {}, timeout=60)
    context = deploy.ssh(migration.SOURCE_MACHINE, retained.remote_scientific_context_identity,
        {"machine_id": migration.SOURCE_MACHINE}, timeout=90)
    jobs = probe.get("jobs") or {}
    deploy.emit("replacement_live_identity", source_files_match=probe.get("hashes") == {row["path"]: row["before_sha256"] for row in receipt["source_files"]},
        installed_entrypoint_matches=probe.get("runtime_entrypoint_sha256") == receipt["runtime"]["installed_entrypoint_before_sha256"],
        runtime_version_matches=probe.get("streamlit_version") == receipt["runtime"]["streamlit_version"],
        workbook_matches=identity == receipt["input_identity"], workbook_rows_775=identity.get("rows") == 775,
        request_matches=context.get("request_sha256") == receipt["smoke_runs"][0]["request_sha256"],
        campaign_matches=context.get("campaign_start_sha256") == receipt["smoke_runs"][0]["campaign_start_sha256"],
        web_healthy=probe.get("health") is True,
        no_active_or_uncertain_jobs=jobs.get("scan_complete") is True and jobs.get("active_jobs") == 0 and jobs.get("uncertain_jobs") == 0)


def self_test():
    import unittest
    class DiagnosisTests(unittest.TestCase):
        def test_metadata_does_not_include_private_machine_config(self):
            result = safe_metadata({"id": "synthetic", "env": {"token": "PRIVATE"}, "config": {"secret": "PRIVATE"}}, ("id", "state"))
            self.assertEqual(result, {"id": "synthetic"})
        def test_migration_flag_is_typed_and_nested(self):
            self.assertTrue(migrated_true({"request": {"migrated": True}}))
            self.assertFalse(migrated_true({"request": {"migrated": "true"}}))
        def test_no_mutation_paths(self):
            source = inspect.getsource(diagnose)
            self.assertNotIn('api("POST"', source); self.assertNotIn('api("DELETE"', source)
            self.assertNotIn("fence(state", source); self.assertNotIn("load_retained_proof", source)
            self.assertNotIn('"action": "write"', source)
    return 0 if unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(DiagnosisTests)).wasSuccessful() else 1


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--self-test"]: raise SystemExit(self_test())
        if sys.argv[1:] != ["--run"]: raise deploy.RepairError("invalid_replacement_diagnostic_mode")
        def interrupted(signum, frame): raise deploy.RepairError("replacement_diagnostic_timeout")
        signal.signal(signal.SIGALRM, interrupted); signal.alarm(300)
        diagnose(); signal.alarm(0)
    except Exception as exc:
        code = str(exc) if type(exc) in (deploy.RepairError, migration.TransitionError) and re.fullmatch(r"[a-z_0-9]{1,80}", str(exc)) else "unexpected_failure"
        kind = type(exc).__name__ if type(exc).__name__ in {"TimeoutError", "URLError", "OSError", "KeyError", "TypeError", "AttributeError"} else "guarded_error"
        deploy.emit("replacement_diagnostic_failed", phase=PHASE, code=code, exception_type=kind)
        raise SystemExit(1)
