"""Restore one exact original after the documented pre-fork failure."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import time

try:
    from scripts import deploy_compass as deploy
    from scripts import migrate_compass_host as migration
    from scripts import resume_compass_validation as retained
except ModuleNotFoundError:
    import deploy_compass as deploy
    import migrate_compass_host as migration
    import resume_compass_validation as retained

FAILED_RUN = "47205860032-1"
FAILED_COMMIT = "9ac97d531fba276a8cb358a0e9e2adcbfe06648f"
FAILED_OWNER = "e9405d58a9653edf"
FAILED_FENCE = "e9405d58a9653edf0f1ecf04d7132455"
PHASE = "initialization"


def remote_recovery_record(request):
    import hashlib
    import json
    import os
    import stat
    if request != {"machine_id": "78410e9cee7928"} or os.environ.get("FLY_MACHINE_ID") != request["machine_id"]:
        raise ValueError("invalid_recovery_target")
    descriptors = []
    def read_file(directory, name, limit, private):
        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
        with os.fdopen(descriptor, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit or (private and (stat.S_IMODE(info.st_mode) != 0o600 or info.st_uid != os.geteuid())):
                raise ValueError("unsafe_recovery_record")
            raw = handle.read(limit + 1)
            after = os.fstat(handle.fileno())
        if len(raw) > limit or (info.st_size, info.st_mtime_ns, info.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError("recovery_record_changed")
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("invalid_recovery_record")
        return value
    try:
        root = os.open("/data/checkpoints", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW); descriptors.append(root)
        directory = root
        for part in ("deployments", "e9405d58a9653edf"):
            directory = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory); descriptors.append(directory)
            info = os.fstat(directory)
            if info.st_uid != os.geteuid() or info.st_mode & 0o022:
                raise ValueError("unsafe_recovery_directory")
        prepared = read_file(directory, "host-transition-prepared.json", 16384, True)
        jobs = os.open("jobs", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root); descriptors.append(jobs)
        try:
            marker = read_file(jobs, "deployment.json", 8192, False)
        except FileNotFoundError:
            marker = None
        if marker is not None and (marker.get("owner") != "e9405d58a9653edf0f1ecf04d7132455" or marker.get("purpose") != "idle-production-update"):
            raise ValueError("recovery_fence_owned_elsewhere")
        return {"prepared": prepared, "fence_present": marker is not None}
    finally:
        for descriptor in reversed(descriptors): os.close(descriptor)


def state_path():
    return Path(os.environ["RUNNER_TEMP"]) / "compass-source-recovery.json"


def save_state(state):
    with tempfile.NamedTemporaryFile(mode="w", dir=state_path().parent, delete=False) as handle:
        json.dump(state, handle); temporary = Path(handle.name)
    temporary.chmod(0o600); os.replace(temporary, state_path())


def cleanup():
    path = state_path()
    if not path.exists(): return
    if path.is_symlink() or path.stat().st_mode & 0o777 != 0o600 or path.stat().st_size > 8192:
        raise deploy.RepairError("unsafe_recovery_state")
    state = json.loads(path.read_bytes())
    if state.get("run") != migration.run_identity() or state.get("machine") != migration.SOURCE_MACHINE:
        raise deploy.RepairError("recovery_state_owner_mismatch")
    lease = deploy.get_lease(migration.SOURCE_MACHINE)
    if lease.get("nonce") and lease["nonce"] != state.get("nonce"):
        raise deploy.RepairError("recovery_lease_owned_elsewhere")
    if lease.get("nonce"):
        deploy.api("DELETE", "/machines/" + migration.SOURCE_MACHINE + "/lease", nonce=state["nonce"])
    path.unlink()


def require_no_destination():
    machines = deploy.api("GET", "/machines")
    for machine in machines:
        if machine.get("id") == migration.SOURCE_MACHINE: continue
        config = machine.get("config") or {}
        if (machine.get("name") == "compass-idle-" + FAILED_OWNER
                or config.get("metadata", {}).get(migration.OWNER_KEY) == FAILED_OWNER
                or (machine.get("state") not in {"destroyed", "destroying"} and config.get("services"))):
            raise deploy.RepairError("recovery_destination_unproven")


def recover():
    global PHASE
    PHASE = "verify_original"
    plan = migration.load_plan()
    source = deploy.api("GET", "/machines/" + migration.SOURCE_MACHINE)
    migration.require_original(source, plan)
    if source.get("state") != "started":
        raise deploy.RepairError("recovery_requires_running_original")
    require_no_destination()
    migration.require_original_volume(deploy.api("GET", "/volumes/" + migration.SOURCE_VOLUME), plan)
    PHASE = "read_exact_private_proof"
    loaded = deploy.ssh(migration.SOURCE_MACHINE, retained.retained.remote_read_validation_receipt,
        {"machine_id": migration.SOURCE_MACHINE, "owner": retained.retained.RECEIPT_OWNER}, timeout=60)
    receipt = loaded["receipt"]
    digest = retained.validate_retained_receipt(receipt, retained.retained.RECEIPT_OWNER, retained.expected_selector())
    if digest != loaded["sha256"]:
        raise deploy.RepairError("recovery_receipt_identity_changed")
    proof = {"production_id": migration.SOURCE_MACHINE, "owner": retained.retained.RECEIPT_OWNER,
        "receipt": receipt, "receipt_sha256": digest}
    migration.require_proof(proof, plan, source)
    observed = deploy.ssh(migration.SOURCE_MACHINE, remote_recovery_record, {"machine_id": migration.SOURCE_MACHINE})
    expected = migration.record({"owner": FAILED_OWNER, "source_run": FAILED_RUN, "source_commit": FAILED_COMMIT,
        "validation_owner": receipt["owner"], "validation_source_run": receipt["source_run"], "validation_source_commit": receipt["source_commit"],
        "receipt_sha256": digest, "source_machine": migration.SOURCE_MACHINE, "source_volume": migration.SOURCE_VOLUME,
        "original_config": source["config"], "candidate_image": receipt["candidate_image"], "input_identity": receipt["input_identity"]}, "prepared")
    if observed.get("prepared") != expected or type(observed.get("fence_present")) is not bool:
        raise deploy.RepairError("recovery_prepared_identity_changed")
    PHASE = "verify_live_health_and_data"
    # Read-only identity checks also verify the exact installed entrypoint,
    # healthy HTTP server, original workbook, idle jobs, request and campaign.
    retained.require_live_identity(migration.SOURCE_MACHINE, receipt)
    PHASE = "acquire_recovery_lease"
    if deploy.get_lease(migration.SOURCE_MACHINE).get("nonce"):
        raise deploy.RepairError("existing_recovery_lease_unverifiable")
    acquired = deploy.api("POST", "/machines/" + migration.SOURCE_MACHINE + "/lease",
        {"ttl": 300, "description": "COMPASS original recovery " + FAILED_OWNER})
    lease = acquired.get("data") or {}; nonce = lease.get("nonce")
    if not isinstance(nonce, str) or not nonce:
        raise deploy.RepairError("recovery_lease_missing")
    save_state({"run": migration.run_identity(), "machine": migration.SOURCE_MACHINE, "nonce": nonce})
    try:
        current = deploy.api("GET", "/machines/" + migration.SOURCE_MACHINE)
        migration.require_original(current, plan, source["config"])
        if current.get("state") != "started" or lease.get("version") != deploy.machine_version(current):
            raise deploy.RepairError("recovery_machine_changed")
        require_no_destination()
        retained.require_live_identity(migration.SOURCE_MACHINE, receipt)
        PHASE = "release_exact_prior_admission_fence"
        released = deploy.ssh(migration.SOURCE_MACHINE, deploy.remote_deployment_fence,
            {"owner": FAILED_FENCE, "action": "release", "contract": deploy.deployment_fence_contract()}, timeout=60)
        if released.get("released") is not True or released.get("admission_contract_verified") is not True:
            raise deploy.RepairError("recovery_fence_release_unproven")
        PHASE = "restore_original_routing"
        response = deploy.api("POST", "/machines/" + migration.SOURCE_MACHINE + "/uncordon", nonce=nonce)
        if not isinstance(response, dict) or response.get("ok") is not True:
            raise deploy.RepairError("recovery_routing_unproven")
        final = deploy.ssh(migration.SOURCE_MACHINE, remote_recovery_record, {"machine_id": migration.SOURCE_MACHINE})
        if final != {"prepared": expected, "fence_present": False}:
            raise deploy.RepairError("recovery_final_fence_unproven")
        deploy.emit("original_recovery_complete", original_config_preserved=True, source_and_workbook_verified=True,
            request_and_campaign_verified=True, admission_open=True, routing_restored=True, no_destination=True)
    finally:
        cleanup()


def self_test():
    import inspect
    import unittest
    from unittest.mock import patch
    class RecoveryTests(unittest.TestCase):
        def test_identity_is_exact_prior_run(self):
            self.assertEqual(hashlib.sha256(FAILED_RUN.encode()).hexdigest()[:16], FAILED_OWNER)
            self.assertEqual(hashlib.sha256(FAILED_RUN.encode()).hexdigest()[:32], FAILED_FENCE)
        def test_remote_guard_is_read_only_and_exact_target(self):
            namespace = {}; source = inspect.getsource(remote_recovery_record); exec(source, namespace)
            self.assertNotIn("O_WRONLY", source); self.assertNotIn("unlink", source)
            with self.assertRaises(ValueError): namespace["remote_recovery_record"]({})
        def test_destination_blocks_recovery(self):
            with patch.object(deploy, "api", return_value=[{"id": "other", "name": "compass-idle-" + FAILED_OWNER}]):
                with self.assertRaises(deploy.RepairError): require_no_destination()
        def test_recovery_never_starts_resizes_or_forks(self):
            source = inspect.getsource(recover)
            self.assertNotIn('"/start"', source); self.assertNotIn('"/stop"', source)
            self.assertNotIn('"POST", "/volumes"', source)
            self.assertNotIn("validate_candidate_only", source)
    return 0 if unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(RecoveryTests)).wasSuccessful() else 1


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--self-test"]: raise SystemExit(self_test())
        def interrupted(signum, frame): raise deploy.RepairError("recovery_budget_exhausted")
        signal.signal(signal.SIGALRM, interrupted); signal.alarm(300)
        if sys.argv[1:] == ["--run"]: recover()
        elif sys.argv[1:] == ["--cleanup"]: cleanup()
        else: raise deploy.RepairError("invalid_recovery_mode")
        signal.alarm(0)
    except Exception as exc:
        code = str(exc) if type(exc) in (deploy.RepairError, migration.TransitionError) and re.fullmatch(r"[a-z_0-9]{1,80}", str(exc)) else "unexpected_failure"
        kind = type(exc).__name__ if type(exc).__name__ in {"TimeoutError", "URLError", "OSError", "KeyError", "TypeError", "AttributeError"} else "guarded_error"
        deploy.emit("original_recovery_failed", phase=PHASE, code=code, exception_type=kind)
        raise SystemExit(1)
