"""Promote the exact independently verified replacement, without another fork.

The retained scientific receipt and prior admission barrier remain untouched
until the reviewed candidate is verified. Current execution ownership is
separate from both historical validation and barrier ownership.
"""
from __future__ import annotations
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
import time
import urllib.error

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
DIAGNOSTIC_RUN = "47208626896"
OWNER_KEY = "compass-replacement-promotion-owner"
PHASE = "initialization"
require = migration.require


def state_path():
    return Path(os.environ["RUNNER_TEMP"]) / "compass-replacement-promotion.json"


def save_state(state):
    with tempfile.NamedTemporaryFile(mode="w", dir=state_path().parent, delete=False) as handle:
        json.dump(state, handle, allow_nan=False)
        handle.flush(); os.fsync(handle.fileno()); temporary = Path(handle.name)
    temporary.chmod(0o600); os.replace(temporary, state_path())


def load_state():
    path = state_path()
    if not path.exists(): return None
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= 1048576
        and path.stat().st_mode & 0o777 == 0o600, "unsafe_promotion_state")
    state = json.loads(path.read_bytes())
    require(state.get("source_run") == migration.run_identity()
        and state.get("owner") == hashlib.sha256(migration.run_identity().encode()).hexdigest()[:16]
        and state.get("machine") == migration.SOURCE_MACHINE and state.get("volume") == NEW_VOLUME,
        "promotion_state_owner_mismatch")
    return state


def require_volume(volume):
    expected = {"id": NEW_VOLUME, "name": "compass_data", "region": "sjc", "zone": "c9e3",
        "state": "created", "size_gb": 5, "encrypted": True,
        "attached_machine_id": migration.SOURCE_MACHINE, "auto_backup_enabled": True,
        "snapshot_retention": 60}
    require(isinstance(volume, dict) and all(type(volume.get(key)) is type(value) and volume[key] == value
        for key, value in expected.items()), "replacement_volume_changed")


def require_machine(machine, expected_config=None):
    require(machine.get("id") == migration.SOURCE_MACHINE and machine.get("region") == "sjc"
        and machine.get("state") in {"started", "stopped", "starting", "stopping", "created", "creating", "updating", "replacing"},
        "replacement_machine_changed")
    config = machine.get("config") or {}; mounts = config.get("mounts")
    require(isinstance(mounts, list) and len(mounts) == 1 and isinstance(mounts[0], dict)
        and mounts[0].get("path") == "/data" and mounts[0].get("volume") == NEW_VOLUME,
        "replacement_mount_changed")
    if expected_config is not None:
        require(deploy.canonical_lifecycle_config(config) == deploy.canonical_lifecycle_config(expected_config),
            "replacement_configuration_changed")
    deploy.machine_version(machine)
    return config


def require_mapping(machine, receipt):
    config = require_machine(machine)
    require(machine.get("state") == "started" and config.get("image") == migration.SOURCE_IMAGE
        and retained.retained.resolved_image(machine) == receipt["baseline_image"], "replacement_image_changed")
    reconstructed = copy.deepcopy(config)
    reconstructed["mounts"][0]["volume"] = migration.SOURCE_VOLUME
    require(receipt["original_volume_id"] == migration.SOURCE_VOLUME
        and migration.digest(reconstructed) == receipt["original_config_sha256"], "replacement_mapping_changed")
    return reconstructed


def require_scientific_population(receipt):
    runs = receipt.get("smoke_runs")
    require(isinstance(runs, list) and len(runs) == 2
        and all(run["analysis_source_records"] == 775 and run["analysis_eligible_records"] == 772
            and run["analysis_excluded_records"] == 3 and run["full_classifier_path"] is True
            and run["actual_acquisition_route"] == "classifier" for run in runs),
        "scientific_population_changed")


def guard(state, expected_config):
    machine = deploy.api("GET", "/machines/" + state["machine"])
    require_machine(machine, expected_config)
    require_volume(deploy.api("GET", "/volumes/" + NEW_VOLUME))
    return machine


def prior_record(receipt, old_config, receipt_sha256):
    return migration.record({"owner": recovery.FAILED_OWNER, "source_run": recovery.FAILED_RUN,
        "source_commit": recovery.FAILED_COMMIT, "validation_owner": receipt["owner"],
        "validation_source_run": receipt["source_run"], "validation_source_commit": receipt["source_commit"],
        "receipt_sha256": receipt_sha256, "source_machine": migration.SOURCE_MACHINE,
        "source_volume": migration.SOURCE_VOLUME, "original_config": old_config,
        "candidate_image": receipt["candidate_image"], "input_identity": receipt["input_identity"]}, "prepared")


def require_prior_fence(state):
    observed = deploy.ssh(state["machine"], recovery.remote_recovery_record, {"machine_id": state["machine"]}, timeout=60)
    require(observed == {"prepared": state["prior_prepared"], "fence_present": True}, "prior_promotion_barrier_changed")
    # Acquire is idempotent for this exact pre-existing marker. Its two
    # admission locks verify the reviewed contract without replacing owner.
    result = deploy.ssh(state["machine"], deploy.remote_deployment_fence,
        {"owner": recovery.FAILED_FENCE, "action": "acquire", "contract": state["fence_contract"]}, timeout=60)
    require(result.get("fenced") is True and result.get("admission_contract_verified") is True,
        "prior_promotion_barrier_unproven")


def release_prior_fence(state):
    result = deploy.ssh(state["machine"], deploy.remote_deployment_fence,
        {"owner": recovery.FAILED_FENCE, "action": "release", "contract": state["fence_contract"]}, timeout=60)
    require(result.get("released") is True and result.get("admission_contract_verified") is True,
        "prior_promotion_release_unproven")


def ensure_lease(state, config):
    machine = guard(state, config)
    current = deploy.get_lease(state["machine"]); nonce = state.get("nonce")
    require(not current.get("nonce") or current.get("nonce") == nonce, "promotion_lease_owned_elsewhere")
    if current.get("nonce") and current.get("version") == deploy.machine_version(machine) and current.get("expires_at", 0) > time.time() + 360:
        return machine
    if current.get("nonce"):
        deploy.api("DELETE", "/machines/" + state["machine"] + "/lease", nonce=nonce)
        state.pop("nonce", None); save_state(state)
    acquired = deploy.api("POST", "/machines/" + state["machine"] + "/lease",
        {"ttl": 600, "description": "COMPASS replacement promotion " + state["owner"]})
    lease = acquired.get("data") or {}; nonce = lease.get("nonce")
    require(isinstance(nonce, str) and nonce, "promotion_lease_missing")
    state["nonce"] = nonce; save_state(state)
    require(lease.get("version") == deploy.machine_version(machine) and lease.get("expires_at", 0) > time.time() + 360,
        "promotion_lease_version_changed")
    refreshed = guard(state, config)
    require(deploy.machine_version(refreshed) == deploy.machine_version(machine), "promotion_version_changed")
    return refreshed


def release_lease(state):
    lease = deploy.get_lease(state["machine"])
    require(not lease.get("nonce") or lease.get("nonce") == state.get("nonce"), "promotion_lease_owned_elsewhere")
    if lease.get("nonce"):
        deploy.api("DELETE", "/machines/" + state["machine"] + "/lease", nonce=state["nonce"])
    state.pop("nonce", None); save_state(state)


def remote_promotion_record(request):
    import hashlib
    import json
    import os
    import re
    import secrets
    import stat
    if (not isinstance(request, dict) or set(request) != {"phase", "record"}
            or request["phase"] not in {"prepared", "verified"} or os.environ.get("FLY_MACHINE_ID") != "78410e9cee7928"):
        raise ValueError("invalid_promotion_record")
    value = request["record"]
    fields = {"schema_version", "owner", "source_run", "source_commit", "diagnostic_run", "machine",
        "original_volume", "replacement_volume", "original_config_sha256", "target_config_sha256",
        "validation_owner", "validation_source_run", "validation_source_commit", "validation_receipt_sha256",
        "candidate_image", "input_identity", "admission_fence_owner"}
    if not isinstance(value, dict) or set(value) != fields or type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ValueError("invalid_promotion_record")
    if (value["machine"] != "78410e9cee7928" or value["original_volume"] != "vol_491x968wyd7y8k5r"
            or value["replacement_volume"] != "vol_rnz0j1xm8gxgnk0r" or value["diagnostic_run"] != "47208626896"
            or value["validation_owner"] != "27db59ef8cdc5f09" or value["validation_source_run"] != "47199111100-1"
            or value["validation_source_commit"] != "dfe6987d62779d6783867caea3f492b46b9741c2"
            or value["admission_fence_owner"] != "e9405d58a9653edf0f1ecf04d7132455"
            or value["candidate_image"] != "registry.fly.io/mof-compass@sha256:4b84fcc8a49fa962b3c9512a2c536b564aa356bcd82f0e83f8bf80bd27110227"):
        raise ValueError("invalid_promotion_record")
    for key in ("original_config_sha256", "target_config_sha256", "validation_receipt_sha256"):
        if not isinstance(value[key], str) or not re.fullmatch(r"[a-f0-9]{64}", value[key]): raise ValueError("invalid_promotion_record")
    if (not isinstance(value["source_commit"], str) or not re.fullmatch(r"[a-f0-9]{40}", value["source_commit"])
            or not isinstance(value["source_run"], str) or not re.fullmatch(r"[0-9]{1,20}-[0-9]{1,4}", value["source_run"])
            or hashlib.sha256(value["source_run"].encode()).hexdigest()[:16] != value["owner"]):
        raise ValueError("invalid_promotion_record")
    identity = value["input_identity"]
    if (not isinstance(identity, dict) or set(identity) != {"rows", "sha256"} or type(identity["rows"]) is not int
            or identity["rows"] != 775 or not isinstance(identity["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", identity["sha256"])):
        raise ValueError("invalid_promotion_record")
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    descriptors, temporary = [], None
    try:
        directory = os.open("/data", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW); descriptors.append(directory)
        for part in ("checkpoints", "deployments", value["owner"]):
            if part != "checkpoints":
                try: os.mkdir(part, mode=0o700, dir_fd=directory)
                except FileExistsError: pass
            directory = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory); descriptors.append(directory)
            info = os.fstat(directory)
            if part != "checkpoints" and (info.st_uid != os.geteuid() or info.st_mode & 0o022): raise ValueError("unsafe_promotion_directory")
        name = "replacement-promotion-" + request["phase"] + ".json"
        temporary = ".promotion-" + secrets.token_hex(12)
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        with os.fdopen(descriptor, "wb") as handle:
            os.fchmod(handle.fileno(), 0o600); handle.write(raw); handle.flush(); os.fsync(handle.fileno())
        try: os.link(temporary, name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
        except FileExistsError: pass
        os.unlink(temporary, dir_fd=directory); temporary = None; os.fsync(directory)
        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
        with os.fdopen(descriptor, "rb") as handle:
            info = os.fstat(handle.fileno())
            if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600 or info.st_nlink != 1
                    or info.st_uid != os.geteuid() or info.st_size > 16384 or handle.read(16385) != raw):
                raise ValueError("promotion_record_changed")
        return {"saved": True, "sha256": hashlib.sha256(raw).hexdigest()}
    finally:
        if temporary is not None:
            try: os.unlink(temporary, dir_fd=descriptors[-1])
            except FileNotFoundError: pass
        for descriptor in reversed(descriptors): os.close(descriptor)


def persist_record(state, phase):
    receipt = state["receipt"]
    value = {"schema_version": 1, "owner": state["owner"], "source_run": state["source_run"],
        "source_commit": state["source_commit"], "diagnostic_run": DIAGNOSTIC_RUN, "machine": state["machine"],
        "original_volume": migration.SOURCE_VOLUME, "replacement_volume": NEW_VOLUME,
        "original_config_sha256": migration.digest(state["original_config"]),
        "target_config_sha256": migration.digest(state["target_config"]),
        "validation_owner": receipt["owner"], "validation_source_run": receipt["source_run"],
        "validation_source_commit": receipt["source_commit"], "validation_receipt_sha256": state["receipt_sha256"],
        "candidate_image": receipt["candidate_image"], "input_identity": receipt["input_identity"],
        "admission_fence_owner": recovery.FAILED_FENCE}
    result = deploy.ssh(state["machine"], remote_promotion_record, {"phase": phase, "record": value}, timeout=60)
    require(result == {"saved": True, "sha256": migration.digest(value)}, "promotion_record_unproven")


def observe_state(state, config, wanted, seconds=150):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        machine = guard(state, config)
        if machine.get("state") == wanted: return machine
        time.sleep(2)
    raise migration.TransitionError("promotion_state_timeout")


def single_state_action(state, config, action):
    require(action in {"stop", "start"}, "invalid_promotion_action")
    ensure_lease(state, config)
    try:
        deploy.api("POST", "/machines/" + state["machine"] + "/" + action,
            {"signal": "SIGTERM", "timeout": "30s"} if action == "stop" else None, nonce=state["nonce"])
    except (TimeoutError, urllib.error.URLError, OSError):
        # The server might have accepted this action. Observe, never resend.
        deploy.emit("promotion_transport_outcome_uncertain", action=action, observation_only=True)
    return observe_state(state, config, "stopped" if action == "stop" else "started")


def update_and_start(state, before, after, phase):
    require(phase in {"replacement_promotion", "replacement_rollback"}, "invalid_replacement_lifecycle")
    def save_nonce(value):
        if value is None: state.pop("nonce", None)
        else: state["nonce"] = value
        save_state(state)
    try:
        return deploy.update_stopped_machine_and_start(state["machine"], before, after,
            phase="destination_runtime", nonce=state.get("nonce"), save_nonce=save_nonce)
    except (TimeoutError, urllib.error.URLError, OSError):
        deploy.emit("promotion_transport_outcome_uncertain", action="update_and_start", observation_only=True)
        # Do not resend update/start. A completed asynchronous start is usable
        # only after the exact reviewed target and volume are observable.
        return observe_state(state, after, "started")


def verify_candidate(state):
    receipt = state["receipt"]
    manifest = {"files": receipt["source_files"], "repair_id": receipt["repair_id"]}
    deploy.wait_health(state["machine"], manifest, seconds=180)
    guard(state, state["target_config"])
    probe = deploy.ssh(state["machine"], deploy.remote_probe, {"check_jobs": True, "health": True})
    deploy.require_idle_production(probe); require(probe.get("health") is True, "replacement_health_unproven")
    deploy.require_input_identity(deploy.ssh(state["machine"], deploy.remote_input_identity, {}, timeout=60),
        expected_rows=775, expected=receipt["input_identity"])
    retained.require_scientific_context(state["machine"], receipt)
    historical = deploy.ssh(state["machine"], retained.retained.remote_read_validation_receipt,
        {"machine_id": state["machine"], "owner": receipt["owner"]}, timeout=60)
    require(historical == {"receipt": receipt, "sha256": state["receipt_sha256"]}, "historical_validation_receipt_changed")
    runtime = deploy.ssh(state["machine"], migration.remote_production_runtime,
        {"machine_id": state["machine"], "repair_id": receipt["repair_id"], "source_files": receipt["source_files"]}, timeout=60)
    deploy.require_runtime_capabilities(runtime)
    current, sessions = runtime.get("current", {}), runtime.get("session_state", {})
    require(isinstance(current, dict) and isinstance(sessions, dict)
        and current.get("idle_timeout_seconds") == 600 and type(current.get("server_pid")) is int
        and type(current.get("supervisor_pid")) is int and current["server_pid"] > 0 and current["supervisor_pid"] > 0
        and isinstance(current.get("run_id"), str) and re.fullmatch(r"[a-f0-9]{32}", current["run_id"])
        and sessions.get("ready") is True and sessions.get("connected") is False
        and sessions.get("run_id") == current["run_id"] and sessions.get("pid") == current["server_pid"],
        "replacement_runtime_unproven")


def promote():
    global PHASE
    require(not state_path().exists(), "promotion_state_exists")
    plan = migration.load_plan(); repair_plan = deploy.load_manifest(migration.ROOT / "scripts/compass-repair.json")
    require(plan["enabled"] is True and repair_plan["enabled"] is True
        and repair_plan.get("production_profile") == deploy.IDLE_PRODUCTION_PROFILE, "reviewed_promotion_required")
    PHASE = "verify_exact_replacement_and_retained_proof"
    machine = deploy.api("GET", "/machines/" + migration.SOURCE_MACHINE)
    original = require_machine(machine)
    require_volume(deploy.api("GET", "/volumes/" + NEW_VOLUME))
    require(machine.get("state") == "started" and original.get("image") == migration.SOURCE_IMAGE,
        "promotion_requires_original_runtime")
    proof = retained.load_retained_proof(plan, repair_plan, machine)
    receipt = proof["receipt"]
    require_scientific_population(receipt)
    old_config = require_mapping(machine, receipt)
    owner = hashlib.sha256(migration.run_identity().encode()).hexdigest()[:16]
    commit = os.environ.get("GITHUB_SHA", "")
    require(re.fullmatch(r"[a-f0-9]{40}", commit) is not None, "invalid_promotion_commit")
    target = deploy.production_config(repair_plan, original, receipt["candidate_image"])
    require(OWNER_KEY not in target.setdefault("metadata", {}), "promotion_metadata_collision")
    target["metadata"][OWNER_KEY] = owner
    state = {"schema_version": 1, "source_run": migration.run_identity(), "source_commit": commit, "owner": owner,
        "machine": migration.SOURCE_MACHINE, "volume": NEW_VOLUME, "original_config": copy.deepcopy(original),
        "target_config": target, "receipt": receipt, "receipt_sha256": proof["receipt_sha256"],
        "prior_prepared": prior_record(receipt, old_config, proof["receipt_sha256"]),
        "fence_contract": deploy.deployment_fence_contract(), "cordon_attempted": False,
        "update_attempted": False, "rollback_closed": False, "public_cutover_attempted": False, "completed": False}
    require_prior_fence(state)
    recovery.require_no_destination()
    save_state(state)
    PHASE = "lease_cordon_and_recheck_barrier"
    ensure_lease(state, state["original_config"])
    state["cordon_attempted"] = True; save_state(state)
    require(deploy.api("POST", "/machines/" + state["machine"] + "/cordon", nonce=state["nonce"]).get("ok") is True,
        "promotion_cordon_unproven")
    require_prior_fence(state)
    retained.require_live_identity(state["machine"], receipt)
    retained.validate_retained_receipt(receipt, receipt["owner"], retained.expected_selector())
    guard(state, state["original_config"])
    persist_record(state, "prepared")
    PHASE = "promote_reviewed_candidate"
    single_state_action(state, state["original_config"], "stop")
    ensure_lease(state, state["original_config"])
    state["update_attempted"] = True; save_state(state)
    update_and_start(state, state["original_config"], target, "replacement_promotion")
    PHASE = "verify_same_machine_candidate"
    verify_candidate(state)
    require_prior_fence(state)
    persist_record(state, "verified")
    deploy.emit("replacement_candidate_verified", historical_science_receipt_preserved=True,
        source_and_workbook_verified=True, request_and_campaign_verified=True,
        same_machine_and_verified_volume=True, production_runtime_verified=True, idle_seconds=600, memory_mb=4096)
    PHASE = "handoff_stopped_candidate"
    ensure_lease(state, target)
    # Admission release is the conservative rollback boundary, even before
    # routing returns. No later cleanup writes an old application config.
    state["rollback_closed"] = True; save_state(state)
    release_prior_fence(state)
    single_state_action(state, target, "stop")
    ensure_lease(state, target)
    require(guard(state, target).get("state") == "stopped", "promotion_final_state_changed")
    state["public_cutover_attempted"] = True; save_state(state)
    require(deploy.api("POST", "/machines/" + state["machine"] + "/uncordon", nonce=state["nonce"]).get("ok") is True,
        "promotion_public_handoff_unproven")
    state["completed"] = True; save_state(state)
    release_lease(state)
    deploy.emit("replacement_promotion_complete", candidate_verified=True, memory_mb=4096, cpu_kind="performance",
        cpus=1, idle_seconds=600, stopped_before_public_handoff=True, automatic_wake=True,
        historical_validation_preserved=True, replacement_origin_not_assumed=True)


def wait_original_health(state):
    deadline = time.monotonic() + 150
    manifest = {"files": state["receipt"]["source_files"]}
    while time.monotonic() < deadline:
        machine = guard(state, state["original_config"])
        if machine.get("state") == "started":
            try:
                probe = deploy.ssh(state["machine"], deploy.remote_probe,
                    {"paths": [row["path"] for row in manifest["files"]], "health": True, "check_jobs": True}, timeout=25)
            except deploy.RepairError:
                time.sleep(2); continue
            require(deploy.source_state(probe, manifest) == "before", "rollback_original_source_changed")
            if probe.get("health") is True:
                deploy.require_idle_production(probe)
                retained.require_live_identity(state["machine"], state["receipt"])
                return
        time.sleep(2)
    raise migration.TransitionError("rollback_original_health_unproven")


def cleanup():
    global PHASE
    state = load_state()
    if state is None: return
    PHASE = "promotion_cleanup"
    if state.get("rollback_closed") or state.get("completed") or state.get("public_cutover_attempted"):
        guard(state, state["target_config"])
        release_lease(state)
        deploy.emit("promotion_cleanup_preserved_candidate", rollback_prohibited=True,
            completed=state.get("completed") is True)
        return
    machine = deploy.api("GET", "/machines/" + state["machine"])
    config = require_machine(machine)
    require(deploy.canonical_lifecycle_config(config) in [deploy.canonical_lifecycle_config(value)
        for value in (state["original_config"], state["target_config"])], "promotion_cleanup_config_unknown")
    require_volume(deploy.api("GET", "/volumes/" + NEW_VOLUME))
    if machine.get("state") in {"creating", "starting", "updating", "replacing", "stopping"}:
        machine = observe_state(state, config, "stopped" if machine["state"] == "stopping" else "started")
    if machine.get("state") == "started":
        require_prior_fence(state)
        probe = deploy.ssh(state["machine"], deploy.remote_probe, {"check_jobs": True})
        deploy.require_idle_production(probe)
    ensure_lease(state, config)
    require(deploy.api("POST", "/machines/" + state["machine"] + "/cordon", nonce=state["nonce"]).get("ok") is True,
        "promotion_recovery_cordon_unproven")
    if deploy.canonical_lifecycle_config(config) != deploy.canonical_lifecycle_config(state["original_config"]):
        # Original fence was proven before the candidate boot and never
        # released on this path. A running candidate must prove it again.
        if machine.get("state") != "stopped": single_state_action(state, config, "stop")
        PHASE = "rollback_exact_original_config"
        update_and_start(state, config, state["original_config"], "replacement_rollback")
    elif machine.get("state") == "stopped":
        PHASE = "observe_original_restart"
        single_state_action(state, state["original_config"], "start")
    PHASE = "verify_exact_original_recovery"
    wait_original_health(state)
    require_prior_fence(state)
    ensure_lease(state, state["original_config"])
    release_prior_fence(state)
    require(deploy.api("POST", "/machines/" + state["machine"] + "/uncordon", nonce=state["nonce"]).get("ok") is True,
        "promotion_original_routing_unproven")
    release_lease(state)
    state_path().unlink()
    deploy.emit("promotion_original_recovered", exact_original_config=True, replacement_volume_preserved=True,
        original_science_verified=True, admission_open=True, routing_restored=True)


def main():
    def interrupted(signum, frame): raise migration.TransitionError("promotion_budget_exhausted")
    signal.signal(signal.SIGALRM, interrupted)
    try:
        if sys.argv[1:] == ["--run"]:
            signal.alarm(18 * 60); promote()
        elif sys.argv[1:] == ["--cleanup"]:
            signal.alarm(9 * 60); cleanup()
        else: raise migration.TransitionError("invalid_promotion_mode")
        signal.alarm(0)
    except Exception as exc:
        code = str(exc) if type(exc) in (deploy.RepairError, migration.TransitionError) and re.fullmatch(r"[a-z_0-9]{1,80}", str(exc)) else "unexpected_failure"
        kind = type(exc).__name__ if type(exc).__name__ in {"TimeoutError", "URLError", "OSError", "KeyError", "TypeError", "AttributeError"} else "guarded_error"
        deploy.emit("replacement_promotion_failed", phase=PHASE, code=code, exception_type=kind)
        return 1
    return 0


if __name__ == "__main__": raise SystemExit(main())
