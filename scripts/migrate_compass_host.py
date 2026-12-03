"""Move the reviewed COMPASS profile to capacity on another host.

Disabled until a reviewed host-capacity diagnosis enables the exact manifest.
Fresh scientific and idle validation precedes every transition. The original
Machine and volume are retained. No rollback is allowed after public routing
is attempted because subsequent destination writes belong to the live state.
Only fixed status/error categories are printed; proofs and configuration stay
private on the runner and on the encrypted application volume.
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

try:
    from scripts import deploy_compass as deploy
except ModuleNotFoundError:
    import deploy_compass as deploy

ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = ROOT / "scripts/compass-host-transition.json"
STATE_NAME = "compass-host-transition-state.json"
OWNER_KEY = "compass-host-transition-owner"
STAGE = "initialization"
SOURCE_MACHINE = "78410e9cee7928"
SOURCE_VOLUME = "vol_491x968wyd7y8k5r"
SOURCE_IMAGE = "registry.fly.io/mof-compass@sha256:f5d0bfb205ec4e1ad52973b5656c626e4bfe3ddbb1b7c5a4106de941f6869fc7"


class TransitionError(Exception):
    pass


def require(condition, code):
    if not condition:
        raise TransitionError(code)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def run_identity():
    value = os.environ.get("GITHUB_RUN_ID", "") + "-" + os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    require(re.fullmatch(r"[0-9]{1,20}-[0-9]{1,4}", value) is not None, "invalid_run_identity")
    return value


def load_plan(path=PLAN_PATH):
    plan = json.loads(path.read_bytes())
    fields = {"schema_version", "enabled", "app", "region", "source_machine_id", "source_volume_id",
        "source_image", "production_profile", "capacity_evidence"}
    require(isinstance(plan, dict) and fields <= set(plan) and set(plan) <= fields | {"resume_validation"}, "invalid_transition_plan")
    require(type(plan["schema_version"]) is int and plan["schema_version"] == 1
        and type(plan["enabled"]) is bool, "invalid_transition_plan")
    require(plan["app"] == "mof-compass" and deploy.APP == plan["app"] and plan["region"] == "sjc"
        and plan["source_machine_id"] == SOURCE_MACHINE and plan["source_volume_id"] == SOURCE_VOLUME
        and plan["source_image"] == SOURCE_IMAGE
        and plan["production_profile"] == deploy.IDLE_PRODUCTION_PROFILE, "unreviewed_transition_target")
    evidence = plan["capacity_evidence"]
    if evidence is not None:
        require(isinstance(evidence, dict) and set(evidence) == {"workflow_run_id", "commit_sha", "category"}
            and type(evidence["workflow_run_id"]) is int and evidence["workflow_run_id"] > 0
            and isinstance(evidence["commit_sha"], str) and re.fullmatch(r"[a-f0-9]{40}", evidence["commit_sha"])
            and evidence["category"] in {"capacity_cpu", "capacity_memory"}, "invalid_capacity_evidence")
    if plan["enabled"]:
        require(evidence is not None, "capacity_evidence_required")
    if "resume_validation" in plan:
        try:
            from scripts.resume_compass_validation import validate_selector
        except ModuleNotFoundError:
            from resume_compass_validation import validate_selector
        validate_selector(plan["resume_validation"])
    return plan


def state_path():
    return Path(os.environ["RUNNER_TEMP"]) / STATE_NAME


def save_state(state):
    path = state_path()
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(state, handle, allow_nan=False)
        handle.flush(); os.fsync(handle.fileno())
        temporary = Path(handle.name)
    temporary.chmod(0o600)
    os.replace(temporary, path)


def load_state():
    path = state_path()
    if not path.exists():
        return None
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= 1048576
        and path.stat().st_mode & 0o777 == 0o600, "unsafe_transition_state")
    state = json.loads(path.read_bytes())
    require(state.get("source_run") == run_identity() and state.get("owner") == hashlib.sha256(run_identity().encode()).hexdigest()[:16]
        and state.get("source_machine") == SOURCE_MACHINE and state.get("source_volume") == SOURCE_VOLUME,
        "transition_state_owner_mismatch")
    return state


def remote_volume_fingerprint(request):
    """Compare copied bytes and metadata without exporting names or contents."""
    import hashlib
    import json
    import os
    from pathlib import Path
    import stat

    if request != {"action": "fingerprint"}:
        raise ValueError("invalid_volume_fingerprint_request")
    root = Path("/data")
    if root.is_symlink() or not root.is_dir() or not os.path.ismount(root):
        raise ValueError("unsafe_volume_fingerprint_root")
    root_device = root.stat().st_dev

    def scan():
        identity = hashlib.sha256()
        files = size = entries = 0
        def visit(path, relative):
            nonlocal files, size, entries
            info = path.lstat()
            entries += 1
            if entries > 200000 or info.st_dev != root_device:
                raise ValueError("volume_fingerprint_limit")
            common = [relative, stat.S_IMODE(info.st_mode), info.st_uid, info.st_gid]
            if stat.S_ISDIR(info.st_mode):
                record = common + ["directory"]
            elif stat.S_ISREG(info.st_mode):
                if info.st_size > 5 * 1024 ** 3 or size + info.st_size > 8 * 1024 ** 3:
                    raise ValueError("volume_fingerprint_limit")
                value = hashlib.sha256()
                descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
                with os.fdopen(descriptor, "rb") as handle:
                    opened = os.fstat(handle.fileno())
                    if (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns) != (
                            info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns):
                        raise ValueError("volume_changed_during_fingerprint")
                    for block in iter(lambda: handle.read(1048576), b""):
                        value.update(block)
                    after = os.fstat(handle.fileno())
                if (after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (info.st_size, info.st_mtime_ns, info.st_ctime_ns):
                    raise ValueError("volume_changed_during_fingerprint")
                files += 1; size += info.st_size
                record = common + ["file", info.st_size, value.hexdigest()]
            elif stat.S_ISLNK(info.st_mode):
                record = common + ["symlink", os.readlink(path)]
            else:
                raise ValueError("unsupported_volume_entry")
            identity.update(json.dumps(record, separators=(",", ":"), ensure_ascii=True).encode() + b"\n")
            if stat.S_ISDIR(info.st_mode):
                for name in sorted(os.listdir(path)):
                    visit(path / name, name if not relative else relative + "/" + name)
        visit(root, "")
        return {"sha256": identity.hexdigest(), "files": files, "bytes": size, "entries": entries}
    os.sync()
    before, after = scan(), scan()
    if before != after:
        raise ValueError("volume_changed_during_fingerprint")
    return before


def remote_transition_record(request):
    """Retain an exact private transition record without replacing a prior one."""
    import hashlib
    import json
    import os
    import re
    import secrets
    import stat

    if not isinstance(request, dict) or set(request) != {"owner", "phase", "record"}:
        raise ValueError("invalid_transition_record")
    owner, phase, record = request["owner"], request["phase"], request["record"]
    if not isinstance(owner, str) or not re.fullmatch(r"[a-f0-9]{16}", owner) or phase not in {"prepared", "verified"}:
        raise ValueError("invalid_transition_record")
    common = {"schema_version", "owner", "source_run", "source_commit", "validation_owner", "validation_source_run", "validation_source_commit", "validation_receipt_sha256", "source_machine",
        "source_volume", "source_config_sha256", "candidate_image", "input_identity"}
    extra = {"destination_machine", "destination_volume", "copied_volume_identity", "destination_config_sha256"}
    if not isinstance(record, dict) or set(record) != common | (extra if phase == "verified" else set()):
        raise ValueError("invalid_transition_record")
    if type(record["schema_version"]) is not int or record["schema_version"] != 1 or record["owner"] != owner:
        raise ValueError("invalid_transition_record")
    for key in ("source_commit", "validation_source_commit"):
        if not isinstance(record[key], str) or not re.fullmatch(r"[a-f0-9]{40}", record[key]):
            raise ValueError("invalid_transition_record")
    if not isinstance(record["source_run"], str) or not re.fullmatch(r"[0-9]{1,20}-[0-9]{1,4}", record["source_run"]) or hashlib.sha256(record["source_run"].encode()).hexdigest()[:16] != owner:
        raise ValueError("invalid_transition_record")
    if (not isinstance(record["validation_source_run"], str) or not re.fullmatch(r"[0-9]{1,20}-[0-9]{1,4}", record["validation_source_run"])
            or not isinstance(record["validation_owner"], str) or not re.fullmatch(r"[a-f0-9]{16}", record["validation_owner"])
            or hashlib.sha256(record["validation_source_run"].encode()).hexdigest()[:16] != record["validation_owner"]):
        raise ValueError("invalid_transition_record")
    for key in ("validation_receipt_sha256", "source_config_sha256") + (("destination_config_sha256",) if phase == "verified" else ()):
        if not isinstance(record[key], str) or not re.fullmatch(r"[a-f0-9]{64}", record[key]):
            raise ValueError("invalid_transition_record")
    for key in ("source_machine",) + (("destination_machine",) if phase == "verified" else ()):
        if not isinstance(record[key], str) or not re.fullmatch(r"[a-f0-9]{6,32}", record[key]):
            raise ValueError("invalid_transition_record")
    for key in ("source_volume",) + (("destination_volume",) if phase == "verified" else ()):
        if not isinstance(record[key], str) or not re.fullmatch(r"vol_[a-z0-9]{8,40}", record[key]):
            raise ValueError("invalid_transition_record")
    if not isinstance(record["candidate_image"], str) or not re.fullmatch(r"registry\.fly\.io/mof-compass@sha256:[a-f0-9]{64}", record["candidate_image"]):
        raise ValueError("invalid_transition_record")
    value = record["input_identity"]
    if not isinstance(value, dict) or set(value) != {"sha256", "rows"} or type(value["rows"]) is not int or value["rows"] != 775 or not isinstance(value["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", value["sha256"]):
        raise ValueError("invalid_transition_record")
    if phase == "verified":
        value = record["copied_volume_identity"]
        if (not isinstance(value, dict) or set(value) != {"sha256", "files", "bytes", "entries"}
                or not isinstance(value["sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", value["sha256"])
                or any(type(value[key]) is not int or value[key] < 0 for key in ("files", "bytes", "entries"))
                or record["source_machine"] == record["destination_machine"] or record["source_volume"] == record["destination_volume"]):
            raise ValueError("invalid_transition_record")
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if len(payload) > 16384:
        raise ValueError("invalid_transition_record")
    descriptors, temporary = [], None
    try:
        directory = os.open("/data", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW); descriptors.append(directory)
        for part in ("checkpoints", "deployments", owner):
            if part != "checkpoints":
                try: os.mkdir(part, mode=0o700, dir_fd=directory)
                except FileExistsError: pass
            directory = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory); descriptors.append(directory)
            info = os.fstat(directory)
            if not stat.S_ISDIR(info.st_mode) or (part != "checkpoints" and (info.st_uid != os.geteuid() or info.st_mode & 0o022)):
                raise ValueError("unsafe_transition_record_directory")
        name = "host-transition-" + phase + ".json"
        temporary = ".transition-" + secrets.token_hex(12) + ".tmp"
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        with os.fdopen(descriptor, "wb") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(payload); handle.flush(); os.fsync(handle.fileno())
        try:
            os.link(temporary, name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
        except FileExistsError:
            pass
        os.unlink(temporary, dir_fd=directory); temporary = None; os.fsync(directory)
        descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
        with os.fdopen(descriptor, "rb") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600 or info.st_nlink != 1 or info.st_uid != os.geteuid() or info.st_size > 16384 or handle.read(16385) != payload:
                raise ValueError("transition_record_identity_mismatch")
        return {"saved": True, "sha256": hashlib.sha256(payload).hexdigest()}
    finally:
        if temporary is not None and descriptors:
            try: os.unlink(temporary, dir_fd=descriptors[-1])
            except FileNotFoundError: pass
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def remote_production_runtime(request):
    """Inspect the exact destination's production supervisor without writes."""
    import hashlib
    import json
    import os
    from pathlib import Path
    import re
    import sys
    import time

    if (not isinstance(request, dict) or set(request) != {"machine_id", "repair_id", "source_files"}
            or not isinstance(request["machine_id"], str) or not re.fullmatch(r"[a-f0-9]{6,32}", request["machine_id"])
            or os.environ.get("FLY_MACHINE_ID") != request["machine_id"]
            or os.environ.get("COMPASS_REPAIR_SMOKE") or os.environ.get("COMPASS_DEPLOYMENT_OWNER")
            or os.environ.get("COMPASS_JOB_DIR", "/data/checkpoints/jobs") != "/data/checkpoints/jobs"
            or os.environ.get("COMPASS_IDLE_TIMEOUT_SECONDS") != "600"):
        raise ValueError("invalid_production_runtime_target")
    marker = Path("/repair/public-repair-id")
    if marker.is_symlink() or not marker.is_file() or marker.read_text().strip() != request["repair_id"]:
        raise ValueError("production_repair_identity_changed")
    files = request["source_files"]
    if not isinstance(files, list) or not 1 <= len(files) <= 100:
        raise ValueError("invalid_production_runtime_target")
    for row in files:
        name = row.get("path") if isinstance(row, dict) else None
        if not isinstance(name, str) or name.startswith("/") or any(part in {"", ".", ".."} for part in name.split("/")):
            raise ValueError("invalid_production_runtime_target")
        path = Path("/app") / name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(Path("/app")) or hashlib.sha256(path.read_bytes()).hexdigest() != row.get("after_sha256"):
            raise ValueError("production_source_changed")
    os.chdir("/app"); sys.path.insert(0, "/app")
    from app.services.streamlit_server import probe_capabilities
    from app.services.idle_supervisor import _snapshot
    directory = Path("/data/checkpoints/jobs/runtime")
    if any(path.is_symlink() for path in (Path("/data"), Path("/data/checkpoints"), Path("/data/checkpoints/jobs"), directory)):
        raise ValueError("unsafe_production_runtime_receipts")
    path = directory / "current.json"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 8192:
        raise ValueError("unsafe_production_runtime_receipts")
    current = json.loads(path.read_bytes())
    if not isinstance(current, dict) or not isinstance(current.get("heartbeat_path"), str):
        raise ValueError("invalid_production_runtime_receipt")
    heartbeat = Path(current["heartbeat_path"])
    if heartbeat.is_symlink() or not heartbeat.resolve().is_relative_to(Path("/tmp")):
        raise ValueError("unsafe_production_runtime_receipts")
    return {"capabilities": probe_capabilities(), "current": current,
        "session_state": _snapshot(heartbeat, current["run_id"], current["server_pid"], time.monotonic(), 10)}


def require_proof(proof, plan, machine):
    try:
        from scripts.diagnose_host_handoff import resolved_image
    except ModuleNotFoundError:
        from diagnose_host_handoff import resolved_image
    require(isinstance(proof, dict) and set(proof) == {"production_id", "owner", "receipt_sha256", "receipt"}, "invalid_validation_handoff")
    receipt = proof["receipt"]
    valid = deploy.remote_validation_receipt({"action": "validate", "owner": proof["owner"], "receipt": receipt})
    require(valid.get("receipt_sha256") == proof["receipt_sha256"] == digest(receipt), "validation_proof_digest_changed")
    if "resume_validation" in plan:
        try:
            from scripts.resume_compass_validation import validate_retained_receipt
        except ModuleNotFoundError:
            from resume_compass_validation import validate_retained_receipt
        validate_retained_receipt(receipt, proof["owner"], plan["resume_validation"])
    else:
        require(receipt["source_run"] == run_identity() and receipt["source_commit"] == os.environ.get("GITHUB_SHA")
            and 0 <= time.time() - receipt["validated_at"] <= 600, "validation_proof_not_current")
    require(proof["production_id"] == plan["source_machine_id"] == machine["id"]
        and receipt["original_volume_id"] == plan["source_volume_id"]
        and machine["config"].get("image") == plan["source_image"]
        and receipt["baseline_image"] == resolved_image(machine)
        and receipt["original_config_sha256"] == digest(machine["config"]), "validation_proof_not_current")
    require(all(run["analysis_source_records"] == 775 and run["analysis_eligible_records"] == 772
        and run["analysis_excluded_records"] == 3 and run["full_classifier_path"] is True
        and run["actual_acquisition_route"] == "classifier" for run in receipt["smoke_runs"]), "scientific_population_changed")
    return receipt


def require_original(machine, plan, expected_config=None):
    require(machine.get("id") == plan["source_machine_id"] and machine.get("region") == plan["region"]
        and machine.get("state") in {"started", "stopped"}, "source_machine_changed")
    config = machine.get("config", {})
    mounts = config.get("mounts")
    one_mount = isinstance(mounts, list) and len(mounts) == 1 and isinstance(mounts[0], dict)
    identity = {"image_matches": config.get("image") == plan["source_image"],
        "single_mount": one_mount, "mount_path_matches": one_mount and mounts[0].get("path") == "/data",
        "mount_volume_matches": one_mount and mounts[0].get("volume") == plan["source_volume_id"]}
    if not all(identity.values()):
        deploy.emit("source_identity_mismatch", **identity)
        raise TransitionError("source_mount_changed")
    require(not config.get("metadata", {}).get(deploy.OWNER_KEY) and not config.get("metadata", {}).get(OWNER_KEY), "source_is_validation_resource")
    if expected_config is not None:
        require(config == expected_config, "source_configuration_changed")
    require(isinstance(machine.get("instance_id"), str) and machine["instance_id"], "source_version_missing")
    return config


def require_original_volume(volume, plan):
    require(volume.get("id") == plan["source_volume_id"] and volume.get("attached_machine_id") == plan["source_machine_id"]
        and volume.get("encrypted") is True and volume.get("region") == plan["region"]
        and volume.get("name") == "compass_data" and type(volume.get("size_gb")) is int and volume["size_gb"] == 5
        and volume.get("state") == "created" and isinstance(volume.get("zone"), str) and volume["zone"], "source_volume_changed")
    require(type(volume.get("auto_backup_enabled")) is bool and type(volume.get("snapshot_retention")) is int
        and 1 <= volume["snapshot_retention"] <= 60, "source_snapshot_policy_unknown")


def fork_request(volume, plan):
    require_original_volume(volume, plan)
    return {"name": volume["name"], "region": volume["region"], "size_gb": volume["size_gb"],
        "encrypted": True, "source_volume_id": volume["id"], "require_unique_zone": True,
        "compute": copy.deepcopy(deploy.IDLE_GUEST), "auto_backup_enabled": volume["auto_backup_enabled"],
        "snapshot_retention": volume["snapshot_retention"]}


def require_fork(volume, source, *, destination_machine=None):
    require(isinstance(volume.get("id"), str) and re.fullmatch(r"vol_[a-z0-9]{8,40}", volume["id"])
        and volume["id"] != source["id"] and volume.get("state") == "created"
        and volume.get("name") == source["name"] and volume.get("region") == source["region"]
        and volume.get("size_gb") == source["size_gb"] and volume.get("encrypted") is True
        and volume.get("snapshot_retention") == source["snapshot_retention"]
        and volume.get("auto_backup_enabled") == source["auto_backup_enabled"]
        and volume.get("zone") and volume["zone"] != source["zone"]
        and volume.get("attached_machine_id") == destination_machine, "fork_placement_or_identity_changed")


def target_config(repair_plan, original, image, volume_id, owner):
    config = deploy.production_config(repair_plan, original, image)
    mounts = config.get("mounts")
    require(isinstance(mounts, list) and len(mounts) == 1 and isinstance(mounts[0], dict)
        and mounts[0].get("volume") == SOURCE_VOLUME and mounts[0].get("path") == "/data", "unexpected_source_mount")
    # Fly includes optional mount settings in its canonical response. Keep
    # every original setting and change only the verified fork volume ID.
    config["mounts"][0]["volume"] = volume_id
    require(OWNER_KEY not in config.setdefault("metadata", {}), "transition_metadata_collision")
    config["metadata"][OWNER_KEY] = owner
    return config


def inspection_config(config):
    result = copy.deepcopy(config)
    result.update(init={"exec": ["/bin/sleep", "infinity"]}, services=[], checks={}, restart={"policy": "no"})
    return result


def canonical_destination_config(config):
    """Normalize only Fly's documented empty/default container-init forms."""
    value = copy.deepcopy(config)
    for key, empty in (("services", []), ("checks", {})):
        if key not in value or value[key] is None:
            value[key] = empty
    init = value.get("init")
    if init is None:
        init = {}; value["init"] = init
    if isinstance(init, dict):
        for key in ("exec", "entrypoint", "cmd"):
            if key in init and init[key] in (None, []):
                init.pop(key)
        if init.get("tty") is False:
            init.pop("tty")
    restart = value.get("restart")
    if isinstance(restart, dict) and restart.get("policy") == "no" and type(restart.get("max_retries")) is int and restart["max_retries"] == 0:
        restart.pop("max_retries")
    return value


def require_destination(machine, state, *, full_config=True):
    config = machine.get("config", {})
    mounts = config.get("mounts")
    require(machine.get("id") == state.get("destination_machine") and machine.get("id") != state["source_machine"]
        and machine.get("name") == "compass-idle-" + state["owner"] and machine.get("region") == "sjc"
        and config.get("metadata", {}).get(OWNER_KEY) == state["owner"]
        and config.get("image") == state["candidate_image"]
        and isinstance(mounts, list) and len(mounts) == 1 and isinstance(mounts[0], dict)
        and mounts[0].get("volume") == state["destination_volume"] and mounts[0].get("path") == "/data"
        and mounts == state["target_config"]["mounts"]
        and config.get("guest") == state["target_config"]["guest"], "destination_identity_changed")
    if full_config:
        require(canonical_destination_config(config) == canonical_destination_config(state["target_config"]), "destination_configuration_changed")
    else:
        require(canonical_destination_config(config) in tuple(canonical_destination_config(item) for item in
            (state["target_config"], inspection_config(state["target_config"]))), "destination_configuration_changed")


def current_machine(machine_id):
    return deploy.api("GET", "/machines/" + machine_id)


def wait_state(machine_id, wanted, *, seconds=120):
    return deploy.wait_for(lambda: current_machine(machine_id), lambda value: value.get("state") == wanted, seconds=seconds)


def ensure_lease(state, which):
    machine_id = state[which + "_machine"]
    current = deploy.get_lease(machine_id)
    stored = state.get(which + "_lease")
    require(not current.get("nonce") or current.get("nonce") == stored, "machine_leased_elsewhere")
    if current.get("nonce") and current.get("expires_at", 0) > time.time() + 360:
        return stored
    if current.get("nonce"):
        deploy.api("DELETE", "/machines/" + machine_id + "/lease", nonce=stored)
        state.pop(which + "_lease", None); save_state(state)
    acquired = deploy.api("POST", "/machines/" + machine_id + "/lease", {"ttl": 600, "description": "Reviewed COMPASS host transition"})
    value = acquired.get("data", {}).get("nonce")
    require(isinstance(value, str) and value, "lease_not_acquired")
    state[which + "_lease"] = value; save_state(state)
    return value


def source_guard(state, plan, *, stopped=False):
    source = current_machine(state["source_machine"])
    require_original(source, plan, state["original_config"])
    require(source["state"] == ("stopped" if stopped else "started"), "source_state_changed")
    volume = deploy.api("GET", "/volumes/" + state["source_volume"])
    require_original_volume(volume, plan)
    keys = {"id", "name", "region", "size_gb", "zone", "encrypted", "attached_machine_id", "auto_backup_enabled", "snapshot_retention"}
    require({key: volume[key] for key in keys} == {key: state["source_volume_details"][key] for key in keys}, "source_volume_policy_changed")
    return source


def fence(state, machine_id, action):
    result = deploy.ssh(machine_id, deploy.remote_deployment_fence, {"owner": state["fence_owner"], "action": action,
        "contract": state["fence_contract"]}, timeout=60)
    require(result.get("released" if action == "release" else "fenced") is True
        and result.get("admission_contract_verified") is True, "admission_fence_unproven")


def record(state, phase):
    result = {"schema_version": 1, "owner": state["owner"], "source_run": state["source_run"],
        "source_commit": state["source_commit"], "validation_receipt_sha256": state["receipt_sha256"],
        "validation_owner": state.get("validation_owner", state["owner"]),
        "validation_source_run": state.get("validation_source_run", state["source_run"]),
        "validation_source_commit": state.get("validation_source_commit", state["source_commit"]),
        "source_machine": state["source_machine"], "source_volume": state["source_volume"],
        "source_config_sha256": digest(state["original_config"]), "candidate_image": state["candidate_image"],
        "input_identity": state["input_identity"]}
    if phase == "verified":
        result.update(destination_machine=state["destination_machine"], destination_volume=state["destination_volume"],
            copied_volume_identity=state["volume_identity"], destination_config_sha256=digest(state["target_config"]))
    return result


def persist_record(state, machine_id, phase):
    value = record(state, phase)
    saved = deploy.ssh(machine_id, remote_transition_record, {"owner": state["owner"], "phase": phase, "record": value})
    require(saved == {"saved": True, "sha256": digest(value)}, "transition_record_unverified")


def verify_new_runtime(state):
    manifest = {"files": state["source_files"], "repair_id": state["repair_id"]}
    deploy.wait_health(state["destination_machine"], manifest, seconds=180)
    machine = current_machine(state["destination_machine"])
    require_destination(machine, state)
    probe = deploy.ssh(machine["id"], deploy.remote_probe, {"check_jobs": True, "health": True})
    deploy.require_idle_production(probe)
    require(probe.get("health") is True, "destination_health_unproven")
    deploy.require_input_identity(deploy.ssh(machine["id"], deploy.remote_input_identity, {}, timeout=60), expected_rows=775, expected=state["input_identity"])
    runtime = deploy.ssh(machine["id"], remote_production_runtime, {"machine_id": machine["id"],
        "repair_id": state["repair_id"], "source_files": state["source_files"]})
    deploy.require_runtime_capabilities(runtime)
    current, sessions = runtime.get("current", {}), runtime.get("session_state", {})
    require(isinstance(current, dict) and isinstance(sessions, dict)
        and current.get("idle_timeout_seconds") == 600 and type(current.get("server_pid")) is int
        and type(current.get("supervisor_pid")) is int and current["server_pid"] > 0 and current["supervisor_pid"] > 0
        and isinstance(current.get("run_id"), str) and re.fullmatch(r"[a-f0-9]{32}", current["run_id"])
        and sessions.get("ready") is True and sessions.get("connected") is False
        and sessions.get("run_id") == current["run_id"] and sessions.get("pid") == current["server_pid"], "destination_runtime_unproven")


def transition(plan):
    global STAGE
    if not plan["enabled"]:
        deploy.emit("host_transition_disabled"); return
    require(not state_path().exists(), "transition_state_already_exists")
    repair_plan = deploy.load_manifest(ROOT / "scripts/compass-repair.json")
    require(repair_plan["enabled"] is True and repair_plan.get("production_profile") == plan["production_profile"], "reviewed_repair_required")
    STAGE = "prevalidation_identity"
    source = current_machine(plan["source_machine_id"])
    require_original(source, plan)
    require(source["state"] == "started", "original_not_running")
    volume = deploy.api("GET", "/volumes/" + plan["source_volume_id"])
    require_original_volume(volume, plan)
    STAGE = "fresh_scientific_and_idle_validation"
    overall_deadline = time.monotonic() + 55 * 60
    if "resume_validation" in plan:
        try:
            from scripts import resume_compass_validation as retained
        except ModuleNotFoundError:
            import resume_compass_validation as retained
        STAGE = "recheck_retained_validation"
        proof = retained.load_retained_proof(plan, repair_plan, source)
    else:
        proof = deploy.validate_candidate_only(repair_plan)
    # The validation helper cancels its own alarm during cleanup. Restore a
    # separate bound before any source fence, stop, fork or routing mutation.
    remaining = int(overall_deadline - time.monotonic())
    require(remaining >= 300, "insufficient_transition_time_budget")
    signal.alarm(min(15 * 60, remaining))
    source = current_machine(plan["source_machine_id"])
    original = require_original(source, plan)
    receipt = require_proof(proof, plan, source)
    volume = deploy.api("GET", "/volumes/" + plan["source_volume_id"])
    require_original_volume(volume, plan)
    current_owner = hashlib.sha256(run_identity().encode()).hexdigest()[:16]
    current_commit = os.environ.get("GITHUB_SHA", "")
    require(isinstance(current_commit, str) and re.fullmatch(r"[a-f0-9]{40}", current_commit), "invalid_transition_source_commit")
    state = {"schema_version": 1, "source_run": run_identity(), "source_commit": current_commit,
        "owner": current_owner, "validation_owner": proof["owner"], "validation_source_run": receipt["source_run"],
        "validation_source_commit": receipt["source_commit"], "receipt_sha256": proof["receipt_sha256"], "source_machine": source["id"],
        "source_volume": volume["id"], "source_volume_details": volume, "original_config": copy.deepcopy(original),
        "candidate_image": receipt["candidate_image"], "source_files": receipt["source_files"],
        "repair_id": receipt["repair_id"], "input_identity": receipt["input_identity"],
        "fence_owner": hashlib.sha256(run_identity().encode()).hexdigest()[:32],
        "fence_contract": deploy.deployment_fence_contract(), "fence_pending": False,
        "source_cordon_attempted": False, "public_cutover_attempted": False, "completed": False}
    save_state(state)
    STAGE = "fence_and_pin_original"
    ensure_lease(state, "source")
    source_guard(state, plan)
    probe = deploy.ssh(source["id"], deploy.remote_probe, {"paths": [row["path"] for row in state["source_files"]], "check_jobs": True, "health": True})
    deploy.require_idle_production(probe)
    require(probe.get("health") is True and deploy.source_state(probe, {"files": state["source_files"]}) == "before", "original_source_changed")
    state["fence_pending"] = True; save_state(state)
    fence(state, source["id"], "acquire")
    deploy.require_input_identity(deploy.ssh(source["id"], deploy.remote_input_identity, {}, timeout=60), expected_rows=775, expected=state["input_identity"])
    if "resume_validation" in plan:
        # Read again while ordinary jobs and data edits are excluded. No
        # campaign reset, replay, receipt rewrite or model training occurs.
        retained.require_live_identity(source["id"], receipt)
        retained.validate_retained_receipt(receipt, proof["owner"], plan["resume_validation"])
    persist_record(state, source["id"], "prepared")
    state["source_cordon_attempted"] = True; save_state(state)
    require(deploy.api("POST", "/machines/" + source["id"] + "/cordon", nonce=state["source_lease"]).get("ok") is True, "source_cordon_unproven")
    state["volume_identity"] = deploy.ssh(source["id"], remote_volume_fingerprint, {"action": "fingerprint"}, timeout=180)
    save_state(state)
    ensure_lease(state, "source")
    source_guard(state, plan)
    deploy.api("POST", "/machines/" + source["id"] + "/stop", {"signal": "SIGTERM", "timeout": "30s"}, nonce=state["source_lease"])
    wait_state(source["id"], "stopped")
    source_guard(state, plan, stopped=True)
    deploy.emit("host_transition_source_stopped", admission_fenced=True, original_retained=True)
    STAGE = "fork_original_volume"
    state["volume_create_attempted"] = True; save_state(state)
    forked = deploy.api("POST", "/volumes", fork_request(volume, plan))
    require(isinstance(forked.get("id"), str) and re.fullmatch(r"vol_[a-z0-9]{8,40}", forked["id"])
        and forked["id"] != state["source_volume"], "fork_identity_missing")
    state["destination_volume"] = forked["id"]; save_state(state)
    forked = deploy.wait_for(lambda: deploy.api("GET", "/volumes/" + state["destination_volume"]), lambda value: value.get("state") == "created", seconds=300)
    require_fork(forked, volume)
    ensure_lease(state, "source")
    source_guard(state, plan, stopped=True)
    STAGE = "verify_fork_before_entrypoint"
    state["target_config"] = target_config(repair_plan, original, state["candidate_image"], forked["id"], state["owner"])
    state["machine_create_attempted"] = True; save_state(state)
    machine = deploy.api("POST", "/machines", {"name": "compass-idle-" + state["owner"], "region": plan["region"],
        "skip_service_registration": True, "config": inspection_config(state["target_config"])})
    require(isinstance(machine.get("id"), str) and re.fullmatch(r"[a-f0-9]{6,32}", machine["id"])
        and machine["id"] != state["source_machine"], "destination_machine_missing")
    state["destination_machine"] = machine["id"]; save_state(state)
    machine = wait_state(machine["id"], "started")
    require_destination(machine, state, full_config=False)
    ensure_lease(state, "destination")
    require(deploy.api("POST", "/machines/" + machine["id"] + "/cordon", nonce=state["destination_lease"]).get("ok") is True, "destination_cordon_unproven")
    require_fork(deploy.api("GET", "/volumes/" + forked["id"]), volume, destination_machine=machine["id"])
    identity = deploy.ssh(machine["id"], remote_volume_fingerprint, {"action": "fingerprint"}, timeout=180)
    require(identity == state["volume_identity"], "fork_bytes_changed")
    deploy.require_input_identity(deploy.ssh(machine["id"], deploy.remote_input_identity, {"before_entrypoint": True}, timeout=60), expected_rows=775, expected=state["input_identity"])
    deploy.emit("host_transition_copy_verified", full_volume_bytes_verified=True, original_volume_retained=True)
    STAGE = "verify_destination_runtime"
    ensure_lease(state, "source")
    ensure_lease(state, "destination")
    source_guard(state, plan, stopped=True)
    machine = current_machine(machine["id"])
    require_destination(machine, state, full_config=False)
    deploy.api("POST", "/machines/" + machine["id"] + "/stop", {"signal": "SIGTERM", "timeout": "30s"}, nonce=state["destination_lease"])
    machine = wait_state(machine["id"], "stopped")
    require_destination(machine, state, full_config=False)
    ensure_lease(state, "destination")
    machine = current_machine(machine["id"])
    require_destination(machine, state, full_config=False)
    require(machine.get("state") == "stopped", "inspection_stop_unproven")
    def save_destination_nonce(value):
        if value is None:
            state.pop("destination_lease", None)
        else:
            state["destination_lease"] = value
        save_state(state)
    machine = deploy.update_stopped_machine_and_start(machine["id"], machine["config"], state["target_config"],
        phase="destination_runtime", nonce=state.get("destination_lease"), save_nonce=save_destination_nonce)
    require_destination(machine, state)
    verify_new_runtime(state)
    persist_record(state, machine["id"], "verified")
    ensure_lease(state, "source")
    ensure_lease(state, "destination")
    source_guard(state, plan, stopped=True)
    STAGE = "handoff_stopped_destination"
    fence(state, machine["id"], "release")
    state["destination_fence_released"] = True; save_state(state)
    deploy.api("POST", "/machines/" + machine["id"] + "/stop", {"signal": "SIGTERM", "timeout": "30s"}, nonce=state["destination_lease"])
    stopped = wait_state(machine["id"], "stopped")
    require_destination(stopped, state)
    ensure_lease(state, "source")
    ensure_lease(state, "destination")
    source_guard(state, plan, stopped=True)
    # From this point onward, a request might wake the destination. Never
    # restore the old fork automatically, even if the API response is lost.
    state["public_cutover_attempted"] = True; save_state(state)
    require(deploy.api("POST", "/machines/" + machine["id"] + "/uncordon", nonce=state["destination_lease"]).get("ok") is True, "public_handoff_unverified")
    state["completed"] = True; save_state(state)
    deploy.emit("host_transition_complete", memory_mb=4096, cpus=1, cpu_kind="performance", idle_timeout_seconds=600,
        original_machine_stopped=True, original_volume_retained=True, new_volume_bytes_verified=True,
        destination_stopped_before_public_handoff=True, autostart=True)


def discover_owned_destination(state):
    if not state.get("machine_create_attempted"):
        return None
    machines = deploy.api("GET", "/machines")
    matches = [machine for machine in machines if machine.get("name") == "compass-idle-" + state["owner"]
        or machine.get("config", {}).get("metadata", {}).get(OWNER_KEY) == state["owner"]]
    require(len(matches) <= 1, "destination_recovery_ambiguous")
    if not matches:
        require(not state.get("destination_machine"), "destination_recovery_missing")
        return None
    machine = matches[0]
    if not state.get("destination_machine"):
        state["destination_machine"] = machine["id"]; save_state(state)
    require_destination(machine, state, full_config=False)
    return machine


def release_leases(state):
    errors = False
    for which in ("destination", "source"):
        nonce = state.get(which + "_lease")
        if not nonce:
            continue
        try:
            current = deploy.get_lease(state[which + "_machine"])
            require(not current.get("nonce") or current.get("nonce") == nonce, "lease_owner_changed")
            if current.get("nonce"):
                deploy.api("DELETE", "/machines/" + state[which + "_machine"] + "/lease", nonce=nonce)
            state.pop(which + "_lease", None); save_state(state)
        except Exception:
            errors = True
    require(not errors, "transition_lease_cleanup_incomplete")


def cleanup():
    state = load_state()
    if state is None:
        return
    plan = load_plan()
    if state.get("public_cutover_attempted"):
        source_guard(state, plan, stopped=True)
        # No app request, start, stop or rollback here: a user might have
        # already started a legitimate job on the new serving destination.
        require_destination(current_machine(state["destination_machine"]), state)
        release_leases(state)
        deploy.emit("host_transition_cleanup", original_stopped=True, automatic_rollback_refused=True,
            handoff_verified=state.get("completed") is True)
        require(state.get("completed") is True, "public_handoff_requires_verification")
        return
    destination = discover_owned_destination(state)
    if destination is not None:
        ensure_lease(state, "destination")
        require(deploy.api("POST", "/machines/" + destination["id"] + "/cordon", nonce=state["destination_lease"]).get("ok") is True, "recovery_cordon_unproven")
        if destination.get("state") != "stopped":
            deploy.api("POST", "/machines/" + destination["id"] + "/stop", {"signal": "SIGTERM", "timeout": "30s"}, nonce=state["destination_lease"])
        require_destination(wait_state(destination["id"], "stopped"), state, full_config=False)
    source = current_machine(state["source_machine"])
    require_original(source, plan, state["original_config"])
    ensure_lease(state, "source")
    if source["state"] == "stopped":
        deploy.api("POST", "/machines/" + source["id"] + "/start", nonce=state["source_lease"])
        source = wait_state(source["id"], "started")
    source_guard(state, plan)
    probe = deploy.ssh(source["id"], deploy.remote_probe, {"paths": [row["path"] for row in state["source_files"]], "health": True, "check_jobs": True})
    deploy.require_idle_production(probe)
    require(probe.get("health") is True and deploy.source_state(probe, {"files": state["source_files"]}) == "before", "original_recovery_unproven")
    deploy.require_input_identity(deploy.ssh(source["id"], deploy.remote_input_identity, {}, timeout=60), expected_rows=775, expected=state["input_identity"])
    if state.get("fence_pending"):
        fence(state, source["id"], "release")
        state["fence_pending"] = False; save_state(state)
    if state.get("source_cordon_attempted"):
        require(deploy.api("POST", "/machines/" + source["id"] + "/uncordon", nonce=state["source_lease"]).get("ok") is True, "original_route_recovery_unverified")
        state["source_cordon_attempted"] = False; save_state(state)
    release_leases(state)
    state["rolled_back"] = True; save_state(state)
    deploy.emit("host_transition_rolled_back", original_healthy=True, original_data_preserved=True,
        retained_fork=bool(state.get("destination_volume")), retained_machine=destination is not None,
        fork_creation_outcome_unknown=bool(state.get("volume_create_attempted") and not state.get("destination_volume")))


def main():
    global STAGE
    require(sys.argv[1:] in (["--run"], ["--cleanup"]), "invalid_mode")
    def interrupted(signum, frame):
        raise TransitionError("transition_budget_exhausted" if signum == signal.SIGALRM else "transition_interrupted")
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
        signal.signal(signum, interrupted)
    try:
        if sys.argv[1:] == ["--cleanup"]:
            signal.alarm(240)
            cleanup()
            if deploy.state_path().exists():
                deploy.cleanup(json.loads(deploy.state_path().read_bytes()))
            return
        signal.alarm(55 * 60)
        transition(load_plan())
    finally:
        signal.alarm(0)
    return


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        code = str(exc) if type(exc) in (TransitionError, deploy.RepairError) and re.fullmatch(r"[a-z_0-9]{1,80}", str(exc)) else "unexpected_failure"
        deploy.emit("host_transition_failed", stage=STAGE, code=code)
        raise SystemExit(1)
