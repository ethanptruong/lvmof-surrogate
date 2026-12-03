"""Build a reviewed repair over the live image, test a snapshot copy, then update.

Private source stays in private images; repairs use only public source inputs.
Scientific output stays on the disposable Fly volume. CI prints allowlisted
status/measurement records only. Runtime resource IDs/configuration stay in a
private runner file for cancellation cleanup. No identifier is hardcoded here.
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

APP = os.environ.get("FLY_APP", "mof-compass")
ROOT = Path(__file__).resolve().parents[1]
MARKER = "COMPASS_REPAIR_V1 "
STAGE = "initialization"
OWNER_KEY = "compass-repair-smoke"
IDLE_PRODUCTION_PROFILE = "performance-4gb-idle-v1"
IDLE_GUEST = {"cpu_kind": "performance", "cpus": 1, "memory_mb": 4096}
IDLE_TIMEOUT_SECONDS = 600
STAGED_IDLE_TIMEOUT_SECONDS = 120
RESOURCE_PHASES = {"load_features", "features_ready", "fit_surrogate", "surrogate_ready", "catalog_ready", "search_space_ready", "neighborhood_select", "neighborhood_ready", "target_features", "target_features_ready", "sample_candidates", "candidates_ready", "candidate_featurization", "candidate_features_ready", "surrogate_predictions_ready", "acquisition_matrix_prepare", "acquisition_classifier_fit", "acquisition_classifier_predict", "acquisition_ready"}
DEPENDENCY_FRAME = r"(?:morfeus|sklearn|scipy|numpy|torch|transformers|requests|urllib3|rdkit|pandas|mendeleev|sqlalchemy)/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_.-]+\.py"


class RepairError(Exception):
    pass


def emit(status, **fields):
    print(json.dumps({"status": status, **fields}, sort_keys=True), flush=True)


def report_build_failure(stdout, stderr):
    """Extract a fixed repair category without exposing private build logs."""
    allowed = {"ambiguous_or_missing_public_scope", "changed_private_scope", "ambiguous_public_change",
        "changed_class_contract", "new_public_scope_collision", "overlapping_public_changes",
        "unsafe_source_path", "source_symlink_rejected", "unsupported_plan", "invalid_changed_paths",
        "changed_private_deployment_file", "unsupported_deployment_comment_context",
        "invalid_entrypoint_syntax", "new_public_file_collision", "invalid_python_syntax",
        "invalid_toml_syntax", "source_file_missing", "invalid_source_encoding",
        "entrypoint_syntax_check_timeout", "repair_exception"}
    for payload in (stdout, stderr):
        for line in payload[-1048576:].splitlines():
            _, marker, tail = line.partition(b"COMPASS_REPAIR_BUILD_V1 ")
            if not marker:
                continue
            try:
                record, _ = json.JSONDecoder().raw_decode(tail.decode("utf-8"))
            except (ValueError, UnicodeError):
                continue
            if (isinstance(record, dict) and record.get("status") == "repair_failed"
                    and isinstance(record.get("code"), str) and record["code"] in allowed):
                emit("repair_build_diagnostic", code=record["code"])
                return


def capture(command, *, input_bytes=None, timeout=60, cwd=None):
    contexts = {("flyctl", "auth", "docker"): "registry_auth", ("docker", "pull"): "image_pull", ("docker", "run"): "image_probe", ("git", "ls-tree"): "public_baseline_inventory", ("git", "show"): "public_baseline_read", ("docker", "build"): "image_build", ("docker", "push"): "image_push", ("docker", "image", "inspect"): "image_digest", ("flyctl", "ssh", "console"): "remote_python"}
    context = next((name for prefix, name in contexts.items() if tuple(command[:len(prefix)]) == prefix), "unknown")
    try:
        result = subprocess.run(command, input=input_bytes, capture_output=True,
                                timeout=timeout, cwd=cwd, check=False)
    except subprocess.TimeoutExpired:
        emit("command_timeout", context=context, timeout_seconds=timeout)
        raise RepairError("command_" + context + "_timeout") from None
    except OSError:
        emit("command_unavailable", context=context)
        raise RepairError("command_" + context + "_unavailable") from None
    if result.returncode:
        if context == "image_build":
            report_build_failure(result.stdout, result.stderr)
        emit("command_failed", context=context, exit_code=result.returncode)
        raise RepairError("command_" + context + "_failed")
    if len(result.stdout) > 8 * 1024 * 1024:
        raise RepairError("command_output_too_large")
    return result.stdout


def api(method, path, body=None, *, nonce=None, timeout=45):
    if not re.fullmatch(r"[a-z0-9-]+", APP):
        raise RepairError("invalid_app")
    headers = {"Authorization": "Bearer " + os.environ["FLY_API_TOKEN"],
               "Content-Type": "application/json"}
    if nonce:
        headers["fly-machine-lease-nonce"] = nonce
    request = urllib.request.Request("https://api.machines.dev/v1/apps/" + APP + path,
        data=None if body is None else json.dumps(body).encode(), headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(8 * 1024 * 1024 + 1)
    except urllib.error.HTTPError as exc:
        # The official Fly error envelope has top-level error/status fields.
        # Retain only a fixed category, never the private body or message.
        category = "unclassified"
        try:
            raw_error = exc.read(65537)
            if len(raw_error) <= 65536:
                category = machine_api_error_category(exc.code, json.loads(raw_error))
        except (OSError, ValueError, UnicodeError):
            pass
        failure = RepairError("api_http_" + str(exc.code))
        failure.fly_category = category
        raise failure from None
    if len(raw) > 8 * 1024 * 1024:
        raise RepairError("api_response_too_large")
    return json.loads(raw) if raw else {}


def machine_api_error_category(status, body):
    """Classify exact official-client refusals; unknown payloads stay private."""
    if not isinstance(body, dict):
        return "unclassified"
    code, message = body.get("status"), body.get("error")
    if isinstance(code, str) and code in {"volume_placement_capacity", "cpu_overcommit_exceeded", "memory_overcommit_exceeded"}:
        return code
    if not isinstance(message, str):
        return "unclassified"
    if status == 412 and code in (None, "", "failed_precondition"):
        message = message.removeprefix("failed_precondition: ")
        return {"machine build not ready, retry the start request": "build_not_ready",
            "unable to start machine from current state: 'created'": "created_not_ready",
            "unable to start machine from current state: 'stopping'": "stopping",
            "machine getting replaced, refusing to start": "replacement_in_progress",
            "machine getting replaced, refusing to start. Retry the start request after the replacement finishes": "replacement_in_progress"}.get(message, "unclassified")
    if status == 409 and code in (None, "", "aborted") and message.removeprefix("aborted: ") == "machine still attempting to start":
        return "start_in_progress"
    return "unclassified"


def lifecycle_api(phase, operation, method, path, body=None, *, nonce=None, timeout=45):
    if phase not in {"staging_preflight", "staging_restart", "destination_runtime"} or operation not in {
            "read", "stop", "update", "start", "retry_start", "read_lease", "acquire_lease", "release_lease"}:
        raise RepairError("invalid_lifecycle_operation")
    try:
        return api(method, path, body, nonce=nonce, timeout=timeout)
    except Exception as exc:
        if operation == "read_lease" and type(exc) is RepairError and str(exc) == "api_http_404":
            return {"data": {}}
        match = re.fullmatch(r"api_http_([0-9]{3})", str(exc)) if type(exc) is RepairError else None
        category = getattr(exc, "fly_category", "unclassified")
        if category not in {"unclassified", "build_not_ready", "created_not_ready", "stopping", "replacement_in_progress",
                "start_in_progress", "volume_placement_capacity", "cpu_overcommit_exceeded", "memory_overcommit_exceeded"}:
            category = "unclassified"
        emit("machine_lifecycle_api_failure", phase=phase, operation=operation,
             http_status=int(match.group(1)) if match else None, category=category)
        raise


def machine_version(machine):
    version, legacy = machine.get("version"), machine.get("instance_id")
    if version is not None and legacy is not None and version != legacy:
        raise RepairError("machine_version_fields_disagree")
    value = version if version is not None else legacy
    if not isinstance(value, str) or not value or len(value) > 128:
        raise RepairError("machine_version_missing")
    return value


def canonical_lifecycle_config(config):
    """Allow only Fly's empty/default serialization forms, preserving values."""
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


def update_stopped_machine_and_start(machine_id, original_config, target_config, *, phase, nonce=None, save_nonce):
    """Pin the accepted new version before start; retry only exact refusals.

    Official flyctl start.go retries build-not-ready/created refusals only
    under the same version, owned lease and stopped state. Arbitrary HTTP412,
    failed updates and uncertain transport responses are never retried here.
    """
    deadline = time.monotonic() + 180
    operation = "preflight"
    before, after = canonical_lifecycle_config(original_config), canonical_lifecycle_config(target_config)
    def request(operation, method, path, body=None, *, nonce=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RepairError("lifecycle_transition_timeout")
        return lifecycle_api(phase, operation, method, path, body, nonce=nonce, timeout=min(45, remaining))
    def read():
        machine = request("read", "GET", "/machines/" + machine_id)
        if machine.get("id") != machine_id:
            raise RepairError("lifecycle_machine_identity_changed")
        return machine
    def check(machine, config, version=None):
        if canonical_lifecycle_config(machine.get("config", {})) != config:
            raise RepairError("lifecycle_configuration_changed")
        if version is not None and machine_version(machine) != version:
            raise RepairError("lifecycle_version_changed")
    def owned_lease(version, *, refresh):
        nonlocal nonce
        response = request("read_lease", "GET", "/machines/" + machine_id + "/lease")
        lease = response.get("data") or {}
        if lease.get("nonce") and lease.get("nonce") != nonce:
            raise RepairError("lifecycle_lease_owned_elsewhere")
        if (lease.get("nonce") == nonce and nonce and lease.get("version") == version
                and type(lease.get("expires_at")) in (int, float) and lease["expires_at"] > time.time() + 45):
            return lease
        if not refresh:
            raise RepairError("lifecycle_lease_version_unproven")
        if lease.get("nonce"):
            request("release_lease", "DELETE", "/machines/" + machine_id + "/lease", nonce=nonce)
        nonce = None; save_nonce(None)
        response = request("acquire_lease", "POST", "/machines/" + machine_id + "/lease",
            {"ttl": 600, "description": "Reviewed COMPASS lifecycle transition"})
        lease = response.get("data") or {}
        value = lease.get("nonce")
        if not isinstance(value, str) or not value:
            raise RepairError("lifecycle_lease_missing")
        nonce = value; save_nonce(nonce)
        if lease.get("version") != version or type(lease.get("expires_at")) not in (int, float) or lease["expires_at"] <= time.time() + 45:
            raise RepairError("lifecycle_lease_version_unproven")
        return lease
    def pause():
        if time.monotonic() >= deadline:
            raise RepairError("lifecycle_transition_timeout")
        time.sleep(2)
    try:
        current = read(); check(current, before)
        if current.get("state") != "stopped":
            raise RepairError("lifecycle_update_requires_stopped")
        old_version = machine_version(current)
        owned_lease(old_version, refresh=True)
        current = read(); check(current, before, old_version)
        if current.get("state") != "stopped":
            raise RepairError("lifecycle_update_requires_stopped")
        operation = "update"
        accepted = request("update", "POST", "/machines/" + machine_id, {
            "config": target_config, "current_version": old_version, "skip_launch": True,
            "skip_service_registration": True}, nonce=nonce)
        if accepted.get("id") != machine_id:
            raise RepairError("lifecycle_update_identity_missing")
        new_version = machine_version(accepted)
        if new_version == old_version:
            raise RepairError("lifecycle_new_version_unproven")
        check(accepted, after, new_version)
        operation = "await_prepared_version"
        while True:
            current = read(); observed = machine_version(current)
            if observed == new_version:
                check(current, after, new_version)
                if current.get("state") in {"created", "stopped"}:
                    break
                if current.get("state") not in {"creating", "updating", "replacing"}:
                    raise RepairError("lifecycle_prepared_state_unexpected")
            elif observed == old_version:
                check(current, before, old_version)
            else:
                raise RepairError("lifecycle_version_changed")
            pause()
        # Updates can move the Machine to a new version before its existing
        # lease follows. Renew our own lease, then recheck the exact version.
        owned_lease(new_version, refresh=True)
        current = read(); check(current, after, new_version)
        if current.get("state") not in {"created", "stopped"}:
            raise RepairError("lifecycle_prepared_state_unexpected")
        operation = "start"
        try:
            request("start", "POST", "/machines/" + machine_id + "/start", nonce=nonce)
        except RepairError as exc:
            category = getattr(exc, "fly_category", None)
            if str(exc) != "api_http_412" or category not in {"build_not_ready", "created_not_ready"}:
                raise
            operation = "await_explicit_start_readiness"
            readiness_deadline = min(deadline, time.monotonic() + 60)
            while True:
                current = read(); check(current, after, new_version)
                if time.monotonic() >= readiness_deadline:
                    raise RepairError("lifecycle_start_readiness_unproven")
                if current.get("state") == "started":
                    break
                if current.get("state") == "stopped":
                    owned_lease(new_version, refresh=False)
                    current = read(); check(current, after, new_version)
                    if current.get("state") != "stopped":
                        raise RepairError("lifecycle_retry_state_changed")
                    operation = "retry_start"
                    request("retry_start", "POST", "/machines/" + machine_id + "/start", nonce=nonce)
                    break
                if current.get("state") not in {"created", "creating", "starting"} or time.monotonic() >= readiness_deadline:
                    raise RepairError("lifecycle_start_readiness_unproven")
                pause()
        operation = "await_started"
        while True:
            current = read(); check(current, after, new_version)
            if current.get("state") == "started":
                emit("machine_lifecycle_started", phase=phase, accepted_version_verified=True, configuration_verified=True)
                return current
            if current.get("state") not in {"created", "creating", "starting", "stopped"}:
                raise RepairError("lifecycle_start_state_unexpected")
            pause()
    except Exception as exc:
        code = str(exc) if type(exc) is RepairError and re.fullmatch(r"[a-z_0-9]{1,80}", str(exc)) else "unexpected_failure"
        emit("machine_lifecycle_failed", phase=phase, operation=operation, code=code)
        raise


def state_path():
    return Path(os.environ["RUNNER_TEMP"]) / "compass-repair-state.json"


def save_state(state):
    path = state_path()
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(state, handle)
        temporary = Path(handle.name)
    temporary.chmod(0o600)
    os.replace(temporary, path)


def production_profile(plan):
    """One reviewed resource/lifecycle migration, never arbitrary sizing."""
    if "production_profile" not in plan:
        return None
    if (type(plan["production_profile"]) is not str
            or plan["production_profile"] != IDLE_PRODUCTION_PROFILE):
        raise RepairError("invalid_production_profile")
    if plan.get("restart_active_recommendation", False):
        raise RepairError("production_profile_conflicts_with_restart")
    return plan["production_profile"]


def smoke_guest(plan, *, smoke_only):
    profile = production_profile(plan)
    kind = plan.get("smoke_cpu_kind", "shared")
    cpus, memory = plan.get("smoke_cpus", 2), plan.get("smoke_memory_mb", 2048)
    if (type(kind) is not str or type(cpus) is not int or type(memory) is not int
            or (kind, cpus, memory) not in {("shared", 2, 2048), ("shared", 4, 4096), ("performance", 1, 4096)}):
        raise RepairError("unsupported_smoke_resources")
    if kind == "performance" and smoke_only is not True and profile is None:
        raise RepairError("performance_smoke_only_required")
    guest = {"cpu_kind": kind, "cpus": cpus, "memory_mb": memory}
    if profile is not None and guest != IDLE_GUEST:
        raise RepairError("production_profile_smoke_resource_mismatch")
    return guest


def production_config(plan, original, image):
    """Preserve the live private config except the exact reviewed changes."""
    updated = copy.deepcopy(original)
    updated["image"] = image
    if production_profile(plan) is None:
        return updated
    guest = original.get("guest", {})
    if (not isinstance(guest, dict) or type(guest.get("cpu_kind")) is not str
            or any(type(guest.get(key)) is not int for key in ("cpus", "memory_mb"))):
        raise RepairError("unexpected_production_size")
    size = tuple(guest.get(key) for key in ("cpu_kind", "cpus", "memory_mb"))
    if size not in {("shared", 2, 2048), ("performance", 1, 4096)}:
        raise RepairError("unexpected_production_size")
    # A custom executable or additional process would bypass the reviewed
    # supervisor. Keep those private configurations intact and fail closed.
    if (not isinstance(original.get("init", {}), dict)
            or not isinstance(original.get("env", {}), dict)
            or original.get("size") or original.get("processes") or original.get("schedule")
            or original.get("auto_destroy") is True
            or any(original.get("init", {}).get(key) for key in ("exec", "entrypoint", "cmd"))):
        raise RepairError("production_runtime_override")
    services = updated.get("services", [])
    if (not isinstance(services, list) or len(services) != 1
            or not isinstance(services[0], dict)
            or services[0].get("internal_port") != 8501
            or services[0].get("protocol") != "tcp"):
        raise RepairError("unexpected_production_services")
    # The Machines API serializes off/stop as legacy booleans. Match its
    # canonical response so strict config equality also protects rollback.
    services[0].update(autostop=False, autostart=True, min_machines_running=0)
    updated["guest"].update(IDLE_GUEST)
    updated.setdefault("env", {})["COMPASS_IDLE_TIMEOUT_SECONDS"] = str(IDLE_TIMEOUT_SECONDS)
    updated["restart"] = {"policy": "on-failure", "max_retries": 3}
    return updated


def wake_existing_idle_production(plan, machine):
    """Wake an already configured idle target without changing its config."""
    if machine.get("state") == "started":
        return machine
    original = machine.get("config", {})
    if (production_profile(plan) is None or machine.get("state") != "stopped"
            or production_config(plan, original, original.get("image")) != original):
        raise RepairError("stopped_production_requires_idle_profile")
    api("POST", "/machines/" + machine["id"] + "/start")
    running = wait_for(lambda: api("GET", "/machines/" + machine["id"]),
                       lambda value: value.get("state") == "started")
    if running.get("config") != original:
        raise RepairError("production_changed")
    emit("production_started_for_validation", configuration_preserved=True)
    return running


def load_manifest(path):
    plan = json.loads(path.read_bytes())
    allowed = {"schema_version", "enabled", "baseline_commit", "paths", "changed_paths", "smoke_timeout_seconds", "smoke_only", "smoke_cpu_kind", "smoke_cpus", "smoke_memory_mb", "replay_acquisition", "restart_active_recommendation", "use_current_defaults", "expected_input_rows", "smoke_repetitions", "production_profile"}
    if set(plan) - allowed or plan.get("schema_version") != 2 or type(plan.get("enabled")) is not bool:
        raise RepairError("invalid_manifest")
    if not isinstance(plan.get("baseline_commit"), str) or not re.fullmatch(r"[a-f0-9]{40}", plan["baseline_commit"]):
        raise RepairError("invalid_public_baseline")
    paths = plan.get("paths")
    if not isinstance(paths, list) or not 1 <= len(paths) <= 100:
        raise RepairError("invalid_manifest_files")
    seen = set()
    for name in paths:
        if not isinstance(name, str) or not re.fullmatch(r"(?:[A-Za-z0-9_.-]+\.py|app/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_.-]+\.py|Dockerfile|docker-entrypoint\.sh|requirements\.txt|fly\.toml|\.streamlit/config\.toml)", name) or name in seen or ".." in name.split("/"):
            raise RepairError("invalid_patch_path")
        seen.add(name)
    changed = plan.get("changed_paths")
    if not isinstance(changed, list) or not changed or any(not isinstance(name, str) for name in changed) or len(set(changed)) != len(changed) or not set(changed) <= seen:
        raise RepairError("invalid_changed_paths")
    timeout = plan.get("smoke_timeout_seconds", 1200)
    if type(timeout) is not int or not 60 <= timeout <= 1800:
        raise RepairError("invalid_smoke_timeout")
    if type(plan.get("smoke_only", False)) is not bool:
        raise RepairError("invalid_smoke_only")
    if type(plan.get("use_current_defaults", False)) is not bool:
        raise RepairError("invalid_current_defaults_option")
    if plan.get("use_current_defaults") is True and (plan.get("restart_active_recommendation", False) or "replay_acquisition" in plan):
        raise RepairError("current_defaults_conflict_with_replay")
    restart = plan.get("restart_active_recommendation", False)
    if type(restart) is not bool:
        raise RepairError("invalid_restart_option")
    if restart and (plan.get("smoke_only", False) or plan.get("replay_acquisition") != "lfbo"):
        raise RepairError("invalid_restart_option")
    if "replay_acquisition" in plan and (plan["replay_acquisition"] != "lfbo" or not (plan.get("smoke_only") is True or restart)):
        raise RepairError("invalid_replay_acquisition")
    smoke_guest(plan, smoke_only=plan.get("smoke_only", False))
    repetitions = plan.get("smoke_repetitions", 1)
    if type(repetitions) is not int or repetitions not in (1, 2):
        raise RepairError("invalid_smoke_repetitions")
    if "expected_input_rows" in plan and (type(plan["expected_input_rows"]) is not int
            or not 1 <= plan["expected_input_rows"] <= 1000000):
        raise RepairError("invalid_expected_input_rows")
    return plan


def deployment_fence_contract():
    import ast
    names = {"_check_admission", "compute_admission", "compute_state_guard", "start_job", "_worker_alive"}
    tree = ast.parse((ROOT / "app/services/bo_runner.py").read_text())
    contract = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                node.body = node.body[1:]
            contract[node.name] = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
    if set(contract) != names:
        raise RepairError("public_admission_contract_missing")
    return contract


def remote_deployment_fence(request):
    """Fence ordinary production updates without stopping any computation."""
    import ast
    import hashlib
    import json
    import os
    from pathlib import Path
    import re
    import sys
    import time

    owner, action = request.get("owner"), request.get("action")
    if not isinstance(owner, str) or not re.fullmatch(r"[a-f0-9]{32}", owner) or action not in {"probe", "acquire", "release"}:
        raise ValueError("invalid_deployment_fence_request")
    names = {"_check_admission", "compute_admission", "compute_state_guard", "start_job", "_worker_alive"}
    expected = request.get("contract")
    if not isinstance(expected, dict) or set(expected) != names:
        raise ValueError("invalid_deployment_fence_contract")
    actual = {}
    tree = ast.parse(Path("/app/app/services/bo_runner.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                node.body = node.body[1:]
            actual[node.name] = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
    if actual != expected:
        raise ValueError("live_admission_contract_mismatch")
    os.chdir("/app"); sys.path.insert(0, "/app")
    from app.services import bo_runner
    root = Path("/data/checkpoints/jobs")
    if (root.is_symlink() or not root.is_dir() or bo_runner.jobs_dir().resolve() != root
            or os.environ.get("COMPASS_DEPLOYMENT_OWNER")):
        raise ValueError("unsafe_deployment_fence_directory")
    if action == "probe":
        return {"admission_contract_verified": True}
    marker = root / "deployment.json"

    def read_marker():
        if marker.is_symlink() or not marker.is_file() or marker.stat().st_size > 8192:
            raise ValueError("invalid_deployment_fence_marker")
        value = json.loads(marker.read_bytes())
        if not isinstance(value, dict) or value.get("owner") != owner or value.get("purpose") != "idle-production-update":
            raise ValueError("deployment_fence_owned_elsewhere")
        return value

    # These two locks use the same ordering as worker launch/state edits.
    # A child admitted just before this fence is detected by execution.lock
    # or its fresh running record, even before it obtains compute.lock.
    with bo_runner._file_lock(root / "admission.lock").acquire(timeout=2):
        if action == "release":
            if marker.exists() or marker.is_symlink():
                read_marker()
                marker.unlink()
            return {"released": True, "admission_contract_verified": True}
        with bo_runner._file_lock(root / "compute.lock").acquire(timeout=0):
            if marker.exists() or marker.is_symlink():
                read_marker()
                return {"fenced": True, "admission_contract_verified": True}
            if any(root.glob("cancel-*.json")):
                raise ValueError("production_cancellation_active")
            with os.scandir(root) as entries:
                for count, entry in enumerate(entries, 1):
                    if count > 1000:
                        raise ValueError("deployment_fence_job_scan_limit")
                    if not re.fullmatch(r"[a-f0-9]{32}", entry.name):
                        continue
                    directory = Path(entry.path)
                    if not entry.is_dir(follow_symlinks=False):
                        raise ValueError("deployment_fence_job_state_unknown")
                    with bo_runner._file_lock(directory / "execution.lock").acquire(timeout=0):
                        path = directory / "status.json"
                        if path.is_symlink() or not path.is_file() or path.stat().st_size > 262144:
                            raise ValueError("deployment_fence_job_state_unknown")
                        state = json.loads(path.read_bytes())
                        if not isinstance(state, dict) or type(state.get("running")) is not bool:
                            raise ValueError("deployment_fence_job_state_unknown")
                        if state["running"] and bo_runner._worker_alive(state):
                            raise ValueError("production_compute_job_active")
            bo_runner._atomic_write_json(marker, {"owner": owner, "purpose": "idle-production-update", "created_at": time.time()})
            read_marker()
            try:
                bo_runner._check_admission()
            except bo_runner.ComputeBusyError:
                return {"fenced": True, "admission_contract_verified": True}
            marker.unlink()
            raise ValueError("deployment_fence_not_enforced")


def remote_validation_receipt(request):
    """Validate and atomically retain private proof; return no scientific data."""
    import hashlib
    import json
    import math
    import os
    import re
    import secrets
    import stat

    limit = 262144
    def require(condition, code="invalid_validation_receipt"):
        if not condition:
            raise ValueError(code)
    def exact(value, keys):
        require(isinstance(value, dict) and set(value) == set(keys))
    def digest(value):
        require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None)
    def number(value):
        require(type(value) in (int, float) and math.isfinite(value))

    action = request.get("action")
    require(action in {"validate", "write"})
    exact(request, {"action", "owner", "receipt"} | ({"receipt_sha256"} if action == "write" else set()))
    owner, receipt = request["owner"], request["receipt"]
    payload = json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    require(len(payload) <= limit, "validation_receipt_too_large")
    require(isinstance(owner, str) and re.fullmatch(r"[a-f0-9]{16}", owner) is not None)
    exact(receipt, {"schema_version", "owner", "source_commit", "source_run", "validated_at",
        "production_profile", "baseline_image", "candidate_image", "repair_id", "source_files", "runtime",
        "original_volume_id", "staging_volume_id", "original_config_sha256", "input_identity",
        "default_policy", "smoke_runs", "lifecycle"})
    require(type(receipt["schema_version"]) is int and receipt["schema_version"] == 1)
    require(receipt["owner"] == owner)
    require(isinstance(receipt["source_run"], str) and re.fullmatch(r"[0-9]{1,20}-[0-9]{1,4}", receipt["source_run"]) is not None)
    require(hashlib.sha256(receipt["source_run"].encode()).hexdigest()[:16] == owner, "validation_receipt_owner_mismatch")
    require(isinstance(receipt["source_commit"], str) and re.fullmatch(r"[a-f0-9]{40}", receipt["source_commit"]) is not None)
    number(receipt["validated_at"])
    require(receipt["validated_at"] >= 1577836800)
    require(receipt["production_profile"] == "performance-4gb-idle-v1")
    for name in ("baseline_image", "candidate_image"):
        require(isinstance(receipt[name], str) and re.fullmatch(r"registry\.fly\.io/mof-compass@sha256:[a-f0-9]{64}", receipt[name]) is not None)
    for name in ("repair_id", "original_config_sha256"):
        digest(receipt[name])
    for name in ("original_volume_id", "staging_volume_id"):
        require(isinstance(receipt[name], str) and re.fullmatch(r"vol_[a-z0-9]{8,40}", receipt[name]) is not None)
    require(receipt["original_volume_id"] != receipt["staging_volume_id"])
    files, paths = receipt["source_files"], set()
    require(isinstance(files, list) and 1 <= len(files) <= 512)
    for row in files:
        exact(row, {"path", "before_sha256", "after_sha256"})
        path = row["path"]
        require(isinstance(path, str) and len(path) <= 240 and re.fullmatch(r"[A-Za-z0-9_./-]+", path) is not None
                and not path.startswith("/") and all(part not in {"", ".", ".."} for part in path.split("/")) and path not in paths)
        paths.add(path)
        if row["before_sha256"] is not None:
            digest(row["before_sha256"])
        digest(row["after_sha256"])
    entrypoint = next((row for row in files if row["path"] == "docker-entrypoint.sh"), None)
    require(entrypoint is not None and entrypoint["before_sha256"] is not None)
    exact(receipt["runtime"], {"streamlit_version", "installed_entrypoint_before_sha256", "installed_entrypoint_after_sha256"})
    require(receipt["runtime"] == {"streamlit_version": "1.58.0",
        "installed_entrypoint_before_sha256": entrypoint["before_sha256"],
        "installed_entrypoint_after_sha256": entrypoint["after_sha256"]})
    identity = receipt["input_identity"]
    exact(identity, {"sha256", "rows"}); digest(identity["sha256"])
    require(type(identity["rows"]) is int and identity["rows"] == 775)
    policy = receipt["default_policy"]
    exact(policy, {"surrogate", "acquisition", "batch_strategy", "batch_size", "diversity_lambda",
        "acquisition_representation", "interactive_spread_calibration", "score_weight_policy", "lfbo_policy"})
    require(policy["surrogate"] == "rf_mi" and policy["acquisition"] == "lfbo"
        and policy["batch_strategy"] == "diverse_greedy" and type(policy["batch_size"]) is int and policy["batch_size"] == 3
        and type(policy["diversity_lambda"]) is float and policy["diversity_lambda"] == 0.3
        and policy["acquisition_representation"] == "surrogate" and policy["interactive_spread_calibration"] is False)
    weights, lfbo = policy["score_weight_policy"], policy["lfbo_policy"]
    exact(weights, {"enabled", "effective_alpha", "configured_alpha", "threshold", "min_frequency"})
    require(weights["enabled"] is False and type(weights["effective_alpha"]) in (int, float) and weights["effective_alpha"] == 0)
    for key in ("configured_alpha", "threshold", "min_frequency"):
        number(weights[key])
    exact(lfbo, {"gamma", "adaptive_gamma", "zero_utility_policy"})
    require(type(lfbo["gamma"]) is float and lfbo["gamma"] == 0.15 and lfbo["adaptive_gamma"] is False and lfbo["zero_utility_policy"] == "equal_priority")
    digests = {"raw_input_sha256_start", "raw_input_sha256_end", "request_sha256", "effective_settings_sha256",
        "candidate_pool_sha256", "exported_scientific_sha256", "exported_csv_sha256", "campaign_start_sha256", "analysis_receipt_sha256"}
    counts = {"candidate_pool_rows", "analysis_source_records", "analysis_eligible_records", "analysis_excluded_records", "analysis_scored_records"}
    runs = receipt["smoke_runs"]
    require(isinstance(runs, list) and len(runs) == 2)
    for index, run in enumerate(runs, 1):
        exact(run, digests | counts | {"run_index", "recommendation_seconds", "worker_exit_code", "oom_kill_count",
            "actual_acquisition_route", "full_classifier_path", "final_acquisition", "fallback_triggered"})
        require(type(run["run_index"]) is int and run["run_index"] == index)
        for key in digests:
            digest(run[key])
        require(run["raw_input_sha256_start"] == run["raw_input_sha256_end"] == identity["sha256"])
        for key in counts:
            require(type(run[key]) is int and 0 <= run[key] <= 100000000)
        require(run["candidate_pool_rows"] > 0 and run["analysis_source_records"] == identity["rows"]
            and run["analysis_eligible_records"] + run["analysis_excluded_records"] == identity["rows"]
            and run["analysis_scored_records"] == run["analysis_eligible_records"])
        number(run["recommendation_seconds"]); require(run["recommendation_seconds"] > 0)
        require(all(type(run[key]) is int and run[key] == 0 for key in ("worker_exit_code", "oom_kill_count")))
        require(run["final_acquisition"] == "lfbo" and run["fallback_triggered"] is False)
        require((run["actual_acquisition_route"] == "classifier" and run["full_classifier_path"] is True)
            or (run["actual_acquisition_route"] == "equal_priority" and run["full_classifier_path"] is False))
    for key in ("request_sha256", "effective_settings_sha256", "candidate_pool_sha256", "exported_scientific_sha256", "campaign_start_sha256"):
        require(runs[0][key] == runs[1][key])
    lifecycle = receipt["lifecycle"]
    proof_flags = {"detached_worker_outlived_idle_timeout", "no_browser_sessions", "clean_idle_exit", "restart_web_health",
        "original_input_preserved", "exported_result_preserved", "default_job_directory_idle_stop"}
    exact(lifecycle, proof_flags | {"final_machine_state", "idle_timeout_seconds", "supervised_run_id", "restart_run_id",
        "supervised_started_at", "restart_started_at"})
    require(all(lifecycle[key] is True for key in proof_flags) and lifecycle["final_machine_state"] == "stopped")
    require(type(lifecycle["idle_timeout_seconds"]) is int and lifecycle["idle_timeout_seconds"] == 120)
    for key in ("supervised_run_id", "restart_run_id"):
        require(isinstance(lifecycle[key], str) and re.fullmatch(r"[a-f0-9]{32}", lifecycle[key]) is not None)
    require(lifecycle["supervised_run_id"] != lifecycle["restart_run_id"])
    for key in ("supervised_started_at", "restart_started_at"):
        number(lifecycle[key])
    require(1577836800 <= lifecycle["supervised_started_at"] < lifecycle["restart_started_at"] <= receipt["validated_at"]
        and runs[1]["recommendation_seconds"] > lifecycle["idle_timeout_seconds"])
    identity_digest = hashlib.sha256(payload).hexdigest()
    if action == "validate":
        return {"receipt_sha256": identity_digest}
    digest(request["receipt_sha256"])
    require(request["receipt_sha256"] == identity_digest, "validation_receipt_identity_mismatch")

    # Descriptor-relative opens prevent symlink replacement along the path.
    descriptors, temporary = [], None
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        directory = os.open("/data", flags); descriptors.append(directory)
        for part in ("checkpoints", "deployments", owner):
            if part != "checkpoints":
                try: os.mkdir(part, mode=0o700, dir_fd=directory)
                except FileExistsError: pass
            directory = os.open(part, flags, dir_fd=directory); descriptors.append(directory)
            info = os.fstat(directory)
            require(stat.S_ISDIR(info.st_mode), "unsafe_validation_receipt_directory")
            if part != "checkpoints":
                require(info.st_uid == os.geteuid() and not info.st_mode & 0o022, "unsafe_validation_receipt_directory")
        def read_existing():
            descriptor = os.open("validated.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
            with os.fdopen(descriptor, "rb") as handle:
                info = os.fstat(handle.fileno())
                require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == os.geteuid()
                    and stat.S_IMODE(info.st_mode) == 0o600 and info.st_size <= limit, "unsafe_validation_receipt_file")
                return handle.read(limit + 1)
        try:
            existing = read_existing()
        except FileNotFoundError:
            temporary = ".validated-" + secrets.token_hex(12) + ".tmp"
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
            with os.fdopen(descriptor, "wb") as handle:
                os.fchmod(handle.fileno(), 0o600)
                handle.write(payload); handle.flush(); os.fsync(handle.fileno())
            try:
                # Atomic publication without replacing an existing receipt.
                os.link(temporary, "validated.json", src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
            except FileExistsError:
                pass
            os.unlink(temporary, dir_fd=directory); temporary = None
            os.fsync(directory)
            existing = read_existing()
        require(existing == payload and hashlib.sha256(existing).hexdigest() == identity_digest,
                "validation_receipt_identity_mismatch")
        return {"saved": True, "receipt_sha256": identity_digest}
    finally:
        if temporary is not None and descriptors:
            try: os.unlink(temporary, dir_fd=descriptors[-1])
            except FileNotFoundError: pass
        for descriptor in reversed(descriptors):
            os.close(descriptor)


def remote_input_identity(request):
    """Read a stable active-workbook identity; returned digests remain private."""
    import ast
    import hashlib
    from pathlib import Path
    from openpyxl import load_workbook

    # Read the configured literal without importing the scientific runtime.
    tree = ast.parse(Path("/app/config.py").read_text())
    values = [ast.literal_eval(node.value) for node in tree.body
              if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                  and target.id == "DATA_FILE_PATH" for target in node.targets)]
    if len(values) != 1 or not isinstance(values[0], str):
        raise ValueError("input_path_unavailable")
    configured = Path(values[0])
    if request.get("before_entrypoint") is True:
        # The isolated Machine starts with sleep, before docker-entrypoint has
        # linked /app/data. Its mounted snapshot stores that directory here.
        if configured.is_absolute() or not configured.parts or configured.parts[0] != "data":
            raise ValueError("input_path_outside_volume")
        active_data = Path("/app") / "data"
        if active_data.is_symlink() and active_data.resolve() != (Path("/data") / "data").resolve():
            raise ValueError("input_path_outside_volume")
        path = (Path("/data") / configured).resolve()
    else:
        path = (Path("/app") / configured).resolve()
    if not path.is_relative_to(Path("/data")) or not path.is_file():
        raise ValueError("input_path_outside_volume")
    def digest():
        value = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1048576), b""):
                value.update(block)
        return value.hexdigest()
    before = digest()
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        # Match the first-sheet table reader, retaining interior empty rows and
        # ignoring only trailing blank spreadsheet formatting.
        last_nonempty = 0
        for index, row in enumerate(workbook.worksheets[0].iter_rows(values_only=True), 1):
            if index > 1000001:
                raise ValueError("input_row_limit")
            if any(value is not None for value in row):
                last_nonempty = index
        rows = max(0, last_nonempty - 1)
    finally:
        workbook.close()
    after = digest()
    if before != after:
        raise ValueError("input_changed_during_probe")
    return {"sha256": before, "rows": rows}


def remote_probe(request):
    import hashlib
    import json
    import math
    import os
    from pathlib import Path
    import re
    import time
    import urllib.request

    hashes = {}
    for name in request.get("paths", []):
        path = Path("/app") / name
        if path.is_symlink() or not path.resolve().is_relative_to(Path("/app")):
            raise ValueError("unsafe_source_path")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    runtime_entrypoint = None
    if "docker-entrypoint.sh" in hashes:
        installed = Path("/usr/local/bin/docker-entrypoint.sh")
        if installed.is_file() and not installed.is_symlink():
            runtime_entrypoint = hashlib.sha256(installed.read_bytes()).hexdigest()
    mount_type, prefix_length = None, -1
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        mount = left.split()[4]
        if ("/tmp" == mount or "/tmp".startswith(mount.rstrip("/") + "/")) and len(mount) > prefix_length:
            mount_type, prefix_length = right.split()[0], len(mount)
    space = os.statvfs("/tmp")
    health = None
    if request.get("health"):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8501/_stcore/health", timeout=3) as response:
                health = response.status == 200
        except Exception:
            health = False
    repair_id = None
    marker = Path("/repair/public-repair-id")
    if marker.is_file() and not marker.is_symlink():
        value = marker.read_text().strip()
        if len(value) == 64 and all(char in "0123456789abcdef" for char in value): repair_id = value
    jobs = None
    streamlit_version = None
    if request.get("runtime_version"):
        import importlib.metadata
        streamlit_version = importlib.metadata.version("streamlit")
        if not re.fullmatch(r"[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}", streamlit_version):
            raise ValueError("unsupported_streamlit_version_format")
    if request.get("check_jobs"):
        jobs = {"scan_complete": True, "active_jobs": 0, "uncertain_jobs": 0}
        directory = Path("/data/checkpoints/jobs")
        if directory.is_symlink():
            jobs["scan_complete"] = False
        elif directory.is_dir():
            try:
                boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
                with os.scandir(directory) as entries:
                    for count, entry in enumerate(entries, 1):
                        if count > 1000:
                            jobs["scan_complete"] = False; break
                        if not re.fullmatch(r"[a-f0-9]{32}", entry.name): continue
                        if not entry.is_dir(follow_symlinks=False):
                            jobs["scan_complete"] = False; continue
                        path = Path(entry.path) / "status.json"
                        if path.is_symlink() or not path.is_file() or path.stat().st_size > 262144:
                            jobs["uncertain_jobs"] += 1; continue
                        try:
                            state = json.loads(path.read_bytes())
                            if not isinstance(state, dict): raise ValueError()
                        except (OSError, ValueError):
                            jobs["uncertain_jobs"] += 1; continue
                        if type(state.get("running")) is not bool:
                            jobs["uncertain_jobs"] += 1; continue
                        if state["running"] is not True: continue
                        pid, expected = state.get("pid"), state.get("process_token")
                        if type(pid) is int and 0 < pid < 2**31 and isinstance(expected, str):
                            try:
                                fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
                                if expected == boot + ":" + fields[19] and fields[0] not in {"Z", "X"}:
                                    jobs["active_jobs"] += 1
                            except FileNotFoundError: pass
                            except (OSError, IndexError): jobs["uncertain_jobs"] += 1
                        else:
                            stamp = state.get("heartbeat_at", state.get("started_at"))
                            if type(stamp) in (int, float) and math.isfinite(stamp) and 0 <= time.time() - stamp <= 60:
                                jobs["active_jobs"] += 1
                            else:
                                jobs["uncertain_jobs"] += 1
            except OSError:
                jobs["scan_complete"] = False
    return {"hashes": hashes, "runtime_entrypoint_sha256": runtime_entrypoint, "streamlit_version": streamlit_version, "repair_id": repair_id, "scratch_filesystem": mount_type if mount_type in {"ext4", "ext3", "ext2", "xfs", "btrfs", "overlay", "tmpfs", "ramfs"} else "other",
            "scratch_disk_backed": mount_type not in (None, "tmpfs", "ramfs"),
            "scratch_available_bytes": space.f_bavail * space.f_frsize, "health": health,
            "jobs": jobs}


def remote_idle_runtime(request):
    """Read the real server capability check and private lifecycle receipts."""
    import json
    import hashlib
    import os
    from pathlib import Path
    import sys
    import time

    if os.environ.get("COMPASS_REPAIR_SMOKE") != request["owner"]:
        raise ValueError("not_a_smoke_machine")
    os.chdir("/app"); sys.path.insert(0, "/app")
    from app.services.streamlit_server import probe_capabilities
    from app.services.idle_supervisor import _snapshot
    capabilities = probe_capabilities()
    result = {"capabilities": capabilities}
    if request.get("receipts"):
        directory = Path(os.environ.get("COMPASS_JOB_DIR", "/data/checkpoints/jobs")).resolve() / "runtime"
        if not directory.is_relative_to(Path("/data")) or directory.is_symlink():
            raise ValueError("unsafe_runtime_receipts")
        for name in ("current", "last_exit"):
            path = directory / (name + ".json")
            if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_size > 8192)):
                raise ValueError("unsafe_runtime_receipts")
            result[name] = json.loads(path.read_bytes()) if path.is_file() else None
        current = result.get("current")
        if isinstance(current, dict):
            heartbeat = Path(current["heartbeat_path"])
            if heartbeat.is_symlink() or not heartbeat.resolve().is_relative_to(Path("/tmp")):
                raise ValueError("unsafe_runtime_receipts")
            result["session_state"] = _snapshot(heartbeat, current["run_id"], current["server_pid"], time.monotonic(), 10)
        if "previous_job_dir" in request:
            previous = Path(request["previous_job_dir"])
            if str(previous) != "/data/checkpoints/repair-smoke-jobs/" + request["owner"] + "-run2":
                raise ValueError("unsafe_runtime_receipts")
            path = previous / "runtime/last_exit.json"
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 8192:
                raise ValueError("unsafe_runtime_receipts")
            result["previous_exit"] = json.loads(path.read_bytes())
    if "artifact_path" in request:
        artifact = Path(request["artifact_path"])
        if (artifact.is_symlink() or not artifact.resolve().is_relative_to(Path("/data"))
                or not artifact.is_file() or artifact.stat().st_size > 268435456):
            raise ValueError("unsafe_runtime_artifact")
        digest = hashlib.sha256()
        with artifact.open("rb") as handle:
            for block in iter(lambda: handle.read(1048576), b""):
                digest.update(block)
        result["artifact_sha256"] = digest.hexdigest()
    return result


def remote_smoke(request):
    """Run the real recommendation page and worker, with private local logs."""
    import ast
    import csv
    import gc
    import hashlib
    import importlib.util
    import json
    import math
    import os
    from pathlib import Path
    import re
    import resource
    import shutil
    import subprocess
    import sys
    import time

    if os.environ.get("COMPASS_REPAIR_SMOKE") != request["owner"]:
        raise ValueError("not_a_smoke_machine")
    saved_out, saved_err = os.dup(1), os.dup(2)
    run_index = request.get("run_index", 1)
    if type(run_index) is not int or run_index not in (1, 2):
        raise ValueError("invalid_smoke_repetitions")
    namespace = request["owner"] + ("-run" + str(run_index) if "run_index" in request else "")
    output = Path("/data") / ("repair-smoke-" + namespace + ".log")
    log_fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.dup2(log_fd, 1); os.dup2(log_fd, 2); os.close(log_fd)
    result = {"ok": False, "phase": "Starting...", "error_category": "smoke_failed", "fixture_selected": False}
    start = time.monotonic(); wall_start = time.time()
    initial_free = os.statvfs("/tmp").f_bavail * os.statvfs("/tmp").f_frsize
    minimum_free = initial_free
    resource_phases = {"load_features", "features_ready", "fit_surrogate", "surrogate_ready", "catalog_ready", "search_space_ready", "neighborhood_select", "neighborhood_ready", "target_features", "target_features_ready", "sample_candidates", "candidates_ready", "candidate_featurization", "candidate_features_ready", "surrogate_predictions_ready", "acquisition_matrix_prepare", "acquisition_classifier_fit", "acquisition_classifier_predict", "acquisition_ready"}
    exception_types = {"MemoryError", "ValueError", "TypeError", "KeyError", "IndexError", "RuntimeError", "OSError", "FileNotFoundError", "ImportError", "ModuleNotFoundError", "AttributeError", "AssertionError", "TimeoutError"}
    source_paths = set(request.get("source_paths", []))
    result.update(resource_trace=[], worker_samples=[], stack_samples=[],
        cgroup_peak_scope="machine_lifetime_including_prior_runs",
        memory_available_scope="sampled_minimum_not_continuous_peak",
        cpu_delta_scope="whole_machine_request_window")
    if "supervised_run_id" in request:
        result["cgroup_peak_scope"] = "current_machine_boot_including_web_server"
    resource_seen, profile_size, last_sample = set(), 0, -30.0
    profile_pending = b""
    job = None
    input_path = None
    memory_sample_count = 0

    def file_digest(path):
        value = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1048576), b""):
                value.update(block)
        return value.hexdigest()

    def stable_digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    def sample_machine_memory():
        nonlocal memory_sample_count
        sample = {}
        for key, candidates in {
            "cgroup_current_bytes": ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
            "cgroup_peak_bytes": ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"),
            "cgroup_limit_bytes": ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        }.items():
            for path in candidates:
                try:
                    value = Path(path).read_text().strip()
                    if value.isdecimal():
                        sample[key] = int(value)
                        break
                except OSError:
                    pass
        try:
            counters = {line.split(":", 1)[0]: line.split(":", 1)[1].split()[0]
                        for line in Path("/proc/meminfo").read_text().splitlines()}
            sample["memory_total_kib"] = int(counters["MemTotal"])
            sample["memory_available_kib"] = int(counters["MemAvailable"])
        except (OSError, ValueError, KeyError):
            pass
        result.update(sample)
        if "cgroup_current_bytes" in sample:
            result["cgroup_sampled_peak_bytes"] = max(result.get("cgroup_sampled_peak_bytes", 0), sample["cgroup_current_bytes"])
        if "memory_available_kib" in sample:
            result["memory_min_available_kib"] = min(result.get("memory_min_available_kib", sample["memory_available_kib"]), sample["memory_available_kib"])
        memory_sample_count += 1
        result["machine_memory_samples"] = memory_sample_count
        return sample

    def verify_supervised_worker(status):
        if "supervised_run_id" not in request:
            return
        import urllib.request
        from app.services.idle_supervisor import _snapshot
        current_path = Path(os.environ["COMPASS_JOB_DIR"]) / "runtime/current.json"
        current = json.loads(current_path.read_bytes())
        timeout = request["supervised_idle_timeout_seconds"]
        if (current.get("run_id") != request["supervised_run_id"]
                or current.get("idle_timeout_seconds") != timeout):
            raise ValueError("supervised_runtime_identity_changed")
        heartbeat = Path(current["heartbeat_path"])
        if heartbeat.is_symlink() or not heartbeat.resolve().is_relative_to(Path("/tmp")):
            raise ValueError("supervised_runtime_identity_changed")
        sessions = _snapshot(heartbeat, current["run_id"], current["server_pid"], time.monotonic(), 10)
        if sessions is None or sessions.get("connected") is not False:
            raise ValueError("supervised_session_state_unproven")
        with urllib.request.urlopen("http://127.0.0.1:8501/_stcore/health", timeout=3) as response:
            if response.status != 200:
                raise ValueError("supervised_web_health_failed")
        result["supervised_runtime_samples"] = result.get("supervised_runtime_samples", 0) + 1
        result["supervised_no_browser_sessions"] = True
        result["supervised_web_health"] = True
        result["supervised_run_identity_verified"] = True
        if status.running is True and status.elapsed_seconds > timeout:
            result["detached_worker_outlived_idle_timeout"] = True

    def preserve_campaign_state():
        # Repeating the same production request must also repeat its starting
        # campaign state. Only the disposable clone is changed. Feature caches
        # remain in place so the second request measures their normal reuse.
        from config import BO_CHECKPOINT_DIR
        campaign = (Path("/app") / BO_CHECKPOINT_DIR).resolve()
        root = Path("/data/checkpoints").resolve()
        if campaign == root or not campaign.is_relative_to(root):
            raise ValueError("campaign_repeat_state_invalid")
        backup = Path("/data") / ("repair-smoke-campaign-" + request["owner"])
        def inspect_directory(path):
            entries = []
            total = 0
            if not path.exists():
                return entries
            if path.is_symlink() or not path.is_dir():
                raise ValueError("campaign_repeat_state_invalid")
            for item in sorted(path.rglob("*")):
                if item.is_symlink() or not (item.is_dir() or item.is_file()):
                    raise ValueError("campaign_repeat_state_invalid")
                if item.is_file():
                    total += item.stat().st_size
                    if len(entries) >= 10000 or total > 536870912:
                        raise ValueError("campaign_repeat_state_invalid")
                    entries.append({"path": str(item.relative_to(path)), "sha256": file_digest(item)})
            return entries
        if run_index == 1:
            initial = inspect_directory(campaign)
            if backup.exists() or backup.is_symlink():
                raise ValueError("campaign_repeat_state_invalid")
            if campaign.exists():
                shutil.copytree(campaign, backup)
            else:
                backup.mkdir(mode=0o700)
            if inspect_directory(backup) != initial:
                raise ValueError("campaign_repeat_state_invalid")
        else:
            if not backup.is_dir() or backup.is_symlink():
                raise ValueError("campaign_repeat_state_invalid")
            initial = inspect_directory(backup)
            inspect_directory(campaign)
            if campaign.exists():
                shutil.rmtree(campaign)
            shutil.copytree(backup, campaign)
            if inspect_directory(campaign) != initial:
                raise ValueError("campaign_repeat_state_invalid")
        result["campaign_start_sha256"] = stable_digest(initial)
        result["campaign_state_replayed"] = True

    def verify_analysis_receipt(metadata, expected_sha, expected_rows):
        receipt = metadata.get("analysis_receipt")
        provenance = metadata.get("provenance", {})
        if not isinstance(receipt, dict) or receipt.get("schema_version") != 1:
            raise ValueError("analysis_receipt_unproven")
        digest = stable_digest(receipt)
        eligibility = receipt.get("training_eligibility", {})
        if not isinstance(eligibility, dict):
            raise ValueError("analysis_receipt_unproven")
        source, eligible, excluded = [eligibility.get(key) for key in
            ("source_records", "eligible_records", "excluded_records")]
        scored = receipt.get("scored_records")
        matrix_rows = [row.get("rows") for row in result["resource_trace"] if row.get("phase") == "features_ready"]
        precision = receipt.get("solvent_fraction_precision", {})
        if (metadata.get("analysis_receipt_sha256") != digest
                or provenance.get("analysis_receipt_sha256") != digest
                or receipt.get("source_data_sha256") != expected_sha
                or any(type(value) is not int or value < 0 for value in (source, eligible, excluded, scored))
                or source != eligible + excluded or not 0 < scored <= eligible
                or (expected_rows is not None and source != expected_rows)
                or receipt.get("analysis_records") != eligible
                or eligibility.get("selection_used_outcomes") is not False
                or eligibility.get("raw_records_preserved") is not True
                or not isinstance(provenance.get("training_ids"), list)
                or len(provenance["training_ids"]) != scored
                or matrix_rows != [scored]
                or not isinstance(precision, dict) or precision.get("source_records_modified") is not False):
            raise ValueError("analysis_receipt_unproven")
        result.update(analysis_receipt_sha256=digest, analysis_receipt_verified=True, analysis_source_records=source,
            analysis_eligible_records=eligible, analysis_excluded_records=excluded,
            analysis_scored_records=scored)
        for source_key, report_key in (("rows_reconciled", "analysis_fraction_rows_derived"),
                                       ("fraction_cells_reconciled", "analysis_fraction_cells_derived")):
            value = precision.get(source_key)
            if type(value) is not int or value < 0:
                raise ValueError("analysis_receipt_unproven")
            result[report_key] = value

    def current_default_policy():
        # Import constants only. Scientific model imports stay in subprocesses.
        import config
        if (config.BO_DEFAULT_SURROGATE != "rf_mi" or config.BO_DEFAULT_ACQUISITION != "lfbo"
                or type(config.BO_BATCH_SIZE) is not int or config.BO_BATCH_SIZE != 3
                or config.BO_DIVERSITY_LAMBDA != 0.3 or config.BO_TAIL_WEIGHT_ENABLED is not False
                or config.BO_LFBO_GAMMA != 0.15 or config.BO_LFBO_ADAPTIVE_GAMMA is not False):
            raise ValueError("current_defaults_config_mismatch")
        return {
            "surrogate": config.BO_DEFAULT_SURROGATE, "acquisition": config.BO_DEFAULT_ACQUISITION,
            "batch_strategy": "diverse_greedy", "batch_size": config.BO_BATCH_SIZE,
            "diversity_lambda": config.BO_DIVERSITY_LAMBDA, "acquisition_representation": "surrogate",
            "interactive_spread_calibration": False,
            "score_weight_policy": {"enabled": False, "effective_alpha": 0.0,
                "configured_alpha": float(config.BO_TAIL_WEIGHT_ALPHA),
                "threshold": float(config.BO_TAIL_WEIGHT_THRESHOLD),
                "min_frequency": float(config.BO_TAIL_WEIGHT_MIN_FREQ)},
            "lfbo_policy": {"gamma": config.BO_LFBO_GAMMA, "adaptive_gamma": False,
                            "zero_utility_policy": "equal_priority"},
        }

    def prepare_replay(saved_request, replay_options):
        arguments = saved_request.get("args")
        if not isinstance(arguments, dict) or arguments.get("bo_acquisition") not in {"lfbo", "lfbo_ssl"}:
            raise ValueError("source_request_acquisition_unsupported")
        source_mode = arguments["bo_acquisition"]
        replay_args = dict(arguments)
        defaults = replay_options.get("use_current_defaults", False)
        if type(defaults) is not bool:
            raise ValueError("invalid_current_defaults_option")
        if defaults and (replay_options.get("authorized_restart") or "replay_acquisition" in replay_options):
            raise ValueError("current_defaults_conflict_with_replay")
        if "replay_acquisition" in replay_options:
            if replay_options["replay_acquisition"] != "lfbo" or not (replay_options.get("smoke_only") is True or replay_options.get("authorized_restart") is True):
                raise ValueError("invalid_replay_acquisition")
            replay_args["bo_acquisition"] = "lfbo"
        metadata = {}
        if defaults:
            policy = current_default_policy()
            overrides = {
                "bo_surrogate": policy["surrogate"], "bo_acquisition": policy["acquisition"],
                "bo_batch_strategy": policy["batch_strategy"], "bo_batch_size": policy["batch_size"],
                "bo_diversity_lambda": policy["diversity_lambda"], "bo_ranking_target": False,
            }
            # Only these non-chemical policy fields change. Reports never echo
            # arbitrary saved values, targets, campaign names or constraints.
            choices = {"bo_surrogate": {"rf_mi", "rf_cl_mi", "rf_cl_only", "xgb_mi", "xgb_cl_mi", "xgb_cl_only"},
                       "bo_acquisition": {"lfbo", "lfbo_ssl"},
                       "bo_batch_strategy": {"diverse_greedy", "constant_liar", "kriging_believer"}}
            records = []
            for key, value in overrides.items():
                old = arguments.get(key)
                if key in choices:
                    safe_old = old if isinstance(old, str) and old in choices[key] else None
                elif key == "bo_ranking_target":
                    safe_old = old if type(old) is bool else None
                else:
                    safe_old = old if type(old) in (int, float) and math.isfinite(old) and 0 <= old <= 10000 else None
                records.append({"parameter": key, "source": safe_old, "effective": value,
                                "changed": type(old) is not type(value) or old != value})
                replay_args[key] = value
            metadata.update(use_current_defaults=True, default_overrides=records,
                            copied_target_constraints_preserved=all(replay_args[key] == value for key, value in arguments.items() if key not in overrides))
        effective_mode = replay_args["bo_acquisition"]
        return replay_args, {"source_acquisition": source_mode, "effective_acquisition": effective_mode,
                             "acquisition_overridden": source_mode != effective_mode, **metadata}

    def require_classifier_route(smoke, expected_mode):
        labels = smoke.get("acquisition_labels", {})
        observed, positive = labels.get("observed_rows"), labels.get("positive_rows")
        if expected_mode not in {"lfbo", "lfbo_ssl"} or labels.get("mode") != expected_mode or type(labels.get("fallback_ei")) is not int or labels["fallback_ei"] != 0 or type(observed) is not int or type(positive) is not int or not 0 < positive < observed:
            raise ValueError("nondegenerate_acquisition_required")
        sequence = [row["phase"] for row in smoke["resource_trace"]]
        required = ["acquisition_classifier_fit", "acquisition_classifier_predict", "acquisition_ready"]
        if expected_mode == "lfbo_ssl": required.insert(0, "acquisition_matrix_prepare")
        cursor = -1
        for phase in required:
            try: cursor = sequence.index(phase, cursor + 1)
            except ValueError: raise ValueError("acquisition_classifier_path_missing") from None

    def inspect_exported_rows(rows, batch_size):
        ranks, recipes, priorities = [], [], []
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("incorrect_batch_size")
        for row in rows:
            priority = float(row["acquisition_value"])
            if not math.isfinite(priority) or not 0 <= priority <= 1: raise ValueError("nonfinite_recommendation")
            priorities.append(priority)
            rank = row.get("batch_rank", "").strip()
            if not rank or rank.lower() == "nan": continue
            number = float(rank)
            if not math.isfinite(number) or not number.is_integer(): raise ValueError("incorrect_batch_size")
            ranks.append(int(number))
            recipe = row.get("recipe_id", "").strip()
            if not recipe or recipe.lower() == "nan": raise ValueError("invalid_distinct_batch")
            recipes.append(recipe)
            if (not all(math.isfinite(float(row[key])) for key in ("pxrd_predicted", "uncertainty"))
                    or float(row["uncertainty"]) < 0):
                raise ValueError("nonfinite_recommendation")
        if len(rows) < batch_size or sorted(ranks) != list(range(1, batch_size + 1)):
            raise ValueError("incorrect_batch_size")
        if len(set(recipes)) != batch_size: raise ValueError("invalid_distinct_batch")
        return {"exported_rows": len(rows), "distinct_batch": True,
                "finite_selected_scores": True, "exported_priorities_zero": all(value == 0.0 for value in priorities)}

    def inspect_full_candidate_pool(metadata, smoke):
        full_count = metadata.get("recipe_count")
        exported_count = smoke.get("exported_rows")
        measured = [row.get("rows") for row in smoke.get("resource_trace", [])
                    if row.get("phase") == "candidate_features_ready"]
        if (type(full_count) is not int or full_count < 1
                or type(exported_count) is not int or not 0 < exported_count <= full_count
                or measured != [full_count]):
            raise ValueError("candidate_pool_count_unproven")
        return full_count

    def require_actual_route(smoke, metadata, expected_mode, *, allow_equal_utility=False):
        acquisition = metadata.get("acquisition") if isinstance(metadata, dict) else None
        fallback = metadata.get("acq_fallback") if isinstance(metadata, dict) else None
        if (not isinstance(acquisition, dict) or not {"requested_method", "effective_method", "fallback_reason", "status", "degeneracy_reason", "zero_utility_policy"} <= set(acquisition)
                or acquisition.get("requested_method") != expected_mode
                or acquisition.get("effective_method") != expected_mode or acquisition.get("fallback_reason") is not None
                or not isinstance(fallback, dict) or not {"triggered", "primary", "final", "reason"} <= set(fallback) or fallback.get("triggered") is not False
                or fallback.get("primary") != expected_mode or fallback.get("final") != expected_mode
                or fallback.get("reason") is not None):
            raise ValueError("actual_acquisition_metadata_invalid")
        labels = smoke.get("acquisition_labels", {})
        observed, positive = labels.get("observed_rows"), labels.get("positive_rows")
        if (type(observed) is not int or observed <= 0 or type(positive) is not int
                or labels.get("mode") != expected_mode or type(labels.get("fallback_ei")) is not int or labels["fallback_ei"] != 0
                or type(acquisition.get("observed_rows")) is not int or acquisition["observed_rows"] != observed
                or type(acquisition.get("positive_rows")) is not int or acquisition["positive_rows"] != positive
                or smoke.get("distinct_batch") is not True or smoke.get("finite_selected_scores") is not True):
            raise ValueError("actual_acquisition_metadata_invalid")
        if expected_mode == "lfbo" and (
                acquisition.get("formula_version") != "song2022-ei-author-7d3364d-maximize-v1"
                or acquisition.get("source_url") != "https://github.com/lfbo-ml/lfbo/blob/7d3364dd0eeab5ac2cfcfcb17c02473d89146195/model.py"
                or type(acquisition.get("negative_reference_rows")) is not int or acquisition["negative_reference_rows"] != observed
                or acquisition.get("weight_normalization") != "positive_mean_then_equal_class_mass_then_total_mean"):
            raise ValueError("actual_acquisition_metadata_invalid")
        if positive == 0 and allow_equal_utility is True and expected_mode == "lfbo":
            phases = [row["phase"] for row in smoke.get("resource_trace", [])]
            if (acquisition.get("status") != "degenerate" or acquisition.get("degeneracy_reason") != "no_positive_utility"
                    or acquisition.get("zero_utility_policy") != "equal_priority"
                    or acquisition.get("tie_policy") != "seeded_selection_among_equal_priorities"
                    or smoke.get("exported_priorities_zero") is not True or "acquisition_ready" not in phases
                    or any(phase in phases for phase in ("acquisition_classifier_fit", "acquisition_classifier_predict"))):
                raise ValueError("equal_utility_route_invalid")
            return {"acquisition_route_verified": True, "actual_acquisition_route": "equal_priority", "full_classifier_path": False}
        # This original gate remains mandatory for every positive-utility run.
        require_classifier_route(smoke, expected_mode)
        if acquisition.get("status") != "fitted" or acquisition.get("degeneracy_reason") is not None:
            raise ValueError("actual_acquisition_metadata_invalid")
        return {"acquisition_route_verified": True, "actual_acquisition_route": "classifier", "full_classifier_path": True}

    def require_current_policy(metadata):
        policy = current_default_policy()
        settings = metadata.get("provenance", {}).get("settings", {})
        if not isinstance(settings, dict): raise ValueError("current_defaults_policy_unproven")
        for key, expected in policy.items():
            if json.dumps(settings.get(key), sort_keys=True) != json.dumps(expected, sort_keys=True):
                raise ValueError("current_defaults_policy_unproven")
        for key in ("score_weight_policy", "lfbo_policy"):
            if json.dumps(metadata.get(key), sort_keys=True) != json.dumps(policy[key], sort_keys=True):
                raise ValueError("current_defaults_policy_unproven")
        acquisition = metadata.get("acquisition", {})
        expected_representation = "surrogate" if acquisition.get("status") == "degenerate" else "fitted_surrogate_feature_pipeline"
        if (acquisition.get("gamma") != policy["lfbo_policy"]["gamma"] or acquisition.get("zero_utility_policy") != "equal_priority"
                or acquisition.get("representation") != expected_representation):
            raise ValueError("current_defaults_policy_unproven")
        return policy

    def lfbo_probe_source():
        # Synthetic observations only. A separate process releases imports such
        # as torch before AppTest and the actual recommendation worker coexist.
        return r'''
import contextlib
import io
import json
with contextlib.redirect_stdout(io.StringIO()):
    import numpy as np
    from bo_core import LFBOAcquisition
    from lfbo_reference import published_lfbo_design

    def check(condition):
        if not bool(condition): raise AssertionError("published_lfbo_probe_failed")

    def forbid_ei(*args, **kwargs):
        raise AssertionError("unexpected_ei_fallback")

    y = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9], dtype=float)
    gamma = 0.25
    threshold = -np.quantile(-y, gamma)
    positive = np.flatnonzero(y > threshold)
    total = len(y) + len(positive)
    improvement = y[positive] - threshold
    # Independent closed form of the authors' two normalizations.
    expected_weights = np.r_[total * improvement / (2 * improvement.sum()),
                             np.full(len(y), total / (2 * len(y)))]
    expected_rows = np.r_[positive, np.arange(len(y))]
    expected_labels = np.r_[np.ones(len(positive), dtype=int), np.zeros(len(y), dtype=int)]
    acquisition = LFBOAcquisition(gamma=gamma, random_state=42, adaptive_gamma=False,
                                  representation="raw", zero_utility_policy="equal_priority")
    acquisition.fallback_ei.score = forbid_ei
    for design in (published_lfbo_design(y, gamma), acquisition._training_design(y, gamma)):
        rows, labels, weights, meta = design
        check(np.array_equal(rows, expected_rows) and np.array_equal(labels, expected_labels))
        check(np.allclose(weights, expected_weights, rtol=1e-14, atol=1e-14))
        check(np.isclose(weights[labels == 1].sum(), total / 2) and np.isclose(weights[labels == 0].sum(), total / 2))
        check(meta["negative_reference_rows"] == len(y) and meta["positive_rows"] == 2)
        check(meta["formula_version"] == "song2022-ei-author-7d3364d-maximize-v1")
        check(meta["source_url"] == "https://github.com/lfbo-ml/lfbo/blob/7d3364dd0eeab5ac2cfcfcb17c02473d89146195/model.py")
        check(meta["weight_normalization"] == "positive_mean_then_equal_class_mass_then_total_mean")
    X = np.column_stack([np.arange(len(y)), np.arange(len(y)) % 3, y / 9])
    candidates = X[[0, 5, 8, 10, 11]]
    original_fit = acquisition.clf.fit
    def checked_fit(features, labels, *, sample_weight):
        check(np.array_equal(features, X[expected_rows].astype(np.float32)))
        check(np.array_equal(labels, expected_labels) and np.allclose(sample_weight, expected_weights, rtol=1e-14, atol=1e-14))
        return original_fit(features, labels, sample_weight=sample_weight)
    acquisition.clf.fit = checked_fit
    priorities = acquisition.score(X, y, candidates)
    check(np.array_equal(acquisition.clf.classes_, [0, 1]) and len(acquisition.clf.estimators_) == 100)
    check(priorities.shape == (len(candidates),) and np.isfinite(priorities).all())
    check(np.all((priorities >= 0) & (priorities <= 1)) and np.any(priorities > 0))
    check(acquisition.metadata_["status"] == "fitted" and acquisition.metadata_["positive_rows"] == 2)
    check(acquisition.metadata_["requested_method"] == "lfbo" and acquisition.metadata_["effective_method"] == "lfbo")
    check(acquisition.metadata_["fallback_reason"] is None and acquisition.effective_method_ == "lfbo")

    tied_y = np.full(len(y), 8.0)
    zero = LFBOAcquisition(gamma=0.15, random_state=42, adaptive_gamma=False,
                          representation="raw", zero_utility_policy="equal_priority")
    zero.fallback_ei.score = forbid_ei
    for rows, labels, weights, meta in (published_lfbo_design(tied_y, 0.15), zero._training_design(tied_y, 0.15)):
        check(np.array_equal(rows, np.arange(len(y))) and np.array_equal(labels, np.zeros(len(y), dtype=int)))
        check(np.array_equal(weights, np.ones(len(y))) and meta["positive_rows"] == 0 and meta["negative_reference_rows"] == len(y))
    zero_priorities = zero.score(X, tied_y, candidates)
    check(np.array_equal(zero_priorities, np.zeros(len(candidates))) and np.isfinite(zero_priorities).all())
    check(not hasattr(zero.clf, "classes_") and zero.effective_method_ == "lfbo")
    check(zero.metadata_["status"] == "degenerate" and zero.metadata_["degeneracy_reason"] == "no_positive_utility")
    check(zero.metadata_["zero_utility_policy"] == "equal_priority" and zero.metadata_["fallback_reason"] is None)
    check(zero.metadata_["requested_method"] == "lfbo" and zero.metadata_["effective_method"] == "lfbo")
    check(zero.metadata_["tie_policy"] == "seeded_selection_among_equal_priorities")
print(json.dumps({"schema_version": 1, "nondegenerate_design": True,
    "nondegenerate_classifier": True, "zero_utility_design": True,
    "zero_utility_equal_priority": True, "no_ei_fallback": True}, sort_keys=True))
'''

    def run_lfbo_probes():
        try:
            completed = subprocess.run([sys.executable, "-c", lfbo_probe_source()],
                capture_output=True, text=True, timeout=60, check=False, cwd="/app")
            if completed.returncode != 0 or len(completed.stdout) > 4096:
                raise ValueError("lfbo_probe_failed")
            proof = json.loads(completed.stdout)
            expected = {"schema_version": 1, "nondegenerate_design": True,
                "nondegenerate_classifier": True, "zero_utility_design": True,
                "zero_utility_equal_priority": True, "no_ei_fallback": True}
            if not isinstance(proof, dict) or json.dumps(proof, sort_keys=True) != json.dumps(expected, sort_keys=True):
                raise ValueError("lfbo_probe_failed")
        except (subprocess.TimeoutExpired, OSError, ValueError, TypeError):
            raise ValueError("lfbo_probe_failed") from None
        return {"lfbo_probes_passed": True, "lfbo_probes": {**proof, "subprocess_exit_verified": True}}

    def cpu_counters():
        import os
        from pathlib import Path
        counters = {"cpu_cgroup_throttle_available": False, "cpu_cgroup_quota_available": False}
        try:
            values = next(line for line in Path("/proc/stat").read_text().splitlines() if line.startswith("cpu ")).split()[1:9]
            ticks = [int(value) for value in values]
            if len(ticks) == 8:
                hz = os.sysconf("SC_CLK_TCK")
                counters.update(vm_cpu_total_seconds=sum(ticks) / hz,
                                vm_cpu_steal_seconds=ticks[7] / hz,
                                vm_cpu_iowait_seconds=ticks[4] / hz)
        except (OSError, ValueError, StopIteration): pass
        for stat_path, quota_path, period_path in (("/sys/fs/cgroup/cpu.stat", "/sys/fs/cgroup/cpu.max", None), ("/sys/fs/cgroup/cpu/cpu.stat", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us"), ("/sys/fs/cgroup/cpu,cpuacct/cpu.stat", "/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us")):
            try:
                values = dict(line.split() for line in Path(stat_path).read_text().splitlines())
                for key in ("usage_usec", "nr_periods", "nr_throttled", "throttled_usec"):
                    if values.get(key, "").isdecimal(): counters["cpu_cgroup_" + key] = int(values[key])
                if values.get("throttled_time", "").isdecimal(): counters["cpu_cgroup_throttled_usec"] = int(values["throttled_time"]) / 1000
                counters["cpu_cgroup_throttle_available"] = "cpu_cgroup_throttled_usec" in counters
                try:
                    quota = Path(quota_path).read_text().split()
                    period = int(Path(period_path).read_text()) if period_path else int(quota[1])
                    counters["cpu_cgroup_quota_available"] = True
                    counters["cpu_cgroup_quota_unlimited"] = quota[0] in ("max", "-1")
                    counters["cpu_cgroup_period_usec"] = period
                    if quota[0].isdecimal(): counters["cpu_cgroup_quota_usec"] = int(quota[0])
                except (OSError, ValueError, IndexError): pass
                break
            except (OSError, ValueError): continue
        return counters
    def diagnose(lines):
        for line in lines[-400:]:
            if line.startswith("[acquisition_labels] "):
                labels = dict(re.findall(r"([a-z_]+)=([A-Za-z0-9_.-]+)", line))
                if labels.get("mode") in {"lfbo", "lfbo_ssl"}:
                    safe_labels = {"mode": labels["mode"]}
                    for key in ("observed_rows", "positive_rows"):
                        value = labels.get(key, "")
                        if re.fullmatch(r"[0-9]{1,10}", value): safe_labels[key] = int(value)
                    if labels.get("fallback_ei") in {"0", "1"}: safe_labels["fallback_ei"] = int(labels["fallback_ei"])
                    result["acquisition_labels"] = safe_labels
            if "[recommend_resource]" in line:
                fields = dict(re.findall(r"([a-z_]+)=([A-Za-z0-9_.-]+)", line))
                if fields.get("phase") in resource_phases:
                    result["resource_phase"] = fields["phase"]
                    event = {"phase": fields["phase"]}
                    for key in ("rss_mib", "peak_mib", "rows", "columns"):
                        raw = fields.get(key, "")
                        if re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,3})?", raw):
                            result["resource_" + key] = event[key] = float(raw) if "." in raw else int(raw)
                    stamp = fields.get("time", "")
                    if re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,3})?", stamp):
                        elapsed = float(stamp) - wall_start
                        identity = (fields["phase"], stamp)
                        if -5 <= elapsed <= int(request["timeout_seconds"]) + 180 and identity not in resource_seen and len(result["resource_trace"]) < 40:
                            resource_seen.add(identity)
                            event["elapsed_seconds"] = round(max(0.0, elapsed), 3)
                            result["resource_trace"].append(event)
            trace = re.match(r'^\s*File "(/app/[^"\n]+)", line ([0-9]{1,8}),', line)
            if trace and trace[1][5:] in source_paths:
                result["traceback_file"] = Path(trace[1]).name
                result["traceback_line"] = int(trace[2])
            error = re.match(r"^([A-Za-z][A-Za-z0-9_]*):", line)
            if error and error[1] in exception_types: result["exception_type"] = error[1]
    def sample_worker(force=False):
        nonlocal last_sample, profile_size, profile_pending
        elapsed = time.monotonic() - start
        if not job or (not force and elapsed - last_sample < 30): return
        last_sample = elapsed
        process = bo_runner._PROCESSES.get(job)
        if process is not None:
            try:
                stat = Path(f"/proc/{process.pid}/stat").read_text().rsplit(")", 1)[1].split()
                cpu = (int(stat[11]) + int(stat[12])) / os.sysconf("SC_CLK_TCK")
                memory = {}
                for line in Path(f"/proc/{process.pid}/status").read_text().splitlines():
                    key, _, raw = line.partition(":")
                    if key in {"VmRSS", "VmHWM"}: memory[key] = int(raw.split()[0])
                sample = {"elapsed_seconds": round(elapsed, 2), "cpu_seconds": round(cpu, 2), "rss_kib": memory.get("VmRSS", 0), "peak_rss_kib": memory.get("VmHWM", 0)}
                limits = cpu_counters()
                sample.update(limits); result.update(limits)
                result["worker_cpu_seconds_last_sample"] = sample["cpu_seconds"]
                result["worker_rss_kib_last_sample"] = sample["rss_kib"]
                result["worker_peak_rss_kib"] = max(result.get("worker_peak_rss_kib", 0), sample["peak_rss_kib"])
                if len(result["worker_samples"]) < 64: result["worker_samples"].append(sample)
            except (OSError, ValueError, IndexError): pass
        profile = bo_runner.job_directory(job) / "profile.log"
        try:
            size = profile.stat().st_size
            if size == profile_size: return
            position = max(profile_size if size > profile_size else 0, size - 262144)
            discontinuity = position != profile_size
            if discontinuity: profile_pending = b""
            with profile.open("rb") as handle:
                handle.seek(position)
                raw = handle.read(262144)
            profile_size = position + len(raw)
            if discontinuity and position: raw = raw.partition(b"\n")[2]
            lines = (profile_pending + raw).split(b"\n")
            profile_pending = lines.pop()[-262144:]
            for line in lines:
                try: record = json.loads(line)
                except (ValueError, UnicodeError): continue
                if not isinstance(record, dict) or type(record.get("time")) not in (int, float): continue
                sample_time = record["time"] - wall_start
                if not math.isfinite(sample_time) or not -5 <= sample_time <= int(request["timeout_seconds"]) + 180: continue
                frames = []
                if not isinstance(record.get("frames"), list): continue
                for frame in record["frames"][:10000]:
                    if not isinstance(frame, dict): continue
                    name, number = frame.get("filename"), frame.get("lineno")
                    if not isinstance(name, str) or len(name) > 500 or type(number) is not int or not 1 <= number <= 100000000: continue
                    if name.startswith("/app/") and name[5:] in source_paths:
                        filename = Path(name).name
                    else:
                        filename = name.rsplit("/site-packages/", 1)[-1]
                        pattern = r"(?:morfeus|sklearn|scipy|numpy|torch|transformers|requests|urllib3|rdkit|pandas|mendeleev|sqlalchemy)/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_.-]+\.py"
                        if not re.fullmatch(pattern, filename) or ".." in filename.split("/"): continue
                    frames.append({"file": filename, "line": number})
                if frames and len(result["stack_samples"]) < 64:
                    result["stack_samples"].append({"elapsed_seconds": round(max(0.0, sample_time), 2), "frames": frames[-64:]})
        except OSError: pass
    try:
        os.chdir("/app"); sys.path.insert(0, "/app")
        result["libconeangle_available"] = importlib.util.find_spec("libconeangle") is not None
        for name in ("data", "checkpoints", "docs"):
            target = Path("/data") / name
            if not target.is_dir():
                raise ValueError("snapshot_directory_missing")
            path = Path("/app") / name
            if path.is_symlink(): path.unlink()
            elif path.exists(): shutil.rmtree(path)
            path.symlink_to(target, target_is_directory=True)
        os.environ["COMPASS_JOB_DIR"] = "/data/checkpoints/repair-smoke-jobs/" + namespace
        os.environ["COMPASS_PROFILE"] = "1"
        if "run_index" in request:
            preserve_campaign_state()
        # Read the original request only inside the disposable snapshot copy.
        # Reuse copied chemistry and constraints. A reviewed current-defaults
        # manifest overrides only the named model/selection policy fields.
        if "restart_owner" in request:
            restart_owner = request["restart_owner"]
            if not isinstance(restart_owner, str) or not re.fullmatch(r"[a-f0-9]{32}", restart_owner) or request.get("authorized_restart") is not True:
                raise ValueError("source_request_invalid")
            pin_path = Path("/data/backups") / ("recommend-restart-" + restart_owner) / "operation.json"
            if pin_path.is_symlink() or not pin_path.is_file() or pin_path.stat().st_size > 262144:
                raise ValueError("source_request_invalid")
            pin = json.loads(pin_path.read_bytes())
            if not isinstance(pin, dict) or pin.get("owner") != restart_owner or not isinstance(pin.get("request"), dict):
                raise ValueError("source_request_invalid")
            latest = (pin["started_at"], pin["request"])
            saved_request = latest[1]
        else:
            original_jobs = Path("/data/checkpoints/jobs")
            if not original_jobs.is_dir() or original_jobs.is_symlink():
                raise ValueError("source_request_missing")
            latest = None
            with os.scandir(original_jobs) as entries:
                for count, entry in enumerate(entries, 1):
                    if count > 1000: raise ValueError("source_request_scan_limit")
                    if not re.fullmatch(r"[a-f0-9]{32}", entry.name) or not entry.is_dir(follow_symlinks=False): continue
                    directory = Path(entry.path)
                    state_path, request_path = directory / "status.json", directory / "request.json"
                    if any(path.is_symlink() or not path.is_file() or path.stat().st_size > 262144 for path in (state_path, request_path)):
                        raise ValueError("source_request_invalid")
                    state, saved = json.loads(state_path.read_bytes()), json.loads(request_path.read_bytes())
                    if not isinstance(state, dict) or not isinstance(saved, dict): raise ValueError("source_request_invalid")
                    if saved.get("kind") != "recommend": continue
                    stamp = state.get("started_at")
                    if type(stamp) not in (int, float) or not math.isfinite(stamp): raise ValueError("source_request_invalid")
                    if latest is None or stamp > latest[0]: latest = (stamp, saved)
            if latest is None: raise ValueError("source_request_missing")
            saved_request = latest[1]
        replay_args, replay_metadata = prepare_replay(saved_request, request)
        result.update(replay_metadata)
        result["request_sha256"] = stable_digest(replay_args)
        if "expected_input_sha256" in request:
            from config import DATA_FILE_PATH
            expected = request["expected_input_sha256"]
            if not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected):
                raise ValueError("input_identity_unproven")
            input_path = (Path("/app") / (replay_args.get("data") or DATA_FILE_PATH)).resolve()
            if not input_path.is_relative_to(Path("/data")) or not input_path.is_file():
                raise ValueError("input_identity_unproven")
            result["raw_input_sha256_start"] = file_digest(input_path)
            if result["raw_input_sha256_start"] != expected:
                raise ValueError("input_identity_unproven")
            result["input_identity_verified"] = True
        sample_machine_memory()
        batch_size = replay_args.get("bo_batch_size")
        if type(batch_size) is not int or not 1 <= batch_size <= 10000:
            raise ValueError("source_request_invalid")
        result.update(request_replayed=True, request_age_seconds=round(max(0, time.time() - latest[0]), 3),
                      request_batch_size=batch_size, fixture_selected=True)
        del saved_request, latest; gc.collect()
        result.update(run_lfbo_probes())
        from streamlit.testing.v1 import AppTest
        from app.services import bo_runner
        page = "/app/app/pages/2_Recommend.py"
        app = AppTest.from_file(page, default_timeout=30).run()
        if app.exception: raise ValueError("ui_exception")
        if request.get("validate_cancellation") is True:
            cancellation_start = time.monotonic()
            stopped = bo_runner.start_job("recommend", dict(replay_args))
            if not stopped.job_id: raise ValueError("cancellation_validation_failed")
            cancellation_deadline = time.monotonic() + 45
            while time.monotonic() < cancellation_deadline:
                state = json.loads((bo_runner.job_directory(stopped.job_id) / "status.json").read_bytes())
                if state and state.get("pid") and state.get("process_token"): break
                time.sleep(0.2)
            else: raise ValueError("cancellation_validation_failed")
            app.query_params["job"] = stopped.job_id
            app.run()
            if app.exception: raise ValueError("ui_exception")
            # Exercise the requested control, service and real Fly kernel together.
            stop_buttons = [button for button in app.button if button.label == "Stop calculation"]
            if len(stop_buttons) != 1 or stop_buttons[0].disabled:
                raise ValueError("cancellation_validation_failed")
            stop_buttons[0].click().run()
            if app.exception: raise ValueError("ui_exception")
            while time.monotonic() < cancellation_deadline:
                stopped = bo_runner.load_job(stopped.job_id)
                if stopped and not stopped.running: break
                time.sleep(0.2)
            if not stopped or stopped.running or not stopped.cancelled or stopped.result is not None:
                raise ValueError("cancellation_validation_failed")
            with bo_runner.compute_state_guard(): pass
            result.update(cancellation_verified=True, cancellation_seconds=round(time.monotonic() - cancellation_start, 3))
            app = AppTest.from_file(page, default_timeout=30).run()
            if app.exception: raise ValueError("ui_exception")
        # The durable service accepts the full saved request. AppTest then
        # reconnects exactly as a browser refresh does, keeping the UI parent.
        cpu_start = cpu_counters()
        launched = bo_runner.start_job("recommend", replay_args)
        job = launched.job_id
        del replay_args
        if not job: raise ValueError("job_reference_missing")
        app.query_params["job"] = job
        app.run()
        if app.exception: raise ValueError("ui_exception")
        deadline = time.monotonic() + int(request["timeout_seconds"])
        phases = {"Starting...", "Loading data...", "Loading features...", "Featurizing dataset...", "Building feature catalog...", "Fitting surrogate...", "Starting recommendation...", "Generating candidate pool...", "Sampling candidate pool...", "Scoring candidates...", "Selecting batch...", "Finalizing recommendations...", "Computing calibration...", "Working...", "Done", "Failed"}
        phases |= set(bo_runner._RESOURCE_PHASES.values())
        while time.monotonic() < deadline:
            status = bo_runner.load_job(job)
            if status is None: raise ValueError("job_record_missing")
            bo_runner.refresh_status(status)
            verify_supervised_worker(status)
            diagnose(status.log)
            sample_worker()
            sample_machine_memory()
            result["phase"] = status.phase if status.phase in phases else "Working..."
            space = os.statvfs("/tmp"); minimum_free = min(minimum_free, space.f_bavail * space.f_frsize)
            if not status.running: break
            app.run()
            if app.exception: raise ValueError("ui_exception")
            time.sleep(5)
        else:
            sample_worker(force=True)
            result["error_category"] = "recommendation_timeout"
            return result
        result["worker_exit_code"] = status.exit_code
        result["recommendation_seconds"] = round(status.elapsed_seconds, 2)
        if status.error:
            error = status.error.lower()
            result["error_category"] = "memory_failure" if "memory" in error or "sigkill" in error or "137" in error else "worker_failed"
            return result
        process = bo_runner._PROCESSES.get(job)
        if process is not None: process.wait(timeout=10)
        csv_path = Path(status.result["csv_path"])
        if not csv_path.resolve().is_relative_to(Path("/data")):
            raise ValueError("result_outside_copy")
        # Paths and digests stay in private runner state. After a real Machine
        # stop/start, the lifecycle gate checks these same exported bytes.
        result["exported_csv_path"] = str(csv_path.resolve())
        result["exported_csv_sha256"] = file_digest(csv_path)
        with csv_path.open(newline="") as handle:
            exported = list(csv.DictReader(handle))
        result.update(inspect_exported_rows(exported, batch_size))
        result["exported_scientific_sha256"] = stable_digest([
            {key: value for key, value in row.items() if key != "request_id"}
            for row in exported])
        del exported
        recovered = AppTest.from_file(page, default_timeout=30)
        recovered.query_params["job"] = job
        recovered.run()
        if recovered.exception or recovered.session_state["rec_csv"] != str(csv_path) or not any(item.value == "Recommendations" for item in recovered.subheader):
            raise ValueError("ui_recovery_failed")
        fallback = status.result.get("meta", {}).get("acq_fallback")
        names = {"lfbo", "lfbo_ssl", "ei", "ucb", "pi", "consensus", "random"}
        if isinstance(fallback, dict) and type(fallback.get("triggered")) is bool and fallback.get("primary") in names and fallback.get("final") in names:
            result.update(requested_acquisition=fallback["primary"], final_acquisition=fallback["final"],
                          fallback_triggered=fallback["triggered"])
            chain = fallback.get("chain")
            if isinstance(chain, list) and 1 <= len(chain) <= 8 and all(isinstance(item, dict) and item.get("name") in names for item in chain):
                result["acquisition_chain"] = [item["name"] for item in chain]
        metadata = status.result.get("meta", {})
        result["candidate_pool_rows"] = inspect_full_candidate_pool(metadata, result)
        pool_digest = metadata.get("candidate_pool_sha256")
        if isinstance(pool_digest, str) and re.fullmatch(r"[a-f0-9]{64}", pool_digest):
            result["candidate_pool_sha256"] = pool_digest
        result["effective_settings_sha256"] = stable_digest(metadata.get("provenance", {}).get("settings", {}))
        if input_path is not None:
            result["raw_input_sha256_end"] = file_digest(input_path)
            result["input_unchanged"] = result["raw_input_sha256_end"] == result["raw_input_sha256_start"]
            result["worker_input_identity_verified"] = metadata.get("provenance", {}).get("data_sha256") == result["raw_input_sha256_start"]
            if result["input_unchanged"] is not True or result["worker_input_identity_verified"] is not True:
                raise ValueError("input_identity_unproven")
            verify_analysis_receipt(metadata, result["raw_input_sha256_start"], request.get("expected_input_rows"))
        result.update(require_actual_route(result, metadata, result["effective_acquisition"],
                                          allow_equal_utility=request.get("use_current_defaults") is True))
        if request.get("use_current_defaults") is True:
            result["current_default_policy"] = require_current_policy(metadata)
            result["current_defaults_policy_verified"] = True
        result.update(ok=True, error_category=None, recommendations=batch_size, ui_recovery=True)
        return result
    except Exception as exc:
        if type(exc).__name__ in exception_types: result["exception_type"] = type(exc).__name__
        known = {"snapshot_directory_missing", "source_request_missing", "source_request_invalid", "source_request_scan_limit", "source_request_acquisition_unsupported", "invalid_replay_acquisition", "nondegenerate_acquisition_required", "acquisition_classifier_path_missing", "ui_exception", "ui_launch_disabled", "job_reference_missing", "job_record_missing", "result_outside_copy", "incorrect_batch_size", "nonfinite_recommendation", "ui_recovery_failed", "cancellation_validation_failed", "invalid_current_defaults_option", "current_defaults_conflict_with_replay", "current_defaults_config_mismatch", "current_defaults_policy_unproven", "invalid_distinct_batch", "actual_acquisition_metadata_invalid", "equal_utility_route_invalid", "lfbo_probe_failed", "input_identity_unproven", "analysis_receipt_unproven", "campaign_repeat_state_invalid", "candidate_pool_count_unproven"}
        known |= {"supervised_runtime_identity_changed", "supervised_session_state_unproven", "supervised_web_health_failed"}
        result["error_category"] = exc.args[0] if exc.args and isinstance(exc.args[0], str) and exc.args[0] in known else "smoke_exception"
        return result
    finally:
        result["elapsed_seconds"] = round(time.monotonic() - start, 2)
        sample_machine_memory()
        cpu_end = cpu_counters()
        if "cpu_start" in locals():
            for key in ("vm_cpu_total_seconds", "vm_cpu_steal_seconds", "vm_cpu_iowait_seconds",
                        "cpu_cgroup_usage_usec", "cpu_cgroup_nr_periods", "cpu_cgroup_nr_throttled", "cpu_cgroup_throttled_usec"):
                if key in cpu_start and key in cpu_end and cpu_end[key] >= cpu_start[key]:
                    result[key + "_delta"] = cpu_end[key] - cpu_start[key]
        if input_path is not None:
            try:
                result["raw_input_sha256_end"] = file_digest(input_path)
                result["input_unchanged"] = result["raw_input_sha256_end"] == result.get("raw_input_sha256_start")
                if result["input_unchanged"] is not True:
                    result.update(ok=False, error_category="input_identity_unproven")
            except OSError:
                result.update(ok=False, input_unchanged=False, error_category="input_identity_unproven")
        result["worker_peak_rss_kib"] = max(result.get("worker_peak_rss_kib", 0), int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss))
        result["parent_peak_rss_kib"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        result["scratch_bytes_used_peak"] = max(0, initial_free - minimum_free)
        for name, path in (("cgroup_current_bytes", "/sys/fs/cgroup/memory.current"), ("cgroup_peak_bytes", "/sys/fs/cgroup/memory.peak")):
            try:
                value = Path(path).read_text().strip()
                if value.isdecimal(): result[name] = int(value)
            except OSError: pass
        for events_path in ("/sys/fs/cgroup/memory.events", "/sys/fs/cgroup/memory/memory.oom_control"):
            try:
                counters = dict(line.split() for line in Path(events_path).read_text().splitlines())
                if counters.get("oom_kill", "").isdecimal():
                    result["oom_kill_count"] = int(counters["oom_kill"])
                    break
            except (OSError, ValueError):
                pass
        try:
            counters = {line.split(":", 1)[0]: line.split(":", 1)[1].split()[0] for line in Path("/proc/meminfo").read_text().splitlines()}
            result["memory_total_kib"] = int(counters["MemTotal"])
            result["memory_available_kib"] = int(counters["MemAvailable"])
        except (OSError, ValueError, KeyError): pass
        sys.stdout.flush(); sys.stderr.flush()
        os.dup2(saved_out, 1); os.dup2(saved_err, 2); os.close(saved_out); os.close(saved_err)


def remote_restart(request):
    """Pin, fence and replay one authorized request without exporting its contents."""
    import hashlib
    import json
    import os
    from pathlib import Path
    import re
    import signal
    import sys
    import time

    owner = request.get("owner")
    if not isinstance(owner, str) or not re.fullmatch(r"[a-f0-9]{32}", owner):
        raise ValueError("invalid_restart_owner")
    root = Path("/data/checkpoints/jobs")
    backup = Path("/data/backups") / ("recommend-restart-" + owner)
    record_path = backup / "operation.json"
    fence = root / "deployment.json"
    if root.is_symlink() or not root.is_dir() or backup.is_symlink() or backup.parent.is_symlink():
        raise ValueError("unsafe_restart_directory")
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()

    def read_json(path):
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 262144:
            raise ValueError("invalid_restart_record")
        value = json.loads(path.read_bytes())
        if not isinstance(value, dict): raise ValueError("invalid_restart_record")
        return value

    def write_json(path, value):
        temporary = path.with_name(path.name + ".tmp-" + owner)
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(descriptor, "w") as handle:
                json.dump(value, handle, sort_keys=True); handle.flush(); os.fsync(handle.fileno())
            os.replace(temporary, path)
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try: os.fsync(directory_fd)
            finally: os.close(directory_fd)
        finally:
            temporary.unlink(missing_ok=True)

    def request_digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def job_names():
        names = []
        with os.scandir(root) as entries:
            for count, entry in enumerate(entries, 1):
                if count > 1000: raise ValueError("restart_job_scan_limit")
                if not re.fullmatch(r"[a-f0-9]{32}", entry.name): continue
                if not entry.is_dir(follow_symlinks=False): raise ValueError("invalid_restart_record")
                names.append(entry.name)
        return sorted(names)

    def identity(pid):
        if type(pid) is not int or not 0 < pid < 2**31: return None
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
            return {"token": boot + ":" + fields[19], "state": fields[0],
                    "pgid": int(fields[2]), "session": int(fields[3])}
        except FileNotFoundError: return None

    def owns_compute_lock(pid):
        lock = root / "compute.lock"
        if lock.is_symlink() or not lock.is_file(): return False
        stat = lock.stat()
        for line in Path("/proc/locks").read_text().splitlines():
            fields = line.split()
            if len(fields) < 6 or fields[1:4] != ["FLOCK", "ADVISORY", "WRITE"] or fields[4] != str(pid): continue
            try:
                device_major, device_minor, inode = fields[5].split(":")
                if (int(device_major, 16), int(device_minor, 16), int(inode)) == (os.major(stat.st_dev), os.minor(stat.st_dev), stat.st_ino): return True
            except ValueError: continue
        return False

    def check_original(record):
        if job_names() != [record["job_id"]]: raise ValueError("original_job_set_changed")
        directory = root / record["job_id"]
        current, saved = read_json(directory / "status.json"), read_json(directory / "request.json")
        if request_digest(saved) != record["request_sha256"] or saved != record["request"]:
            raise ValueError("original_request_changed")
        process = identity(record["pid"])
        if record["boot_id"] != boot or not process or process["token"] != record["process_token"] or process["state"] in {"Z", "X"} or process["pgid"] != record["pid"] or process["session"] != record["pid"]:
            raise ValueError("original_process_changed")
        if current.get("kind") != "recommend" or current.get("running") is not True or current.get("pid") != record["pid"] or current.get("process_token") != record["process_token"] or current.get("started_at") != record["started_at"] or current.get("result") is not None or current.get("finished_at") is not None:
            raise ValueError("original_job_changed")
        if not owns_compute_lock(record["pid"]): raise ValueError("original_compute_lock_missing")
        return process

    def remove_own_fence():
        if not fence.exists(): return
        marker = read_json(fence)
        if marker.get("owner") != owner: raise ValueError("deployment_fence_owner_changed")
        fence.unlink()

    action = request.get("action")
    if action == "pin":
        if record_path.exists() or fence.exists(): raise ValueError("restart_already_prepared")
        names = job_names()
        if len(names) != 1: raise ValueError("original_job_selection_ambiguous")
        directory = root / names[0]
        status, saved = read_json(directory / "status.json"), read_json(directory / "request.json")
        arguments = saved.get("args")
        if saved.get("kind") != "recommend" or not isinstance(arguments, dict) or arguments.get("bo_acquisition") != "lfbo_ssl" or type(arguments.get("bo_batch_size")) is not int or not 1 <= arguments["bo_batch_size"] <= 10000:
            raise ValueError("original_request_unsupported")
        record = {"schema_version": 1, "owner": owner, "job_id": names[0], "request": saved,
                  "request_sha256": request_digest(saved), "pid": status.get("pid"),
                  "process_token": status.get("process_token"), "started_at": status.get("started_at"),
                  "boot_id": boot, "pause_intent": False, "paused": False, "restarted_as": None}
        check_original(record)
        backup.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        backup.mkdir(mode=0o700)
        write_json(record_path, record); os.sync()
        return {"pinned": True, "source_acquisition": "lfbo_ssl", "request_batch_size": arguments["bo_batch_size"]}

    record = read_json(record_path)
    if record.get("schema_version") != 1 or record.get("owner") != owner or not re.fullmatch(r"[a-f0-9]{32}", str(record.get("job_id", ""))) or request_digest(record.get("request")) != record.get("request_sha256"):
        raise ValueError("invalid_restart_record")
    if action == "check":
        check_original(record)
        return {"original_identity_verified": True, "original_compute_lock_verified": True}
    if action == "fence":
        check_original(record)
        if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
            raise ValueError("safe_pause_unavailable")
        descriptor = os.pidfd_open(record["pid"], 0)
        try:
            check_original(record)
            if fence.exists(): raise ValueError("deployment_fence_exists")
            write_json(fence, {"owner": owner})
            record["pause_intent"] = True; write_json(record_path, record)
            signal.pidfd_send_signal(descriptor, signal.SIGSTOP)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                process = identity(record["pid"])
                if process and process["token"] == record["process_token"] and process["state"] in {"T", "t"}: break
                time.sleep(0.05)
            else: raise ValueError("original_pause_failed")
            check_original(record)
            record["paused"] = True; write_json(record_path, record); os.sync()
            return {"original_paused": True, "original_compute_lock_verified": True, "admission_fenced": True}
        except BaseException:
            process = identity(record["pid"])
            if record["boot_id"] == boot and process and process["token"] == record["process_token"]:
                signal.pidfd_send_signal(descriptor, signal.SIGCONT)
            remove_own_fence()
            record.update(paused=False, pause_intent=False); write_json(record_path, record)
            raise
        finally: os.close(descriptor)
    if action == "release":
        if record["boot_id"] == boot and record.get("pause_intent"):
            process = identity(record["pid"])
            if process and process["token"] == record["process_token"] and process["state"] in {"T", "t"}:
                descriptor = os.pidfd_open(record["pid"], 0)
                try:
                    confirmed = identity(record["pid"])
                    if confirmed and confirmed["token"] == record["process_token"]:
                        signal.pidfd_send_signal(descriptor, signal.SIGCONT)
                finally: os.close(descriptor)
        remove_own_fence()
        record.update(paused=False, pause_intent=False); write_json(record_path, record)
        return {"restart_fence_released": True}
    if action != "replay": raise ValueError("invalid_restart_action")
    original_process = identity(record["pid"])
    if boot == record["boot_id"] or original_process and original_process["token"] == record["process_token"]:
        raise ValueError("original_reboot_not_verified")
    if not record.get("restart_linked") and read_json(fence).get("owner") != owner: raise ValueError("deployment_fence_owner_changed")
    os.chdir("/app"); sys.path.insert(0, "/app")
    os.environ["COMPASS_JOB_DIR"] = str(root)
    os.environ["COMPASS_DEPLOYMENT_OWNER"] = owner
    from filelock import FileLock
    from app.services import bo_runner
    with FileLock(str(backup / "operation.lock"), timeout=0):
        record = read_json(record_path)
        old_directory = root / record["job_id"]
        with FileLock(str(old_directory / "status.lock"), timeout=0):
            old = read_json(old_directory / "status.json")
            if old.get("result") is not None: raise ValueError("original_completed_result_preserved")
            if old.get("started_at") != record["started_at"] or old.get("process_token") != record["process_token"]:
                raise ValueError("original_job_changed")
            if old.get("cancelled") is not True:
                old.update(running=False, cancelled=True, cancel_requested=True, phase="Cancelled", finished_at=time.time(), result=None, error=None, cancel_error=None)
                write_json(old_directory / "status.json", old)
        arguments = dict(record["request"]["args"]); arguments["bo_acquisition"] = "lfbo"
        names = job_names()
        new_jobs = [name for name in names if name != record["job_id"]]
        if record.get("restarted_as"):
            new_id = record["restarted_as"]
            if new_jobs != [new_id]: raise ValueError("restart_job_set_changed")
        elif new_jobs:
            if len(new_jobs) != 1: raise ValueError("restart_job_set_changed")
            new_id = new_jobs[0]
            saved = read_json(root / new_id / "request.json")
            if saved != {"kind": "recommend", "args": arguments}: raise ValueError("restart_job_set_changed")
        else:
            launched = bo_runner.start_job("recommend", arguments)
            new_id = launched.job_id
            if not isinstance(new_id, str) or not re.fullmatch(r"[a-f0-9]{32}", new_id): raise ValueError("restart_launch_failed")
        if read_json(root / new_id / "request.json") != {"kind": "recommend", "args": arguments}:
            raise ValueError("restart_request_changed")
        record["restarted_as"] = new_id; write_json(record_path, record)
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            status = bo_runner.load_job(new_id)
            if status is None: raise ValueError("restart_launch_failed")
            current = read_json(root / new_id / "status.json")
            if not status.running:
                if status.error or status.cancelled or not isinstance(status.result, dict) or not current.get("process_token"):
                    raise ValueError("restart_launch_failed")
                break
            process = identity(current.get("pid"))
            if process and current.get("process_token") == process["token"] and process["state"] not in {"Z", "X"}: break
            time.sleep(0.5)
        else: raise ValueError("restart_identity_timeout")
        bo_runner.link_restarted_job(record["job_id"], new_id)
        remove_own_fence()
        record.update(paused=False, pause_intent=False, restart_linked=True, restarted_at=time.time())
        write_json(record_path, record); os.sync()
        return {"restarted": True, "source_acquisition": "lfbo_ssl", "effective_acquisition": "lfbo",
                "request_preserved": True, "original_linked": True, "worker_identity_verified": True,
                "request_batch_size": arguments["bo_batch_size"]}


def remote_watch_restart(request):
    """Watch the private replacement; return only bounded operational metadata."""
    import csv
    import json
    import math
    import os
    from pathlib import Path
    import re
    import sys
    import time

    owner = request.get("owner")
    if not isinstance(owner, str) or not re.fullmatch(r"[a-f0-9]{32}", owner): raise ValueError("invalid_restart_owner")
    timeout = request.get("timeout_seconds", 1200)
    if type(timeout) is not int or not 60 <= timeout <= 1800: raise ValueError("invalid_restart_timeout")
    record_path = Path("/data/backups") / ("recommend-restart-" + owner) / "operation.json"
    if record_path.is_symlink() or not record_path.is_file() or record_path.stat().st_size > 262144: raise ValueError("invalid_restart_record")
    record = json.loads(record_path.read_bytes())
    job = record.get("restarted_as")
    if record.get("owner") != owner or not isinstance(job, str) or not re.fullmatch(r"[a-f0-9]{32}", job): raise ValueError("invalid_restart_record")
    old_stdout, old_stderr = os.dup(1), os.dup(2)
    fd = os.open(record_path.parent / "replay-watch.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.dup2(fd, 1); os.dup2(fd, 2); os.close(fd)
    started = time.monotonic()
    result = {"ok": False, "terminal": False, "requested_acquisition": "lfbo", "error_category": "replay_watch_timeout", "resource_trace": []}
    phases = {"load_features", "features_ready", "fit_surrogate", "surrogate_ready", "catalog_ready", "search_space_ready", "neighborhood_select", "neighborhood_ready", "target_features", "target_features_ready", "sample_candidates", "candidates_ready", "candidate_featurization", "candidate_features_ready", "surrogate_predictions_ready", "acquisition_matrix_prepare", "acquisition_classifier_fit", "acquisition_classifier_predict", "acquisition_ready"}
    seen = set()
    try:
        os.chdir("/app"); sys.path.insert(0, "/app")
        os.environ["COMPASS_JOB_DIR"] = "/data/checkpoints/jobs"
        from app.services import bo_runner
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status = bo_runner.load_job(job)
            if status is None: raise ValueError("restart_record_missing")
            for line in status.log[-400:]:
                if "[recommend_resource]" not in line: continue
                fields = dict(re.findall(r"([a-z_]+)=([A-Za-z0-9_.-]+)", line))
                phase, stamp = fields.get("phase"), fields.get("time", "")
                if phase not in phases or not re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,3})?", stamp): continue
                key = (phase, stamp)
                elapsed = float(stamp) - status.started_at
                if key in seen or not -5 <= elapsed <= 86400 or len(result["resource_trace"]) >= 40: continue
                seen.add(key)
                event = {"phase": phase, "elapsed_seconds": round(max(0.0, elapsed), 3)}
                for name in ("rss_mib", "peak_mib", "rows", "columns"):
                    value = fields.get(name, "")
                    if re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,3})?", value): event[name] = float(value) if "." in value else int(value)
                result["resource_trace"].append(event)
            if not status.running: break
            time.sleep(3)
        else:
            result["still_running"] = True
            result["elapsed_seconds"] = round(status.elapsed_seconds, 2)
            return result
        result["terminal"] = True
        result["still_running"] = False
        result["elapsed_seconds"] = round(status.elapsed_seconds, 2)
        if status.error or status.cancelled or not isinstance(status.result, dict):
            result["error_category"] = "replay_failed"
            return result
        csv_path = Path(status.result.get("csv_path", ""))
        if not csv_path.is_file() or not csv_path.resolve().is_relative_to(Path("/data")):
            raise ValueError("result_outside_volume")
        expected = record["request"]["args"]["bo_batch_size"]
        count, ranks = 0, []
        with csv_path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                count += 1
                value = row.get("batch_rank", "").strip()
                if not value or value.lower() == "nan": continue
                rank = float(value)
                if not rank.is_integer() or not all(math.isfinite(float(row[key])) for key in ("pxrd_predicted", "uncertainty", "acquisition_value")):
                    raise ValueError("invalid_replay_recommendations")
                ranks.append(int(rank))
        if count < expected or sorted(ranks) != list(range(1, expected + 1)):
            raise ValueError("invalid_replay_recommendations")
        fallback = status.result.get("meta", {}).get("acq_fallback")
        names = {"lfbo", "lfbo_ssl", "ei", "ucb", "pi", "consensus", "random"}
        if isinstance(fallback, dict) and type(fallback.get("triggered")) is bool and fallback.get("primary") in names and fallback.get("final") in names:
            chain = fallback.get("chain")
            if isinstance(chain, list) and 1 <= len(chain) <= 8 and all(isinstance(item, dict) and item.get("name") in names for item in chain):
                result.update(requested_acquisition=fallback["primary"], final_acquisition=fallback["final"],
                              fallback_triggered=fallback["triggered"], acquisition_chain=[item["name"] for item in chain])
        from streamlit.testing.v1 import AppTest
        recovered = AppTest.from_file("/app/app/pages/2_Recommend.py", default_timeout=30)
        recovered.query_params["job"] = record["job_id"]
        recovered.run()
        if recovered.exception or recovered.session_state["rec_csv"] != str(csv_path) or not any(item.value == "Recommendations" for item in recovered.subheader):
            raise ValueError("replay_ui_recovery_failed")
        result.update(ok=True, error_category=None, recommendations=expected, candidate_pool_rows=count, ui_recovery=True)
        return result
    except Exception as exc:
        codes = {"restart_record_missing", "result_outside_volume", "invalid_replay_recommendations", "replay_ui_recovery_failed"}
        result["error_category"] = exc.args[0] if exc.args and isinstance(exc.args[0], str) and exc.args[0] in codes else "replay_watch_failed"
        return result
    finally:
        result["watch_seconds"] = round(time.monotonic() - started, 2)
        sys.stdout.flush(); sys.stderr.flush()
        os.dup2(old_stdout, 1); os.dup2(old_stderr, 2); os.close(old_stdout); os.close(old_stderr)


def ssh(machine_id, function, payload, *, timeout=60):
    if not re.fullmatch(r"[a-f0-9]{6,32}", machine_id):
        raise RepairError("invalid_machine_id")
    program = inspect.getsource(function)
    program += "\nimport json, sys\ntry:\n    result=" + function.__name__ + "(json.loads(sys.stdin.buffer.read(4194305)))\n"
    program += "    print(" + repr(MARKER) + "+json.dumps(result))\nexcept Exception:\n    sys.exit(1)\n"
    raw = capture(["flyctl", "ssh", "console", "-a", APP, "--machine", machine_id, "-q", "-C", "python -I -B -c " + shlex.quote(program)], input_bytes=json.dumps(payload).encode(), timeout=timeout)
    lines = [line[len(MARKER):] for line in raw.decode().splitlines() if line.startswith(MARKER)]
    if len(lines) != 1: raise RepairError("invalid_remote_response")
    return json.loads(lines[0])


def source_state(probe, manifest):
    hashes = probe["hashes"]
    if ("docker-entrypoint.sh" in hashes
            and (hashes["docker-entrypoint.sh"] is None
                 or probe.get("runtime_entrypoint_sha256") != hashes["docker-entrypoint.sh"])):
        raise RepairError("runtime_entrypoint_mismatch")
    if all(hashes.get(row["path"]) == row["after_sha256"] for row in manifest["files"]): return "after"
    if all(hashes.get(row["path"]) == row["before_sha256"] for row in manifest["files"]): return "before"
    raise RepairError("live_source_hash_mismatch")


def require_idle_production(probe):
    """Fail closed on live or uncertain compute jobs; never edits job state."""
    jobs = probe.get("jobs")
    if not isinstance(jobs, dict) or jobs.get("scan_complete") is not True:
        raise RepairError("production_job_guard_incomplete")
    if type(jobs.get("active_jobs")) is not int or type(jobs.get("uncertain_jobs")) is not int:
        raise RepairError("production_job_guard_incomplete")
    if jobs["active_jobs"] or jobs["uncertain_jobs"]:
        emit("production_update_blocked", active_jobs=jobs["active_jobs"], uncertain_jobs=jobs["uncertain_jobs"])
        raise RepairError("production_compute_job_active")


def report_smoke_exit(machine_id):
    """Allowlisted machine exit evidence after an interrupted SSH probe."""
    try:
        machine = api("GET", "/machines/" + machine_id)
        result = {"metadata_available": True}
        states = {"created", "starting", "started", "stopping", "stopped", "suspended", "destroying", "destroyed"}
        if machine.get("state") in states: result["machine_state"] = machine["state"]
        for event in machine.get("events", [])[:40]:
            request = event.get("request") or {}
            value = (request.get("MonitorEvent") or {}).get("exit_event") or request.get("exit_event")
            if not isinstance(value, dict): continue
            for key in ("exit_code", "guest_exit_code", "signal", "guest_signal"):
                if type(value.get(key)) is int: result[key] = value[key]
            if type(value.get("oom_killed")) is bool: result["oom_killed"] = value["oom_killed"]
            break
        emit("smoke_machine_exit", **result)
    except Exception:
        emit("smoke_machine_exit", metadata_available=False)


def wait_for(fetch, predicate, *, seconds=180):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = fetch()
        if predicate(value): return value
        time.sleep(5)
    raise RepairError("wait_timeout")


def newest_snapshot(volume_id):
    snapshots = api("GET", "/volumes/" + volume_id + "/snapshots")
    ready = [row for row in snapshots if row.get("status") == "created" and row.get("id")]
    if not ready: raise RepairError("verified_snapshot_missing")
    selected = max(ready, key=lambda row: row.get("created_at", ""))
    created = datetime.fromisoformat(selected["created_at"].replace("Z", "+00:00"))
    if created < datetime.now(timezone.utc) - timedelta(hours=36):
        raise RepairError("backup_snapshot_too_old")
    return selected


def fresh_snapshot(volume_id):
    old_ids = {row["id"] for row in api("GET", "/volumes/" + volume_id + "/snapshots")}
    api("POST", "/volumes/" + volume_id + "/snapshots", {})
    return wait_for(lambda: api("GET", "/volumes/" + volume_id + "/snapshots"),
        lambda rows: any(row.get("id") not in old_ids and row.get("status") == "created" for row in rows), seconds=300)


def public_repair_inputs(plan):
    """Read the reviewed public working tree, never the deployed source."""
    repaired = {}
    for name in plan["changed_paths"]:
        path = ROOT / name
        if any(parent.is_symlink() for parent in (path, *path.parents) if parent != ROOT and ROOT in parent.parents):
            raise RepairError("unsafe_public_source_path")
        if not path.is_file() or path.stat().st_size > 2 * 1024 * 1024:
            raise RepairError("invalid_public_source_file")
        repaired[name] = path.read_bytes()
    identity = {"plan": plan, "public_files": {name: hashlib.sha256(data).hexdigest() for name, data in repaired.items()}}
    repair_id = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return repaired, repair_id


def image_probe(reference, paths):
    program = inspect.getsource(remote_probe)
    program += "\nimport json,sys\nprint(json.dumps(remote_probe(json.loads(sys.stdin.buffer.read(65537)))))\n"
    raw = capture(["docker", "run", "--rm", "-i", "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=64", "--memory=128m", "--cpus=1", "--entrypoint", "python", reference, "-I", "-B", "-c", program], input_bytes=json.dumps({"paths": paths}).encode(), timeout=90)
    result = json.loads(raw)
    hashes = result.get("hashes", {})
    if set(hashes) != set(paths) or any(value is not None and (not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value)) for value in hashes.values()):
        raise RepairError("invalid_image_probe")
    return result


def runtime_manifest(plan, before, after, repair_id):
    """Generate private runtime guards; these never enter the public repository."""
    paths = plan["paths"]
    if set(before) != set(paths) or set(after) != set(paths) or any(value is None for value in after.values()):
        raise RepairError("image_source_missing")
    changed = {name for name in paths if before[name] != after[name]}
    if changed != set(plan["changed_paths"]):
        raise RepairError("unexpected_image_source_changes")
    return {"repair_id": repair_id, "files": [{"path": name, "before_sha256": before[name], "after_sha256": after[name]} for name in paths]}


def build_candidate(plan, image_ref, state, live_probe):
    digest = image_ref.get("digest", "")
    if image_ref.get("registry") != "registry.fly.io" or image_ref.get("repository") != APP or not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
        raise RepairError("invalid_live_image_digest")
    base = "registry.fly.io/" + APP + "@" + digest
    state["baseline_image"] = base
    tag = "registry.fly.io/" + APP + ":repair-" + state["owner"]
    repaired, repair_id = public_repair_inputs(plan)
    capture(["flyctl", "auth", "docker"], timeout=60)
    capture(["docker", "pull", base], timeout=900)
    if production_profile(plan) is not None:
        entrypoint = json.loads(capture(["docker", "image", "inspect", "--format", "{{json .Config.Entrypoint}}", base]))
        if entrypoint != ["/usr/local/bin/docker-entrypoint.sh"]:
            raise RepairError("unreviewed_image_entrypoint")
    base_probe = image_probe(base, plan["paths"])
    if base_probe["hashes"] != live_probe["hashes"]:
        raise RepairError("live_source_differs_from_pinned_image")
    if "docker-entrypoint.sh" in plan["changed_paths"]:
        if any(probe.get("runtime_entrypoint_sha256") != probe["hashes"].get("docker-entrypoint.sh")
               or probe.get("runtime_entrypoint_sha256") is None for probe in (base_probe, live_probe)):
            raise RepairError("runtime_entrypoint_mismatch")
    if base_probe.get("repair_id") == repair_id and live_probe.get("repair_id") == repair_id:
        manifest = {"repair_id": repair_id, "files": [{"path": name, "before_sha256": value, "after_sha256": value} for name, value in base_probe["hashes"].items()]}
        state["candidate_image"] = base
        state["runtime_manifest"] = manifest
        save_state(state)
        return base, manifest, True
    with tempfile.TemporaryDirectory(dir=os.environ["RUNNER_TEMP"], prefix="compass-build-") as directory:
        context = Path(directory)
        (context / "compass-repair.json").write_text(json.dumps(plan))
        (context / "public-repair-id").write_text(repair_id + "\n")
        (context / "baseline").mkdir(); (context / "repaired").mkdir()
        baseline_paths = set(capture(["git", "ls-tree", "-r", "--name-only", plan["baseline_commit"], "--", *plan["changed_paths"]], cwd=ROOT).decode().splitlines())
        if not baseline_paths <= set(plan["changed_paths"]): raise RepairError("unexpected_public_baseline_paths")
        for name in plan["changed_paths"]:
            updated = context / "repaired" / name; updated.parent.mkdir(parents=True, exist_ok=True)
            updated.write_bytes(repaired[name])
            if name in baseline_paths:
                original = context / "baseline" / name; original.parent.mkdir(parents=True, exist_ok=True)
                original.write_bytes(capture(["git", "show", plan["baseline_commit"] + ":" + name], cwd=ROOT))
        shutil.copyfile(ROOT / "scripts/apply_compass_repair.py", context / "apply_compass_repair.py")
        dockerfile = "ARG BASE_IMAGE\nFROM ${BASE_IMAGE}\nCOPY compass-repair.json apply_compass_repair.py public-repair-id /repair/\nCOPY baseline/ /repair/baseline/\nCOPY repaired/ /repair/repaired/\n"
        if "docker-entrypoint.sh" in plan["changed_paths"]:
            dockerfile += "RUN test ! -L /usr/local/bin/docker-entrypoint.sh && cmp -s /app/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh\n"
        dockerfile += "RUN python -I -B /repair/apply_compass_repair.py /app /repair/baseline /repair/repaired /repair/compass-repair.json\n"
        if "docker-entrypoint.sh" in plan["changed_paths"]:
            dockerfile += "RUN install -m 0755 /app/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh\n"
        (context / "Dockerfile").write_text(dockerfile)
        capture(["docker", "build", "--build-arg", "BASE_IMAGE=" + base, "--tag", tag, str(context)], timeout=900)
    candidate_probe = image_probe(tag, plan["paths"])
    if candidate_probe.get("repair_id") != repair_id: raise RepairError("candidate_repair_identity_missing")
    if ("docker-entrypoint.sh" in plan["changed_paths"]
            and candidate_probe.get("runtime_entrypoint_sha256") != candidate_probe["hashes"].get("docker-entrypoint.sh")):
        raise RepairError("runtime_entrypoint_mismatch")
    manifest = runtime_manifest(plan, base_probe["hashes"], candidate_probe["hashes"], repair_id)
    state["runtime_manifest"] = manifest; save_state(state)
    capture(["docker", "push", tag], timeout=900)
    inspected = json.loads(capture(["docker", "image", "inspect", tag]))
    references = inspected[0].get("RepoDigests", [])
    reference = next((value for value in references if value.startswith("registry.fly.io/" + APP + "@sha256:")), None)
    if not reference or not re.fullmatch(re.escape("registry.fly.io/" + APP + "@sha256:") + r"[a-f0-9]{64}", reference):
        raise RepairError("candidate_digest_missing")
    state["candidate_image"] = reference; save_state(state)
    return reference, manifest, False


def wait_health(machine_id, manifest, *, seconds=180):
    deadline = time.monotonic() + seconds
    paths = [row["path"] for row in manifest["files"]]
    while time.monotonic() < deadline:
        try:
            machine = api("GET", "/machines/" + machine_id)
            if machine.get("state") == "started":
                probe = ssh(machine_id, remote_probe, {"paths": paths, "health": True}, timeout=30)
                if probe.get("health") and source_state(probe, manifest) == "after": return
        except RepairError:
            pass
        time.sleep(5)
    raise RepairError("production_health_failed")


def require_runtime_capabilities(probe):
    capabilities = probe.get("capabilities")
    if (not isinstance(capabilities, dict)
            or capabilities.get("streamlit_version") != "1.58.0"
            or capabilities.get("server_backend") != "starlette"
            or any(capabilities.get(name) is not True for name in
                   ("javascript_html", "route_factory", "session_states", "supported"))):
        raise RepairError("unsupported_streamlit_runtime")
    return {key: capabilities[key] for key in ("streamlit_version", "server_backend",
            "javascript_html", "route_factory", "session_states", "supported")}


def require_runtime_started(probe, *, previous_run=None):
    require_runtime_capabilities(probe)
    current, sessions = probe.get("current"), probe.get("session_state")
    if (not isinstance(current, dict) or not isinstance(sessions, dict)
            or not isinstance(current.get("run_id"), str)
            or not re.fullmatch(r"[a-f0-9]{32}", current["run_id"])
            or current["run_id"] == previous_run
            or type(current.get("started_at")) not in (int, float)
            or not math.isfinite(current["started_at"])
            or any(type(current.get(key)) is not int or current[key] <= 0
                   for key in ("server_pid", "supervisor_pid"))
            or current.get("idle_timeout_seconds") != STAGED_IDLE_TIMEOUT_SECONDS
            or sessions.get("run_id") != current["run_id"]
            or sessions.get("pid") != current.get("server_pid")
            or sessions.get("ready") is not True or sessions.get("connected") is not False):
        raise RepairError("staging_runtime_start_unproven")
    return current["run_id"]


def stage_runtime_config(state, machine, *, default_job_directory=False):
    """Only the owned, cordoned snapshot clone can receive a test timeout."""
    config = machine.get("config", {})
    mounts = config.get("mounts", [])
    if (machine.get("id") != state.get("smoke_machine")
            or machine.get("id") == state.get("production_id")
            or config.get("metadata", {}).get(OWNER_KEY) != state["owner"]
            or config.get("image") != state["candidate_image"]
            or config.get("services", []) != [] or config.get("checks", {}) != {}
            or len(mounts) != 1 or mounts[0].get("path") != "/data"
            or mounts[0].get("volume") != state["smoke_volume"]
            or mounts[0].get("volume") == state["production_volume"]
            or {key: config.get("guest", {}).get(key) for key in IDLE_GUEST} != IDLE_GUEST
            or config.get("env", {}).get("COMPASS_REPAIR_SMOKE") != state["owner"]):
        raise RepairError("staging_runtime_ownership_failed")
    updated = copy.deepcopy(config)
    updated["init"] = {}
    updated["restart"] = {"policy": "on-failure", "max_retries": 3}
    updated["env"]["COMPASS_IDLE_TIMEOUT_SECONDS"] = str(STAGED_IDLE_TIMEOUT_SECONDS)
    if default_job_directory:
        updated["env"].pop("COMPASS_JOB_DIR", None)
    else:
        updated["env"]["COMPASS_JOB_DIR"] = "/data/checkpoints/repair-smoke-jobs/" + state["owner"] + "-run2"
    return updated


def start_staging_runtime(state, manifest):
    machine_id = state["smoke_machine"]
    capabilities = require_runtime_capabilities(ssh(machine_id, remote_idle_runtime, {"owner": state["owner"]}, timeout=60))
    emit("staging_runtime_capabilities_verified", **capabilities)
    current = api("GET", "/machines/" + machine_id)
    updated = stage_runtime_config(state, current)
    state["lifecycle_job_directory"] = updated["env"]["COMPASS_JOB_DIR"]
    state["validated_streamlit_version"] = capabilities["streamlit_version"]
    save_state(state)
    api("POST", "/machines/" + machine_id,
        {"config": updated, "current_version": current["instance_id"], "skip_service_registration": True})
    wait_health(machine_id, manifest)
    probe = ssh(machine_id, remote_idle_runtime, {"owner": state["owner"], "receipts": True}, timeout=60)
    state["lifecycle_run_id"] = require_runtime_started(probe)
    state["lifecycle_started_at"] = probe["current"]["started_at"]
    save_state(state)
    emit("staging_real_server_started", web_health=True, idle_timeout_seconds=STAGED_IDLE_TIMEOUT_SECONDS)


def require_supervised_smoke(smoke):
    if (any(smoke.get(key) is not True for key in
            ("supervised_no_browser_sessions", "supervised_web_health",
             "supervised_run_identity_verified", "detached_worker_outlived_idle_timeout"))
            or type(smoke.get("supervised_runtime_samples")) is not int
            or smoke["supervised_runtime_samples"] < 2
            or type(smoke.get("recommendation_seconds")) not in (int, float)
            or not math.isfinite(smoke["recommendation_seconds"])
            or smoke["recommendation_seconds"] <= STAGED_IDLE_TIMEOUT_SECONDS):
        raise RepairError("staging_detached_worker_protection_unproven")


def require_clean_machine_stop(machine, *, not_before):
    def reject(category, code="staging_idle_exit_not_clean"):
        # Categories are fixed literals. Never expose raw event/config/error data.
        emit("staging_idle_exit_diagnostic", category=category)
        raise RepairError(code)

    if machine.get("state") != "stopped":
        reject("machine_not_stopped", "staging_idle_stop_unproven")
    events = machine.get("events", [])
    if not isinstance(events, list):
        reject("invalid_event_collection")
    for event in events[:40]:
        if not isinstance(event, dict):
            reject("invalid_event")
        request = event.get("request")
        request = {} if request is None else request
        if not isinstance(request, dict):
            reject("invalid_request")
        monitor = request.get("MonitorEvent")
        monitor = {} if monitor is None else monitor
        if not isinstance(monitor, dict):
            reject("invalid_monitor_event")
        values = [value for value in (monitor.get("exit_event"), request.get("exit_event")) if value is not None]
        if not values:
            continue
        canonical = []
        # fly-go MachineExitEvent omits successful zero/false fields, but
        # always emits exited_at. The run-specific durable receipt separately
        # proves the supervisor intended a clean idle shutdown.
        for value in values:
            if not isinstance(value, dict):
                reject("invalid_exit_event")
            try:
                stamp = datetime.fromisoformat(value["exited_at"].replace("Z", "+00:00"))
                if stamp.tzinfo is None or stamp.year < 2020:
                    raise ValueError()
            except (KeyError, AttributeError, ValueError, TypeError):
                reject("invalid_exit_timestamp")
            if stamp.timestamp() < not_before:
                reject("exit_before_current_run")
            fields = {key: value.get(key, 0) for key in ("exit_code", "guest_exit_code")}
            signals = {key: value.get(key, 0) for key in ("signal", "guest_signal")}
            flags = {key: value.get(key, False) for key in ("oom_killed", "requested_stop", "restarting")}
            if any(type(number) is not int or number != 0 for number in fields.values()):
                reject("nonzero_or_invalid_exit_code")
            # Observed Fly normal exits use -1 for an unsignaled process.
            # Zero/omitted is the equivalent fly-go representation. Positive
            # signals and every other value remain rejected.
            if any(type(number) is not int or number not in (-1, 0) for number in signals.values()):
                reject("termination_signal_or_invalid_signal")
            if any(flag is not False for flag in flags.values()):
                reject("nonfalse_or_invalid_exit_flag")
            canonical.append((stamp, fields, dict.fromkeys(signals, 0), flags))
        if any(value != canonical[0] for value in canonical[1:]):
            reject("conflicting_exit_envelopes", "staging_idle_exit_disagreement")
        return
    reject("exit_event_missing", "staging_idle_exit_missing")


def require_idle_receipt(receipt, run_id):
    if (not isinstance(receipt, dict) or receipt.get("run_id") != run_id
            or receipt.get("reason") != "idle" or receipt.get("exit_code") != 0
            or receipt.get("server_exit_code") != 0
            or receipt.get("signal") is not None
            or receipt.get("idle_timeout_seconds") != STAGED_IDLE_TIMEOUT_SECONDS
            or any(type(receipt.get(name)) not in (int, float) or not math.isfinite(receipt[name])
                   for name in ("started_at", "stopped_at"))
            or receipt["stopped_at"] - receipt["started_at"] < STAGED_IDLE_TIMEOUT_SECONDS):
        raise RepairError("staging_idle_receipt_unproven")


def release_staging_lifecycle_lease(state, *, phase):
    nonce = state.get("smoke_lease_nonce")
    if not nonce:
        return
    machine_id = state["smoke_machine"]
    if machine_id == state["production_id"]:
        raise RepairError("staging_runtime_ownership_failed")
    response = lifecycle_api(phase, "read_lease", "GET", "/machines/" + machine_id + "/lease")
    lease = response.get("data") or {}
    if lease.get("nonce") and lease["nonce"] != nonce:
        raise RepairError("staging_lease_owned_elsewhere")
    if lease.get("nonce"):
        lifecycle_api(phase, "release_lease", "DELETE", "/machines/" + machine_id + "/lease", nonce=nonce)
    state.pop("smoke_lease_nonce", None); save_state(state)


def update_owned_staging_and_start(state, stopped, target, *, phase):
    # This calls the existing strict ownership/mount/image/resource guard;
    # its returned profile is deliberately unused for a sleep-only preflight.
    stage_runtime_config(state, stopped)
    def save_nonce(value):
        if value is None:
            state.pop("smoke_lease_nonce", None)
        else:
            state["smoke_lease_nonce"] = value
        save_state(state)
    try:
        return update_stopped_machine_and_start(state["smoke_machine"], stopped["config"], target,
            phase=phase, nonce=state.get("smoke_lease_nonce"), save_nonce=save_nonce)
    finally:
        release_staging_lifecycle_lease(state, phase=phase)


def acquire_staging_lifecycle_lease(state, machine, *, phase):
    stage_runtime_config(state, machine)
    machine_id, version = machine["id"], machine_version(machine)
    response = lifecycle_api(phase, "read_lease", "GET", "/machines/" + machine_id + "/lease")
    lease = response.get("data") or {}
    if lease.get("nonce") and lease.get("nonce") != state.get("smoke_lease_nonce"):
        raise RepairError("staging_lease_owned_elsewhere")
    if lease.get("nonce"):
        release_staging_lifecycle_lease(state, phase=phase)
    response = lifecycle_api(phase, "acquire_lease", "POST", "/machines/" + machine_id + "/lease",
        {"ttl": 600, "description": "Reviewed COMPASS sleep-only preflight"})
    lease = response.get("data") or {}
    nonce = lease.get("nonce")
    if not isinstance(nonce, str) or not nonce:
        raise RepairError("staging_lease_missing")
    state["smoke_lease_nonce"] = nonce; save_state(state)
    if lease.get("version") != version or type(lease.get("expires_at")) not in (int, float) or lease["expires_at"] <= time.time() + 180:
        raise RepairError("staging_lease_version_unproven")


def preflight_staging_restart(state, manifest, input_identity):
    """Exercise Fly restart preparation before any expensive scientific run."""
    machine_id = state["smoke_machine"]
    machine = lifecycle_api("staging_preflight", "read", "GET", "/machines/" + machine_id)
    stage_runtime_config(state, machine)
    config = copy.deepcopy(machine["config"])
    normalized = canonical_lifecycle_config(config)
    if (machine.get("state") != "started" or normalized.get("init") != {"exec": ["/bin/sleep", "infinity"]}
            or normalized.get("restart") != {"policy": "no"}
            or normalized.get("services") != [] or normalized.get("checks") != {}
            or "COMPASS_JOB_DIR" in config.get("env", {})
            or "COMPASS_IDLE_TIMEOUT_SECONDS" in config.get("env", {})):
        raise RepairError("staging_preflight_sleep_identity_changed")
    try:
        acquire_staging_lifecycle_lease(state, machine, phase="staging_preflight")
        current = lifecycle_api("staging_preflight", "read", "GET", "/machines/" + machine_id)
        stage_runtime_config(state, current)
        if (current.get("state") != "started" or machine_version(current) != machine_version(machine)
                or canonical_lifecycle_config(current["config"]) != normalized):
            raise RepairError("staging_preflight_configuration_changed")
        lifecycle_api("staging_preflight", "stop", "POST", "/machines/" + machine_id + "/stop",
            {"signal": "SIGTERM", "timeout": "30s"}, nonce=state["smoke_lease_nonce"])
        stopped = wait_for(lambda: lifecycle_api("staging_preflight", "read", "GET", "/machines/" + machine_id),
            lambda value: value.get("state") == "stopped", seconds=120)
        stage_runtime_config(state, stopped)
        if canonical_lifecycle_config(stopped["config"]) != normalized:
            raise RepairError("staging_preflight_configuration_changed")
        target = copy.deepcopy(config)
        if "compass-lifecycle-preflight" in target.setdefault("metadata", {}):
            raise RepairError("staging_preflight_metadata_collision")
        target["metadata"]["compass-lifecycle-preflight"] = state["owner"]
        update_owned_staging_and_start(state, stopped, target, phase="staging_preflight")
        probe = ssh(machine_id, remote_probe, {"paths": [row["path"] for row in manifest["files"]]}, timeout=60)
        # source_state also verifies the installed entrypoint against the exact
        # docker-entrypoint.sh digest, as in the initial snapshot preflight.
        if source_state(probe, manifest) != "after" or probe.get("scratch_disk_backed") is not True:
            raise RepairError("staging_preflight_source_changed")
        require_input_identity(ssh(machine_id, remote_input_identity, {"before_entrypoint": True}, timeout=60),
            expected_rows=775, expected=input_identity)
        emit("staging_restart_preflight_verified", sleep_only=True, app_not_started=True,
            source_identity_preserved=True, input_identity_preserved=True)
    finally:
        release_staging_lifecycle_lease(state, phase="staging_preflight")


def finish_staging_lifecycle(state, manifest, smoke, input_identity):
    """Prove real job survival, idle exit, durable results, and restart."""
    require_supervised_smoke(smoke)
    machine_id = state["smoke_machine"]
    stopped = wait_for(lambda: api("GET", "/machines/" + machine_id),
                       lambda value: value.get("state") == "stopped", seconds=STAGED_IDLE_TIMEOUT_SECONDS + 180)
    require_clean_machine_stop(stopped, not_before=state["lifecycle_started_at"])
    # The second boot checks the copied production job directory as well,
    # including stale historical job records and any admission barriers.
    updated = stage_runtime_config(state, stopped, default_job_directory=True)
    update_owned_staging_and_start(state, stopped, updated, phase="staging_restart")
    wait_health(machine_id, manifest)
    if input_identity is not None:
        require_input_identity(ssh(machine_id, remote_input_identity, {}, timeout=60),
                               expected_rows=input_identity["rows"], expected=input_identity)
    probe = ssh(machine_id, remote_idle_runtime, {
        "owner": state["owner"], "receipts": True,
        "previous_job_dir": state["lifecycle_job_directory"],
        "artifact_path": smoke["exported_csv_path"],
    }, timeout=60)
    require_runtime_started(probe, previous_run=state["lifecycle_run_id"])
    require_idle_receipt(probe.get("previous_exit"), state["lifecycle_run_id"])
    artifact_digest = smoke.get("exported_csv_sha256")
    if (not isinstance(artifact_digest, str) or not re.fullmatch(r"[a-f0-9]{64}", artifact_digest)
            or probe.get("artifact_sha256") != artifact_digest):
        raise RepairError("staging_result_persistence_unproven")
    stopped = wait_for(lambda: api("GET", "/machines/" + machine_id),
                       lambda value: value.get("state") == "stopped", seconds=STAGED_IDLE_TIMEOUT_SECONDS + 180)
    require_clean_machine_stop(stopped, not_before=probe["current"]["started_at"])
    state["lifecycle_verified"] = True
    state["lifecycle_proof"] = {
        "detached_worker_outlived_idle_timeout": True, "no_browser_sessions": True,
        "clean_idle_exit": True, "restart_web_health": True, "original_input_preserved": True,
        "exported_result_preserved": True, "default_job_directory_idle_stop": True,
        "final_machine_state": "stopped", "idle_timeout_seconds": STAGED_IDLE_TIMEOUT_SECONDS,
        "supervised_run_id": state["lifecycle_run_id"], "restart_run_id": probe["current"]["run_id"],
        "supervised_started_at": state["lifecycle_started_at"], "restart_started_at": probe["current"]["started_at"],
    }
    save_state(state)
    emit("staging_lifecycle_verified", detached_worker_outlived_idle_timeout=True,
         no_browser_sessions=True, clean_idle_exit=True, restart_web_health=True,
         original_input_preserved=True, exported_result_preserved=True,
         default_job_directory_idle_stop=True, final_machine_state="stopped")


def validation_receipt(state, plan, manifest, input_identity):
    """Build proof only after the existing scientific and lifecycle gates pass."""
    if production_profile(plan) != IDLE_PRODUCTION_PROFILE or state.get("lifecycle_verified") is not True:
        raise RepairError("validation_receipt_gates_unproven")
    runs = state.get("smoke_runs")
    if not isinstance(runs, list) or len(runs) != 2:
        raise RepairError("validation_receipt_gates_unproven")
    require_input_identity(input_identity, expected_rows=775)
    for index, smoke in enumerate(runs):
        require_smoke_contract(smoke, use_current_defaults=True)
        require_smoke_identity(smoke, input_identity, previous=runs[index - 1] if index else None)
    require_supervised_smoke(runs[-1])
    if runs[0].get("current_default_policy") != runs[1].get("current_default_policy"):
        raise RepairError("validation_receipt_policy_changed")
    keys = {"raw_input_sha256_start", "raw_input_sha256_end", "request_sha256", "effective_settings_sha256",
        "candidate_pool_sha256", "exported_scientific_sha256", "exported_csv_sha256", "campaign_start_sha256",
        "analysis_receipt_sha256", "candidate_pool_rows", "analysis_source_records", "analysis_eligible_records",
        "analysis_excluded_records", "analysis_scored_records", "recommendation_seconds", "worker_exit_code",
        "oom_kill_count", "actual_acquisition_route", "full_classifier_path", "final_acquisition", "fallback_triggered"}
    entrypoint = next((row for row in manifest["files"] if row["path"] == "docker-entrypoint.sh"), {})
    receipt = {
        "schema_version": 1, "owner": state["owner"], "source_commit": os.environ.get("GITHUB_SHA"),
        "source_run": os.environ.get("GITHUB_RUN_ID", "") + "-" + os.environ.get("GITHUB_RUN_ATTEMPT", "1"),
        "validated_at": time.time(), "production_profile": IDLE_PRODUCTION_PROFILE,
        "baseline_image": state.get("baseline_image"), "candidate_image": state["candidate_image"],
        "repair_id": manifest["repair_id"], "source_files": copy.deepcopy(manifest["files"]),
        "runtime": {"streamlit_version": state.get("validated_streamlit_version"),
            "installed_entrypoint_before_sha256": entrypoint.get("before_sha256"),
            "installed_entrypoint_after_sha256": entrypoint.get("after_sha256")},
        "original_volume_id": state["production_volume"], "staging_volume_id": state["smoke_volume"],
        "original_config_sha256": hashlib.sha256(json.dumps(state["original_config"], sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
        "input_identity": copy.deepcopy(input_identity), "default_policy": copy.deepcopy(runs[-1]["current_default_policy"]),
        "smoke_runs": [{"run_index": index, **{key: smoke.get(key) for key in keys}} for index, smoke in enumerate(runs, 1)],
        "lifecycle": copy.deepcopy(state.get("lifecycle_proof")),
    }
    remote_validation_receipt({"action": "validate", "owner": state["owner"], "receipt": receipt})
    return receipt


def persist_validation_receipt(state, plan, manifest, input_identity):
    receipt = validation_receipt(state, plan, manifest, input_identity)
    digest = hashlib.sha256(json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    result = ssh(state["production_id"], remote_validation_receipt, {
        "action": "write", "owner": state["owner"], "receipt": receipt, "receipt_sha256": digest,
    }, timeout=60)
    if not isinstance(result, dict) or result.get("saved") is not True or result.get("receipt_sha256") != digest:
        raise RepairError("validation_receipt_write_unverified")
    state["validation_receipt_sha256"] = digest
    save_state(state)
    emit("validation_receipt_saved", validation_receipt_saved=True)
    return receipt


def validate_candidate_only(plan):
    """Run the exact reviewed idle plan and return private proof, without promotion."""
    if (plan != load_manifest(ROOT / "scripts/compass-repair.json") or plan.get("enabled") is not True
            or production_profile(plan) != IDLE_PRODUCTION_PROFILE):
        raise RepairError("validation_only_plan_unreviewed")
    return deploy(plan, smoke_only=True)


def get_lease(machine_id):
    try:
        response = api("GET", "/machines/" + machine_id + "/lease")
        return response.get("data") or {}
    except RepairError as exc:
        if str(exc) == "api_http_404": return {}
        raise


def rollback_if_needed(state):
    if not state.get("production_update_pending") or state.get("production_verified"): return
    current = api("GET", "/machines/" + state["production_id"])
    if current["config"]["image"] != state["candidate_image"]:
        if current["config"]["image"] == state["original_config"]["image"]:
            if current["config"] != state["original_config"]:
                raise RepairError("rollback_refused_configuration_drift")
            state["production_update_pending"] = False; save_state(state); return
        raise RepairError("rollback_refused_unexpected_image")
    expected = state.get("expected_config")
    if expected is None:
        expected = copy.deepcopy(state["original_config"]); expected["image"] = state["candidate_image"]
    if current["config"] != expected:
        raise RepairError("rollback_refused_configuration_drift")
    lease = get_lease(state["production_id"])
    if lease.get("nonce") and lease["nonce"] != state.get("lease_nonce"):
        raise RepairError("rollback_refused_other_lease")
    if not lease.get("nonce"):
        renewed = api("POST", "/machines/" + state["production_id"] + "/lease", {"ttl": 600, "description": "COMPASS repair rollback"})
        state["lease_nonce"] = renewed["data"]["nonce"]; save_state(state)
        current = api("GET", "/machines/" + state["production_id"])
        if current["config"] != expected: raise RepairError("rollback_refused_configuration_drift")
    api("POST", "/machines/" + state["production_id"], {"config": state["original_config"], "current_version": current["instance_id"]}, nonce=state.get("lease_nonce"))
    wait_for(lambda: api("GET", "/machines/" + state["production_id"]), lambda value: value.get("state") == "started")
    wait_for(lambda: ssh(state["production_id"], remote_probe, {"paths": [], "health": True}, timeout=30), lambda value: value.get("health") is True)
    state["production_update_pending"] = False; save_state(state)
    emit("production_rolled_back")


def cleanup(state):
    # Leave the remaining workflow budget for rollback and resource deletion.
    signal.alarm(0)
    errors = []
    try: rollback_if_needed(state)
    except Exception: errors.append("rollback_failed")
    if state.get("deployment_fence_pending"):
        try:
            if state.get("production_update_pending") and not state.get("production_verified"):
                raise RepairError("deployment_fence_retained_for_rollback")
            released = ssh(state["production_id"], remote_deployment_fence, {
                "owner": state["deployment_fence_owner"], "action": "release",
                "contract": state["deployment_fence_contract"],
            }, timeout=60)
            if released.get("released") is not True:
                raise RepairError("deployment_fence_release_failed")
            state["deployment_fence_pending"] = False
            save_state(state)
        except Exception:
            errors.append("deployment_fence_release_failed")
    if state.get("restart_fenced"):
        try:
            ssh(state["production_id"], remote_restart, {"owner": state["restart_owner"], "action": "release"}, timeout=60)
            state["restart_fenced"] = False; save_state(state)
        except Exception: errors.append("restart_fence_release_failed")
    try:
        machines = api("GET", "/machines")
        owned = [m for m in machines if m.get("config", {}).get("metadata", {}).get(OWNER_KEY) == state["owner"]]
        for machine in owned:
            if machine["id"] == state.get("production_id"): raise RepairError("cleanup_target_conflict")
            if machine["id"] == state.get("smoke_machine") and state.get("smoke_lease_nonce"):
                release_staging_lifecycle_lease(state, phase="staging_restart")
            api("DELETE", "/machines/" + machine["id"] + "?force=true")
        volumes = api("GET", "/volumes")
        for volume in volumes:
            if volume.get("name") != state["volume_name"]: continue
            if volume["id"] == state.get("production_volume"): raise RepairError("cleanup_target_conflict")
            if volume.get("state") in ("pending_destroy", "destroyed"): continue
            def detached_volume():
                try: return api("GET", "/volumes/" + volume["id"])
                except RepairError as exc:
                    if str(exc) == "api_http_404": return {"state": "destroyed"}
                    raise
            detached = wait_for(detached_volume, lambda value: not value.get("attached_machine_id"), seconds=120)
            if detached.get("state") not in ("pending_destroy", "destroyed"):
                api("DELETE", "/volumes/" + volume["id"])
    except Exception: errors.append("temporary_cleanup_failed")
    if state.get("lease_nonce"):
        try:
            lease = get_lease(state["production_id"])
            if lease.get("nonce") == state["lease_nonce"]:
                api("DELETE", "/machines/" + state["production_id"] + "/lease", nonce=state["lease_nonce"])
            state.pop("lease_nonce", None); save_state(state)
        except Exception: errors.append("lease_release_failed")
    if errors:
        emit("cleanup_incomplete", rollback_failed="rollback_failed" in errors,
             temporary_cleanup_failed="temporary_cleanup_failed" in errors,
             restart_fence_release_failed="restart_fence_release_failed" in errors,
             deployment_fence_release_failed="deployment_fence_release_failed" in errors)
        raise RepairError("cleanup_incomplete")
    state_path().unlink(missing_ok=True)
    emit("temporary_resources_removed")


def sanitize_smoke(smoke, paths):
    def numeric(value):
        return type(value) in (int, float) and math.isfinite(value) and 0 <= value < 1e15
    cpu_keys = {"vm_cpu_total_seconds", "vm_cpu_steal_seconds", "vm_cpu_iowait_seconds", "cpu_cgroup_usage_usec", "cpu_cgroup_nr_periods", "cpu_cgroup_nr_throttled", "cpu_cgroup_throttled_usec", "cpu_cgroup_quota_usec", "cpu_cgroup_period_usec"}
    cpu_flags = {"cpu_cgroup_throttle_available", "cpu_cgroup_quota_available", "cpu_cgroup_quota_unlimited"}
    delta_keys = {key + "_delta" for key in cpu_keys if key not in {"cpu_cgroup_quota_usec", "cpu_cgroup_period_usec"}}
    keys = {"ok", "cancellation_verified", "cancellation_seconds", "recommendation_seconds", "fixture_selected", "request_replayed", "request_age_seconds", "request_batch_size", "acquisition_overridden", "fallback_triggered", "full_classifier_path", "libconeangle_available", "recommendations", "candidate_pool_rows", "exported_rows", "ui_recovery", "elapsed_seconds", "worker_peak_rss_kib", "worker_current_rss_kib", "worker_cpu_seconds", "worker_cpu_seconds_last_sample", "worker_rss_kib_last_sample", "parent_peak_rss_kib", "scratch_bytes_used_peak", "cgroup_current_bytes", "cgroup_peak_bytes", "oom_kill_count", "memory_total_kib", "memory_available_kib", "worker_exit_code", "resource_rss_mib", "resource_peak_mib", "resource_rows", "resource_columns", "traceback_line", "use_current_defaults", "copied_target_constraints_preserved", "current_defaults_policy_verified", "lfbo_probes_passed", "acquisition_route_verified", "distinct_batch", "finite_selected_scores", "exported_priorities_zero", "input_identity_verified", "input_unchanged", "worker_input_identity_verified", "repeat_identity_verified", "cgroup_limit_bytes", "cgroup_sampled_peak_bytes", "memory_min_available_kib", "machine_memory_samples", "campaign_state_replayed", "analysis_receipt_verified", "analysis_source_records", "analysis_eligible_records", "analysis_excluded_records", "analysis_scored_records", "analysis_fraction_rows_derived", "analysis_fraction_cells_derived"} | cpu_keys | cpu_flags | delta_keys
    keys |= {"supervised_runtime_samples", "supervised_no_browser_sessions", "supervised_web_health",
             "supervised_run_identity_verified", "detached_worker_outlived_idle_timeout"}
    safe = {key: value for key, value in smoke.items() if key in keys and (type(value) is bool or value is None or (type(value) in (int, float) and math.isfinite(value)))}
    for key, expected in {
        "cgroup_peak_scope": "machine_lifetime_including_prior_runs",
        "memory_available_scope": "sampled_minimum_not_continuous_peak",
        "cpu_delta_scope": "whole_machine_request_window",
    }.items():
        if smoke.get(key) == expected:
            safe[key] = expected
    if smoke.get("cgroup_peak_scope") == "current_machine_boot_including_web_server":
        safe["cgroup_peak_scope"] = smoke["cgroup_peak_scope"]
    for key in ("source_acquisition", "effective_acquisition"):
        if smoke.get(key) in {"lfbo", "lfbo_ssl"}: safe[key] = smoke[key]
    acquisition_names = {"lfbo", "lfbo_ssl", "ei", "ucb", "pi", "consensus", "random"}
    for key in ("requested_acquisition", "final_acquisition"):
        if smoke.get(key) in acquisition_names: safe[key] = smoke[key]
    chain = smoke.get("acquisition_chain")
    if isinstance(chain, list) and 1 <= len(chain) <= 8 and all(isinstance(name, str) and name in acquisition_names for name in chain):
        safe["acquisition_chain"] = chain
    if smoke.get("actual_acquisition_route") in {"classifier", "equal_priority"}:
        safe["actual_acquisition_route"] = smoke["actual_acquisition_route"]
    probes = smoke.get("lfbo_probes")
    if isinstance(probes, dict):
        safe["lfbo_probes"] = {key: probes[key] for key in ("nondegenerate_design", "nondegenerate_classifier", "zero_utility_design", "zero_utility_equal_priority", "no_ei_fallback", "subprocess_exit_verified") if type(probes.get(key)) is bool}
        if type(probes.get("schema_version")) is int and probes["schema_version"] == 1:
            safe["lfbo_probes"]["schema_version"] = 1
    choices = {"bo_surrogate": {"rf_mi", "rf_cl_mi", "rf_cl_only", "xgb_mi", "xgb_cl_mi", "xgb_cl_only"},
               "bo_acquisition": {"lfbo", "lfbo_ssl"},
               "bo_batch_strategy": {"diverse_greedy", "constant_liar", "kriging_believer"}}
    overrides = smoke.get("default_overrides")
    if isinstance(overrides, list) and len(overrides) <= 6:
        safe["default_overrides"] = []
        for record in overrides:
            if not isinstance(record, dict): continue
            key = record.get("parameter")
            if not isinstance(key, str) or key not in set(choices) | {"bo_batch_size", "bo_diversity_lambda", "bo_ranking_target"} or type(record.get("changed")) is not bool: continue
            values = [record.get(name) for name in ("source", "effective")]
            if key in choices:
                valid = all(value is None or isinstance(value, str) and value in choices[key] for value in values)
            elif key == "bo_ranking_target": valid = all(value is None or type(value) is bool for value in values)
            else: valid = all(value is None or numeric(value) and value <= 10000 for value in values)
            if valid: safe["default_overrides"].append({"parameter": key, "source": values[0], "effective": values[1], "changed": record["changed"]})
    policy = smoke.get("current_default_policy")
    if isinstance(policy, dict):
        safe_policy = {}
        for key, allowed in {"surrogate": choices["bo_surrogate"], "acquisition": choices["bo_acquisition"],
                             "batch_strategy": choices["bo_batch_strategy"], "acquisition_representation": {"surrogate"}}.items():
            if isinstance(policy.get(key), str) and policy[key] in allowed: safe_policy[key] = policy[key]
        for key in ("batch_size", "diversity_lambda"):
            if numeric(policy.get(key)): safe_policy[key] = policy[key]
        for key, allowed in {"score_weight_policy": {"enabled", "effective_alpha", "configured_alpha", "threshold", "min_frequency"},
                             "lfbo_policy": {"gamma", "adaptive_gamma", "zero_utility_policy"}}.items():
            nested = policy.get(key)
            if isinstance(nested, dict):
                safe_policy[key] = {name: value for name, value in nested.items() if name in allowed and (type(value) is bool or numeric(value) or name == "zero_utility_policy" and value == "equal_priority")}
        safe["current_default_policy"] = safe_policy
    if smoke.get("resource_phase") in RESOURCE_PHASES: safe["resource_phase"] = smoke["resource_phase"]
    if smoke.get("exception_type") in {"MemoryError", "ValueError", "TypeError", "KeyError", "IndexError", "RuntimeError", "OSError", "FileNotFoundError", "ImportError", "ModuleNotFoundError", "AttributeError", "AssertionError", "TimeoutError"}: safe["exception_type"] = smoke["exception_type"]
    basenames = {Path(path).name for path in paths if path.endswith(".py")}
    if smoke.get("traceback_file") in basenames: safe["traceback_file"] = smoke["traceback_file"]
    safe["phase"] = smoke.get("phase") if smoke.get("phase") in {"Starting...", "Loading data...", "Loading features...", "Featurizing dataset...", "Building feature catalog...", "Fitting surrogate...", "Starting recommendation...", "Generating candidate pool...", "Sampling candidate pool...", "Scoring candidates...", "Selecting batch...", "Finalizing recommendations...", "Computing calibration...", "Preparing surrogate...", "Preparing candidate search...", "Preparing search space...", "Preparing target chemistry...", "Finding similar chemistry...", "Preparing target features...", "Featurizing target chemistry...", "Preparing candidate sampling...", "Sampling candidate conditions...", "Preparing candidate features...", "Featurizing candidate pool...", "Computing acquisition values...", "Preparing acquisition training data...", "Training acquisition model...", "Scoring acquisition values...", "Selecting recommendation batch...", "Working...", "Done", "Failed"} else "Working..."
    safe["error_category"] = smoke.get("error_category") if smoke.get("error_category") in {None, "smoke_failed", "source_request_missing", "source_request_invalid", "source_request_scan_limit", "source_request_acquisition_unsupported", "invalid_replay_acquisition", "nondegenerate_acquisition_required", "acquisition_classifier_path_missing", "chemistry_selection_failed", "recommendation_timeout", "memory_failure", "worker_failed", "snapshot_directory_missing", "ui_exception", "ui_launch_disabled", "job_reference_missing", "job_record_missing", "result_outside_copy", "incorrect_batch_size", "nonfinite_recommendation", "ui_recovery_failed", "cancellation_validation_failed", "smoke_exception", "invalid_current_defaults_option", "current_defaults_conflict_with_replay", "current_defaults_config_mismatch", "current_defaults_policy_unproven", "invalid_distinct_batch", "actual_acquisition_metadata_invalid", "equal_utility_route_invalid", "lfbo_probe_failed", "input_identity_unproven", "analysis_receipt_unproven", "campaign_repeat_state_invalid", "candidate_pool_count_unproven"} else "unknown"
    safe["resource_trace"] = []
    labels = smoke.get("acquisition_labels")
    if isinstance(labels, dict) and labels.get("mode") in {"lfbo", "lfbo_ssl"}:
        safe["acquisition_labels"] = {"mode": labels["mode"]}
        for key in ("observed_rows", "positive_rows"):
            if type(labels.get(key)) is int and 0 <= labels[key] < 10**10:
                safe["acquisition_labels"][key] = labels[key]
        if type(labels.get("fallback_ei")) is int and labels["fallback_ei"] in (0, 1):
            safe["acquisition_labels"]["fallback_ei"] = labels["fallback_ei"]
    for item in smoke.get("resource_trace", [])[:40]:
        if not isinstance(item, dict) or item.get("phase") not in RESOURCE_PHASES or not numeric(item.get("elapsed_seconds")): continue
        event = {key: value for key, value in item.items() if key in {"elapsed_seconds", "rss_mib", "peak_mib", "rows", "columns"} and numeric(value)}
        event["phase"] = item["phase"]; safe["resource_trace"].append(event)
    safe["worker_samples"] = []
    for item in smoke.get("worker_samples", [])[:64]:
        if not isinstance(item, dict) or not numeric(item.get("elapsed_seconds")): continue
        safe["worker_samples"].append({key: value for key, value in item.items() if (key in ({"elapsed_seconds", "cpu_seconds", "rss_kib", "peak_rss_kib"} | cpu_keys) and numeric(value)) or (key in cpu_flags and type(value) is bool)})
    safe["stack_samples"] = []
    for item in smoke.get("stack_samples", [])[:64]:
        if not isinstance(item, dict) or not numeric(item.get("elapsed_seconds")): continue
        frames = []
        for frame in item.get("frames", [])[:64]:
            if not isinstance(frame, dict): continue
            name, line = frame.get("file"), frame.get("line")
            if not isinstance(name, str) or type(line) is not int or not 1 <= line <= 100000000: continue
            if name not in basenames and (not re.fullmatch(DEPENDENCY_FRAME, name) or ".." in name.split("/")): continue
            frames.append({"file": name, "line": line})
        if frames: safe["stack_samples"].append({"elapsed_seconds": item["elapsed_seconds"], "frames": frames})
    return safe


def require_smoke_contract(smoke, *, use_current_defaults=False):
    """Accept evidence for the actual route, plus both independent LFBO probes."""
    if (any(smoke.get(key) is not True for key in ("ok", "ui_recovery", "request_replayed", "acquisition_route_verified", "lfbo_probes_passed", "distinct_batch", "finite_selected_scores"))
            or type(smoke.get("oom_kill_count")) is not int or smoke["oom_kill_count"] != 0):
        raise RepairError("smoke_failed")
    probes = smoke.get("lfbo_probes", {})
    if (not isinstance(probes, dict) or type(probes.get("schema_version")) is not int or probes["schema_version"] != 1
            or any(probes.get(key) is not True for key in ("nondegenerate_design", "nondegenerate_classifier", "zero_utility_design", "zero_utility_equal_priority", "no_ei_fallback", "subprocess_exit_verified"))):
        raise RepairError("smoke_failed")
    route = smoke.get("actual_acquisition_route")
    if route == "equal_priority":
        if (use_current_defaults is not True or smoke.get("full_classifier_path") is not False
                or smoke.get("effective_acquisition") != "lfbo" or smoke.get("exported_priorities_zero") is not True):
            raise RepairError("smoke_failed")
    elif route != "classifier" or smoke.get("full_classifier_path") is not True:
        raise RepairError("smoke_failed")
    if smoke.get("fallback_triggered") is not False or smoke.get("final_acquisition") != smoke.get("effective_acquisition") or smoke.get("effective_acquisition") not in {"lfbo", "lfbo_ssl"}:
        raise RepairError("smoke_failed")
    if use_current_defaults is True:
        if any(smoke.get(key) is not True for key in ("use_current_defaults", "copied_target_constraints_preserved", "current_defaults_policy_verified")):
            raise RepairError("current_defaults_policy_unproven")
        policy = smoke.get("current_default_policy", {})
        if (not isinstance(policy, dict) or not isinstance(policy.get("score_weight_policy"), dict)
                or not isinstance(policy.get("lfbo_policy"), dict)):
            raise RepairError("current_defaults_policy_unproven")
        if (not isinstance(policy, dict) or policy.get("surrogate") != "rf_mi" or policy.get("acquisition") != "lfbo"
                or policy.get("batch_strategy") != "diverse_greedy" or type(policy.get("batch_size")) is not int or policy["batch_size"] != 3
                or policy.get("diversity_lambda") != 0.3 or policy.get("acquisition_representation") != "surrogate"
                or policy.get("score_weight_policy", {}).get("enabled") is not False
                or policy.get("score_weight_policy", {}).get("effective_alpha") != 0.0
                or policy.get("lfbo_policy", {}) != {"gamma": 0.15, "adaptive_gamma": False, "zero_utility_policy": "equal_priority"}
                or type(smoke.get("request_batch_size")) is not int or smoke["request_batch_size"] != 3):
            raise RepairError("current_defaults_policy_unproven")


def require_input_identity(identity, *, expected_rows=None, expected=None):
    """Validate private input digests and report no scientific contents."""
    if (not isinstance(identity, dict) or not isinstance(identity.get("sha256"), str)
            or not re.fullmatch(r"[a-f0-9]{64}", identity["sha256"])
            or type(identity.get("rows")) is not int or identity["rows"] <= 0):
        raise RepairError("input_identity_unproven")
    if expected_rows is not None and identity["rows"] != expected_rows:
        raise RepairError("unexpected_input_rows")
    if expected is not None and identity != expected:
        raise RepairError("input_changed_since_snapshot")
    return identity


def require_smoke_identity(smoke, expected, *, previous=None):
    """Keep repeated requests on exactly the same private data and recipe pool."""
    if (any(smoke.get(key) is not True for key in
            ("input_identity_verified", "input_unchanged", "worker_input_identity_verified", "analysis_receipt_verified"))
            or any(smoke.get(key) != expected["sha256"] for key in
                ("raw_input_sha256_start", "raw_input_sha256_end"))):
        raise RepairError("input_identity_unproven")
    if previous is not None:
        for key in ("request_sha256", "effective_settings_sha256",
                    "candidate_pool_sha256", "exported_scientific_sha256", "campaign_start_sha256"):
            value = smoke.get(key)
            if (not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value)
                    or value != previous.get(key)):
                raise RepairError("repeated_recommendation_changed")
        if smoke.get("campaign_state_replayed") is not True or previous.get("campaign_state_replayed") is not True:
            raise RepairError("repeated_recommendation_changed")
        smoke["repeat_identity_verified"] = True


def deploy(plan, *, smoke_only=False):
    global STAGE
    if type(smoke_only) is not bool or type(plan.get("smoke_only", False)) is not bool:
        raise RepairError("invalid_smoke_only")
    smoke_only = smoke_only or plan.get("smoke_only", False)
    staged_guest = smoke_guest(plan, smoke_only=smoke_only)
    use_current_defaults = plan.get("use_current_defaults", False)
    if type(use_current_defaults) is not bool:
        raise RepairError("invalid_current_defaults_option")
    if use_current_defaults and (plan.get("restart_active_recommendation", False) or "replay_acquisition" in plan):
        raise RepairError("current_defaults_conflict_with_replay")
    repetitions = plan.get("smoke_repetitions", 1)
    if type(repetitions) is not int or repetitions not in (1, 2):
        raise RepairError("invalid_smoke_repetitions")
    expected_rows = plan.get("expected_input_rows")
    if expected_rows is not None and (type(expected_rows) is not int or not 1 <= expected_rows <= 1000000):
        raise RepairError("invalid_expected_input_rows")
    verify_input = expected_rows is not None or repetitions > 1
    profile = production_profile(plan)
    if profile is not None and (repetitions != 2 or use_current_defaults is not True or expected_rows != 775):
        raise RepairError("production_profile_validation_requirements")
    restart = plan.get("restart_active_recommendation", False)
    if type(restart) is not bool or restart and (smoke_only or plan.get("replay_acquisition") != "lfbo"):
        raise RepairError("invalid_restart_option")
    if "replay_acquisition" in plan and (plan["replay_acquisition"] != "lfbo" or not (smoke_only or restart)):
        raise RepairError("invalid_replay_acquisition")
    if not plan["enabled"]:
        emit("deployment_disabled"); return
    run_id = os.environ["GITHUB_RUN_ID"] + "-" + os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    if not re.fullmatch(r"[0-9]{1,20}-[0-9]{1,4}", run_id): raise RepairError("invalid_run_id")
    owner = hashlib.sha256(run_id.encode()).hexdigest()[:16]
    STAGE = "discover_production"
    machines = api("GET", "/machines")
    target_states = {"started", "stopped"} if profile is not None else {"started"}
    targets = [m for m in machines if not m.get("config", {}).get("metadata", {}).get(OWNER_KEY) and m.get("state") in target_states and any(mount.get("path") == "/data" for mount in m.get("config", {}).get("mounts", []))]
    if len(targets) != 1: raise RepairError("production_selection_ambiguous")
    production = targets[0]; config = production["config"]
    guest = config.get("guest", {})
    proposed_config = production_config(plan, config, config["image"]) if profile else config
    if profile is None and (guest.get("cpu_kind"), guest.get("cpus"), guest.get("memory_mb")) != ("shared", 2, 2048): raise RepairError("unexpected_production_size")
    if not smoke_only and staged_guest != {key: proposed_config["guest"][key] for key in ("cpu_kind", "cpus", "memory_mb")}:
        raise RepairError("smoke_resource_mismatch_for_deployment")
    emit("staging_resources_selected", cpu_kind=staged_guest["cpu_kind"], cpus=staged_guest["cpus"], memory_mb=staged_guest["memory_mb"], smoke_only=smoke_only)
    mounts = [mount for mount in config["mounts"] if mount.get("path") == "/data"]
    if len(mounts) != 1: raise RepairError("unexpected_volume_mounts")
    volume_id = mounts[0]["volume"]
    volume = api("GET", "/volumes/" + volume_id)
    if volume.get("encrypted") is not True or volume.get("attached_machine_id") != production["id"]: raise RepairError("invalid_production_volume")
    if profile is not None:
        production = wake_existing_idle_production(plan, production)
    paths = plan["paths"]
    probe_request = {"paths": paths}
    if profile is not None:
        probe_request["runtime_version"] = True
    probe = ssh(production["id"], remote_probe, probe_request)
    if profile is not None:
        version = probe.get("streamlit_version")
        if not isinstance(version, str) or not re.fullmatch(r"[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}", version):
            raise RepairError("runtime_version_unavailable")
        emit("production_runtime_identified", streamlit_version=version)
    if probe.get("scratch_disk_backed") is not True: raise RepairError("disk_backed_scratch_required")
    emit("production_scratch_verified", filesystem=probe["scratch_filesystem"], available_bytes=probe["scratch_available_bytes"])
    state = {"owner": owner, "volume_name": "repair_smoke_" + owner,
        "production_id": production["id"], "production_volume": volume_id,
        "original_config": config, "production_update_pending": False, "production_verified": False,
        "restart_owner": hashlib.sha256(run_id.encode()).hexdigest()[:32] if restart else None,
        "restart_fenced": False, "replay_started": False, "replay_verified": False}
    if profile is not None:
        state.update(deployment_fence_owner=hashlib.sha256(run_id.encode()).hexdigest()[:32],
                     deployment_fence_contract=deployment_fence_contract(), deployment_fence_pending=False)
    save_state(state)
    try:
        if profile is not None:
            fenced = ssh(production["id"], remote_deployment_fence, {
                "owner": state["deployment_fence_owner"], "action": "probe",
                "contract": state["deployment_fence_contract"],
            }, timeout=60)
            if fenced.get("admission_contract_verified") is not True:
                raise RepairError("production_admission_contract_unproven")
            emit("production_admission_contract_verified")
        STAGE = "build_candidate"
        candidate, manifest, already_applied = build_candidate(plan, production["image_ref"], state, probe)
        if already_applied and not smoke_only:
            if restart: raise RepairError("restart_requires_new_reviewed_image")
            if production_config(plan, config, candidate) != config:
                raise RepairError("existing_repair_configuration_mismatch")
            health = ssh(production["id"], remote_probe, {"paths": paths, "health": True})
            if source_state(health, manifest) != "after" or health.get("health") is not True: raise RepairError("existing_repair_verification_failed")
            emit("repair_already_applied", source_files=len(paths), web_health=True)
            return
        emit("candidate_built", source_files=len(paths))
        if restart:
            STAGE = "pin_authorized_recommendation"
            pinned = ssh(production["id"], remote_restart, {"owner": state["restart_owner"], "action": "pin"})
            if pinned.get("pinned") is not True: raise RepairError("restart_pin_failed")
            emit("authorized_request_pinned", request_batch_size=pinned["request_batch_size"], source_acquisition=pinned["source_acquisition"])
        STAGE = "restore_smoke_volume"
        # Capture the latest request and its private data on Fly, without
        # stopping the production calculation or transferring its contents.
        input_identity = None
        if verify_input:
            input_identity = require_input_identity(
                ssh(production["id"], remote_input_identity, {}, timeout=60), expected_rows=expected_rows)
            state["input_identity"] = input_identity
            save_state(state)
        fresh_snapshot(volume_id)
        snapshot = newest_snapshot(volume_id)
        restored = api("POST", "/volumes", {"name": state["volume_name"], "region": production["region"], "size_gb": volume["size_gb"], "snapshot_id": snapshot["id"], "encrypted": True, "auto_backup_enabled": False, "compute": staged_guest})
        state["smoke_volume"] = restored["id"]; save_state(state)
        wait_for(lambda: api("GET", "/volumes/" + state["smoke_volume"]), lambda value: value.get("state") == "created", seconds=300)
        STAGE = "create_smoke_machine"
        staged = api("POST", "/machines", {"name": "repair-smoke-" + owner, "region": production["region"], "skip_service_registration": True, "config": {"image": candidate, "guest": staged_guest, "services": [], "checks": {}, "init": {"exec": ["/bin/sleep", "infinity"]}, "env": {"COMPASS_REPAIR_SMOKE": owner, "COMPASS_DATA_DIR": "/data", "HF_HOME": "/data/.hf_cache"}, "mounts": [{"volume": state["smoke_volume"], "path": "/data"}], "metadata": {OWNER_KEY: owner}, "restart": {"policy": "no"}}})
        state["smoke_machine"] = staged["id"]; save_state(state)
        wait_for(lambda: api("GET", "/machines/" + staged["id"]), lambda value: value.get("state") == "started")
        staged_probe = ssh(staged["id"], remote_probe, {"paths": paths})
        if source_state(staged_probe, manifest) != "after" or staged_probe.get("scratch_disk_backed") is not True: raise RepairError("staging_preflight_failed")
        emit("staging_scratch_verified", filesystem=staged_probe["scratch_filesystem"], available_bytes=staged_probe["scratch_available_bytes"])
        if verify_input:
            require_input_identity(ssh(staged["id"], remote_input_identity, {"before_entrypoint": True}, timeout=60),
                                   expected_rows=expected_rows, expected=input_identity)
            emit("staging_input_verified", input_rows=input_identity["rows"], snapshot_matches_live=True)
        if profile is not None:
            STAGE = "staging_restart_preflight"
            preflight_staging_restart(state, manifest, input_identity)
        STAGE = "real_recommendation_smoke"
        timeout = plan.get("smoke_timeout_seconds", 1200)
        if type(timeout) is not int or not 60 <= timeout <= 1800: raise RepairError("invalid_smoke_timeout")
        smoke_runs = []
        # The configured budget covers all requests, rather than multiplying
        # an expensive real-data validation timeout by the repetition count.
        smoke_deadline = time.monotonic() + timeout
        for run_index in range(1, repetitions + 1):
            if profile is not None and run_index == 2:
                STAGE = "start_staging_real_server"
                start_staging_runtime(state, manifest)
                STAGE = "supervised_recommendation_smoke"
            remaining = min(timeout, int(smoke_deadline - time.monotonic()))
            if remaining < 60:
                raise RepairError("smoke_validation_budget_exhausted")
            try:
                smoke_request = {"owner": owner, "timeout_seconds": remaining, "source_paths": paths, "smoke_only": smoke_only}
                if repetitions > 1: smoke_request["run_index"] = run_index
                if profile is not None and run_index == 2:
                    smoke_request.update(supervised_run_id=state["lifecycle_run_id"],
                                         supervised_idle_timeout_seconds=STAGED_IDLE_TIMEOUT_SECONDS)
                if input_identity is not None:
                    smoke_request["expected_input_sha256"] = input_identity["sha256"]
                    smoke_request["expected_input_rows"] = input_identity["rows"]
                if use_current_defaults: smoke_request["use_current_defaults"] = True
                if "replay_acquisition" in plan: smoke_request["replay_acquisition"] = plan["replay_acquisition"]
                if restart:
                    smoke_request.update(restart_owner=state["restart_owner"], validate_cancellation=True, authorized_restart=True)
                smoke = ssh(staged["id"], remote_smoke, smoke_request, timeout=remaining + 240)
            except Exception:
                report_smoke_exit(staged["id"])
                raise
            emit("smoke_result", run_index=run_index, **sanitize_smoke(smoke, paths))
            require_smoke_contract(smoke, use_current_defaults=use_current_defaults)
            if input_identity is not None:
                require_smoke_identity(smoke, input_identity, previous=smoke_runs[-1] if smoke_runs else None)
            if restart and smoke.get("cancellation_verified") is not True:
                raise RepairError("staging_cancellation_failed")
            if profile is not None and run_index == 2:
                require_supervised_smoke(smoke)
            smoke_runs.append(smoke)
            state["smoke_runs"] = smoke_runs
            save_state(state)
        if profile is not None:
            STAGE = "verify_staging_idle_lifecycle"
            finish_staging_lifecycle(state, manifest, smoke_runs[-1], input_identity)
        if smoke_only and profile is None:
            emit("isolated_validation_complete", production_unchanged=True, full_classifier_path=smoke["full_classifier_path"],
                 actual_acquisition_route=smoke["actual_acquisition_route"], source_files=len(paths),
                 completed_requests=len(smoke_runs), repeat_identity_verified=smoke.get("repeat_identity_verified", False))
            return
        STAGE = "predeployment_snapshot"
        current = api("GET", "/machines/" + production["id"])
        if current["config"] != config: raise RepairError("production_changed")
        if profile is not None:
            current = wake_existing_idle_production(plan, current)
        preflight = ssh(production["id"], remote_probe, {"paths": paths, "check_jobs": True})
        if restart:
            checked = ssh(production["id"], remote_restart, {"owner": state["restart_owner"], "action": "check"})
            if checked.get("original_identity_verified") is not True: raise RepairError("original_job_changed")
        else:
            require_idle_production(preflight)
        if source_state(preflight, manifest) != ("after" if already_applied else "before"):
            raise RepairError("production_changed")
        if input_identity is not None:
            require_input_identity(ssh(production["id"], remote_input_identity, {}, timeout=60),
                                   expected_rows=expected_rows, expected=input_identity)
        required = int(sum(run.get("scratch_bytes_used_peak", 0) for run in smoke_runs) * 1.2) + 256 * 1024 * 1024
        if not preflight.get("scratch_disk_backed") or preflight["scratch_available_bytes"] < required: raise RepairError("insufficient_production_scratch")
        if profile is not None:
            STAGE = "retain_private_validation_receipt"
            receipt = persist_validation_receipt(state, plan, manifest, input_identity)
            STAGE = "predeployment_snapshot"
        if smoke_only:
            emit("isolated_validation_complete", production_unchanged=True, full_classifier_path=smoke["full_classifier_path"],
                 actual_acquisition_route=smoke["actual_acquisition_route"], source_files=len(paths),
                 completed_requests=len(smoke_runs), repeat_identity_verified=smoke.get("repeat_identity_verified", False))
            # This return stays private to a calling driver. The CLI discards
            # it; public logs contain only the verified boolean above.
            return {"production_id": production["id"], "owner": owner,
                    "receipt_sha256": state["validation_receipt_sha256"], "receipt": receipt}
        fresh_snapshot(volume_id)
        STAGE = "update_production"
        lease = api("POST", "/machines/" + production["id"] + "/lease", {"ttl": 600, "description": "Reviewed COMPASS repair"})
        state["lease_nonce"] = lease["data"]["nonce"]; save_state(state)
        current = api("GET", "/machines/" + production["id"])
        if current["config"] != config: raise RepairError("production_changed")
        # The authorized original keeps its compute lock while stopped. The
        # new image observes the durable admission fence before accepting work.
        if restart:
            state["restart_fenced"] = True; save_state(state)
            fenced = ssh(production["id"], remote_restart, {"owner": state["restart_owner"], "action": "fence"})
            if fenced.get("original_paused") is not True or fenced.get("original_compute_lock_verified") is not True or fenced.get("admission_fenced") is not True:
                raise RepairError("original_fence_failed")
            emit("authorized_worker_fenced", original_compute_lock_verified=True)
        else:
            require_idle_production(ssh(production["id"], remote_probe, {"check_jobs": True}))
            if profile is not None:
                # Record intent before SSH so interruption after marker write
                # still leaves enough private state for owner-only cleanup.
                state["deployment_fence_pending"] = True
                save_state(state)
                fenced = ssh(production["id"], remote_deployment_fence, {
                    "owner": state["deployment_fence_owner"], "action": "acquire",
                    "contract": state["deployment_fence_contract"],
                }, timeout=60)
                if fenced.get("fenced") is not True or fenced.get("admission_contract_verified") is not True:
                    raise RepairError("production_admission_fence_unproven")
                emit("production_admission_fenced")
        if input_identity is not None:
            require_input_identity(ssh(production["id"], remote_input_identity, {}, timeout=60),
                                   expected_rows=expected_rows, expected=input_identity)
        updated_config = production_config(plan, config, candidate)
        state["expected_config"] = updated_config
        state["production_update_pending"] = True; save_state(state)
        api("POST", "/machines/" + production["id"], {"config": updated_config, "current_version": current["instance_id"]}, nonce=state["lease_nonce"])
        STAGE = "verify_production"
        wait_health(production["id"], manifest)
        final = api("GET", "/machines/" + production["id"])
        if final["config"] != updated_config: raise RepairError("production_configuration_drift")
        state["production_verified"] = True; save_state(state)
        emit("repair_deployed", source_files=len(paths), volume_preserved=True,
             resources_preserved=profile is None, production_profile=profile,
             web_health=True)
        if restart:
            STAGE = "restart_authorized_recommendation"
            replay = ssh(production["id"], remote_restart, {"owner": state["restart_owner"], "action": "replay"}, timeout=150)
            if replay.get("restarted") is not True or replay.get("original_linked") is not True or replay.get("worker_identity_verified") is not True:
                raise RepairError("production_replay_launch_failed")
            state.update(replay_started=True, restart_fenced=False); save_state(state)
            emit("authorized_recommendation_restarted", **replay)
            STAGE = "watch_production_recommendation"
            verified = ssh(production["id"], remote_watch_restart, {"owner": state["restart_owner"], "timeout_seconds": 1200}, timeout=1320)
            emit("production_replay_result", **verified)
            state["replay_verified"] = verified.get("ok") is True; save_state(state)
            if verified.get("ok") is not True: raise RepairError("production_replay_not_verified")
    finally:
        cleanup(state)


def self_test():
    import unittest
    from contextlib import contextmanager, nullcontext
    from unittest.mock import patch

    class RepairTests(unittest.TestCase):
        def test_completed_original_result_is_preserved_after_reboot(self):
            from types import ModuleType, SimpleNamespace
            with self.restart_fixture() as fixture:
                owner = fixture["owner"]
                remote_restart({"owner": owner, "action": "pin"})
                operation = fixture["backups"] / ("recommend-restart-" + owner) / "operation.json"
                record = json.loads(operation.read_bytes()); record["boot_id"] = "previous-boot"; record["process_token"] = "previous-boot:1"
                operation.write_text(json.dumps(record))
                completed = {**fixture["status"], "process_token": record["process_token"], "running": False,
                             "result": {"private": "PRIVATE_RESULT"}, "finished_at": time.time()}
                path = fixture["job"] / "status.json"; path.write_text(json.dumps(completed))
                (fixture["jobs"] / "deployment.json").write_text(json.dumps({"owner": owner}))
                services = ModuleType("app.services"); services.bo_runner = SimpleNamespace()
                locks = ModuleType("filelock"); locks.FileLock = lambda *args, **kwargs: nullcontext()
                with patch.dict(sys.modules, {"app.services": services, "filelock": locks}), patch("os.chdir"), patch.dict(os.environ, {}):
                    with self.assertRaisesRegex(ValueError, "original_completed_result_preserved"):
                        remote_restart({"owner": owner, "action": "replay"})
                self.assertEqual(json.loads(path.read_bytes()), completed)

        def test_healthy_image_is_not_rolled_back_for_scientific_failure(self):
            state = {"production_update_pending": True, "production_verified": True, "replay_verified": False}
            with patch(__name__ + ".api", side_effect=AssertionError("must not touch production")):
                rollback_if_needed(state)

        def test_final_acquisition_report_excludes_private_thresholds(self):
            report = sanitize_smoke({"requested_acquisition": "lfbo", "final_acquisition": "ei",
                "fallback_triggered": True, "acquisition_chain": ["lfbo", "ei"],
                "meta": {"private": "PRIVATE", "tau": 0.123}, "source_acquisition": "lfbo_ssl"}, ["main.py"])
            self.assertEqual(report["acquisition_chain"], ["lfbo", "ei"])
            self.assertTrue(report["fallback_triggered"])
            self.assertNotIn("PRIVATE", json.dumps(report))
            self.assertNotIn("acquisition_chain", sanitize_smoke({"acquisition_chain": ["lfbo", "PRIVATE"]}, ["main.py"]))

        def test_authorized_restart_plan_is_explicit_and_resource_preserving(self):
            plan = {"schema_version": 2, "enabled": False, "baseline_commit": "a" * 40,
                    "paths": ["main.py"], "changed_paths": ["main.py"],
                    "restart_active_recommendation": True, "replay_acquisition": "lfbo", "smoke_only": False}
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "plan.json"; path.write_text(json.dumps(plan))
                self.assertTrue(load_manifest(path)["restart_active_recommendation"])
                for change in ({"restart_active_recommendation": 1}, {"smoke_only": True}, {"replay_acquisition": "lfbo_ssl"}):
                    path.write_text(json.dumps({**plan, **change}))
                    with self.assertRaises(RepairError): load_manifest(path)

        @contextmanager
        def restart_fixture(self):
            import select
            actual_path = Path
            with tempfile.TemporaryDirectory() as directory:
                temporary = actual_path(directory); jobs = temporary / "jobs"; jobs.mkdir()
                backups = temporary / "backups"; backups.mkdir()
                job = jobs / ("a" * 32); job.mkdir()
                worker = subprocess.Popen([sys.executable, "-u", "-c",
                    "import fcntl,sys,time; f=open(sys.argv[1],'a'); fcntl.flock(f,fcntl.LOCK_EX); print('ready',flush=True); time.sleep(120)",
                    str(jobs / "compute.lock")], stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
                try:
                    if not select.select([worker.stdout], [], [], 5)[0]: raise RuntimeError("fixture_start_failed")
                    self.assertEqual(worker.stdout.readline(), b"ready\n")
                    fields = actual_path(f"/proc/{worker.pid}/stat").read_text().rpartition(")")[2].split()
                    boot = actual_path("/proc/sys/kernel/random/boot_id").read_text().strip()
                    status = {"kind": "recommend", "running": True, "pid": worker.pid,
                              "process_token": boot + ":" + fields[19], "started_at": time.time(),
                              "finished_at": None, "result": None}
                    request = {"kind": "recommend", "args": {"bo_acquisition": "lfbo_ssl", "bo_batch_size": 3,
                               "bo_linker": "PRIVATE_TEST_INPUT", "unrelated_setting": [1, 2]}}
                    (job / "status.json").write_text(json.dumps(status))
                    (job / "request.json").write_text(json.dumps(request))
                    def mapped(value):
                        return {"/data/checkpoints/jobs": jobs, "/data/backups": backups}.get(str(value), actual_path(value))
                    with patch("pathlib.Path", side_effect=mapped), patch("os.sync"):
                        yield {"owner": "b" * 32, "job": job, "jobs": jobs, "backups": backups,
                               "status": status, "request": request, "process": worker, "boot": boot}
                finally:
                    if worker.poll() is None:
                        os.kill(worker.pid, signal.SIGCONT); worker.terminate()
                        try: worker.wait(timeout=5)
                        except subprocess.TimeoutExpired: worker.kill(); worker.wait(timeout=5)
                    worker.stdout.close(); worker.stderr.close()

        @unittest.skipUnless(hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"), "Linux pidfd required")
        def test_restart_fences_only_pinned_flock_owner_and_resumes_on_release(self):
            with self.restart_fixture() as fixture:
                owner = fixture["owner"]
                pinned = remote_restart({"owner": owner, "action": "pin"})
                self.assertTrue(pinned["pinned"])
                self.assertNotIn("PRIVATE_TEST_INPUT", json.dumps(pinned))
                operation = fixture["backups"] / ("recommend-restart-" + owner) / "operation.json"
                self.assertEqual(operation.stat().st_mode & 0o777, 0o600)
                fenced = remote_restart({"owner": owner, "action": "fence"})
                self.assertTrue(fenced["original_compute_lock_verified"])
                self.assertTrue((fixture["jobs"] / "deployment.json").exists())
                self.assertEqual(Path(f"/proc/{fixture['process'].pid}/stat").read_text().rpartition(")")[2].split()[0], "T")
                remote_restart({"owner": owner, "action": "release"})
                self.assertFalse((fixture["jobs"] / "deployment.json").exists())
                self.assertFalse(json.loads(operation.read_bytes())["paused"])

        def test_restart_rejects_new_jobs_and_never_overwrites_completed_original(self):
            with self.restart_fixture() as fixture:
                owner = fixture["owner"]
                remote_restart({"owner": owner, "action": "pin"})
                new = fixture["jobs"] / ("c" * 32); new.mkdir()
                with self.assertRaisesRegex(ValueError, "original_job_set_changed"):
                    remote_restart({"owner": owner, "action": "fence"})
                new.rmdir()
                original = {**fixture["status"], "running": False, "result": {"private": "PRIVATE_RESULT"}, "finished_at": time.time()}
                (fixture["job"] / "status.json").write_text(json.dumps(original))
                with self.assertRaisesRegex(ValueError, "original_job_changed"):
                    remote_restart({"owner": owner, "action": "fence"})
                self.assertEqual(json.loads((fixture["job"] / "status.json").read_bytes()), original)
                self.assertFalse((fixture["jobs"] / "deployment.json").exists())

        def test_restart_release_refuses_another_owner(self):
            with self.restart_fixture() as fixture:
                remote_restart({"owner": fixture["owner"], "action": "pin"})
                fence = fixture["jobs"] / "deployment.json"
                fence.write_text(json.dumps({"owner": "d" * 32}))
                with self.assertRaisesRegex(ValueError, "deployment_fence_owner_changed"):
                    remote_restart({"owner": fixture["owner"], "action": "release"})
                self.assertEqual(json.loads(fence.read_bytes())["owner"], "d" * 32)

        def test_replay_is_idempotent_and_changes_only_acquisition(self):
            from types import ModuleType, SimpleNamespace
            with self.restart_fixture() as fixture:
                owner = fixture["owner"]
                remote_restart({"owner": owner, "action": "pin"})
                operation = fixture["backups"] / ("recommend-restart-" + owner) / "operation.json"
                record = json.loads(operation.read_bytes()); record["boot_id"] = "previous-boot"
                record["process_token"] = "previous-boot:1"
                operation.write_text(json.dumps(record))
                old = fixture["status"].copy(); old["process_token"] = record["process_token"]
                (fixture["job"] / "status.json").write_text(json.dumps(old))
                (fixture["jobs"] / "deployment.json").write_text(json.dumps({"owner": owner}))
                started = []
                replacement_id = "e" * 32
                def start_job(kind, args):
                    started.append((kind, copy.deepcopy(args)))
                    directory = fixture["jobs"] / replacement_id; directory.mkdir()
                    (directory / "request.json").write_text(json.dumps({"kind": kind, "args": args}))
                    (directory / "status.json").write_text(json.dumps({"pid": fixture["process"].pid, "process_token": fixture["status"]["process_token"], "started_at": time.time(), "running": False, "result": {"csv_path": "PRIVATE_OUTPUT"}}))
                    return SimpleNamespace(job_id=replacement_id)
                def link(old_id, new_id):
                    path = fixture["jobs"] / old_id / "status.json"; value = json.loads(path.read_bytes())
                    self.assertTrue(value["cancelled"])
                    self.assertLessEqual(value["finished_at"], json.loads((fixture["jobs"] / new_id / "status.json").read_bytes())["started_at"])
                    value["restarted_as"] = new_id; path.write_text(json.dumps(value))
                services = ModuleType("app.services")
                services.bo_runner = SimpleNamespace(start_job=start_job, link_restarted_job=link,
                    load_job=lambda _: SimpleNamespace(running=False, error=None, cancelled=False, result={"csv_path": "PRIVATE_OUTPUT"}))
                locks = ModuleType("filelock"); locks.FileLock = lambda *args, **kwargs: nullcontext()
                with patch.dict(sys.modules, {"app.services": services, "filelock": locks}), patch("os.chdir"), patch.dict(os.environ, {}):
                    first = remote_restart({"owner": owner, "action": "replay"})
                    second = remote_restart({"owner": owner, "action": "replay"})
                expected = copy.deepcopy(fixture["request"]["args"]); expected["bo_acquisition"] = "lfbo"
                self.assertEqual(started, [("recommend", expected)])
                self.assertTrue(first["restarted"] and second["restarted"])
                self.assertNotIn("PRIVATE", json.dumps(first))
                self.assertFalse((fixture["jobs"] / "deployment.json").exists())

        def test_replay_override_preserves_every_other_argument(self):
            import ast
            tree = ast.parse(inspect.getsource(remote_smoke))
            function = next(node for node in tree.body[0].body if isinstance(node, ast.FunctionDef) and node.name == "prepare_replay")
            namespace = {}
            exec(compile(ast.Module(body=[function], type_ignores=[]), "<replay-test>", "exec"), namespace)
            saved = {"args": {"bo_acquisition": "lfbo_ssl", "bo_linker": "PRIVATE_TEST_CHEMISTRY", "bo_surrogate": "rf_cl_mi", "bo_batch_size": 3, "extra_settings": [1, 2]}}
            expected = copy.deepcopy(saved["args"]); expected["bo_acquisition"] = "lfbo"
            replay, metadata = namespace["prepare_replay"](saved, {"replay_acquisition": "lfbo", "smoke_only": True})
            self.assertEqual(replay, expected)
            self.assertEqual(saved["args"]["bo_acquisition"], "lfbo_ssl")
            self.assertEqual(metadata, {"source_acquisition": "lfbo_ssl", "effective_acquisition": "lfbo", "acquisition_overridden": True})
            self.assertEqual(namespace["prepare_replay"](saved, {})[0], saved["args"])
            with self.assertRaisesRegex(ValueError, "invalid_replay_acquisition"):
                namespace["prepare_replay"](saved, {"replay_acquisition": "lfbo", "smoke_only": False})

        def test_lfbo_and_ssl_classifier_gates_reject_fallback_and_missing_stages(self):
            import ast
            tree = ast.parse(inspect.getsource(remote_smoke))
            function = next(node for node in tree.body[0].body if isinstance(node, ast.FunctionDef) and node.name == "require_classifier_route")
            namespace = {}
            exec(compile(ast.Module(body=[function], type_ignores=[]), "<classifier-route-test>", "exec"), namespace)
            check = namespace["require_classifier_route"]
            smoke = {"acquisition_labels": {"mode": "lfbo", "observed_rows": 775, "positive_rows": 100, "fallback_ei": 0}, "resource_trace": [{"phase": phase} for phase in ("acquisition_classifier_fit", "acquisition_classifier_predict", "acquisition_ready")]}
            check(smoke, "lfbo")
            for replacement in ({"fallback_ei": 1}, {"positive_rows": 0}, {"positive_rows": 775}, {"mode": "lfbo_ssl"}):
                with self.assertRaisesRegex(ValueError, "nondegenerate_acquisition_required"):
                    check({**smoke, "acquisition_labels": {**smoke["acquisition_labels"], **replacement}}, "lfbo")
            with self.assertRaisesRegex(ValueError, "acquisition_classifier_path_missing"):
                check({**smoke, "resource_trace": smoke["resource_trace"][1:]}, "lfbo")
            ssl = {**smoke, "acquisition_labels": {**smoke["acquisition_labels"], "mode": "lfbo_ssl"}}
            with self.assertRaisesRegex(ValueError, "acquisition_classifier_path_missing"): check(ssl, "lfbo_ssl")
            ssl["resource_trace"] = [{"phase": "acquisition_matrix_prepare"}] + ssl["resource_trace"]
            check(ssl, "lfbo_ssl")

        def test_replay_mode_is_smoke_only_and_reported_without_private_data(self):
            plan = {"schema_version": 2, "enabled": True, "baseline_commit": "a" * 40, "paths": ["main.py"], "changed_paths": ["main.py"], "smoke_only": True, "replay_acquisition": "lfbo"}
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "plan.json"; path.write_text(json.dumps(plan))
                self.assertEqual(load_manifest(path)["replay_acquisition"], "lfbo")
                for change in ({"smoke_only": False}, {"replay_acquisition": "lfbo_ssl"}, {"replay_acquisition": None}, {"replay_acquisition": True}):
                    path.write_text(json.dumps({**plan, **change}))
                    with self.assertRaisesRegex(RepairError, "invalid_replay_acquisition"): load_manifest(path)
            report = sanitize_smoke({"source_acquisition": "lfbo_ssl", "effective_acquisition": "lfbo", "acquisition_overridden": True, "args": {"smiles": "PRIVATE"}, "acquisition_labels": {"mode": "lfbo", "observed_rows": 775, "positive_rows": 100, "fallback_ei": 0, "tau": "PRIVATE", "gamma": "PRIVATE"}}, ["main.py"])
            self.assertEqual(report["effective_acquisition"], "lfbo")
            self.assertEqual(report["acquisition_labels"]["mode"], "lfbo")
            self.assertNotIn("PRIVATE", json.dumps(report))

        def test_smoke_only_is_a_strict_plan_boolean(self):
            plan = {"schema_version": 2, "enabled": True, "baseline_commit": "a" * 40,
                    "paths": ["main.py"], "changed_paths": ["main.py"], "smoke_only": True}
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "plan.json"; path.write_text(json.dumps(plan))
                self.assertTrue(load_manifest(path)["smoke_only"])
                path.write_text(json.dumps({**plan, "smoke_only": 1}))
                with self.assertRaisesRegex(RepairError, "invalid_smoke_only"): load_manifest(path)
                path.write_text(json.dumps({**plan, "smoke_cpus": 4, "smoke_memory_mb": 4096}))
                self.assertEqual(load_manifest(path)["smoke_memory_mb"], 4096)
                for cpu, memory in ((2, 8192), (1, 4096), (4, 6144), (True, 2048)):
                    path.write_text(json.dumps({**plan, "smoke_cpus": cpu, "smoke_memory_mb": memory}))
                    with self.assertRaisesRegex(RepairError, "unsupported_smoke_resources"): load_manifest(path)

        def test_smoke_resource_kind_allows_only_exact_tuples_and_strict_types(self):
            plan = {"schema_version": 2, "enabled": True, "baseline_commit": "a" * 40,
                    "paths": ["main.py"], "changed_paths": ["main.py"], "smoke_only": True}
            self.assertEqual(smoke_guest(plan, smoke_only=True),
                             {"cpu_kind": "shared", "cpus": 2, "memory_mb": 2048})
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "plan.json"
                for kind, cpus, memory in (("shared", 2, 2048), ("shared", 4, 4096), ("performance", 1, 4096)):
                    candidate = {**plan, "smoke_cpu_kind": kind, "smoke_cpus": cpus, "smoke_memory_mb": memory}
                    path.write_text(json.dumps(candidate))
                    loaded = load_manifest(path)
                    self.assertEqual(smoke_guest(loaded, smoke_only=True),
                                     {"cpu_kind": kind, "cpus": cpus, "memory_mb": memory})
                invalid = (("shared", 1, 4096), ("shared", 2, 4096), ("performance", 2, 2048),
                           ("performance", 2, 4096), ("performance", 1, 2048), ("performance", 1, 8192),
                           ("dedicated", 1, 4096), ("SHARED", 2, 2048), (None, 2, 2048),
                           (True, 2, 2048), (1, 2, 2048), ([], 2, 2048), ({}, 2, 2048),
                           ("shared", 2.0, 2048), ("shared", "2", 2048), ("performance", True, 4096),
                           ("shared", 2, 2048.0), ("shared", 2, "2048"), ("shared", 2, True))
                for kind, cpus, memory in invalid:
                    candidate = {**plan, "smoke_cpu_kind": kind, "smoke_cpus": cpus, "smoke_memory_mb": memory}
                    path.write_text(json.dumps(candidate))
                    with self.subTest(kind=kind, cpus=cpus, memory=memory):
                        with self.assertRaisesRegex(RepairError, "unsupported_smoke_resources"):
                            load_manifest(path)
                        with patch(__name__ + ".api") as request, patch(__name__ + ".save_state") as save:
                            with self.assertRaisesRegex(RepairError, "unsupported_smoke_resources"):
                                deploy(candidate)
                        request.assert_not_called()
                        save.assert_not_called()

        def test_performance_without_smoke_only_fails_before_api_or_state_write(self):
            from contextlib import ExitStack
            plan = {"schema_version": 2, "enabled": True, "baseline_commit": "a" * 40,
                    "paths": ["main.py"], "changed_paths": ["main.py"],
                    "smoke_cpu_kind": "performance", "smoke_cpus": 1, "smoke_memory_mb": 4096}
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "plan.json"
                for options in ({}, {"smoke_only": False}):
                    candidate = {**plan, **options}
                    path.write_text(json.dumps(candidate))
                    with self.assertRaisesRegex(RepairError, "performance_smoke_only_required"):
                        load_manifest(path)
                    with ExitStack() as stack:
                        operations = [stack.enter_context(patch(__name__ + "." + name))
                                      for name in ("api", "save_state", "build_candidate", "fresh_snapshot", "ssh", "cleanup")]
                        with self.assertRaisesRegex(RepairError, "performance_smoke_only_required"):
                            deploy(candidate)
                        for operation in operations:
                            operation.assert_not_called()
                for value in (1, "true", None):
                    with patch(__name__ + ".api") as request, patch(__name__ + ".save_state") as save:
                        with self.assertRaisesRegex(RepairError, "invalid_smoke_only"):
                            deploy({**plan, "smoke_only": value})
                        with self.assertRaisesRegex(RepairError, "invalid_smoke_only"):
                            deploy(plan, smoke_only=value)
                    request.assert_not_called()
                    save.assert_not_called()

        def test_live_job_guard_rejects_active_unknown_and_incomplete(self):
            require_idle_production({"jobs": {"scan_complete": True, "active_jobs": 0, "uncertain_jobs": 0}})
            for jobs in (None, {}, {"scan_complete": False},
                         {"scan_complete": True, "active_jobs": 1, "uncertain_jobs": 0},
                         {"scan_complete": True, "active_jobs": 0, "uncertain_jobs": 1}):
                with self.assertRaises(RepairError): require_idle_production({"jobs": jobs})

        def test_remote_job_guard_rejects_malformed_running_field(self):
            real_path = Path
            with tempfile.TemporaryDirectory() as directory:
                root = real_path(directory)
                job = root / ("a" * 32); job.mkdir()
                def mapped_path(value):
                    return root if str(value) == "/data/checkpoints/jobs" else real_path(value)
                for state in ({}, {"running": "false"}, {"running": 0}):
                    (job / "status.json").write_text(json.dumps(state))
                    with patch("pathlib.Path", side_effect=mapped_path):
                        result = remote_probe({"check_jobs": True})
                    self.assertEqual(result["jobs"]["uncertain_jobs"], 1)
                    with self.assertRaises(RepairError): require_idle_production(result)

        def test_acquisition_label_sanitizer_omits_thresholds_and_private_fields(self):
            value = sanitize_smoke({"acquisition_labels": {"mode": "lfbo_ssl", "observed_rows": 775,
                "positive_rows": 100, "fallback_ei": 0, "tau": 0.9, "gamma": 0.1, "smiles": "PRIVATE"}}, ["main.py"])
            self.assertEqual(value["acquisition_labels"], {"mode": "lfbo_ssl", "observed_rows": 775, "positive_rows": 100, "fallback_ei": 0})
            self.assertNotIn("PRIVATE", json.dumps(value))
            for phase in ("Preparing acquisition training data...", "Training acquisition model...", "Scoring acquisition values..."):
                self.assertEqual(sanitize_smoke({"phase": phase}, ["main.py"])["phase"], phase)

        def test_smoke_only_and_live_guard_prevent_production_update(self):
            from contextlib import ExitStack
            config = {"image": "original", "guest": {"cpu_kind": "shared", "cpus": 2, "memory_mb": 2048}, "mounts": [{"path": "/data", "volume": "original-volume"}]}
            original_config = copy.deepcopy(config)
            production = {"id": "aabbcc", "region": "sjc", "state": "started", "config": config, "image_ref": {}}
            manifest = {"files": [{"path": "main.py", "before_sha256": "old", "after_sha256": "new"}]}
            for smoke_only, smoke_kind, smoke_cpus, smoke_memory in (
                    (True, "shared", 2, 2048), (True, "shared", 4, 4096),
                    (True, "performance", 1, 4096), (False, "shared", 2, 2048)):
                calls = []
                def fake_api(method, path, body=None, **kwargs):
                    calls.append((method, path, copy.deepcopy(body)))
                    if method == "GET" and path == "/machines": return [production]
                    if method == "GET" and path == "/machines/aabbcc": return production
                    if path == "/volumes/original-volume": return {"encrypted": True, "attached_machine_id": "aabbcc", "size_gb": 10}
                    if method == "POST" and path == "/volumes": return {"id": "temporary-volume"}
                    if method == "POST" and path == "/machines": return {"id": "ddeeff"}
                    raise AssertionError("unexpected API call")
                def fake_ssh(machine_id, function, payload, **kwargs):
                    if function is remote_smoke:
                        return {"ok": True, "ui_recovery": True, "full_classifier_path": True, "request_replayed": True,
                            "oom_kill_count": 0, "acquisition_route_verified": True, "actual_acquisition_route": "classifier",
                            "distinct_batch": True, "finite_selected_scores": True, "lfbo_probes_passed": True,
                            "effective_acquisition": "lfbo", "final_acquisition": "lfbo", "fallback_triggered": False,
                            "lfbo_probes": {"schema_version": 1, "nondegenerate_design": True, "nondegenerate_classifier": True,
                                "zero_utility_design": True, "zero_utility_equal_priority": True, "no_ei_fallback": True,
                                "subprocess_exit_verified": True}}
                    return {"hashes": {"main.py": "old" if machine_id == "aabbcc" else "new"}, "scratch_disk_backed": True,
                            "scratch_filesystem": "overlay", "scratch_available_bytes": 8 * 1024**3,
                            "jobs": {"scan_complete": True, "active_jobs": 1, "uncertain_jobs": 0}}
                with ExitStack() as stack:
                    stack.enter_context(patch.dict(os.environ, {"GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "1"}))
                    for name, options in {
                        "api": {"side_effect": fake_api}, "ssh": {"side_effect": fake_ssh},
                        "build_candidate": {"return_value": ("candidate", manifest, False)},
                        "save_state": {}, "cleanup": {}, "fresh_snapshot": {},
                        "newest_snapshot": {"return_value": {"id": "snapshot"}}, "wait_for": {"return_value": {}}
                    }.items(): stack.enter_context(patch(__name__ + "." + name, **options))
                    emitted = stack.enter_context(patch(__name__ + ".emit"))
                    plan = {"enabled": True, "paths": ["main.py"], "smoke_only": smoke_only,
                            "smoke_cpu_kind": smoke_kind, "smoke_cpus": smoke_cpus, "smoke_memory_mb": smoke_memory}
                    if smoke_only: deploy(plan)
                    else:
                        with self.assertRaisesRegex(RepairError, "production_compute_job_active"): deploy(plan)
                    selected = next(call for call in emitted.call_args_list if call.args == ("staging_resources_selected",))
                    self.assertEqual(selected.kwargs, {"cpu_kind": smoke_kind, "cpus": smoke_cpus,
                                                      "memory_mb": smoke_memory, "smoke_only": smoke_only})
                self.assertFalse(any(method != "GET" and path.startswith("/machines/aabbcc") for method, path, _ in calls))
                expected_guest = {"cpu_kind": smoke_kind, "cpus": smoke_cpus, "memory_mb": smoke_memory}
                staged = next(body for method, path, body in calls if method == "POST" and path == "/machines")
                restored = next(body for method, path, body in calls if method == "POST" and path == "/volumes")
                self.assertEqual(staged["config"]["guest"], expected_guest)
                self.assertEqual(restored["compute"], expected_guest)
                self.assertEqual(staged["config"]["services"], [])
                self.assertIs(staged["skip_service_registration"], True)
                self.assertEqual(config, original_config)

        def test_runtime_guards_reject_unplanned_source_changes(self):
            plan = {"paths": ["main.py", "config.py"], "changed_paths": ["main.py"]}
            before = {"main.py": "a", "config.py": "b"}
            after = {"main.py": "c", "config.py": "b"}
            self.assertEqual(len(runtime_manifest(plan, before, after, "public-id")["files"]), 2)
            with self.assertRaises(RepairError): runtime_manifest(plan, before, {"main.py": "c", "config.py": "changed"}, "public-id")
            with self.assertRaises(RepairError): runtime_manifest(plan, before, before, "public-id")
            with self.assertRaises(RepairError): runtime_manifest(plan, before, {"main.py": "c", "config.py": None}, "public-id")

        def test_public_plan_rejects_derived_hashes_and_unsafe_paths(self):
            plan = {"schema_version": 2, "enabled": False, "baseline_commit": "a" * 40, "paths": ["main.py"], "changed_paths": ["main.py"]}
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "plan.json"; path.write_text(json.dumps(plan))
                self.assertEqual(load_manifest(path), plan)
                for change in ({"files": []}, {"before_sha256": "a" * 64}, {"paths": ["../main.py"]}, {"changed_paths": ["config.py"]}, {"baseline_commit": "HEAD"}):
                    path.write_text(json.dumps({**plan, **change}))
                    with self.assertRaises(RepairError): load_manifest(path)

        def test_public_identity_uses_public_content_and_rejects_symlinks(self):
            plan = {"changed_paths": ["main.py"]}
            with tempfile.TemporaryDirectory() as directory, patch(__name__ + ".ROOT", Path(directory)):
                path = Path(directory) / "main.py"; path.write_text("x = 1\n")
                first = public_repair_inputs(plan)[1]
                path.write_text("x = 2\n")
                self.assertNotEqual(first, public_repair_inputs(plan)[1])
                path.unlink(); path.symlink_to("other.py")
                with self.assertRaises(RepairError): public_repair_inputs(plan)

        def test_source_states_are_fail_closed_and_idempotent(self):
            manifest = {"files": [{"path": "main.py", "before_sha256": "a", "after_sha256": "b"}]}
            self.assertEqual(source_state({"hashes": {"main.py": "a"}}, manifest), "before")
            self.assertEqual(source_state({"hashes": {"main.py": "b"}}, manifest), "after")
            with self.assertRaises(RepairError): source_state({"hashes": {"main.py": "c"}}, manifest)

        def test_smoke_diagnostics_exclude_private_strings_and_unknown_paths(self):
            secret = "private-chemistry-or-credential"
            smoke = {"ok": False, "worker_cpu_seconds": 12.3, "phase": secret,
                "resource_trace": [{"phase": "target_features", "elapsed_seconds": 3, "rows": 775, "raw": secret}, {"phase": secret, "elapsed_seconds": 4}],
                "worker_samples": [{"elapsed_seconds": 30, "cpu_seconds": 40, "rss_kib": 500000, "secret": secret}],
                "stack_samples": [{"elapsed_seconds": 60, "frames": [{"file": "main.py", "line": 120}, {"file": "sklearn/feature_selection/_mutual_info.py", "line": 320}, {"file": "sklearn/../private.py", "line": 1}, {"file": "/data/" + secret, "line": 1}, {"file": secret + ".py", "line": 2}], "raw": secret}]}
            safe = sanitize_smoke(smoke, ["main.py"])
            self.assertNotIn(secret, json.dumps(safe))
            self.assertEqual(safe["phase"], "Working...")
            self.assertEqual(len(safe["resource_trace"]), 1)
            self.assertEqual([frame["file"] for frame in safe["stack_samples"][0]["frames"]], ["main.py", "sklearn/feature_selection/_mutual_info.py"])
            self.assertEqual(safe["worker_samples"][0]["cpu_seconds"], 40)

        def test_command_failures_report_context_without_captured_output(self):
            import contextlib
            import io
            secret = "private-command-output"
            result = subprocess.CompletedProcess(["docker", "pull"], 17, stdout=secret.encode(), stderr=secret.encode())
            output = io.StringIO()
            with patch(__name__ + ".subprocess.run", return_value=result), contextlib.redirect_stdout(output):
                with self.assertRaisesRegex(RepairError, "command_image_pull_failed"):
                    capture(["docker", "pull", "private-image"])
            self.assertNotIn(secret, output.getvalue())
            self.assertNotIn("private-image", output.getvalue())
            self.assertEqual(json.loads(output.getvalue())["context"], "image_pull")

        def test_cpu_counters_are_numeric_and_distinguish_unlimited_quota(self):
            import ast
            tree = ast.parse(inspect.getsource(remote_smoke))
            function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "cpu_counters")
            namespace = {}
            exec(compile(ast.Module(body=[function], type_ignores=[]), "<cpu-counters>", "exec"), namespace)
            files = {"/proc/stat": "cpu  100 0 50 200 20 0 10 60 20 0\n",
                     "/sys/fs/cgroup/cpu.stat": "usage_usec 1000000\nnr_periods 100\nnr_throttled 40\nthrottled_usec 500000\n",
                     "/sys/fs/cgroup/cpu.max": "max 100000\n"}
            def read(path, *args, **kwargs):
                if str(path) not in files: raise FileNotFoundError
                return files[str(path)]
            with patch("pathlib.Path.read_text", read), patch("os.sysconf", return_value=100):
                counters = namespace["cpu_counters"]()
            self.assertEqual(counters["vm_cpu_steal_seconds"], 0.6)
            self.assertEqual(counters["vm_cpu_total_seconds"], 4.4)
            self.assertEqual(counters["cpu_cgroup_throttled_usec"], 500000)
            self.assertTrue(counters["cpu_cgroup_quota_unlimited"])
            self.assertNotIn("cpu_cgroup_quota_usec", counters)
            self.assertTrue(all(type(value) in (int, float, bool) for value in counters.values()))

        def test_cleanup_never_deletes_production(self):
            state = {"owner": "test", "production_id": "prod", "production_volume": "prodvol", "volume_name": "temporary"}
            calls = []
            def fake(method, path, body=None, **kwargs):
                calls.append((method, path))
                return [{"id": "prod", "config": {"metadata": {OWNER_KEY: "test"}}}]
            with patch(__name__ + ".api", side_effect=fake):
                with self.assertRaises(RepairError): cleanup(state)
            self.assertFalse(any(method == "DELETE" for method, _ in calls))

        def test_remote_functions_are_self_contained_syntax(self):
            for function in (remote_probe, remote_input_identity, remote_idle_runtime, remote_deployment_fence, remote_validation_receipt, remote_smoke, remote_restart, remote_watch_restart):
                compile(inspect.getsource(function), "<remote-helper>", "exec")

        def test_cleanup_waits_for_volume_detachment(self):
            state = {"owner": "test", "production_id": "prod", "production_volume": "prodvol", "volume_name": "temporary"}
            calls, polls = [], [0]
            def fake(method, path, body=None, **kwargs):
                calls.append((method, path))
                if path == "/machines": return [{"id": "smoke", "config": {"metadata": {OWNER_KEY: "test"}}}]
                if path == "/volumes": return [{"id": "tempvol", "name": "temporary", "attached_machine_id": "smoke"}]
                if method == "GET" and path == "/volumes/tempvol":
                    polls[0] += 1
                    return {"id": "tempvol", "attached_machine_id": "smoke" if polls[0] == 1 else None}
                return {}
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"RUNNER_TEMP": directory}), patch(__name__ + ".api", side_effect=fake), patch(__name__ + ".time.sleep"):
                cleanup(state)
            self.assertEqual(polls[0], 2)
            self.assertLess(calls.index(("DELETE", "/machines/smoke?force=true")), calls.index(("DELETE", "/volumes/tempvol")))

        def test_rollback_refuses_unrelated_configuration_change(self):
            state = {"production_update_pending": True, "production_id": "prod", "candidate_image": "candidate", "original_config": {"image": "old", "env": {"key": "original"}}}
            current = {"config": {"image": "candidate", "env": {"key": "new_user_value"}}}
            with patch(__name__ + ".api", return_value=current) as request:
                with self.assertRaisesRegex(RepairError, "rollback_refused_configuration_drift"):
                    rollback_if_needed(state)
            request.assert_called_once_with("GET", "/machines/prod")

    return 0 if unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(RepairTests)).wasSuccessful() else 1


if __name__ == "__main__":
    try:
        if sys.argv[1:] == ["--self-test"]:
            raise SystemExit(self_test())
        if sys.argv[1:] == ["--cleanup"]:
            if state_path().exists(): cleanup(json.loads(state_path().read_text()))
        elif sys.argv[1:] in (["--run"], ["--smoke-only"]):
            def interrupted(signum, frame):
                raise RepairError("workflow_budget_exhausted" if signum == signal.SIGALRM else "termination_requested")
            signal.signal(signal.SIGTERM, interrupted)
            signal.signal(signal.SIGALRM, interrupted)
            signal.alarm(50 * 60)
            deploy(load_manifest(ROOT / "scripts/compass-repair.json"), smoke_only=sys.argv[1:] == ["--smoke-only"])
            signal.alarm(0)
        else:
            raise RepairError("invalid_mode")
    except Exception as exc:
        # Error codes originate in this helper; other exception text is private.
        code = str(exc) if type(exc) is RepairError and re.fullmatch(r"[a-z_0-9]{1,80}", str(exc)) else "unexpected_failure"
        emit("repair_failed", stage=STAGE, code=code)
        raise SystemExit(1)
