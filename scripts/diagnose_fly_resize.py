"""One guarded resource-only Fly resize, with private error-body diagnostics.

No image build, scientific run, fallback size, automatic retry, or rollback.
Only the already-authorized guest CPU/RAM fields are changed. The reviewed
deployment helpers provide source, job, admission, and health checks.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import shlex
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

try:
    from scripts import deploy_compass as deploy
except ModuleNotFoundError:
    import deploy_compass as deploy


TARGET = {"cpu_kind": "performance", "cpus": 1, "memory_mb": 4096}
MAX_ERROR_BYTES = 65536
CATEGORIES = {"capacity_cpu", "capacity_memory", "lease", "version", "unclassified"}
STATE_FILE = "compass-resize-diagnostic-state.json"
ERROR_FILE = "compass-resize-http-error.bin"
SSH_STDOUT_FILE = "compass-resize-ssh-stdout.bin"
SSH_STDERR_FILE = "compass-resize-ssh-stderr.bin"
SSH_ERROR_MARKER = "COMPASS_RESIZE_EXCEPTION_V1 "
SSH_PHASES = {"initial_probe", "admission_probe", "admission_acquire",
              "post_resize_probe", "admission_release"}
REMOTE_EXCEPTION_TYPES = {"ValueError", "TypeError", "KeyError", "IndexError",
    "AttributeError", "FileNotFoundError", "PermissionError", "OSError",
    "ModuleNotFoundError", "ImportError", "SyntaxError", "TimeoutError",
    "JSONDecodeError", "Timeout"}
REMOTE_ERROR_CODES = {"unsafe_source_path", "unsupported_streamlit_version_format",
    "invalid_deployment_fence_request", "invalid_deployment_fence_contract",
    "live_admission_contract_mismatch", "unsafe_deployment_fence_directory",
    "invalid_deployment_fence_marker", "deployment_fence_owned_elsewhere",
    "production_cancellation_active", "deployment_fence_job_scan_limit",
    "deployment_fence_job_state_unknown", "production_compute_job_active",
    "deployment_fence_not_enforced"}
OPERATION_BUDGET_SECONDS = 240
CLEANUP_BUDGET_SECONDS = 75
DEFINITIVE_REJECTION_STATUS = {400, 409, 412, 422}


class ResizeError(Exception):
    pass


class OperationDeadline(BaseException):
    """Bypass per-request Exception handlers so the whole phase stops."""


def deadline_signal(signum, frame):
    raise OperationDeadline()


@contextmanager
def deadline(seconds):
    previous = signal.signal(signal.SIGALRM, deadline_signal)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class HttpFailure(ResizeError):
    def __init__(self, status: int, category: str):
        self.status = status
        self.category = category if category in CATEGORIES else "unclassified"
        super().__init__("http_failure")


def classify_error(payload: bytes) -> str:
    """Interpret bounded text as data; never include its contents in output."""
    message = payload[:MAX_ERROR_BYTES].decode("utf-8", errors="replace").lower()
    cpu_code = re.search(r"\bcpu_overcommit_exceeded\b", message)
    memory_code = re.search(r"\bmemory_overcommit_exceeded\b", message)
    if cpu_code or memory_code:
        if cpu_code and memory_code:
            return "unclassified"
        return "capacity_cpu" if cpu_code else "capacity_memory"
    if re.search(r"\bleas(?:e|ed)\b|lease_nonce|lease-nonce", message):
        return "lease"
    if re.search(r"current[_ -]version|version (?:mismatch|conflict)|stale (?:instance|version)|instance[_ -]version", message):
        return "version"
    capacity = re.search(r"insufficient|not enough|out of|no (?:available )?capacity|capacity (?:unavailable|exhausted)|unable to (?:allocate|reserve)|could not (?:allocate|reserve)", message)
    if capacity:
        memory = bool(re.search(r"\bmemory\b|\bram\b", message))
        cpu = bool(re.search(r"\bcpu(?:s)?\b|\bvcpu(?:s)?\b|performance[-_ ](?:cpu|1x)|\bcompute\b", message))
        if memory and not cpu:
            return "capacity_memory"
        if cpu and not memory:
            return "capacity_cpu"
    return "unclassified"


def private_path(name: str) -> Path:
    return Path(os.environ["RUNNER_TEMP"]) / name


def save_private(path: Path, payload: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        output.write(payload)
        output.flush()
        os.fsync(output.fileno())
    temporary.chmod(0o600)
    os.replace(temporary, path)


def save_state(state: dict) -> None:
    save_private(private_path(STATE_FILE), json.dumps(state, allow_nan=False).encode())


def ssh_failure_details(stdout: bytes, stderr: bytes) -> dict:
    """Return public enums only; private paths, messages and commands stay local."""
    for line in stdout[:MAX_ERROR_BYTES].splitlines():
        if not line.startswith(SSH_ERROR_MARKER.encode()):
            continue
        try:
            value = json.loads(line[len(SSH_ERROR_MARKER):])
        except (ValueError, UnicodeError):
            continue
        if (isinstance(value, dict) and set(value) == {"type", "code"}
                and isinstance(value.get("type"), str) and isinstance(value.get("code"), str)
                and value.get("type") in REMOTE_EXCEPTION_TYPES | {"unclassified"}
                and value.get("code") in REMOTE_ERROR_CODES | {"unclassified"}):
            return {"category": "remote_exception", "exception_type": value["type"],
                    "code": value["code"]}
    message = stderr[:MAX_ERROR_BYTES].decode("utf-8", errors="replace").lower()
    categories = (
        ("ssh_authentication", r"unable to authenticate|authentication failed|permission denied \(publickey\)"),
        ("ssh_handshake", r"ssh: handshake failed"),
        ("ssh_network", r"no route to host|network is unreachable|connection refused"),
        ("ssh_timeout", r"i/o timeout|context deadline exceeded|connection timed out"),
        ("ssh_machine_unavailable", r"no (?:running )?(?:machines|instances) (?:found|available)|machine is not running"),
        ("ssh_remote_executable", r"python: (?:command )?not found|exec: \"python\": executable file not found"),
    )
    for category, pattern in categories:
        if re.search(pattern, message):
            return {"category": category}
    return {"category": "unclassified"}


def diagnostic_ssh(machine_id, function, payload, *, phase, timeout=60):
    """The reviewed SSH operation with bounded, allowlisted failure evidence."""
    if (phase not in SSH_PHASES or function not in (deploy.remote_probe, deploy.remote_deployment_fence)
            or not re.fullmatch(r"[a-f0-9]{6,32}", machine_id)):
        raise ResizeError("invalid_diagnostic_probe")
    program = inspect.getsource(function)
    program += "\nimport json, sys\ntry:\n    result=" + function.__name__ + "(json.loads(sys.stdin.buffer.read(4194305)))\n"
    program += "    print(" + repr(deploy.MARKER) + "+json.dumps(result))\nexcept Exception as exc:\n"
    program += "    kind=type(exc).__name__\n    code=exc.args[0] if exc.args and isinstance(exc.args[0], str) else ''\n"
    program += "    safe={'type': kind if kind in " + repr(sorted(REMOTE_EXCEPTION_TYPES)) + " else 'unclassified', 'code': code if code in " + repr(sorted(REMOTE_ERROR_CODES)) + " else 'unclassified'}\n"
    program += "    print(" + repr(SSH_ERROR_MARKER) + "+json.dumps(safe))\n    sys.exit(1)\n"
    command = ["flyctl", "ssh", "console", "-a", deploy.APP, "--machine", machine_id,
               "-q", "-C", "python -I -B -c " + shlex.quote(program)]
    deploy.emit("resize_probe", phase=phase, state="started")
    try:
        result = subprocess.run(command, input=json.dumps(payload).encode(),
                                capture_output=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        save_private(private_path(SSH_STDOUT_FILE), (exc.stdout or b"")[:MAX_ERROR_BYTES])
        save_private(private_path(SSH_STDERR_FILE), (exc.stderr or b"")[:MAX_ERROR_BYTES])
        deploy.emit("resize_probe_failed", phase=phase, category="ssh_timeout")
        raise ResizeError("diagnostic_ssh_timeout") from None
    except OSError:
        deploy.emit("resize_probe_failed", phase=phase, category="ssh_unavailable")
        raise ResizeError("diagnostic_ssh_unavailable") from None
    if result.returncode:
        save_private(private_path(SSH_STDOUT_FILE), result.stdout[:MAX_ERROR_BYTES])
        save_private(private_path(SSH_STDERR_FILE), result.stderr[:MAX_ERROR_BYTES])
        deploy.emit("resize_probe_failed", phase=phase, exit_code=result.returncode,
                    **ssh_failure_details(result.stdout, result.stderr))
        raise ResizeError("diagnostic_ssh_failed")
    if len(result.stdout) > MAX_ERROR_BYTES:
        deploy.emit("resize_probe_failed", phase=phase, category="response_too_large")
        raise ResizeError("diagnostic_ssh_response_too_large")
    try:
        lines = [line[len(deploy.MARKER):] for line in result.stdout.decode().splitlines()
                 if line.startswith(deploy.MARKER)]
        if len(lines) != 1:
            raise ValueError()
        value = json.loads(lines[0])
        if not isinstance(value, dict):
            raise ValueError()
    except (ValueError, UnicodeError):
        save_private(private_path(SSH_STDOUT_FILE), result.stdout[:MAX_ERROR_BYTES])
        save_private(private_path(SSH_STDERR_FILE), result.stderr[:MAX_ERROR_BYTES])
        deploy.emit("resize_probe_failed", phase=phase, category="invalid_remote_response")
        raise ResizeError("diagnostic_ssh_invalid_response") from None
    deploy.emit("resize_probe", phase=phase, state="verified_response")
    return value


def remove_private_diagnostics():
    for name in (ERROR_FILE, SSH_STDOUT_FILE, SSH_STDERR_FILE):
        private_path(name).unlink(missing_ok=True)


def api(method, path, body=None, *, nonce=None, missing_ok=False):
    """The same Fly transport, plus a bounded private HTTP-error capture."""
    if deploy.APP != "mof-compass" or not re.fullmatch(r"/[A-Za-z0-9_/-]+", path):
        raise ResizeError("invalid_target")
    headers = {"Authorization": "Bearer " + os.environ["FLY_API_TOKEN"],
               "Content-Type": "application/json"}
    if nonce:
        headers["fly-machine-lease-nonce"] = nonce
    request = urllib.request.Request(
        "https://api.machines.dev/v1/apps/" + deploy.APP + path,
        data=None if body is None else json.dumps(body).encode(),
        headers=headers, method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            raw = response.read(8 * 1024 * 1024 + 1)
    except urllib.error.HTTPError as exc:
        if missing_ok and exc.code == 404:
            return {}
        payload = exc.read(MAX_ERROR_BYTES + 1)[:MAX_ERROR_BYTES]
        save_private(private_path(ERROR_FILE), payload)
        category = classify_error(payload)
        deploy.emit("resize_http_failure", category=category, http_status=int(exc.code))
        raise HttpFailure(int(exc.code), category) from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise ResizeError("transport_failed") from None
    if len(raw) > 8 * 1024 * 1024:
        raise ResizeError("response_too_large")
    try:
        return json.loads(raw) if raw else {}
    except (ValueError, UnicodeError):
        raise ResizeError("invalid_response") from None


def owner() -> str:
    run = os.environ["GITHUB_RUN_ID"] + "-" + os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    if not re.fullmatch(r"[0-9]{1,20}-[0-9]{1,4}", run):
        raise ResizeError("invalid_run")
    return hashlib.sha256(("compass-resource-resize-" + run).encode()).hexdigest()[:32]


def resized_config(original: dict) -> dict:
    guest = original.get("guest")
    if (not isinstance(guest, dict) or type(guest.get("cpu_kind")) is not str
            or any(type(guest.get(key)) is not int for key in ("cpus", "memory_mb"))
            or tuple(guest[key] for key in ("cpu_kind", "cpus", "memory_mb"))
            not in {("shared", 2, 2048), ("performance", 1, 4096)}
            or not isinstance(original.get("image"), str)
            or re.fullmatch(r"registry\.fly\.io/mof-compass@sha256:[a-f0-9]{64}", original["image"]) is None):
        raise ResizeError("unreviewed_resource_profile")
    updated = copy.deepcopy(original)
    updated["guest"].update(TARGET)
    return updated


def select_production(machines):
    if not isinstance(machines, list):
        raise ResizeError("invalid_machine_list")
    candidates = [machine for machine in machines if isinstance(machine, dict)
                  and not machine.get("config", {}).get("metadata", {}).get(deploy.OWNER_KEY)
                  and any(mount.get("path") == "/data" for mount in machine.get("config", {}).get("mounts", []))]
    if len(candidates) != 1:
        raise ResizeError("production_selection_ambiguous")
    machine = candidates[0]
    if (machine.get("state") != "started" or not isinstance(machine.get("id"), str)
            or not re.fullmatch(r"[a-f0-9]{12,32}", machine["id"])
            or not isinstance(machine.get("instance_id"), str) or not machine["instance_id"]):
        raise ResizeError("production_not_ready")
    return machine


def require_same_machine(machine: dict, state: dict) -> str:
    if machine.get("id") != state["machine_id"]:
        raise ResizeError("machine_identity_changed")
    actual = machine.get("config")
    if actual == state["target_config"]:
        return "target"
    if actual == state["original_config"]:
        return "original"
    raise ResizeError("configuration_drift")


def require_original_machine(machine: dict, state: dict) -> None:
    if (require_same_machine(machine, state) != "original" or machine.get("state") != "started"
            or not isinstance(machine.get("instance_id"), str) or not machine["instance_id"]):
        raise ResizeError("production_changed")


def require_current_lease(machine: dict, nonce: str) -> None:
    response = api("GET", "/machines/" + machine["id"] + "/lease")
    lease = response.get("data") or {}
    checks = {"lease_current_nonce_owned": lease.get("nonce") == nonce,
              "current_version_present": isinstance(machine.get("instance_id"), str)
                  and bool(machine["instance_id"])}
    expiry = lease.get("expires_at")
    if type(expiry) in (int, float) and math.isfinite(expiry):
        checks["lease_unexpired"] = expiry > time.time()
    if "version" in machine:
        checks["version_matches_instance_id"] = machine["version"] == machine["instance_id"]
    if "current_version" in machine:
        checks["current_version_matches_instance_id"] = machine["current_version"] == machine["instance_id"]
    deploy.emit("resize_preflight", **checks)
    if not all(checks.values()):
        raise ResizeError("lease_or_version_unproven")


def verify_health_and_source(state: dict, *, seconds=180) -> str:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        current = api("GET", "/machines/" + state["machine_id"])
        outcome = require_same_machine(current, state)
        if (outcome == "original" and state.get("update_attempted")
                and state.get("update_response") != "definitive_rejection"):
            # An accepted or interrupted write might still be in flight. An
            # immediate old-config read does not prove safe recovery.
            time.sleep(3)
            continue
        if current.get("state") == "started":
            probe = diagnostic_ssh(state["machine_id"], deploy.remote_probe,
                               {"paths": state["source_paths"], "health": True},
                               phase="post_resize_probe", timeout=30)
            if (probe.get("hashes") != state["source_hashes"]
                    or probe.get("runtime_entrypoint_sha256") != state["entrypoint_sha256"]):
                raise ResizeError("source_identity_changed")
            if probe.get("health") is True:
                return outcome
        time.sleep(3)
    raise ResizeError("health_unproven")


def cleanup() -> bool:
    path = private_path(STATE_FILE)
    if not path.exists():
        remove_private_diagnostics()
        return True
    if path.is_symlink() or path.stat().st_size > 2 * 1024 * 1024:
        raise ResizeError("invalid_recovery_state")
    state = json.loads(path.read_bytes())
    if state.get("owner") != owner():
        raise ResizeError("recovery_owner_mismatch")
    complete = True
    if state.get("fence_pending"):
        try:
            outcome = verify_health_and_source(state)
            released = diagnostic_ssh(state["machine_id"], deploy.remote_deployment_fence,
                                  {"owner": state["owner"], "contract": state["contract"],
                                   "action": "release"}, phase="admission_release", timeout=60)
            if released.get("released") is not True:
                raise ResizeError("fence_release_unproven")
            state.update(fence_pending=False, observed_outcome=outcome)
            save_state(state)
        except Exception:
            complete = False
            deploy.emit("resize_cleanup", fence_released=False, recovery_required=True)
    if state.get("lease_nonce"):
        try:
            response = api("GET", "/machines/" + state["machine_id"] + "/lease", missing_ok=True)
            lease = response.get("data") or {}
            if lease.get("nonce"):
                if lease["nonce"] != state["lease_nonce"]:
                    raise ResizeError("lease_owner_changed")
                api("DELETE", "/machines/" + state["machine_id"] + "/lease", nonce=state["lease_nonce"])
            state.pop("lease_nonce", None)
            save_state(state)
        except Exception:
            complete = False
            deploy.emit("resize_cleanup", lease_released=False, recovery_required=True)
    if complete:
        path.unlink(missing_ok=True)
        remove_private_diagnostics()
        deploy.emit("resize_cleanup", fence_released=True, lease_released=True, recovery_required=False)
    return complete


def run() -> int:
    deploy.emit("resize_runtime", python_version=".".join(str(part) for part in sys.version_info[:3]))
    if private_path(STATE_FILE).exists():
        raise ResizeError("pending_resize_recovery")
    machine = select_production(api("GET", "/machines"))
    original = machine["config"]
    target = resized_config(original)
    mounts = original.get("mounts", [])
    if (len(mounts) != 1 or mounts[0].get("path") != "/data"
            or not isinstance(mounts[0].get("volume"), str)
            or not re.fullmatch(r"vol_[a-zA-Z0-9]+", mounts[0]["volume"])):
        raise ResizeError("unexpected_volume_mounts")
    volume = api("GET", "/volumes/" + mounts[0]["volume"])
    if volume.get("encrypted") is not True or volume.get("attached_machine_id") != machine["id"]:
        raise ResizeError("volume_identity_unproven")
    paths = deploy.load_manifest(deploy.ROOT / "scripts/compass-repair.json")["paths"]
    probe = diagnostic_ssh(machine["id"], deploy.remote_probe,
                       {"paths": paths, "health": True, "check_jobs": True},
                       phase="initial_probe", timeout=60)
    deploy.require_idle_production(probe)
    if (probe.get("health") is not True or not isinstance(probe.get("hashes"), dict)
            or set(probe["hashes"]) != set(paths)):
        raise ResizeError("initial_health_or_source_unproven")
    contract = deploy.deployment_fence_contract()
    identity = owner()
    checked = diagnostic_ssh(machine["id"], deploy.remote_deployment_fence,
                         {"owner": identity, "contract": contract, "action": "probe"},
                         phase="admission_probe", timeout=60)
    if checked.get("admission_contract_verified") is not True:
        raise ResizeError("admission_contract_unproven")
    if target == original:
        deploy.emit("resize_already_applied", resources_verified=True, image_preserved=True, web_health=True)
        return 0
    state = {"owner": identity, "machine_id": machine["id"], "original_config": original,
             "target_config": target, "source_paths": paths, "source_hashes": probe["hashes"],
             "entrypoint_sha256": probe.get("runtime_entrypoint_sha256"), "contract": contract,
             "fence_pending": False, "update_attempted": False}
    save_state(state)
    lease = api("POST", "/machines/" + machine["id"] + "/lease",
                {"ttl": 600, "description": "Authorized COMPASS resource resize"})
    nonce = (lease.get("data") or {}).get("nonce")
    if not isinstance(nonce, str) or not nonce:
        raise ResizeError("lease_unproven")
    state["lease_nonce"] = nonce
    save_state(state)
    current = api("GET", "/machines/" + machine["id"])
    require_original_machine(current, state)
    state["fence_pending"] = True
    save_state(state)
    fenced = diagnostic_ssh(machine["id"], deploy.remote_deployment_fence,
                        {"owner": identity, "contract": contract, "action": "acquire"},
                        phase="admission_acquire", timeout=60)
    if fenced.get("fenced") is not True or fenced.get("admission_contract_verified") is not True:
        raise ResizeError("admission_fence_unproven")
    current = api("GET", "/machines/" + machine["id"])
    require_original_machine(current, state)
    require_current_lease(current, nonce)
    state["update_attempted"] = True
    state["update_response"] = "ambiguous"
    save_state(state)
    response_failed = False
    try:
        api("POST", "/machines/" + machine["id"],
            {"config": target, "current_version": current["instance_id"]}, nonce=nonce)
        state["update_response"] = "accepted"
    except HttpFailure as exc:
        response_failed = True
        if exc.status in DEFINITIVE_REJECTION_STATUS and exc.category != "unclassified":
            state["update_response"] = "definitive_rejection"
    except ResizeError:
        response_failed = True
    finally:
        save_state(state)
    outcome = verify_health_and_source(state)
    state["observed_outcome"] = outcome
    save_state(state)
    deploy.emit("resize_outcome", applied=outcome == "target", image_preserved=True,
                other_configuration_preserved=True, source_preserved=True, web_health=True,
                response_failed=response_failed)
    return 0 if outcome == "target" else 1


def self_test() -> bool:
    import unittest
    from unittest.mock import patch

    class Tests(unittest.TestCase):
        def test_only_authorized_guest_fields_change(self):
            original = {"image": "registry.fly.io/mof-compass@sha256:" + "a" * 64,
                "guest": {"cpu_kind": "shared", "cpus": 2,
                "memory_mb": 2048, "kernel_args": ["preserved"]}, "env": {"PRIVATE": "preserved"},
                "mounts": [{"path": "/data", "volume": "vol_test"}], "services": [{"unchanged": True}]}
            before = copy.deepcopy(original)
            updated = resized_config(original)
            expected = copy.deepcopy(original); expected["guest"].update(TARGET)
            self.assertEqual(updated, expected)
            self.assertEqual(original, before)
            for guest in ({"cpu_kind": "shared", "cpus": 4, "memory_mb": 4096},
                          {"cpu_kind": "performance", "cpus": True, "memory_mb": 4096}):
                with self.assertRaises(ResizeError):
                    resized_config({**original, "guest": guest})
            with self.assertRaises(ResizeError):
                resized_config({**original, "image": "registry.fly.io/mof-compass:mutable"})

        def test_classification_is_bounded_and_specific(self):
            cases = {b"insufficient cpu capacity PRIVATE": "capacity_cpu",
                     b'{"error":"cpu_overcommit_exceeded","message":"PRIVATE"}': "capacity_cpu",
                     b'{"error":"memory_overcommit_exceeded","message":"PRIVATE"}': "capacity_memory",
                     b"cpu_overcommit_exceeded memory_overcommit_exceeded PRIVATE": "unclassified",
                     b"could not reserve memory PRIVATE": "capacity_memory",
                     b"lease nonce mismatch PRIVATE": "lease",
                     b"current_version is stale PRIVATE": "version",
                     b"insufficient cpu and memory PRIVATE": "unclassified",
                     b"PRIVATE": "unclassified"}
            for payload, category in cases.items():
                self.assertEqual(classify_error(payload), category)
            self.assertEqual(classify_error(b"x" * MAX_ERROR_BYTES + b" insufficient cpu"), "unclassified")

        def test_http_body_stays_private_and_only_category_is_emitted(self):
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                    "RUNNER_TEMP": directory, "FLY_API_TOKEN": "PRIVATE_TOKEN"}):
                error = urllib.error.HTTPError("https://private.invalid", 400, "PRIVATE_ERROR", {},
                                              io.BytesIO(b"insufficient cpu PRIVATE" + b"x" * MAX_ERROR_BYTES))
                output = io.StringIO()
                from contextlib import redirect_stdout
                with patch.object(urllib.request, "urlopen", side_effect=error), redirect_stdout(output):
                    with self.assertRaises(HttpFailure) as caught:
                        api("POST", "/machines/aaaaaaaaaaaaaa", {"config": {"PRIVATE": True}})
                self.assertEqual(caught.exception.category, "capacity_cpu")
                self.assertNotIn("PRIVATE", output.getvalue())
                path = private_path(ERROR_FILE)
                self.assertEqual(path.stat().st_size, MAX_ERROR_BYTES)
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

        def test_ssh_diagnostic_exposes_only_fixed_categories(self):
            marker = SSH_ERROR_MARKER.encode()
            self.assertEqual(ssh_failure_details(marker + b'{"type":"ValueError","code":"unsafe_source_path"}', b"PRIVATE"),
                {"category": "remote_exception", "exception_type": "ValueError", "code": "unsafe_source_path"})
            for value in ({"type": "PRIVATE", "code": "PRIVATE"},
                          {"type": [], "code": "unsafe_source_path"},
                          {"type": "ValueError", "code": "unsafe_source_path", "PRIVATE": True}):
                self.assertEqual(ssh_failure_details(marker + json.dumps(value).encode(), b"PRIVATE"),
                                 {"category": "unclassified"})
            self.assertEqual(ssh_failure_details(b"PRIVATE", b"ssh: handshake failed PRIVATE"),
                             {"category": "ssh_handshake"})
            self.assertEqual(ssh_failure_details(b"", b"x" * MAX_ERROR_BYTES + b"ssh: handshake failed"),
                             {"category": "unclassified"})

        def test_ssh_failure_private_capture_is_bounded_and_restricted(self):
            from contextlib import redirect_stdout
            result = subprocess.CompletedProcess([], 1, b"PRIVATE" + b"x" * MAX_ERROR_BYTES,
                                                 b"connection refused PRIVATE" + b"x" * MAX_ERROR_BYTES)
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"RUNNER_TEMP": directory}), \
                    patch.object(subprocess, "run", return_value=result), redirect_stdout(io.StringIO()) as output:
                with self.assertRaises(ResizeError):
                    diagnostic_ssh("a" * 14, deploy.remote_probe, {"PRIVATE": True}, phase="initial_probe")
                self.assertNotIn("PRIVATE", output.getvalue())
                self.assertIn('"category": "ssh_network"', output.getvalue())
                for name in (SSH_STDOUT_FILE, SSH_STDERR_FILE):
                    path = private_path(name)
                    self.assertEqual(path.stat().st_size, MAX_ERROR_BYTES)
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
                self.assertTrue(cleanup())
                self.assertEqual(list(Path(directory).iterdir()), [])

        def test_generated_remote_program_catches_real_exception_without_message(self):
            from contextlib import redirect_stdout
            run_local = subprocess.run
            def execute_program(command, **options):
                self.assertEqual(command[:3], ["flyctl", "ssh", "console"])
                remote = shlex.split(command[-1])
                self.assertEqual(remote[:4], ["python", "-I", "-B", "-c"])
                return run_local([sys.executable, "-I", "-B", "-c", remote[4]], **options)
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"RUNNER_TEMP": directory}), \
                    patch.object(subprocess, "run", side_effect=execute_program), redirect_stdout(io.StringIO()) as output:
                with self.assertRaises(ResizeError):
                    diagnostic_ssh("a" * 14, deploy.remote_probe, {"paths": ["../../PRIVATE"]},
                                   phase="initial_probe")
                self.assertNotIn("PRIVATE", output.getvalue())
                self.assertIn('"exception_type": "ValueError"', output.getvalue())
                self.assertIn('"code": "unsafe_source_path"', output.getvalue())
                self.assertTrue(cleanup())

        def test_ssh_success_preserves_private_result_without_logging(self):
            from contextlib import redirect_stdout
            value = {"PRIVATE": "PRIVATE_HASH"}
            result = subprocess.CompletedProcess([], 0, (deploy.MARKER + json.dumps(value)).encode(), b"PRIVATE")
            with patch.object(subprocess, "run", return_value=result), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(diagnostic_ssh("a" * 14, deploy.remote_probe, {}, phase="initial_probe"), value)
                self.assertNotIn("PRIVATE", output.getvalue())

        def test_exact_original_or_target_required_for_cleanup(self):
            state = {"machine_id": "aaaaaaaaaaaaaa", "original_config": {"image": "old"},
                     "target_config": {"image": "old", "guest": TARGET}}
            for config, expected in ((state["original_config"], "original"), (state["target_config"], "target")):
                self.assertEqual(require_same_machine({"id": state["machine_id"], "config": config}, state), expected)
            for machine in ({"id": "other", "config": state["original_config"]},
                            {"id": state["machine_id"], "config": {"image": "different"}}):
                with self.assertRaises(ResizeError):
                    require_same_machine(machine, state)

        def test_single_production_and_no_stopped_machine_autostart(self):
            machine = {"id": "a" * 14, "instance_id": "version", "state": "started",
                       "config": {"mounts": [{"path": "/data"}]}}
            self.assertEqual(select_production([machine]), machine)
            for machines in ([], [machine, machine], [{**machine, "state": "stopped"}]):
                with self.assertRaises(ResizeError):
                    select_production(machines)

        def exercise_lifecycle(self, mode):
            """Exercise the real driver and cleanup, replacing external I/O only."""
            from contextlib import redirect_stdout
            import itertools
            machine = {"id": "a" * 14, "instance_id": "PRIVATE_VERSION", "state": "started",
                       "config": {"image": "registry.fly.io/mof-compass@sha256:" + "a" * 64,
                           "guest": {"cpu_kind": "shared", "cpus": 2,
                           "memory_mb": 2048}, "mounts": [{"path": "/data", "volume": "vol_test"}],
                           "env": {"PRIVATE": "unchanged"}, "services": [{"PRIVATE": "unchanged"}]}}
            original = copy.deepcopy(machine["config"])
            path = "/machines/" + machine["id"]
            calls, fences = [], []
            probe = {"hashes": {"Dockerfile": "a" * 64}, "runtime_entrypoint_sha256": "b" * 64,
                     "health": True, "jobs": {"scan_complete": True, "active_jobs": 0,
                                              "uncertain_jobs": 0}}
            if mode == "active_job":
                probe["jobs"]["active_jobs"] = 1

            def fake_api(method, requested, body=None, **options):
                calls.append((method, requested, copy.deepcopy(body), options))
                if method == "GET" and requested == "/machines":
                    return [copy.deepcopy(machine)]
                if method == "GET" and requested == "/volumes/vol_test":
                    return {"encrypted": True, "attached_machine_id": machine["id"]}
                if method == "GET" and requested == path:
                    return copy.deepcopy(machine)
                if requested == path + "/lease":
                    if method == "DELETE":
                        return {}
                    return {"data": {"nonce": "PRIVATE_NONCE", "expires_at": time.time() + 600}}
                if method == "POST" and requested == path:
                    self.assertEqual(options, {"nonce": "PRIVATE_NONCE"})
                    self.assertEqual(body, {"config": resized_config(original),
                                            "current_version": "PRIVATE_VERSION"})
                    if mode == "rejected":
                        raise HttpFailure(400, "capacity_cpu")
                    if mode == "ambiguous_original":
                        raise ResizeError("transport_failed")
                    if mode == "server_error_original":
                        raise HttpFailure(500, "capacity_cpu")
                    if mode == "timeout_original":
                        raise HttpFailure(408, "version")
                    if mode == "unclassified_rejection_original":
                        raise HttpFailure(400, "unclassified")
                    if mode == "accepted_original":
                        return copy.deepcopy(machine)
                    machine["config"] = copy.deepcopy(body["config"])
                    if mode == "drift":
                        machine["config"]["image"] = "UNREVIEWED_IMAGE"
                    if mode == "applied_response_lost":
                        raise ResizeError("transport_failed")
                    return copy.deepcopy(machine)
                self.fail("unexpected external request")

            def fake_ssh(machine_id, function, request, **options):
                self.assertEqual(machine_id, machine["id"])
                if function is deploy.remote_probe:
                    return copy.deepcopy(probe)
                self.assertIs(function, deploy.remote_deployment_fence)
                fences.append(request["action"])
                if request["action"] == "release":
                    return {"released": True}
                return {"admission_contract_verified": True, "fenced": True}

            module = sys.modules[__name__]
            with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                    "RUNNER_TEMP": directory, "GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "1"}), \
                    patch.object(module, "api", side_effect=fake_api), \
                    patch.object(module, "diagnostic_ssh", side_effect=fake_ssh), \
                    patch.object(deploy, "load_manifest", return_value={"paths": ["Dockerfile"]}), \
                    patch.object(deploy, "deployment_fence_contract", return_value={"contract": "digest"}), \
                    patch.object(time, "monotonic", side_effect=itertools.count(0, 100)), \
                    patch.object(time, "sleep"), \
                    patch.object(sys, "argv", ["diagnostic", "--run"]), redirect_stdout(io.StringIO()) as output:
                result = main()
                self.assertNotIn("PRIVATE", output.getvalue())
                self.assertNotIn("UNREVIEWED", output.getvalue())
                retained = json.loads(private_path(STATE_FILE).read_bytes()) if private_path(STATE_FILE).exists() else None
            updates = [call for call in calls if call[0:2] == ("POST", path)]
            self.assertEqual(len(updates), 0 if mode == "active_job" else 1)
            self.assertFalse(any(call[1].endswith(("/start", "/stop", "/restart")) for call in calls))
            if mode in {"drift", "ambiguous_original", "server_error_original", "timeout_original",
                        "unclassified_rejection_original", "accepted_original"}:
                self.assertEqual(result, 1)
                self.assertNotIn("release", fences)
                self.assertTrue(retained["fence_pending"])
                self.assertNotIn("lease_nonce", retained)
                self.assertEqual(machine["config"]["image"],
                                 "UNREVIEWED_IMAGE" if mode == "drift" else original["image"])
            elif mode == "active_job":
                self.assertEqual(result, 1)
                self.assertEqual(fences, [])
                self.assertIsNone(retained)
                self.assertFalse(any(call[0] != "GET" for call in calls))
            else:
                self.assertEqual(result, 1 if mode == "rejected" else 0)
                self.assertEqual(fences, ["probe", "acquire", "release"])
                self.assertIsNone(retained)
                self.assertEqual(machine["config"], original if mode == "rejected" else resized_config(original))
                self.assertEqual(sum(call[0:2] == ("DELETE", path + "/lease") for call in calls), 1)

        def test_success_changes_only_approved_resources_and_releases_owned_fence(self):
            self.exercise_lifecycle("success")

        def test_rejected_update_keeps_original_without_retry_or_rollback(self):
            self.exercise_lifecycle("rejected")

        def test_lost_response_uses_observed_target_without_second_update(self):
            self.exercise_lifecycle("applied_response_lost")

        def test_uncertain_config_drift_retains_admission_fence(self):
            self.exercise_lifecycle("drift")

        def test_ambiguous_write_cannot_release_fence_from_old_healthy_config(self):
            for mode in ("ambiguous_original", "server_error_original", "timeout_original",
                         "unclassified_rejection_original", "accepted_original"):
                with self.subTest(mode=mode):
                    self.exercise_lifecycle(mode)

        def test_deadline_interrupts_phase_and_restores_handler(self):
            previous = signal.getsignal(signal.SIGALRM)
            with self.assertRaises(OperationDeadline):
                with deadline(0.01):
                    signal.pause()
            self.assertIs(signal.getsignal(signal.SIGALRM), previous)
            self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0.0, 0.0))

        def test_active_job_blocks_all_mutation(self):
            self.exercise_lifecycle("active_job")

        def test_lease_and_current_version_must_match(self):
            module = sys.modules[__name__]
            machine = {"id": "a" * 14, "instance_id": "PRIVATE_VERSION", "version": "PRIVATE_VERSION",
                       "current_version": "PRIVATE_VERSION"}
            for lease, current in (({"nonce": "other"}, machine),
                                   ({"nonce": "owned", "expires_at": time.time() - 1}, machine),
                                   ({"nonce": "owned"}, {**machine, "version": "other"}),
                                   ({"nonce": "owned"}, {**machine, "current_version": "other"})):
                with patch.object(module, "api", return_value={"data": lease}), patch.object(deploy, "emit"):
                    with self.assertRaises(ResizeError):
                        require_current_lease(current, "owned")

    return unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful()


def main() -> int:
    if sys.argv[1:] == ["--self-test"]:
        return 0 if self_test() else 1
    if sys.argv[1:] not in (["--run"], ["--cleanup"]):
        raise SystemExit("Use --self-test, --run, or --cleanup")
    result = 1
    previous_handlers = {number: signal.signal(number, deadline_signal)
                         for number in (signal.SIGTERM, signal.SIGINT)}
    try:
        if sys.argv[1:] == ["--cleanup"]:
            with deadline(CLEANUP_BUDGET_SECONDS):
                return 0 if cleanup() else 1
        with deadline(OPERATION_BUDGET_SECONDS):
            result = run()
    except HttpFailure as exc:
        deploy.emit("resize_failed", category=exc.category, http_status=exc.status)
    except Exception:
        deploy.emit("resize_failed", category="unclassified")
    except OperationDeadline:
        deploy.emit("resize_deadline", recovery_required=True)
    finally:
        if sys.argv[1:] == ["--run"]:
            try:
                with deadline(CLEANUP_BUDGET_SECONDS):
                    if not cleanup():
                        result = 1
            except (Exception, OperationDeadline):
                deploy.emit("resize_cleanup", recovery_required=True)
                result = 1
        for number, handler in previous_handlers.items():
            signal.signal(number, handler)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
