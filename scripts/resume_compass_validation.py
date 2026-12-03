"""Reuse one immutable, fully validated proof after fresh read-only checks."""
from __future__ import annotations

import json
import re
import time

try:
    from scripts import deploy_compass as deploy
    from scripts import diagnose_host_handoff as retained
except ModuleNotFoundError:
    import deploy_compass as deploy
    import diagnose_host_handoff as retained

MAX_AGE_SECONDS = 7200


def expected_selector():
    return {"owner": retained.RECEIPT_OWNER, "source_run": retained.VALIDATED_RUN,
        "source_commit": retained.VALIDATED_COMMIT, "candidate_image": retained.CANDIDATE_IMAGE,
        "max_age_seconds": MAX_AGE_SECONDS}


def validate_selector(selector):
    if (not isinstance(selector, dict) or selector != expected_selector()
            or type(selector.get("max_age_seconds")) is not int):
        raise deploy.RepairError("unreviewed_retained_validation_selector")


def validate_retained_receipt(receipt, owner, selector):
    validate_selector(selector)
    result = deploy.remote_validation_receipt({"action": "validate", "owner": owner, "receipt": receipt})
    if (owner != selector["owner"] or receipt["owner"] != selector["owner"]
            or receipt["source_run"] != selector["source_run"] or receipt["source_commit"] != selector["source_commit"]
            or receipt["candidate_image"] != selector["candidate_image"]
            or not 0 <= time.time() - receipt["validated_at"] <= selector["max_age_seconds"]):
        raise deploy.RepairError("retained_validation_provenance_or_age_changed")
    return result["receipt_sha256"]


def remote_scientific_context_identity(request):
    """Reproduce request/campaign digests without importing or changing science."""
    import ast
    import hashlib
    import json
    import math
    import os
    from pathlib import Path
    import re

    if request != {"machine_id": "78410e9cee7928"} or os.environ.get("FLY_MACHINE_ID") != request["machine_id"]:
        raise ValueError("invalid_scientific_context_target")
    def stable_digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    def read_json(path):
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 262144:
            raise ValueError("invalid_scientific_context_record")
        before = path.stat()
        raw = path.read_bytes()
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError("scientific_context_changed_during_read")
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("invalid_scientific_context_record")
        return value
    root = Path("/data/checkpoints/jobs")
    if root.is_symlink() or not root.is_dir():
        raise ValueError("invalid_scientific_context_directory")
    def request_identity():
        latest = None
        with os.scandir(root) as entries:
            for count, entry in enumerate(entries, 1):
                if count > 1000:
                    raise ValueError("scientific_context_scan_limit")
                if not re.fullmatch(r"[a-f0-9]{32}", entry.name) or not entry.is_dir(follow_symlinks=False):
                    continue
                directory = Path(entry.path)
                state, saved = read_json(directory / "status.json"), read_json(directory / "request.json")
                if saved.get("kind") != "recommend":
                    continue
                stamp = state.get("started_at")
                if type(stamp) not in (int, float) or not math.isfinite(stamp):
                    raise ValueError("invalid_scientific_context_record")
                if latest is None or stamp > latest[0]:
                    latest = (stamp, saved)
        if latest is None or not isinstance(latest[1].get("args"), dict):
            raise ValueError("scientific_context_request_missing")
        arguments = dict(latest[1]["args"])
        if arguments.get("bo_acquisition") not in {"lfbo", "lfbo_ssl"}:
            raise ValueError("scientific_context_acquisition_changed")
        # These are the exact six policy overrides used by the validated
        # current-default replay. Every chemistry/constraint field is retained.
        arguments.update(bo_surrogate="rf_mi", bo_acquisition="lfbo", bo_batch_strategy="diverse_greedy",
            bo_batch_size=3, bo_diversity_lambda=0.3, bo_ranking_target=False)
        return stable_digest(arguments)
    tree = ast.parse(Path("/app/config.py").read_text())
    values = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "BO_CHECKPOINT_DIR" for target in node.targets)]
    if len(values) != 1 or not isinstance(values[0], str):
        raise ValueError("scientific_campaign_path_unknown")
    campaign = (Path("/app") / values[0]).resolve()
    checkpoint_root = Path("/data/checkpoints").resolve()
    if campaign == checkpoint_root or not campaign.is_relative_to(checkpoint_root):
        raise ValueError("scientific_campaign_path_unsafe")
    def campaign_identity():
        entries, total = [], 0
        if not campaign.exists():
            return stable_digest(entries)
        if campaign.is_symlink() or not campaign.is_dir():
            raise ValueError("invalid_scientific_campaign_directory")
        for item in sorted(campaign.rglob("*")):
            if item.is_symlink() or not (item.is_dir() or item.is_file()):
                raise ValueError("invalid_scientific_campaign_directory")
            if item.is_file():
                before = item.stat(); total += before.st_size
                if len(entries) >= 10000 or total > 536870912:
                    raise ValueError("scientific_campaign_scan_limit")
                value = hashlib.sha256()
                with item.open("rb") as handle:
                    for block in iter(lambda: handle.read(1048576), b""):
                        value.update(block)
                after = item.stat()
                if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                    raise ValueError("scientific_context_changed_during_read")
                entries.append({"path": str(item.relative_to(campaign)), "sha256": value.hexdigest()})
        return stable_digest(entries)
    before = {"request_sha256": request_identity(), "campaign_start_sha256": campaign_identity()}
    after = {"request_sha256": request_identity(), "campaign_start_sha256": campaign_identity()}
    if before != after:
        raise ValueError("scientific_context_changed_during_read")
    return before


def require_scientific_context(machine_id, receipt):
    current = deploy.ssh(machine_id, remote_scientific_context_identity, {"machine_id": machine_id}, timeout=90)
    expected = {key: receipt["smoke_runs"][0][key] for key in ("request_sha256", "campaign_start_sha256")}
    if current != expected:
        deploy.emit("retained_scientific_context_mismatch",
            request_matches=isinstance(current, dict) and current.get("request_sha256") == expected["request_sha256"],
            campaign_matches=isinstance(current, dict) and current.get("campaign_start_sha256") == expected["campaign_start_sha256"])
        raise deploy.RepairError("retained_scientific_context_changed")


def require_live_identity(machine_id, receipt):
    probe = deploy.ssh(machine_id, deploy.remote_probe,
        {"paths": [row["path"] for row in receipt["source_files"]], "health": True, "check_jobs": True, "runtime_version": True})
    deploy.require_idle_production(probe)
    if (deploy.source_state(probe, {"files": receipt["source_files"]}) != "before"
            or probe.get("health") is not True or probe.get("streamlit_version") != receipt["runtime"]["streamlit_version"]):
        raise deploy.RepairError("retained_live_source_changed")
    deploy.require_input_identity(deploy.ssh(machine_id, deploy.remote_input_identity, {}, timeout=60),
        expected_rows=775, expected=receipt["input_identity"])
    require_scientific_context(machine_id, receipt)


def load_retained_proof(plan, repair_plan, machine):
    selector = plan.get("resume_validation")
    validate_selector(selector)
    if machine.get("id") != plan["source_machine_id"] or machine.get("state") != "started":
        raise deploy.RepairError("retained_source_machine_changed")
    loaded = deploy.ssh(machine["id"], retained.remote_read_validation_receipt,
        {"machine_id": machine["id"], "owner": selector["owner"]}, timeout=60)
    if not isinstance(loaded, dict) or set(loaded) != {"receipt", "sha256"}:
        raise deploy.RepairError("invalid_retained_validation_response")
    receipt = loaded["receipt"]
    digest = validate_retained_receipt(receipt, selector["owner"], selector)
    if digest != loaded["sha256"]:
        raise deploy.RepairError("retained_validation_bytes_changed")
    _, repair_id = deploy.public_repair_inputs(repair_plan)
    if receipt["repair_id"] != repair_id or {row["path"] for row in receipt["source_files"]} != set(repair_plan["paths"]):
        raise deploy.RepairError("retained_reviewed_source_changed")
    require_live_identity(machine["id"], receipt)
    # The candidate is immutable; inspect its bytes without starting the app,
    # mounting scientific data, or running another recommendation.
    deploy.capture(["flyctl", "auth", "docker"], timeout=60)
    deploy.capture(["docker", "pull", selector["candidate_image"]], timeout=900)
    probe = deploy.image_probe(selector["candidate_image"], repair_plan["paths"])
    if (probe.get("repair_id") != receipt["repair_id"]
            or deploy.source_state(probe, {"files": receipt["source_files"]}) != "after"):
        raise deploy.RepairError("retained_candidate_identity_changed")
    entrypoint = json.loads(deploy.capture(["docker", "image", "inspect", "--format", "{{json .Config.Entrypoint}}", selector["candidate_image"]]))
    if entrypoint != ["/usr/local/bin/docker-entrypoint.sh"]:
        raise deploy.RepairError("retained_candidate_entrypoint_changed")
    deploy.emit("retained_validation_rechecked", prior_full_validation_verified=True, immutable_candidate_verified=True,
        source_and_workbook_verified=True, request_and_campaign_verified=True, maximum_age_seconds=MAX_AGE_SECONDS)
    return {"production_id": machine["id"], "owner": selector["owner"], "receipt_sha256": digest, "receipt": receipt}
