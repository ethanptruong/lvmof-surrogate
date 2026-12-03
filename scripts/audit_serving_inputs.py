"""Audit the active serving workbook without changing records or model state.

Only aggregate counts, fixed status codes and booleans leave Fly. Record-level
details, workbook identities and comparisons stay in a private audit receipt.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import sys

if __package__:
    from .deploy_compass import api, ssh, RepairError, OWNER_KEY
else:
    from deploy_compass import api, ssh, RepairError, OWNER_KEY


ROOT = Path(__file__).resolve().parents[1]
# This identifies an existing successful public freeze workflow, not a data hash.
REFERENCE_RUN = "46589539720"
REFERENCE_ATTEMPT = 1
CONTRACT_ERRORS = {
    "Solvent quantities must be numeric when recorded.": "quantity_not_numeric",
    "Solvent quantities must be finite and nonnegative.": "quantity_invalid",
    "Solvent identity and name alias conflict.": "identity_alias_conflict",
    "Recorded solvent fraction exceeds one.": "fraction_exceeds_one",
    "A positive solvent quantity lacks an identity.": "positive_quantity_without_identity",
    "Recorded solvent fraction and volume conflict.": "zero_quantity_conflict",
    "Duplicate solvent metadata conflict.": "duplicate_metadata_conflict",
    "Recorded solvent fractions do not sum to one; records were not normalized.": "fraction_sum_mismatch",
    "Recorded solvent volumes differ from the recorded total.": "volume_sum_mismatch",
    "Recorded solvent volume and fraction disagree.": "component_fraction_volume_mismatch",
}
CODES = tuple(CONTRACT_ERRORS.values()) + ("unexpected_contract_exception",)
ERROR_CODES = {
    "invalid_request", "invalid_data_mount", "unsafe_path", "input_not_regular",
    "input_too_large", "input_missing", "source_changed", "reference_invalid",
    "receipt_exists", "receipt_verification_failed", "invalid_public_result",
    "production_selection_failed", "production_mount_invalid", "audit_failed",
}


def extract_contract_source(path):
    """Extract one exact public function without importing the application."""
    source = Path(path).read_text(encoding="utf-8")
    matches = [node for node in ast.parse(source).body
               if isinstance(node, ast.FunctionDef) and node.name == "canonicalize_solvent_components"]
    if len(matches) != 1 or matches[0].decorator_list:
        raise ValueError("invalid_request")
    result = ast.get_source_segment(source, matches[0]) + "\n"
    if ast.dump(ast.parse(result).body[0], include_attributes=False) != ast.dump(matches[0], include_attributes=False):
        raise ValueError("invalid_request")
    return result


def solvent_predicates(row, suffixes):
    """Supplemental checks use the canonicalizer's component and tolerance rules.

    Missing cells arrive as None. Ambiguous identities and invalid quantities
    make affected sums unevaluable, rather than turning missing data into passes.
    """
    import math

    violations, fields, components = set(), {}, {}
    ambiguous = False

    def identity(value):
        text = "" if value is None else str(value).strip().upper()
        return "" if text in {"", "NA", "N/A", "NAN", "NONE", "NULL"} else text

    def number(field):
        value = row.get(field)
        if value is None:
            return float("nan")
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError):
            violations.add("quantity_not_numeric"); fields[field] = "quantity_not_numeric"
            return float("nan")
        if not math.isfinite(result) or result < 0:
            violations.add("quantity_invalid"); fields[field] = "quantity_invalid"
            return float("nan")
        return result

    def close(first, reference, rtol, atol):
        return abs(first - reference) <= atol + rtol * abs(reference)

    for slot in (1, 2, 3):
        direct, alias = identity(row.get(f"solvent_{slot}")), identity(row.get(f"solvent_{slot}_name"))
        if direct and alias and direct != alias:
            violations.add("identity_alias_conflict"); ambiguous = True
        name = direct or alias
        fraction = number(f"solvent_{slot}_fraction")
        volume = number(f"solvent_{slot}_volume_ml")
        if math.isfinite(fraction) and fraction > 1:
            violations.add("fraction_exceeds_one")
        if not name:
            if (math.isfinite(fraction) and fraction > 0) or (math.isfinite(volume) and volume > 0):
                violations.add("positive_quantity_without_identity"); ambiguous = True
            continue
        if (fraction == 0 and math.isfinite(volume) and volume > 0) or (volume == 0 and math.isfinite(fraction) and fraction > 0):
            violations.add("zero_quantity_conflict"); ambiguous = True
        if fraction == 0 or volume == 0:
            continue
        extras = {suffix: row.get(f"solvent_{slot}_{suffix}") for suffix in suffixes}
        if name in components:
            old = components[name]
            old["fraction"] += fraction; old["volume_ml"] += volume
            for suffix, value in extras.items():
                previous = old["extras"][suffix]
                if previous is not None and value is not None and previous != value:
                    violations.add("duplicate_metadata_conflict")
                if previous is None:
                    old["extras"][suffix] = value
        else:
            components[name] = {"fraction": fraction, "volume_ml": volume, "extras": extras}
    ordered = [components[name] for name in sorted(components)]
    fractions, volumes = [x["fraction"] for x in ordered], [x["volume_ml"] for x in ordered]
    total = number("total_solvent_volume_ml")
    invalid_fractions = any(field.endswith("_fraction") for field in fields)
    invalid_volumes = any(field.endswith("_volume_ml") for field in fields)
    fraction_ready = bool(ordered) and not ambiguous and not invalid_fractions and all(math.isfinite(x) for x in fractions)
    volume_ready = bool(ordered) and not ambiguous and not invalid_volumes and math.isfinite(total) and all(math.isfinite(x) for x in volumes)
    fraction_sum = sum(fractions) if fraction_ready else None
    volume_sum = sum(volumes) if volume_ready else None
    if fraction_ready and not close(fraction_sum, 1.0, 0.0, 1e-6):
        violations.add("fraction_sum_mismatch")
    if volume_ready and not close(volume_sum, total, 1e-6, 1e-9):
        violations.add("volume_sum_mismatch")
    component_checks, component_failures = 0, 0
    if not ambiguous and math.isfinite(total) and total > 0:
        for item in ordered:
            fraction, volume = item["fraction"], item["volume_ml"]
            if math.isfinite(fraction) and math.isfinite(volume):
                component_checks += 1
                if not close(fraction * total, volume, 1e-6, 1e-9):
                    violations.add("component_fraction_volume_mismatch"); component_failures += 1
    return {"violations": sorted(violations), "invalid_quantity_fields": fields,
            "retained_component_count": len(ordered), "fraction_sum_evaluable": fraction_ready,
            "volume_sum_evaluable": volume_ready, "fraction_sum": fraction_sum,
            "volume_sum": volume_sum, "recorded_total": total if math.isfinite(total) else None,
            "volume_sum_minus_total": volume_sum - total if volume_ready else None,
            "component_checks": component_checks, "component_failures": component_failures}


def remote_audit(request, data_root="/data", require_mount=True):
    """Self-contained private audit. The only writes are a new audit receipt."""
    import ast
    import contextlib
    import hashlib
    import io
    import json
    import os
    from pathlib import Path
    import re
    import stat

    root = Path(data_root)

    def regular_bytes(relative, limit):
        parts = relative.split("/")
        if any(part in {"", ".", ".."} for part in parts) or root.is_symlink():
            raise ValueError("unsafe_path")
        directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for part in parts[:-1]:
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                os.close(directory); directory = child
            descriptor = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
            with os.fdopen(descriptor, "rb") as handle:
                before = os.fstat(handle.fileno())
                if not stat.S_ISREG(before.st_mode): raise ValueError("input_not_regular")
                if not 0 < before.st_size <= limit: raise ValueError("input_too_large")
                value = handle.read(limit + 1)
                after = os.fstat(handle.fileno())
                current = os.stat(parts[-1], dir_fd=directory, follow_symlinks=False)
                identity = lambda info: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                if identity(before) != identity(after) or identity(before) != identity(current) or len(value) != before.st_size:
                    raise ValueError("source_changed")
                return value
        finally:
            os.close(directory)

    allowed_errors = {"invalid_request", "invalid_data_mount", "unsafe_path", "input_not_regular",
                      "input_too_large", "input_missing", "source_changed", "reference_invalid",
                      "receipt_exists", "receipt_verification_failed", "audit_failed"}
    try:
        expected_keys = {"run_id", "reference_run", "reference_attempt", "contract_source", "predicate_source", "contract_errors"}
        if not isinstance(request, dict) or set(request) != expected_keys:
            raise ValueError("invalid_request")
        if not re.fullmatch(r"[0-9]{1,20}-[0-9]{1,4}", str(request["run_id"])) or not re.fullmatch(r"[0-9]{1,20}", str(request["reference_run"])):
            raise ValueError("invalid_request")
        if type(request["reference_attempt"]) is not int or not 1 <= request["reference_attempt"] <= 9999:
            raise ValueError("invalid_request")
        if root.is_symlink() or (require_mount and not os.path.ismount(root)):
            raise ValueError("invalid_data_mount")
        active_path = "data/Experiments_with_Calculated_Properties_no_linker.xlsx"
        freeze_directory = "publication-validation/science-" + str(request["reference_run"]) + "-" + str(request["reference_attempt"])
        frozen_path, inventory_path = freeze_directory + "/frozen-input.xlsx", freeze_directory + "/inventory.json"
        active_bytes = regular_bytes(active_path, 16 * 1024 * 1024)
        frozen_bytes = regular_bytes(frozen_path, 16 * 1024 * 1024)
        inventory_bytes = regular_bytes(inventory_path, 2 * 1024 * 1024)
        digest = lambda value: hashlib.sha256(value).hexdigest()
        inventory = json.loads(inventory_bytes)
        if inventory.get("status") != "inventory_complete" or inventory.get("workbook_sha256") != digest(frozen_bytes) or inventory.get("rows") != 775:
            raise ValueError("reference_invalid")
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = "1"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            import numpy as np
            import pandas as pd

            functions = {"np": np, "pd": pd}
            for key, name in (("contract_source", "canonicalize_solvent_components"), ("predicate_source", "solvent_predicates")):
                source = request[key]
                if not isinstance(source, str) or len(source) > 65536: raise ValueError("invalid_request")
                tree = ast.parse(source)
                if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != name or tree.body[0].decorator_list:
                    raise ValueError("invalid_request")
                exec(compile(tree, "<public-input-audit>", "exec"), functions)
            contract, predicates = functions["canonicalize_solvent_components"], functions["solvent_predicates"]
            errors = request["contract_errors"]
            if not isinstance(errors, dict) or len(errors) != 10 or any(not isinstance(k, str) or not re.fullmatch(r"[a-z_]{1,64}", v) for k, v in errors.items()):
                raise ValueError("invalid_request")
            codes = tuple(errors.values()) + ("unexpected_contract_exception",)
            frames = {"active": pd.read_excel(io.BytesIO(active_bytes)), "frozen": pd.read_excel(io.BytesIO(frozen_bytes))}
            if len(frames["frozen"]) != 775 or any(len(frame) > 20000 for frame in frames.values()):
                raise ValueError("reference_invalid")

            def cell(value):
                if pd.isna(value): return None
                return value.item() if isinstance(value, np.generic) else value

            def json_cell(value):
                value = cell(value)
                if isinstance(value, float) and not np.isfinite(value):
                    return {"nonfinite": "positive_infinity" if value > 0 else "negative_infinity"}
                if value is None or isinstance(value, (str, int, float, bool)): return value
                return {"type": type(value).__name__, "text": str(value)}

            def json_values(value):
                if isinstance(value, dict): return {str(key): json_values(item) for key, item in value.items()}
                if isinstance(value, list): return [json_values(item) for item in value]
                return json_cell(value)

            summaries, details = {}, {}
            for label, frame in frames.items():
                first = {code: 0 for code in codes}; supplementary = {code: 0 for code in codes}
                passed, records, fraction_evaluable, volume_evaluable = 0, [], 0, 0
                suffixes = sorted({column.split("_", 2)[2] for column in frame.columns if isinstance(column, str)
                                   and any(column.startswith(f"solvent_{slot}_") for slot in (1, 2, 3))} - {"fraction", "volume_ml", "name"})
                for position in range(len(frame)):
                    raw = frame.iloc[position].to_dict()
                    first_code = None
                    try:
                        contract(frame.iloc[[position]].copy(deep=True))
                        passed += 1
                    except Exception as error:
                        first_code = errors.get(str(error), "unexpected_contract_exception")
                        first[first_code] += 1
                    supplemental = predicates({key: cell(value) for key, value in raw.items()}, suffixes)
                    for code in supplemental["violations"]:
                        if code not in supplementary: raise ValueError("invalid_request")
                        supplementary[code] += 1
                    fraction_evaluable += int(supplemental["fraction_sum_evaluable"])
                    volume_evaluable += int(supplemental["volume_sum_evaluable"])
                    values = {str(key): json_cell(value) for key, value in raw.items()
                              if str(key).startswith("solvent_") or key in {"total_solvent_volume_ml", "experiment_id"}}
                    records.append({"row_position": position, "excel_row": position + 2,
                                    "recorded_values": values, "first_failure": first_code,
                                    "supplementary": json_values(supplemental)})
                details[label] = records
                summaries[label] = {"rows": len(frame), "contract_passed_rows": passed,
                                    "contract_failed_rows": len(frame) - passed,
                                    "fraction_sum_evaluable_rows": fraction_evaluable,
                                    "volume_sum_evaluable_rows": volume_evaluable,
                                    "first_failure_counts": first, "supplementary_failure_counts": supplementary}

            def keys(frame):
                if "experiment_id" not in frame:
                    return [None] * len(frame)
                return [None if cell(value) is None or not str(value).strip() else str(value).strip()
                        for value in frame["experiment_id"]]

            from collections import Counter
            active_keys, frozen_keys = keys(frames["active"]), keys(frames["frozen"])
            active_counts, frozen_counts = Counter(active_keys), Counter(frozen_keys)
            active_map = {key: index for index, key in enumerate(active_keys) if key is not None and active_counts[key] == 1}
            frozen_map = {key: index for index, key in enumerate(frozen_keys) if key is not None and frozen_counts[key] == 1}
            shared = set(active_map) & set(frozen_map)
            comparison = {"matched_rows": len(shared), "changed_rows": 0, "solvent_changed_rows": 0, "score_changed_rows": 0,
                          "active_only_rows": sum(key is not None and key not in frozen_counts for key in active_keys),
                          "frozen_only_rows": sum(key is not None and key not in active_counts for key in frozen_keys),
                          "active_missing_id_rows": active_counts[None], "frozen_missing_id_rows": frozen_counts[None],
                          "active_ambiguous_id_rows": sum(count for key, count in active_counts.items() if key is not None and count > 1),
                          "frozen_ambiguous_id_rows": sum(count for key, count in frozen_counts.items() if key is not None and count > 1)}
            differences = []
            columns = list(dict.fromkeys([*frames["active"].columns, *frames["frozen"].columns]))
            for key in sorted(shared):
                left, right = frames["active"].iloc[active_map[key]], frames["frozen"].iloc[frozen_map[key]]
                changed = []
                for column in columns:
                    a, b = json_cell(left.get(column)), json_cell(right.get(column))
                    if a != b:
                        changed.append({"column": str(column), "active": a, "frozen": b})
                if changed:
                    comparison["changed_rows"] += 1
                    comparison["solvent_changed_rows"] += int(any(item["column"].startswith("solvent_") or item["column"] == "total_solvent_volume_ml" for item in changed))
                    comparison["score_changed_rows"] += int(any(item["column"] == "pxrd_score" for item in changed))
                    differences.append({"experiment_id": key, "active_row_position": active_map[key], "frozen_row_position": frozen_map[key], "changed_cells": changed})
            active_after = regular_bytes(active_path, 16 * 1024 * 1024)
            frozen_after = regular_bytes(frozen_path, 16 * 1024 * 1024)
            inventory_after = regular_bytes(inventory_path, 2 * 1024 * 1024)
            unchanged = active_after == active_bytes and frozen_after == frozen_bytes and inventory_after == inventory_bytes
            unexpected = any(summary["first_failure_counts"]["unexpected_contract_exception"] for summary in summaries.values())
            status = "audit_complete" if unchanged and not unexpected else "source_changed" if not unchanged else "audit_failed"
            public = {"status": status, "active_matches_freeze": active_bytes == frozen_bytes,
                      "active_rows_match_known_freeze_count": len(frames["active"]) == 775,
                      "source_files_unchanged": unchanged, "reference_integrity_verified": True,
                      "row_order_matches_freeze": active_keys == frozen_keys,
                      "columns_match_freeze": list(frames["active"].columns) == list(frames["frozen"].columns),
                      "active": summaries["active"], "frozen": summaries["frozen"], "comparison_counts": comparison}
            receipt = {"schema_version": 1, "audit_run": request["run_id"], "summary": public,
                       "source_files": {"active": {"path": active_path, "before_sha256": digest(active_bytes), "after_sha256": digest(active_after)},
                                        "frozen": {"path": frozen_path, "before_sha256": digest(frozen_bytes), "after_sha256": digest(frozen_after)},
                                        "inventory": {"path": inventory_path, "before_sha256": digest(inventory_bytes), "after_sha256": digest(inventory_after)}},
                       "contract_source_sha256": digest(request["contract_source"].encode()),
                       "predicate_source_sha256": digest(request["predicate_source"].encode()),
                       "records": details, "matched_record_changes": differences,
                       "active_only_identifiers": [key for key in active_keys if key is not None and key not in frozen_counts],
                       "frozen_only_identifiers": [key for key in frozen_keys if key is not None and key not in active_counts],
                       "raw_outcomes_modified": False, "records_dropped": False, "records_normalized": False,
                       "model_fits": False, "application_state_modified": False}
            base = root / "input-audits"
            try: base.mkdir(mode=0o700)
            except FileExistsError: pass
            if base.is_symlink() or not base.is_dir() or stat.S_IMODE(base.stat().st_mode) & 0o077:
                raise ValueError("unsafe_path")
            destination = base / request["run_id"]
            try: destination.mkdir(mode=0o700)
            except FileExistsError: raise ValueError("receipt_exists") from None
            payload = (json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode()
            temporary = destination / ".receipt.partial"
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload); handle.flush(); os.fsync(handle.fileno())
            final = destination / "receipt.json"
            os.replace(temporary, final)
            if final.read_bytes() != payload or stat.S_IMODE(final.stat().st_mode) != 0o600:
                raise ValueError("receipt_verification_failed")
            public["private_receipt_verified"] = True
            return public
    except Exception as error:
        code = str(error) if isinstance(error, ValueError) and str(error) in allowed_errors else "input_missing" if isinstance(error, FileNotFoundError) else "audit_failed"
        return {"status": "audit_failed", "error_code": code}


def sanitize_public(result):
    """Reject unexpected shapes and omit every non-allowlisted value."""
    if not isinstance(result, dict) or result.get("status") not in {"audit_complete", "source_changed", "audit_failed"}:
        raise ValueError("invalid_public_result")
    safe = {"status": result["status"]}
    if "error_code" in result:
        safe["error_code"] = result["error_code"] if result["error_code"] in ERROR_CODES else "audit_failed"
    for key in ("active_matches_freeze", "active_rows_match_known_freeze_count", "source_files_unchanged", "reference_integrity_verified", "row_order_matches_freeze", "columns_match_freeze", "private_receipt_verified"):
        if key in result:
            if type(result[key]) is not bool: raise ValueError("invalid_public_result")
            safe[key] = result[key]

    def count(value):
        if type(value) is not int or not 0 <= value <= 100000: raise ValueError("invalid_public_result")
        return value

    for label in ("active", "frozen"):
        if label not in result: continue
        row = result[label]
        safe[label] = {key: count(row[key]) for key in ("rows", "contract_passed_rows", "contract_failed_rows", "fraction_sum_evaluable_rows", "volume_sum_evaluable_rows")}
        for field in ("first_failure_counts", "supplementary_failure_counts"):
            safe[label][field] = {code: count(row[field][code]) for code in CODES}
        if safe[label]["rows"] != safe[label]["contract_passed_rows"] + safe[label]["contract_failed_rows"] or sum(safe[label]["first_failure_counts"].values()) != safe[label]["contract_failed_rows"]:
            raise ValueError("invalid_public_result")
    if "comparison_counts" in result:
        safe["comparison_counts"] = {key: count(result["comparison_counts"][key]) for key in (
            "matched_rows", "changed_rows", "solvent_changed_rows", "score_changed_rows", "active_only_rows", "frozen_only_rows",
            "active_missing_id_rows", "frozen_missing_id_rows", "active_ambiguous_id_rows", "frozen_ambiguous_id_rows")}
    if safe["status"] == "audit_complete" and (not safe.get("private_receipt_verified") or not safe.get("source_files_unchanged") or not safe.get("reference_integrity_verified") or not {"active", "frozen", "comparison_counts"} <= safe.keys()):
        raise ValueError("invalid_public_result")
    return safe


def run():
    """Read the existing machine; never create, restart or deploy a resource."""
    machines = api("GET", "/machines")
    live = [machine for machine in machines if machine.get("state") == "started"
            and not machine.get("config", {}).get("metadata", {}).get(OWNER_KEY)
            and any(mount.get("path") == "/data" for mount in machine.get("config", {}).get("mounts", []))]
    if len(live) != 1: raise ValueError("production_selection_failed")
    machine = live[0]
    mounts = [mount for mount in machine["config"]["mounts"] if mount.get("path") == "/data"]
    if len(mounts) != 1: raise ValueError("production_mount_invalid")
    volume = api("GET", "/volumes/" + mounts[0]["volume"])
    if volume.get("encrypted") is not True or volume.get("attached_machine_id") != machine["id"]:
        raise ValueError("production_mount_invalid")
    request = {"run_id": os.environ["GITHUB_RUN_ID"] + "-" + os.environ.get("GITHUB_RUN_ATTEMPT", "1"),
               "reference_run": REFERENCE_RUN, "reference_attempt": REFERENCE_ATTEMPT,
               "contract_source": extract_contract_source(ROOT / "data_processing.py"),
               "predicate_source": inspect.getsource(solvent_predicates), "contract_errors": CONTRACT_ERRORS}
    return sanitize_public(ssh(machine["id"], remote_audit, request, timeout=180))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True)
    parser.parse_args(argv)
    try:
        result = run()
    except Exception as error:
        code = str(error) if isinstance(error, ValueError) and str(error) in ERROR_CODES else "audit_failed"
        result = {"status": "audit_failed", "error_code": code}
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "audit_complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
