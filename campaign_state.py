"""Campaign identity and idempotent assimilation of linked laboratory results.

Recommendation requests are records, not experimental outcomes. Only completed,
linked results for the same canonical chemistry update a campaign trust region.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from datetime import datetime, timezone


CAMPAIGN_SCHEMA = "compass-science-campaign-v1"
TARGET_COLUMNS = ("smiles_precursor", "smiles_linker_1", "smiles_modulator")
_ABSENT = {"", "nan", "none", "na", "n/a", "null", "<na>"}


def canonical_smiles(value, *, required=False):
    text = "" if value is None else str(value).strip()
    if text.lower() in _ABSENT:
        if required:
            raise ValueError("A valid precursor and linker are required.")
        return ""
    from scientific_contracts import canonical_molecular_identity
    canonical, _quality = canonical_molecular_identity(text)
    return canonical


def canonical_target(precursor, linker, modulator=None):
    return {
        "smiles_precursor": canonical_smiles(precursor, required=True),
        "smiles_linker_1": canonical_smiles(linker, required=True),
        "smiles_modulator": canonical_smiles(modulator),
    }


def stable_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def campaign_identity(target, *, campaign_name="default", policy=None):
    payload = {"schema": CAMPAIGN_SCHEMA, "target": dict(target),
               "name": str(campaign_name).strip() or "default",
               "policy": copy.deepcopy(policy or {})}
    return stable_hash(payload), payload


def _validated_bounds(bounds):
    result = {}
    for name, interval in sorted(bounds.items()):
        if len(interval) != 2:
            raise ValueError("Campaign process bounds require two finite endpoints.")
        lo, hi = map(float, interval)
        if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
            raise ValueError("Campaign process bounds require finite ordered endpoints.")
        result[str(name)] = [lo, hi]
    return result


def _solvent_name(value):
    text = "" if value is None else str(value).strip()
    return "" if text.lower() in _ABSENT else text.upper()


def search_domain_descriptor(bounds, solvent_pairs):
    """Freeze the numerical and canonical solvent domain used for this campaign.

    A binary pair also permits its pure endpoints when the fraction bounds reach
    zero or one. These are the same compositions produced by recipe
    canonicalization. This is a search-domain declaration, not chemical approval.
    """
    numerical = _validated_bounds(bounds)
    phi_lo, phi_hi = numerical.get("phi_1", [0.0, 1.0])
    if not 0 <= phi_lo <= phi_hi <= 1:
        raise ValueError("Campaign solvent fractions must lie between zero and one.")
    compositions = set()
    inventory = set()
    for pair in solvent_pairs:
        first = _solvent_name(pair.get("solvent_1"))
        second = _solvent_name(pair.get("solvent_2"))
        if not first:
            raise ValueError("The campaign search domain requires named solvents.")
        inventory.add(first)
        if not second or first == second:
            compositions.add(((first,), 1.0, 1.0))
            continue
        inventory.add(second)
        names = tuple(sorted((first, second)))
        lo, hi = (phi_lo, phi_hi) if first == names[0] else (1 - phi_hi, 1 - phi_lo)
        if lo < 1 and hi > 0:
            compositions.add((names, lo, hi))
        if lo == 0:
            compositions.add(((names[1],), 1.0, 1.0))
        if hi == 1:
            compositions.add(((names[0],), 1.0, 1.0))
    if not compositions:
        raise ValueError("The campaign search domain has no solvent compositions.")
    return {"schema": "campaign-search-domain-v1", "bounds": numerical,
            "solvents": sorted(inventory), "max_solvent_components": 2,
            "solvent_compositions": [
                {"solvents": list(names), "first_fraction_bounds": [lo, hi]}
                for names, lo, hi in sorted(compositions)]}


def validate_region_domain(trust_region, domain):
    """Reject a saved region from a different numerical search domain."""
    if _validated_bounds(trust_region.full_bounds) != domain["bounds"]:
        raise ValueError("Saved campaign bounds differ from the declared search domain.")


def matches_solvent_domain(row, domain):
    """Check physical component identities and fractions without changing them.

    Use the same predicate for rounded proposed recipes and actual completed
    recipes. Solvent slot permutations and inactive zero fractions are neutral.
    """
    components = {}
    total = 0.0
    for slot in range(1, 4):
        name = _solvent_name(row.get(f"solvent_{slot}"))
        raw = row.get(f"solvent_{slot}_fraction")
        if raw is None or str(raw).strip().lower() in _ABSENT:
            if name:
                return False
            fraction = 0.0
        else:
            try:
                fraction = float(raw)
            except (TypeError, ValueError):
                return False
        if not math.isfinite(fraction) or not 0 <= fraction <= 1:
            return False
        total += fraction
        if fraction > 0:
            if not name:
                return False
            components[name] = components.get(name, 0.0) + fraction
    if not math.isclose(total, 1.0, rel_tol=0, abs_tol=1e-6):
        return False
    if not components or len(components) > domain["max_solvent_components"]:
        return False
    names = sorted(components)
    fraction = components[names[0]]
    return any(
        names == composition["solvents"]
        and composition["first_fraction_bounds"][0] - 1e-9 <= fraction
        <= composition["first_fraction_bounds"][1] + 1e-9
        for composition in domain["solvent_compositions"]
    )


def new_campaign(identity, descriptor):
    return {"schema": CAMPAIGN_SCHEMA, "campaign_id": identity,
            "descriptor": copy.deepcopy(descriptor), "consumed_results": {},
            "trust_region": None, "best_completed_score": None}


def _result_payload(row):
    score = float(row["pxrd_score"])
    if not math.isfinite(score) or not score.is_integer() or not 0 <= score <= 9:
        raise ValueError("Completed PXRD outcomes must be integers from zero to nine.")
    payload = {
        "experiment_id": str(row["experiment_id"]).strip(),
        "request_id": str(row.get("recommendation_request_id", "")),
        "recipe_id": str(row.get("recommended_recipe_id", "")),
        "target": canonical_target(*(row.get(c) for c in TARGET_COLUMNS)),
        "secondary_linker": canonical_smiles(row.get("smiles_linker_2")),
        "score": int(score),
    }
    # Freeze the actual recipe, including declared overrides, with its result.
    for key in ("solvent_1", "solvent_2", "solvent_3", "solvent_1_fraction",
                "solvent_2_fraction", "solvent_3_fraction", "temperature_k",
                "equivalents", "metal_over_linker_ratio", "linker_conc",
                "reaction_hours", "total_solvent_volume_ml"):
        value = row.get(key)
        if value is not None and not (isinstance(value, float) and math.isnan(value)):
            payload[key] = value.item() if hasattr(value, "item") else value
    return payload


def assimilate_completed_results(state, records, requests, trust_region, *, preview=False):
    """Return a copied state and events; update the supplied region only on new results.

    Preview mode performs no assimilation and leaves the supplied region alone.
    Changed or deleted consumed results fail closed rather than silently retaining
    search history inconsistent with the workbook.
    """
    result = copy.deepcopy(state)
    if preview:
        return result, []
    request_map = {str(r.get("request_id")): r for r in requests}
    rows = records.to_dict("records") if hasattr(records, "to_dict") else list(records)
    consumed = result.setdefault("consumed_results", {})
    eligible = {}
    excluded = []
    policy = result["descriptor"].get("policy", {})
    domain = policy.get("search_domain")
    if domain is not None:
        validate_region_domain(trust_region, domain)
    for row in rows:
        request = request_map.get(str(row.get("recommendation_request_id", "")))
        if not request or request.get("preview") or request.get("campaign_id") != result["campaign_id"]:
            continue
        if row.get("result_status") != "completed" or str(row.get("campaign_id", "")) != result["campaign_id"]:
            continue
        recipe_id = str(row.get("recommended_recipe_id", ""))
        if recipe_id not in {str(c.get("recipe_id")) for c in request.get("top_candidates", [])}:
            raise ValueError("Completed result refers to an unknown recommended recipe.")
        payload = _result_payload(row)
        if payload["target"] != result["descriptor"]["target"] or payload["secondary_linker"]:
            excluded.append({"experiment_id": payload["experiment_id"],
                             "reason": "executed_chemistry_outside_single_linker_campaign"})
            continue  # An overridden chemistry is a different scientific campaign.
        experiment_id = payload["experiment_id"]
        fixed_values = {"reaction_hours": policy.get("reaction_hours"),
                        "total_solvent_volume_ml": policy.get("total_volume_ml")}
        if not policy.get("include_metal_ratio", True):
            fixed_values["metal_over_linker_ratio"] = policy.get("metal_over_linker")
        outside = []
        if domain is not None and not matches_solvent_domain(row, domain):
            outside.append("solvent_composition")
        for column, expected in fixed_values.items():
            if expected is None:
                continue
            try:
                matches = math.isclose(float(row.get(column)), float(expected), rel_tol=0, abs_tol=1e-9)
            except (TypeError, ValueError):
                matches = False
            if not matches:
                outside.append(column)
        for name, (lo, hi) in trust_region.full_bounds.items():
            if name == "phi_1":
                continue  # Canonical solvent order changes its pair-specific orientation.
            try:
                value = float(row.get(name))
            except (TypeError, ValueError):
                outside.append(name)
                continue
            if not math.isfinite(value) or not lo <= value <= hi:
                outside.append(name)
        if outside:
            excluded.append({"experiment_id": experiment_id,
                             "reason": "executed_recipe_outside_declared_campaign_policy", "fields": sorted(set(outside))})
            continue
        if not experiment_id or experiment_id in eligible:
            raise ValueError("Completed result IDs must be nonblank and unique.")
        eligible[experiment_id] = (str(row.get("completed_at", "")), payload, row)
    for experiment_id, digest in consumed.items():
        if experiment_id not in eligible or stable_hash(eligible[experiment_id][1]) != digest:
            raise ValueError("An already assimilated result changed or was removed. Reset this campaign before replaying its corrected results.")
    result["excluded_result_links"] = excluded
    events = []
    for experiment_id, (_, payload, row) in sorted(eligible.items(), key=lambda item: (item[1][0], item[0])):
        if experiment_id in consumed:
            continue
        score = payload["score"]
        trust_region.update(float(score))
        prior_best = result.get("best_completed_score")
        if prior_best is None or score > prior_best:
            center = {}
            for name, (lo, hi) in trust_region.full_bounds.items():
                column = "solvent_1_fraction" if name == "phi_1" else name
                try:
                    value = float(row.get(column))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value) and lo <= value <= hi:
                    center[name] = value
            if center:
                trust_region.recenter(center)
            result["best_completed_score"] = score
        consumed[experiment_id] = stable_hash(payload)
        events.append({"experiment_id": experiment_id, "request_id": payload["request_id"], "score": score})
    result["trust_region"] = trust_region.to_dict()
    return result, events


def linked_result_fields(request, candidate, actual_row):
    """Attach an immutable proposed recipe and explicit executed overrides."""
    proposed = {k: v for k, v in candidate.items() if k not in {
        "pxrd_predicted", "uncertainty", "acquisition_value", "batch_rank", "diversity_combined_score"}}
    overrides = {k: {"proposed": value, "executed": actual_row.get(k)}
                 for k, value in proposed.items() if k in actual_row and actual_row.get(k) != value}
    return {
        "recommendation_request_id": request["request_id"],
        "campaign_id": request["campaign_id"],
        "recommended_recipe_id": candidate["recipe_id"],
        "result_status": "completed",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "planned_recipe_json": json.dumps(proposed, sort_keys=True, allow_nan=False),
        "execution_overrides_json": json.dumps(overrides, sort_keys=True, allow_nan=False),
    }
