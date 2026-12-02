"""Canonical, executable recipe values shared by scoring and result export.

Amounts are molecular micromoles. ``metal_over_linker_ratio`` retains the
historical column name, but its declared basis is precursor molecules/linker.
This module validates arithmetic and representation, not chemical safety.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd


RECIPE_SCHEMA_VERSION = "recipe-v2-precursor-molecular-ratio"
RATIO_BASIS = "precursor_molecule_per_linker"
_ABSENT = {"", "NA", "N/A", "NAN", "NONE", "NULL"}
_RECIPE_NUMERIC = (
    "temperature_k", "reaction_hours", "equivalents", "linker_conc",
    "metal_over_linker_ratio", "total_solvent_volume_ml",
)


def canonical_mixture(solvent_1, solvent_2=None, phi_1=1.0):
    """Return a unique binary-mixture representation, preserving composition."""
    def name(value):
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            return ""
        value = str(value).strip().upper()
        return "" if value in _ABSENT else value

    first, second = name(solvent_1), name(solvent_2)
    phi = float(phi_1)
    if not np.isfinite(phi) or not 0.0 <= phi <= 1.0:
        raise ValueError("Solvent fraction must be finite and between zero and one.")
    if not first:
        if second and phi == 0.0:
            return second, "", 1.0
        raise ValueError("A recipe requires a solvent with positive fraction.")
    if not second or first == second or phi == 1.0:
        return first, "", 1.0
    if phi == 0.0:
        return second, "", 1.0
    if second < first:
        first, second, phi = second, first, 1.0 - phi
    return first, second, float(round(phi, 12))


def physical_recipe_keys(recipes):
    """Hash physical composition and available process values, never row labels."""
    keys = []
    for _, row in recipes.iterrows():
        mixture = canonical_mixture(
            row.get("solvent_1"), row.get("solvent_2"), row.get("phi_1", 1.0)
        )
        values = {"schema": RECIPE_SCHEMA_VERSION, "mixture": mixture}
        for column in _RECIPE_NUMERIC:
            if column in recipes.columns:
                value = float(row[column])
                if not np.isfinite(value):
                    raise ValueError("Recipe values must be finite.")
                values[column] = value
        for column in ("smiles_precursor", "smiles_linker_1", "smiles_linker_2", "smiles_modulator"):
            if column in recipes.columns:
                value = row[column]
                text = None if pd.isna(value) else str(value).strip()
                values[column] = None if text is None or text.upper() in _ABSENT else text
        payload = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)
        keys.append(hashlib.sha256(payload.encode("utf-8")).hexdigest())
    return np.asarray(keys, dtype=object)


def canonicalize_recipes(
    recipes, *, modulator_present, reaction_hours=None,
    metal_over_linker_ratio=None, total_volume_ml=2.0, deduplicate=True,
    exclude_recipe_keys=(), fraction_step=0.1,
):
    """Round before scoring, canonicalize mixtures, and derive every amount.

    The temperature grid is 1 K, equivalents grid 1, concentration grid
    0.01 micromol/mL, and the default solvent grid is 0.1. Duration and the
    explicitly supplied molecular ratio are retained without hidden rounding.
    """
    result = pd.DataFrame(recipes).copy()
    # Recommendation recipes are binary. Historical ternary experiments use
    # the separate observed-data parser and must not be truncated here.
    third_is_explicitly_zero = pd.Series(False, index=result.index)
    for column in ("solvent_3_fraction", "solvent_3_volume_ml"):
        if column not in result:
            continue
        values = pd.to_numeric(result[column], errors="raise")
        if ((values < 0) | np.isinf(values)).any():
            raise ValueError("Third-solvent amounts must be finite and nonnegative.")
        if (values > 0).any():
            raise ValueError("Candidate recipes support at most two solvents; positive third-solvent input is unsupported.")
        third_is_explicitly_zero |= values.eq(0)
    if "solvent_3" in result:
        third_named = result["solvent_3"].map(
            lambda value: False if value is None or pd.isna(value)
            else str(value).strip().upper() not in _ABSENT
        )
        if (third_named & ~third_is_explicitly_zero).any():
            raise ValueError("A third-solvent identity needs an explicit zero amount in a binary candidate recipe.")
    result["solvent_3"] = ""
    result["solvent_3_volume_ml"] = 0.0
    defaults = {
        "reaction_hours": reaction_hours,
        "metal_over_linker_ratio": metal_over_linker_ratio,
        "total_solvent_volume_ml": total_volume_ml,
        "phi_1": 1.0,
        "solvent_2": "",
    }
    for column, value in defaults.items():
        if column not in result and value is not None:
            result[column] = value
    if "equivalents" not in result and not modulator_present:
        result["equivalents"] = 0.0
    required = set(_RECIPE_NUMERIC) | {"solvent_1", "solvent_2", "phi_1"}
    missing = required.difference(result.columns)
    if missing:
        raise ValueError("Incomplete recipe fields: " + ", ".join(sorted(missing)))
    for column in (*_RECIPE_NUMERIC, "phi_1"):
        result[column] = pd.to_numeric(result[column], errors="raise").astype(float)
        if not np.isfinite(result[column].to_numpy()).all():
            raise ValueError(f"Recipe field {column} must be finite.")
    for column in ("temperature_k", "reaction_hours", "linker_conc", "metal_over_linker_ratio", "total_solvent_volume_ml"):
        if (result[column] <= 0).any():
            raise ValueError(f"Recipe field {column} must be positive.")
    if (result["equivalents"] < 0).any():
        raise ValueError("Modulator equivalents must be nonnegative.")
    if not result["phi_1"].between(0.0, 1.0).all():
        raise ValueError("Solvent fractions must be between zero and one.")

    result["temperature_k"] = result["temperature_k"].round(0)
    result["equivalents"] = result["equivalents"].round(0)
    result["linker_conc"] = result["linker_conc"].round(2)
    if (result["temperature_k"] <= 0).any() or (result["linker_conc"] <= 0).any():
        raise ValueError("Bench rounding produced a nonpositive temperature or concentration.")
    if not modulator_present:
        result["equivalents"] = 0.0
    if fraction_step is not None:
        step = float(fraction_step)
        if not np.isfinite(step) or step <= 0 or step > 1:
            raise ValueError("Solvent grid must be in (0, 1].")
        result["phi_1"] = np.clip(np.round(result["phi_1"] / step) * step, 0.0, 1.0)
    mixtures = [canonical_mixture(a, b, f) for a, b, f in zip(
        result["solvent_1"], result["solvent_2"], result["phi_1"])]
    if mixtures:
        result[["solvent_1", "solvent_2", "phi_1"]] = pd.DataFrame(mixtures, index=result.index)
    result["solvent_1_fraction"] = result["phi_1"].astype(float)
    result["solvent_2_fraction"] = 1.0 - result["solvent_1_fraction"]
    result["solvent_3_fraction"] = 0.0
    result["reaction_hours_missing"] = 0.0
    result["temperature_k_missing"] = 0.0
    result["metal_conc"] = result["linker_conc"] * result["metal_over_linker_ratio"]
    result["mod_conc"] = result["linker_conc"] * result["equivalents"]
    result["total_conc"] = result["linker_conc"] + result["metal_conc"] + result["mod_conc"]
    for source, internal, displayed in (
        ("linker_conc", "umol_linker", "linker_umol"),
        ("metal_conc", "umol_metal_precursor", "precursor_umol"),
        ("mod_conc", "umol_modulator", "modulator_umol"),
    ):
        result[internal] = result[source] * result["total_solvent_volume_ml"]
        result[displayed] = result[internal]
    result["recipe_id"] = physical_recipe_keys(result)
    if exclude_recipe_keys is not None and len(exclude_recipe_keys):
        result = result.loc[~result["recipe_id"].isin(set(exclude_recipe_keys))]
    if deduplicate:
        result = result.drop_duplicates("recipe_id", keep="first")
    return result.reset_index(drop=True)
