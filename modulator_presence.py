"""Effective free-modulator identity from explicit dose records.

This is an input interpretation, not an edit to recorded experiments. Zero
free-modulator dose removes only the separately added modulator. Ligands in
the recorded precursor graph are outside this policy and remain unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


MODULATOR_PRESENCE_POLICY = "explicit_zero_free_modulator_absent_v1"
MODULATOR_DOSE_FIELDS = ("equivalents", "umol_modulator", "modulator_umol", "mod_conc")
_IDENTITY_COLUMNS = ("smiles_modulator", "smiles_modulator_raw",
                     "smiles_modulator_canon", "smiles_modulator_feat")


def _identity(value):
    if value is None or not isinstance(value, str):
        return None
    text = value.strip()
    return None if not text or text.lower() in {"none", "nan", "na", "n/a"} else text


def resolve_modulator_presence(row):
    """Return effective SMILES and an explicit presence-status label.

    Only zero versus positive is compared across units. No conversion or
    precursor/linker amount-basis assumption is made. Missing dose remains
    unknown. An explicitly recorded zero is sufficient evidence of absence,
    unless another recorded dose is positive, in which case the row conflicts.
    """
    identity = next((value for column in _IDENTITY_COLUMNS
                     if (value := _identity(row.get(column))) is not None), None)
    known = {}
    for column in MODULATOR_DOSE_FIELDS:
        value = row.get(column)
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            continue
        if isinstance(value, str) and value.strip().lower() in {"", "none", "nan", "na", "n/a"}:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Free-modulator dose {column} is not numeric.") from error
        if not np.isfinite(number) or number < 0:
            raise ValueError(f"Free-modulator dose {column} must be finite and nonnegative when recorded.")
        known[column] = number
    zero = [column for column, value in known.items() if value == 0.0]
    positive = [column for column, value in known.items() if value > 0.0]
    if zero and positive:
        raise ValueError("Conflicting free-modulator doses: zero in " + ", ".join(zero)
                         + "; positive in " + ", ".join(positive) + ".")
    if zero:
        return None, "absent_explicit_zero"
    if positive:
        if identity is None:
            raise ValueError("Positive free-modulator dose requires a recorded molecular identity.")
        return identity, "present_explicit_positive"
    if identity is not None:
        return identity, "identity_known_amount_unknown"
    return None, "identity_and_amount_unknown"


def effective_modulator_view(frame, *, copy=True):
    """Expose effective identity to all descriptors while retaining raw input.

    ``smiles_modulator_recorded`` and ``smiles_modulator_raw`` preserve source
    identity. The latter remains available for valid parser fallback, but
    fingerprint code must never use that fallback for explicit zero dose.
    Canonical/featurizable aliases are cleared for absent free modulator.
    This transformation is idempotent and never reads outcomes.
    """
    result = frame.copy() if copy else frame
    if "smiles_modulator" not in result:
        result["smiles_modulator"] = None
    if "smiles_modulator_recorded" not in result:
        result["smiles_modulator_recorded"] = result["smiles_modulator"].copy()
    if "smiles_modulator_raw" not in result:
        result["smiles_modulator_raw"] = result["smiles_modulator"].copy()
    resolved = [resolve_modulator_presence(row) for _, row in result.iterrows()]
    result["smiles_modulator"] = pd.Series([item[0] for item in resolved],
                                            index=result.index, dtype=object)
    result["free_modulator_presence"] = pd.Series([item[1] for item in resolved],
                                                  index=result.index, dtype=object)
    absent = result["free_modulator_presence"].eq("absent_explicit_zero")
    for column in ("smiles_modulator_canon", "smiles_modulator_feat"):
        if column in result:
            result.loc[absent, column] = None
    return result
