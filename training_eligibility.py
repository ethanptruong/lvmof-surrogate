"""Outcome-independent eligibility for recorded molecular encodings.

Keep every source record intact. The analysis view excludes only the reviewed
neutral tetravalent B(F)4 motif linked through one F to an encoded metal. No
formal charge, bond, or molecular identity is inferred. Other parsing defects
remain errors. The returned ledger belongs with private feature/result data.
"""
from __future__ import annotations

import hashlib
import json
import math

import pandas as pd
from rdkit import Chem

from modulator_presence import MODULATOR_DOSE_FIELDS, resolve_modulator_presence
from scientific_contracts import METALS, parse_molecular_graph, validate_experiment_ids


TRAINING_ELIGIBILITY_POLICY_VERSION = "recorded_graph_eligibility_v1"
_QUARANTINE_REASON = "unresolved_neutral_tetravalent_boron_in_recorded_metal_BF4_graph"
_PARSER_ERROR = "Invalid valence is unrelated to an encoded metal center."
_INPUT_COLUMNS = (
    "experiment_id", "smiles_precursor", "smiles_linker_1", "smiles_linker_2",
    "smiles_modulator", "smiles_modulator_raw", "smiles_modulator_canon",
    "smiles_modulator_feat", *MODULATOR_DOSE_FIELDS,
)


def _input_value(value):
    if value is None or pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        # The actual dose resolver rejects infinities. Avoid non-standard JSON.
        return str(value)
    if isinstance(value, (str, float, int, bool)):
        return value
    return str(value)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _present(value):
    return isinstance(value, str) and value.strip().lower() not in {"", "none", "nan"}


def _reviewed_neutral_bf4_defect(smiles):
    """Recognize one narrow unsupported motif and validate all remaining atoms.

    Removing the motif below is solely an eligibility check on a disposable
    graph. The remainder is never returned, fitted, or used as a replacement
    molecular input. Its purpose is to ensure the known defect cannot hide a
    separate unsupported error in the recorded precursor.
    """
    with Chem.rdBase.BlockLogs():
        raw = Chem.MolFromSmiles(smiles, sanitize=False)
    if raw is None:
        return False
    motifs = []
    for atom in raw.GetAtoms():
        if (atom.GetSymbol() != "B" or atom.GetFormalCharge() != 0
                or atom.GetDegree() != 4 or atom.GetNumExplicitHs() != 0
                or atom.GetIsAromatic()):
            continue
        fluorines = list(atom.GetNeighbors())
        if any(neighbor.GetSymbol() != "F" or neighbor.GetFormalCharge() != 0
               or neighbor.GetIsAromatic() or neighbor.GetNumExplicitHs() != 0
               for neighbor in fluorines):
            continue
        links = []
        valid = True
        for fluorine in fluorines:
            if any(bond.GetBondType() != Chem.BondType.SINGLE for bond in fluorine.GetBonds()):
                valid = False
                break
            others = [neighbor for neighbor in fluorine.GetNeighbors()
                      if neighbor.GetIdx() != atom.GetIdx()]
            if len(others) > 1 or any(neighbor.GetSymbol() not in METALS for neighbor in others):
                valid = False
                break
            links.extend(others)
        if valid and len(links) == 1:
            motifs.append({atom.GetIdx(), *(neighbor.GetIdx() for neighbor in fluorines)})
    if len(motifs) != 1:
        return False
    audit_graph = Chem.RWMol(raw)
    for index in sorted(motifs[0], reverse=True):
        audit_graph.RemoveAtom(index)
    audit_graph = audit_graph.GetMol()
    if not audit_graph.GetNumAtoms() or not any(atom.GetSymbol() in METALS for atom in audit_graph.GetAtoms()):
        return False
    try:
        with Chem.rdBase.BlockLogs():
            audit_smiles = Chem.MolToSmiles(audit_graph, canonical=False)
        parse_molecular_graph(audit_smiles)
    except (ValueError, RuntimeError):
        return False
    return True


def training_eligibility_view(frame):
    """Return an unchanged-column training subset and its private input ledger.

    Selection never reads outcomes or uses a fixed dataset size. Recorded
    predictor gaps remain eligible. The existing explicit-zero free-modulator
    policy controls whether a recorded modulator contributes molecular input.
    All nonempty linkers and effective modulators are validated even when a
    precursor qualifies for the narrow exclusion; unrelated errors fail.
    """
    validate_experiment_ids(frame)
    if "smiles_precursor" not in frame:
        raise ValueError("Training records lack the precursor molecular input.")
    checks = {}

    def check(smiles, *, precursor=False):
        key = (smiles, precursor)
        if key in checks:
            return checks[key]
        try:
            parse_molecular_graph(smiles)
            result = None
        except ValueError as error:
            if (precursor and str(error) == _PARSER_ERROR
                    and _reviewed_neutral_bf4_defect(smiles)):
                result = {"reason": _QUARANTINE_REASON, "parser_error": str(error)}
            else:
                raise ValueError("Training molecular input is outside the supported eligibility policy: "
                                 + str(error)) from error
        checks[key] = result
        return result

    retained, exclusions, source_inputs, eligible_inputs = [], [], [], []
    for position, (_, row) in enumerate(frame.iterrows()):
        record_input = {column: _input_value(row.get(column)) for column in _INPUT_COLUMNS}
        source_inputs.append(record_input)
        exclusion = check(row.get("smiles_precursor"), precursor=True)
        for column in ("smiles_linker_1", "smiles_linker_2"):
            smiles = row.get(column)
            if _present(smiles):
                check(smiles)
        modulator, _ = resolve_modulator_presence(row)
        if modulator is not None:
            check(modulator)
        if exclusion:
            exclusions.append({
                "source_row_index": position,
                "experiment_id": str(row["experiment_id"]),
                "record_input_sha256": _digest(record_input),
                "role": "precursor", **exclusion,
            })
        else:
            retained.append(position)
            eligible_inputs.append(record_input)
    if not retained:
        raise ValueError("No training records satisfy the molecular eligibility policy.")
    eligible = frame.iloc[retained].copy(deep=True)
    receipt = {
        "policy_version": TRAINING_ELIGIBILITY_POLICY_VERSION,
        "source_records": len(frame),
        "eligible_records": len(eligible),
        "excluded_records": len(exclusions),
        "source_row_indices": retained,
        "eligible_experiment_ids": [str(value) for value in eligible["experiment_id"]],
        "source_input_sha256": _digest(source_inputs),
        "eligible_input_sha256": _digest(eligible_inputs),
        "exclusions": exclusions,
        "selection_used_outcomes": False,
        "raw_records_preserved": True,
        "charges_or_bonds_inferred": False,
    }
    return eligible, receipt
