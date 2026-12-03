"""Validated scientific data contracts, independent of fitted model state."""
from __future__ import annotations
import re
from collections import Counter
import numpy as np
import pandas as pd
from rdkit import Chem

SCIENTIFIC_SCHEMA_VERSION = 'compass-science-v2'
METALS = frozenset({'Pd', 'Rh', 'Pt', 'Ag', 'Ir', 'Au', 'Cu', 'Co', 'Ni', 'Fe', 'Ru', 'Os', 'Re', 'W', 'Mo'})


def validate_experiment_ids(df, column='experiment_id'):
    if column not in df:
        raise ValueError('Required experiment identifier column is missing.')
    ids = df[column]
    if ids.isna().any() or ids.astype(str).str.strip().eq('').any():
        raise ValueError('Experiment identifiers must be nonempty.')
    # String normalization is for validation only; original records are unchanged.
    if ids.duplicated().any() or ids.astype(str).str.strip().duplicated().any():
        raise ValueError('Duplicate experiment identifiers require explicit resolution.')
    return df


def validate_pxrd_scores(values, *, allow_missing=True):
    series = pd.Series(values, copy=False)
    missing = series.isna() | series.astype(str).str.strip().eq('')
    # Validation must neither mutate source outcomes nor require writable
    # backing storage when the input comes from a read-only feature bundle.
    numeric = pd.to_numeric(series, errors='coerce').to_numpy(dtype=float, copy=True)
    invalid = (~missing.to_numpy()) & (~np.isfinite(numeric) | (numeric < 0) | (numeric > 9) | (numeric != np.floor(numeric)))
    if invalid.any():
        raise ValueError('PXRD scores must be finite integers from 0 through 9; invalid records were not modified.')
    if not allow_missing and missing.any():
        raise ValueError('PXRD scores are required for these records.')
    numeric[missing.to_numpy()] = np.nan
    return numeric


def contrastive_labels(y, target_mode):
    values = np.asarray(y, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError('Contrastive targets must be a finite one-dimensional vector.')
    if target_mode == 'raw_score':
        values = validate_pxrd_scores(values, allow_missing=False)
        return np.digitize(values, [3.0, 6.0]).astype(np.int64)
    if target_mode == 'ordinal_classes':
        if not np.isin(values, [0, 1, 2]).all():
            raise ValueError('Ordinal contrastive labels must be 0, 1, or 2.')
        return values.astype(np.int64)
    if target_mode == 'rank':
        if ((values < 0) | (values > 1)).any():
            raise ValueError('Rank targets must be in [0, 1].')
        # Rank mode describes relative thirds, not PXRD crystallinity classes.
        return np.digitize(values, [1 / 3, 2 / 3]).astype(np.int64)
    raise ValueError('Unknown contrastive target mode.')


def parse_oxidation_assignment(name=None, explicit=None):
    """Read an explicitly supplied state or a parenthesized name assignment.

    Missing states remain missing. No metal-specific common-state inference.
    Conflicting explicit/name assignments raise rather than altering records.
    """
    states = []
    if explicit is not None and not pd.isna(explicit) and str(explicit).strip():
        try:
            value = float(explicit)
        except (TypeError, ValueError) as exc:
            raise ValueError('Invalid explicit oxidation state.') from exc
        if not np.isfinite(value) or value != int(value) or not -8 <= value <= 8:
            raise ValueError('Invalid explicit oxidation state.')
        states.append(value)
    roman = {'0': 0, 'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6, 'VII': 7, 'VIII': 8}
    if isinstance(name, str):
        for token in re.findall(r'\(([+-]?\d+|VIII|VII|VI|IV|V|III|II|I)\)', name.upper()):
            value = roman[token] if token in roman else int(token)
            if not -8 <= value <= 8:
                raise ValueError('Invalid name oxidation-state assignment.')
            states.append(float(value))
    if not states:
        return float('nan')
    if len(set(states)) != 1:
        raise ValueError('Conflicting oxidation states require an explicit per-center representation.')
    return states[0]


def _is_recorded_metal_carbonyl_oxygen(atom):
    """Recognize only the neutral terminal O in an explicit metal-C#O graph.

    This preserves the connectivity convention described by Quirós et al.,
    J. Cheminformatics 10, 23 (2018), doi:10.1186/s13321-018-0279-6.
    It does not infer charges, electronic structure, or a free-CO molecule.
    """
    if (atom.GetSymbol() != 'O' or atom.GetDegree() != 1
            or atom.GetFormalCharge() != 0 or atom.GetNumExplicitHs() != 0):
        return False
    carbon = atom.GetNeighbors()[0]
    if (carbon.GetSymbol() != 'C' or carbon.GetDegree() != 2
            or carbon.GetFormalCharge() != 0 or carbon.GetNumExplicitHs() != 0):
        return False
    bond = atom.GetOwningMol().GetBondBetweenAtoms(atom.GetIdx(), carbon.GetIdx())
    if bond.GetBondType() != Chem.BondType.TRIPLE:
        return False
    other = [neighbor for neighbor in carbon.GetNeighbors() if neighbor.GetIdx() != atom.GetIdx()]
    return len(other) == 1 and other[0].GetSymbol() in METALS


def parse_molecular_graph(smiles):
    """Parse recorded connectivity without inventing coordination/charge.

    Metal-bound atoms and the narrowly identified terminal oxygen of a
    recorded metal-C#O group retain their explicit graph. Only the valence
    property check is omitted, with specific reasons recorded. Other
    sanitation errors and unrelated organic valence errors fail explicitly.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError('A molecular graph requires a nonempty SMILES string.')
    with Chem.rdBase.BlockLogs():
        raw = Chem.MolFromSmiles(smiles, sanitize=False)
    if raw is None or raw.GetNumAtoms() == 0:
        raise ValueError('Molecular syntax could not be parsed.')
    # RDKit's organometallic cleanup changes bond types. Preserve recorded bonds.
    cleanup = getattr(Chem.SanitizeFlags, 'SANITIZE_CLEANUP_ORGANOMETALLICS', 0)
    operations = int(Chem.SanitizeFlags.SANITIZE_ALL) & ~int(cleanup)
    mol = Chem.Mol(raw)
    with Chem.rdBase.BlockLogs():
        error = int(Chem.SanitizeMol(mol, sanitizeOps=operations, catchErrors=True))
    if error == 0:
        return mol, {'status': 'fully_sanitized', 'sanitize_flags': 0,
                     'coordination_valence': False, 'connectivity_preserved': True,
                     'valence_exception_reasons': [], 'nonstandard_valence_atom_count': 0}
    if error != int(Chem.SanitizeFlags.SANITIZE_PROPERTIES):
        raise ValueError('Molecular sanitation failed outside supported coordination valence handling.')
    with Chem.rdBase.BlockLogs():
        problems = Chem.DetectChemistryProblems(raw, sanitizeOps=operations)
    reasons = []
    for problem in problems:
        if problem.GetType() != 'AtomValenceException' or not hasattr(problem, 'GetAtomIdx'):
            raise ValueError('Unsupported molecular sanitation error.')
        atom = raw.GetAtomWithIdx(problem.GetAtomIdx())
        if atom.GetSymbol() in METALS or any(n.GetSymbol() in METALS for n in atom.GetNeighbors()):
            reasons.append('metal_or_directly_bound_atom')
        elif _is_recorded_metal_carbonyl_oxygen(atom):
            reasons.append('metal_carbonyl_terminal_oxygen')
        else:
            raise ValueError('Invalid valence is unrelated to an encoded metal center.')
    if not problems:
        raise ValueError('Unclassified molecular sanitation error.')
    mol = Chem.Mol(raw)
    mol.UpdatePropertyCache(strict=False)
    remaining = operations & ~int(Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    with Chem.rdBase.BlockLogs():
        second_error = int(Chem.SanitizeMol(mol, sanitizeOps=remaining, catchErrors=True))
    if second_error:
        raise ValueError('Coordination graph has additional unsupported sanitation errors.')
    return mol, {'status': 'coordination_valence', 'sanitize_flags': error,
                 'coordination_valence': True, 'connectivity_preserved': True,
                 'valence_exception_reasons': sorted(set(reasons)),
                 'nonstandard_valence_atom_count': len(problems)}


def molecular_graph(smiles):
    return parse_molecular_graph(smiles)[0]


def canonical_molecular_identity(smiles):
    mol, quality = parse_molecular_graph(smiles)
    return Chem.MolToSmiles(mol, canonical=True), quality


def precursor_graph(smiles):
    """Return graph facts, retaining connected ligands and disconnected ions.

    Fragment membership is not evidence of coordination. Donor/bridge counts
    use explicit graph edges only; charge is the encoded formal charge.
    """
    mol = molecular_graph(smiles)
    metal_indices = {a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() in METALS}
    symbols = sorted({mol.GetAtomWithIdx(i).GetSymbol() for i in metal_indices})
    if not metal_indices:
        raise ValueError('Precursor graph contains no supported metal center.')
    rw = Chem.RWMol(mol)
    for atom in rw.GetAtoms():
        if atom.GetIdx() not in metal_indices and any(n.GetIdx() in metal_indices for n in atom.GetNeighbors()):
            atom.SetNumExplicitHs(atom.GetTotalNumHs())
            atom.SetNoImplicit(True)
    for index in sorted(metal_indices, reverse=True):
        rw.RemoveAtom(index)
    stripped = rw.GetMol()
    stripped.UpdatePropertyCache(strict=False)
    ligands = Counter()
    ligand_graphs = {}
    for fragment in Chem.GetMolFrags(stripped, asMols=True, sanitizeFrags=False):
        token = Chem.MolToSmiles(fragment, canonical=True)
        ligands[token] += 1
        # Keep the validated parent context. A detached carbonyl fragment is
        # not a license to accept the same encoding as a free organic input.
        ligand_graphs[token] = fragment
    neighbor_counts = [sum(n.GetIdx() not in metal_indices for n in mol.GetAtomWithIdx(i).GetNeighbors()) for i in sorted(metal_indices)]
    bridges = sum(a.GetSymbol() in {'F', 'Cl', 'Br', 'I'} and sum(n.GetIdx() in metal_indices for n in a.GetNeighbors()) >= 2 for a in mol.GetAtoms())
    return {'mol': mol, 'metal_symbols': tuple(symbols), 'metal_count': len(metal_indices),
            'ligands': dict(ligands), 'ligand_graphs': ligand_graphs,
            'coordination_counts': tuple(neighbor_counts),
            'bridging_halides': int(bridges),
            'metal_metal_bond': any(b.GetBeginAtomIdx() in metal_indices and b.GetEndAtomIdx() in metal_indices for b in mol.GetBonds()),
            'formal_charge': sum(a.GetFormalCharge() for a in mol.GetAtoms())}


def canonical_chemistry_groups(df):
    """Outcome-independent groups: precursor and unordered two-linker multiset."""
    def canon(value, required=False):
        if value is None or pd.isna(value) or not str(value).strip():
            if required:
                raise ValueError('Required chemistry identity is missing.')
            return ''
        return Chem.MolToSmiles(molecular_graph(value), canonical=True)
    keys = []
    for _, row in df.iterrows():
        precursor = canon(row.get('smiles_precursor'), required=True)
        linkers = sorted([canon(row.get('smiles_linker_1'), required=True), canon(row.get('smiles_linker_2'))])
        keys.append((precursor, *linkers))
    unique = sorted(set(keys))
    lookup = {key: index for index, key in enumerate(unique)}
    return np.array([lookup[key] for key in keys], dtype=int), tuple(unique)
