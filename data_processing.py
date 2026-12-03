"""
data_processing.py - Data loading, cleaning, and inventory construction.
"""

import pandas as pd
import numpy as np
from rdkit import Chem, rdBase, RDLogger
from collections import Counter
import copy

from config import COLMAP


# -- SMILES utilities ---


from modulator_presence import effective_modulator_view


from scientific_contracts import (validate_experiment_ids, validate_pxrd_scores,
                                  precursor_graph, canonical_chemistry_groups, canonical_molecular_identity)

def canonicalize_smiles(smiles):
    if smiles is None or pd.isna(smiles) or not isinstance(smiles, str) or not smiles.strip():
        return None
    return canonical_molecular_identity(smiles)[0]


def deconstruct_precursor(smiles):
    """Graph-derived ligand inventory; disconnected species are retained."""
    graph = precursor_graph(smiles)
    metal = graph['metal_symbols'][0] if len(graph['metal_symbols']) == 1 else None
    return metal, graph['ligands']


def assert_required_columns(df: pd.DataFrame, colmap: dict, required_keys=("id","precursor","linker1","modulator")):
    missing_keys = [k for k in required_keys if k not in colmap]
    if missing_keys:
        raise KeyError(f"COLMAP is missing keys: {missing_keys}")

    missing_cols = [colmap[k] for k in required_keys if colmap[k] not in df.columns]
    if missing_cols:
        raise KeyError(f"DataFrame is missing required columns: {missing_cols}")

    id_col = colmap["id"]
    null_ids = df[id_col].isna().sum()
    dup_ids = df[id_col].duplicated().sum()

    if null_ids > 0:
        raise ValueError(f"{id_col} has {null_ids} null values (merge/key will break).")
    if dup_ids > 0:
        raise ValueError("Duplicate experiment identifiers require explicit resolution.")


def clean_smiles(x):
    """Normalize missing/placeholder values but DO NOT rename df columns."""
    if pd.isna(x) or not isinstance(x, str):
        return None
    s = x.strip()
    if not s or s.lower() in {"none", "nan"}:
        return None
    return s


def smiles_parse_ok(smiles):
    s = clean_smiles(smiles)
    if s is None:
        return False
    m = Chem.MolFromSmiles(s)
    if m is not None:
        return True
    # fallback: sometimes sanitization fails for weird coordination/ions
    m2 = Chem.MolFromSmiles(s, sanitize=False)
    return m2 is not None


def add_parse_diagnostics(df, colmap, keys=("precursor","linker1","modulator","linker2")):
    out = df.copy()
    for k in keys:
        if k not in colmap or colmap[k] not in out.columns:
            continue
        col = colmap[k]
        out[f"qa_{k}_smiles_clean"] = out[col].map(clean_smiles)
        out[f"qa_{k}_parse_ok"] = out[col].map(smiles_parse_ok)

        # Print quick stats
        n = len(out)
        ok = int(out[f"qa_{k}_parse_ok"].sum())
        print(f"{k}: parse_ok {ok}/{n} ({ok/n:.1%})")

        # Show top failing raw strings
        fails = out.loc[~out[f"qa_{k}_parse_ok"], col].value_counts(dropna=False).head(15)
        if len(fails) > 0:
            print(f"Top failing {k} strings:")
            print(fails)
            print("-"*60)
    return out


# -- Data loading ---

def load_data(file_path: str) -> pd.DataFrame:
    """Read and validate records without silently modifying measured values."""
    df = pd.read_excel(file_path)
    unnamed = [c for c in df.columns if str(c).startswith('Unnamed') and df[c].isna().all()]
    df = df.drop(columns=unnamed)
    validate_experiment_ids(df)
    if 'pxrd_score' not in df:
        raise ValueError('Dataset lacks the PXRD target column.')
    validate_pxrd_scores(df['pxrd_score'], allow_missing=True)
    return df


SOLVENT_FRACTION_PRECISION_POLICY = 'recorded-volume-fractions-v1'


def reconcile_solvent_fraction_precision(df: pd.DataFrame):
    """Return an analysis copy and a private receipt for bounded precision gaps.

    Recorded component volumes take precedence only when every active solvent
    has an identity, a positive finite volume and fraction, and the volumes
    agree with the positive recorded total under the strict volume contract.
    Each fraction discrepancy and the fraction-sum discrepancy must be at most
    0.001. This covers three-decimal truncation without accepting material
    composition conflicts. The 1e-12 comparison allowance is floating-point
    arithmetic tolerance, not an additional measurement tolerance.

    Only rows that fail the strict fraction checks are transformed. Unknown
    values, component volumes, totals, identifiers and outcomes are untouched.
    This helper does not replace validation: callers must pass the copy to
    canonicalize_solvent_components before feature generation. Receipt details
    belong with private scientific inputs; log aggregate counts only.
    """
    analysis = df.copy(deep=True)
    bound = 1e-3
    comparison_epsilon = 1e-12
    absent = {'', 'NA', 'N/A', 'NAN', 'NONE', 'NULL'}
    changes = []

    def identity(value):
        if value is None or pd.isna(value):
            return ''
        value = str(value).strip().upper()
        return '' if value in absent else value

    def number(value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return np.nan
        return value if np.isfinite(value) else np.nan

    for position, (_, row) in enumerate(df.iterrows()):
        total = number(row.get('total_solvent_volume_ml'))
        if not np.isfinite(total) or total <= 0:
            continue
        active = []
        eligible = True
        for slot in (1, 2, 3):
            direct = identity(row.get(f'solvent_{slot}'))
            alias = identity(row.get(f'solvent_{slot}_name'))
            fraction = number(row.get(f'solvent_{slot}_fraction'))
            volume = number(row.get(f'solvent_{slot}_volume_ml'))
            if direct and alias and direct != alias:
                eligible = False
                break
            name = direct or alias
            if not name:
                if ((np.isfinite(fraction) and fraction != 0)
                        or (np.isfinite(volume) and volume != 0)):
                    eligible = False
                    break
                continue
            # A named, explicitly absent component is accepted only in the
            # same zero/missing combinations allowed by the strict contract.
            if ((fraction == 0 and (volume == 0 or np.isnan(volume)))
                    or (volume == 0 and np.isnan(fraction))):
                continue
            if (not np.isfinite(fraction) or not 0 < fraction <= 1
                    or not np.isfinite(volume) or volume <= 0):
                eligible = False
                break
            active.append((slot, name, fraction, volume))
        if not eligible or not active:
            continue
        fractions = np.array([item[2] for item in active], dtype=float)
        volumes = np.array([item[3] for item in active], dtype=float)
        if not np.isclose(volumes.sum(), total, rtol=1e-6, atol=1e-9):
            continue
        if (np.isclose(fractions.sum(), 1., rtol=0, atol=1e-6)
                and np.isclose(fractions * total, volumes, rtol=1e-6, atol=1e-9).all()):
            continue
        derived = volumes / total
        if (abs(fractions.sum() - 1.) > bound + comparison_epsilon
                or np.any(np.abs(fractions - derived) > bound + comparison_epsilon)):
            continue
        components = []
        for (slot, name, fraction, volume), value in zip(active, derived):
            if fraction == value:
                continue
            column = f'solvent_{slot}_fraction'
            analysis.iat[position, analysis.columns.get_loc(column)] = float(value)
            components.append({'source_slot': slot, 'solvent': name,
                               'recorded_fraction': fraction,
                               'analysis_fraction': float(value),
                               'recorded_volume_ml': volume})
        if components:
            experiment_id = row.get('experiment_id')
            changes.append({'row_position': position,
                            'experiment_id': None if pd.isna(experiment_id) else str(experiment_id),
                            'recorded_total_volume_ml': total,
                            'components': components})
    receipt = {'policy': SOLVENT_FRACTION_PRECISION_POLICY,
               'maximum_absolute_fraction_delta': bound,
               'maximum_absolute_fraction_sum_delta': bound,
               'floating_point_comparison_epsilon': comparison_epsilon,
               'source_records_modified': False,
               'rows_examined': len(df), 'rows_reconciled': len(changes),
               'fraction_cells_reconciled': sum(len(item['components']) for item in changes),
               'changes': changes}
    return analysis, receipt


def add_solvent_cosmo_features(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute mixture descriptors on a copy from recorded composition.

    Workbook Mix_* values lack verified resource provenance. Clear those
    derived columns before recomputation so unsupported rows stay missing
    instead of retaining stale values. Source records remain unchanged.
    """
    from cosmo_features import enrich_with_cosmo_features, COSMO_COLS

    analysis, precision_receipt = reconcile_solvent_fraction_precision(df)
    analysis = canonicalize_solvent_components(analysis)
    analysis = analysis.drop(columns=[column for column in COSMO_COLS if column in analysis])
    print(f"[solvent precision] Derived analysis fractions for {precision_receipt['rows_reconciled']} rows from consistent recorded volumes.")
    print(f'[COSMO] Recomputing mixture descriptors for {len(analysis)} rows from recorded composition.')
    enriched = enrich_with_cosmo_features(analysis, overwrite=True)
    enriched.attrs['solvent_fraction_precision'] = precision_receipt
    return enriched


# -- Missing value handling ---

# Structural absence: no second/third solvent was used → 0 is the correct value.
_STRUCTURAL_ZERO_COLS = [
    "solvent_2_volume_ml",
    "solvent_2_fraction",
    "solvent_3_volume_ml",
    "solvent_3_fraction",
]

# Data-quality gaps: conditions not recorded → impute with median + add missing flag.
# A binary <col>_missing column is added so the model can learn that the imputed
# value is uncertain, rather than treating it as a real measurement.
_MEDIAN_IMPUTE_COLS = [
    "reaction_hours",
    "temperature_k",
]


def fix_missingness(df: pd.DataFrame) -> pd.DataFrame:
    """Preserve unknown measurements for fold-local imputation.

    A missing amount is a structural zero only when its solvent is absent.
    No medians or other population statistics are fitted here.
    """
    df = df.copy()
    for index in (2, 3):
        identity = f'solvent_{index}_name'
        if identity not in df:
            identity = f'solvent_{index}'
        absent = df[identity].isna() | df[identity].astype(str).str.strip().eq('') if identity in df else pd.Series(False, index=df.index)
        for col in (f'solvent_{index}_volume_ml', f'solvent_{index}_fraction'):
            if col in df:
                values = pd.to_numeric(df[col], errors='coerce')
                df[col] = values.mask(absent & values.isna(), 0.0)
    for col in _MEDIAN_IMPUTE_COLS:
        if col in df:
            values = pd.to_numeric(df[col], errors='coerce')
            df[f'{col}_missing'] = values.isna().astype(float)
            df[col] = values
    return df


# -- Inventory construction ---

def build_inventory(df: pd.DataFrame, *, strict_amounts=False) -> pd.DataFrame:
    """Ligand counts under the declared precursor-molecule recipe convention.

    Historical ratio units are not verified for every precursor/campaign.
    Unknown or nonpositive ratios leave positive/unknown-dose modulator counts
    missing. Explicit zero free-modulator dose contributes nothing regardless
    of ratio; precursor-bound ligands and original records remain intact. Candidate
    generation uses strict_amounts=True after validating its recipe.
    """
    validate_experiment_ids(df)
    effective = effective_modulator_view(df)
    rows = []
    for _, row in effective.iterrows():
        if strict_amounts:
            try:
                ratio = float(row.get('metal_over_linker_ratio'))
            except (TypeError, ValueError):
                ratio = np.nan
            if not np.isfinite(ratio) or ratio <= 0:
                raise ValueError('Candidate inventory requires a finite positive precursor/linker ratio.')
        metal, ligands = deconstruct_precursor(row.get('smiles_precursor'))
        result = {'experiment_id': row['experiment_id'], 'metal_atom': metal}
        for smiles, count in ligands.items():
            result[f'Total_{smiles}'] = float(count)
        mod = clean_smiles(row.get('smiles_modulator'))
        if mod:
            canonical = canonicalize_smiles(mod)
            if canonical is None:
                raise ValueError('Modulator identity is not a valid molecular graph.')
            try:
                equivalents = float(row.get('equivalents'))
                ratio = float(row.get('metal_over_linker_ratio'))
            except (TypeError, ValueError):
                equivalents = ratio = np.nan
            valid = np.isfinite(equivalents) and equivalents >= 0 and np.isfinite(ratio) and ratio > 0
            if strict_amounts and not valid:
                raise ValueError('Candidate modulator inventory requires finite amounts and a positive precursor/linker ratio.')
            count = equivalents / ratio if valid else np.nan
            key = f'Total_{canonical}'
            result[key] = result.get(key, 0.0) + count
        rows.append(result)
    cols = sorted({key for row in rows for key in row if key.startswith('Total_')})
    for row in rows:
        for key in cols:
            row.setdefault(key, 0.0)
    return pd.DataFrame(rows, columns=['experiment_id', 'metal_atom', *cols])


# -- Merge ---

def merge_data(df: pd.DataFrame, df_inventory: pd.DataFrame) -> pd.DataFrame:
    """One-to-one inventory merge preserving exact row order."""
    validate_experiment_ids(df)
    validate_experiment_ids(df_inventory)
    if set(df['experiment_id']) != set(df_inventory['experiment_id']):
        raise ValueError('Inventory identifiers do not match experiment identifiers.')
    merged = pd.merge(df, df_inventory, on='experiment_id', how='left', validate='one_to_one', sort=False)
    merged.attrs = copy.deepcopy(df.attrs)
    return merged


# -- Process variable audit ---

def run_process_variable_audit(df_merged: pd.DataFrame) -> None:
    """
    Run a comprehensive audit of process variables in df_merged, printing
    NaN counts, coercion failures, temperature sanity checks, and per-experiment
    breakdown of missing values.
    """
    # Read the canonical list from config so the audit stays in sync with
    # feature_assembly.assemble_features (which also uses PROCESS_COLS).
    from config import PROCESS_COLS as process_cols

    process_cols_present = [c for c in process_cols if c in df_merged.columns]
    process_df = df_merged[process_cols_present].apply(pd.to_numeric, errors='coerce')

    # -- 1. Global NaN summary ---
    print("=" * 65)
    print("  STEP 1 - NaN counts per column (raw, before any imputation)")
    print("=" * 65)
    nan_summary = process_df.isnull().sum()
    total_nan = nan_summary.sum()
    print(f"  Total NaN entries across all process vars: {total_nan}")
    print()
    for col, n in nan_summary.items():
        if n > 0:
            pct = 100 * n / len(process_df)
            print(f"  {col:<35} {n:>4} NaNs  ({pct:.1f}%)")
    if total_nan == 0:
        print("  No NaNs found - issue is NOT missing values from the source file.")

    # -- 2. Coercion failures - values that became NaN after to_numeric ---
    print()
    print("=" * 65)
    print("  STEP 2 - Values coerced to NaN (non-numeric strings in source)")
    print("=" * 65)
    raw_df = df_merged[process_cols_present]
    coercion_failures = {}
    for col in process_cols_present:
        original = raw_df[col]
        coerced  = pd.to_numeric(original, errors='coerce')
        bad_mask = coerced.isnull() & original.notna()  # was something, became NaN
        if bad_mask.any():
            coercion_failures[col] = df_merged.loc[bad_mask, 'experiment_id'].tolist()
            print(f"\n  ⚠️  {col} - {bad_mask.sum()} coercion failure(s):")
            print(f"      Raw values: {original[bad_mask].unique().tolist()}")
            print(f"      Experiments: {coercion_failures[col][:10]}")

    if not coercion_failures:
        print("  ✅ No coercion failures - all values are numeric or truly NaN.")

    # -- 3. Temperature-specific check ---
    print()
    print("=" * 65)
    print("  STEP 3 - Temperature sanity check (expected: 298-393 K)")
    print("=" * 65)
    if 'temperature_k' in process_df.columns:
        temp = process_df['temperature_k']
        low_mask  = temp.notna() & (temp < 200)
        high_mask = temp.notna() & (temp > 500)
        null_mask = temp.isnull()
        print(f"  NaN:            {null_mask.sum()} experiments")
        print(f"  < 200 K (cold): {low_mask.sum()} experiments")
        print(f"  > 500 K (hot):  {high_mask.sum()} experiments")
        if low_mask.any():
            print(f"\n  🔴 Suspiciously cold experiments:")
            print(df_merged.loc[low_mask, ['experiment_id', 'temperature_k',
                                              'precursor_iupac_standardized',
                                              'metal_atom']].head(20))
        if null_mask.any():
            print(f"\n  🔴 Experiments with no temperature recorded:")
            print(df_merged.loc[null_mask, ['experiment_id', 'temperature_k',
                                               'precursor_iupac_standardized',
                                               'metal_atom']].head(20))

    # -- 4. Find ALL experiments with ANY bad process variable ---
    print()
    print("=" * 65)
    print("  STEP 4 - All experiments with ≥1 NaN process variable")
    print("=" * 65)
    any_nan_mask = process_df.isnull().any(axis=1)
    print(f"  {any_nan_mask.sum()} / {len(process_df)} experiments have at least one NaN")

    if any_nan_mask.any():
        # Which columns are NaN for each bad experiment
        bad_df = df_merged.loc[any_nan_mask, ['experiment_id', 'metal_atom',
                                               'precursor_iupac_standardized']].copy()
        bad_df['nan_columns'] = process_df[any_nan_mask].apply(
            lambda row: [c for c in row.index if pd.isnull(row[c])], axis=1
        )
        bad_df['n_nan_cols'] = bad_df['nan_columns'].apply(len)
        bad_df = bad_df.sort_values('n_nan_cols', ascending=False)
        print(f"\n  Worst offenders (most missing process vars):")
        print(bad_df.head(30))

        # -- 5. Pattern - are bad experiments clustered by metal or source file? --
        print()
        print("=" * 65)
        print("  STEP 5 - Are NaN experiments clustered by metal or source?")
        print("=" * 65)
        print("\n  Metal breakdown of NaN experiments:")
        print(df_merged.loc[any_nan_mask, 'metal_atom'].value_counts().to_string())
        if 'source_file' in df_merged.columns:
            print("\n  Source file breakdown of NaN experiments:")
            print(df_merged.loc[any_nan_mask, 'source_file'].value_counts().to_string())


# -- Worst experiments lookup ---

def get_worst_experiments(df_merged: pd.DataFrame, worst_ids: list) -> pd.DataFrame:
    """Return a subset of df_merged for the specified experiment IDs, showing solvent columns."""
    worst_mask = df_merged['experiment_id'].isin(worst_ids)
    solvent_cols = ['solvent_1', 'solvent_2', 'solvent_3',
                    'total_solvent_volume_ml', 'solvent_1_fraction',
                    'temperature_k', 'reaction_hours']
    return df_merged.loc[worst_mask, ['experiment_id'] + solvent_cols]

def canonicalize_solvent_components(df: pd.DataFrame) -> pd.DataFrame:
    """Sort all recorded solvent components with quantities kept together.

    This returns a copy. Fractions are neither rounded nor renormalized.
    Duplicate names are combined by sums; conflicting names or measurements
    fail explicitly. Missing measurements remain missing.
    """
    result = df.copy()
    absent = {'', 'NA', 'N/A', 'NAN', 'NONE', 'NULL'}

    def identity(value):
        if value is None or pd.isna(value):
            return ''
        value = str(value).strip().upper()
        return '' if value in absent else value

    def numeric(value):
        if value is None or pd.isna(value):
            return np.nan
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError('Solvent quantities must be numeric when recorded.') from exc
        if not np.isfinite(number) or number < 0:
            raise ValueError('Solvent quantities must be finite and nonnegative.')
        return number

    suffixes = sorted({column.split('_', 2)[2] for column in df.columns
                       if any(column.startswith(f'solvent_{slot}_') for slot in (1, 2, 3))}
                      - {'fraction', 'volume_ml', 'name'})
    for index, row in df.iterrows():
        components = {}
        for slot in (1, 2, 3):
            direct, alias = identity(row.get(f'solvent_{slot}')), identity(row.get(f'solvent_{slot}_name'))
            if direct and alias and direct != alias:
                raise ValueError('Solvent identity and name alias conflict.')
            name = direct or alias
            fraction = numeric(row.get(f'solvent_{slot}_fraction'))
            volume = numeric(row.get(f'solvent_{slot}_volume_ml'))
            if np.isfinite(fraction) and fraction > 1:
                raise ValueError('Recorded solvent fraction exceeds one.')
            if not name:
                if (np.isfinite(fraction) and fraction > 0) or (np.isfinite(volume) and volume > 0):
                    raise ValueError('A positive solvent quantity lacks an identity.')
                continue
            if ((fraction == 0 and np.isfinite(volume) and volume > 0)
                    or (volume == 0 and np.isfinite(fraction) and fraction > 0)):
                raise ValueError('Recorded solvent fraction and volume conflict.')
            if fraction == 0 or volume == 0:
                continue
            extras = {suffix: row.get(f'solvent_{slot}_{suffix}') for suffix in suffixes}
            if name in components:
                old = components[name]
                old['fraction'] += fraction
                old['volume_ml'] += volume
                for suffix, value in extras.items():
                    existing = old['extras'][suffix]
                    if pd.notna(existing) and pd.notna(value) and existing != value:
                        raise ValueError('Duplicate solvent metadata conflict.')
                    if pd.isna(existing):
                        old['extras'][suffix] = value
            else:
                components[name] = {'fraction': fraction, 'volume_ml': volume, 'extras': extras}
        ordered = sorted(components.items())
        fractions = np.array([item['fraction'] for _, item in ordered])
        volumes = np.array([item['volume_ml'] for _, item in ordered])
        total = numeric(row.get('total_solvent_volume_ml'))
        if len(fractions) and np.isfinite(fractions).all() and not np.isclose(fractions.sum(), 1., rtol=0, atol=1e-6):
            raise ValueError('Recorded solvent fractions do not sum to one; records were not normalized.')
        if len(volumes) and np.isfinite(volumes).all() and np.isfinite(total) and not np.isclose(volumes.sum(), total, rtol=1e-6, atol=1e-9):
            raise ValueError('Recorded solvent volumes differ from the recorded total.')
        if np.isfinite(total) and total > 0:
            for _, item in ordered:
                if np.isfinite(item['fraction']) and np.isfinite(item['volume_ml']) and not np.isclose(item['fraction'] * total, item['volume_ml'], rtol=1e-6, atol=1e-9):
                    raise ValueError('Recorded solvent volume and fraction disagree.')
        for slot in (1, 2, 3):
            name, item = ordered[slot - 1] if slot <= len(ordered) else ('', {'fraction': 0., 'volume_ml': 0., 'extras': {}})
            result.at[index, f'solvent_{slot}'] = name or None
            if f'solvent_{slot}_name' in result:
                result.at[index, f'solvent_{slot}_name'] = name or None
            for field in ('fraction', 'volume_ml'):
                result.at[index, f'solvent_{slot}_{field}'] = item[field]
            for suffix in suffixes:
                result.at[index, f'solvent_{slot}_{suffix}'] = item['extras'].get(suffix, np.nan)
    return result
