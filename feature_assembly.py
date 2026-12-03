"""
feature_assembly.py - Functions to build and assemble the full feature matrix
for the LVMOF-Surrogate pipeline.
"""


from functools import lru_cache

import numpy as np
import pandas as pd
from drfp import DrfpEncoder

# drfp 0.2.6 + NumPy 1.24+ bug: DrfpEncoder.hash casts blake2b 32-bit hashes
# (range [0, 2**32)) into np.int32, which overflows. Reinterpret bits via
# uint32.view(int32) so high hashes wrap to negative without raising.
def _drfp_hash_patched(shingling):
    from hashlib import blake2b
    vals = [int(blake2b(t, digest_size=4).hexdigest(), 16) for t in shingling]
    return np.array(vals, dtype=np.uint32).view(np.int32)
DrfpEncoder.hash = staticmethod(_drfp_hash_patched)
from featurization import (
    get_metal_descriptors, get_precursor_geometry,
    get_physicochem_10, get_tepid_value,
    get_mordred_racs_smiles_with_stats,
    get_phosphine_sterics, process_for_sterics, map_sterics_processed,
    chemberta_batch, get_ext_rdkit, get_3d_shape, get_vsa_descriptors,
    get_composition, get_maccs, get_key_fragments,
    get_g14_hub_topology, get_g14_smarts_features,
    get_ttp_features,
    get_atom_pair_fp, get_torsion_fp, get_graph_topo_descriptors, get_estate_fp,
    get_metal_center_block, get_coligand_block, get_complex_level_block,
    morgan_fp_numpy, canonicalize_smiles_keep,
    normalize_inventory_token,
    calc, num_descriptors,
    _normalize_inventory_token, get_mordred_racs_smiles_with_stats,
    finite, _f,
    BERT_DIM, _N_TOTAL, _EXT_RDKIT_BASE_NAMES,
    embed_organic_3d, run_soap_block, SOAP_DIM,
    parse_oxidation_state, get_d_electron_count, get_cbc,
    make_rxn_smiles
)
from data_processing import clean_smiles

from modulator_presence import (effective_modulator_view,
                                MODULATOR_PRESENCE_POLICY)


from scientific_contracts import (SCIENTIFIC_SCHEMA_VERSION, validate_experiment_ids,
                                  molecular_graph, canonical_molecular_identity, precursor_graph)

from config import (
    TARGET_METALS, GEOMETRY_LABELS, PROCESS_COLS,
    METAL_BLOCK_DIM, COLIGAND_BLOCK_DIM, COMPLEX_BLOCK_DIM,
    G14_HUB_NAMES, ALL_G14_SMARTS_NAMES,
    TTP_DIM, TTP_FEATURE_NAMES,
    SHAPE_3D_NAMES, VSA_NAMES, COMPOSITION_NAMES, MACCS_NAMES, FRAGMENT_NAMES,
    HALIDE_FEAT_COLS,
)


def build_metal_features(df_merged):
    """
    Build metal descriptor features (Block A: mendeleev + OHE).
    Returns (X_metal_block_aug, metal_names_aug).
    """
    from featurization import get_metal_descriptors, lookup_metal_descriptors

    if 'metal_atom' not in df_merged.columns:
        raise KeyError("df_merged must have 'metal_atom' column (from df_inventory merge).")

    metal_descriptor_cache = {
        sym: get_metal_descriptors(sym) for sym in TARGET_METALS
    }
    zero_descriptor = get_metal_descriptors("XYZ")
    metal_descriptor_names = list(next(iter(metal_descriptor_cache.values())).keys())

    metal_descriptor_rows = df_merged['metal_atom'].apply(
        lambda s: lookup_metal_descriptors(s, metal_descriptor_cache, zero_descriptor)
    )

    X_metal = np.array([
        [row[name] for name in metal_descriptor_names]
        for row in metal_descriptor_rows
    ], dtype=float)

    bad = ~np.isfinite(X_metal)
    if bad.any():
        X_metal[bad] = np.nan

    metal_ohe_df = pd.get_dummies(
        df_merged['metal_atom'].fillna('Unknown'),
        prefix='metal_is'
    )

    for sym in TARGET_METALS:
        col = f'metal_is_{sym}'
        if col not in metal_ohe_df.columns:
            metal_ohe_df[col] = 0

    ohe_cols = sorted([f'metal_is_{sym}' for sym in TARGET_METALS] + ['metal_is_Unknown'])
    metal_ohe_df = metal_ohe_df.reindex(columns=ohe_cols, fill_value=0)
    metal_ohe_df = metal_ohe_df[ohe_cols]
    X_metal_ohe = metal_ohe_df.values.astype(float)
    metal_names = metal_descriptor_names + ohe_cols

    df_merged['precursor_ox_state'] = df_merged.apply(
        lambda r: parse_oxidation_state(r.get('precursor_iupac_standardized'),
            r.get('precursor_oxidation_state', r.get('oxidation_state'))), axis=1)
    df_merged['d_electron_count'] = df_merged.apply(
        lambda r: get_d_electron_count(r['metal_atom'], r['precursor_ox_state']),
        axis=1
    )

    df_merged['precursor_nL'], df_merged['precursor_nX'] = zip(
        *df_merged.get('precursor_iupac_standardized', pd.Series(None, index=df_merged.index)).apply(get_cbc)
    )

    geom_rows = df_merged.apply(
        lambda r: get_precursor_geometry(
            r.get('smiles_precursor_canon', r.get('smiles_precursor', '')),
            r['metal_atom'],
            r['d_electron_count']
        )[0],
        axis=1
    )
    df_geom = pd.DataFrame(list(geom_rows))

    for _col in [f'precgeom_{g}' for g in GEOMETRY_LABELS]:
        if _col not in df_geom.columns:
            df_geom[_col] = 0.0
    df_geom = df_geom[[f'precgeom_{g}' for g in GEOMETRY_LABELS]]

    X_prec_geom = df_geom.values.astype(float)
    X_d_electron = df_merged[['d_electron_count', 'precursor_ox_state']].values.astype(float)
    Xcbc = df_merged[['precursor_nL', 'precursor_nX']].fillna(0).values.astype(float)

    _d_cov = (
        df_merged['d_electron_count'].fillna(0).values
        + df_merged['precursor_ox_state'].fillna(0).values
    )
    _tec_cov = (
        _d_cov
        + 2.0 * df_merged['precursor_nL'].fillna(0).values
        + 1.0 * df_merged['precursor_nX'].fillna(0).values
    )

    _tec_known = (
        (df_merged['precursor_nL'].fillna(0) + df_merged['precursor_nX'].fillna(0)) > 0
    ).astype(float).values

    Xtec = np.column_stack([
        _tec_cov,
        18.0 - _tec_cov,
        16.0 - _tec_cov,
        (_tec_cov == 18.0).astype(float),
        (_tec_cov == 16.0).astype(float),
        ((_tec_cov != 18.0) & (_tec_cov != 16.0)).astype(float),
        _tec_known,
    ])

    X_metal_block = np.hstack([X_metal, X_metal_ohe])

    X_metal_block_aug = np.hstack([
        X_metal_block,
        X_d_electron,
        X_prec_geom,
        Xcbc,
        Xtec,
    ])

    d_electron_names = ['metal_d_electron_count', 'metal_precursor_ox_state']
    prec_geom_names = [f'precgeom_{g}' for g in GEOMETRY_LABELS]
    cbc_names = ['precursor_nL', 'precursor_nX']
    tec_names = [
        'tec_covalent', 'tec_delta18', 'tec_delta16',
        'tec_is_18e', 'tec_is_16e', 'tec_is_other', 'tec_cbc_known'
    ]

    metal_names_aug = metal_names + d_electron_names + prec_geom_names + cbc_names + tec_names
    return X_metal_block_aug, metal_names_aug



def build_precursor_auxiliary_features(df_merged):
    """
    Build precursor metal center, co-ligand, and complex-level feature blocks.
    Returns (Xprecursor_full,).
    """
    precursor_smiles_col = next(
        (c for c in ['smiles_precursor_canon', 'smiles_precursor_raw', 'smiles_precursor']
         if c in df_merged.columns), None)
    iupac_col = 'precursor_iupac_standardized'

    if precursor_smiles_col is None:
        raise KeyError("No precursor SMILES column found in df_merged.")

    # Block A: Metal center
    Xmetal_center = np.stack(
        [get_metal_center_block(
            row[precursor_smiles_col],
            row[iupac_col] if iupac_col in df_merged.columns else '',
            row.get('precursor_oxidation_state', row.get('oxidation_state')))
         for _, row in df_merged.iterrows()])

    # Block B: Co-ligand inventory
    Xcoligand = np.stack(
        df_merged[precursor_smiles_col].apply(get_coligand_block).values)

    # Block C: Complex-level
    Xcomplex_level = np.stack(
        df_merged[precursor_smiles_col].apply(get_complex_level_block).values)

    for name, arr in [('Metal center', Xmetal_center),
                      ('Co-ligand',    Xcoligand),
                      ('Complex-level', Xcomplex_level)]:
        bad = ~np.isfinite(arr)
        if bad.any():
            arr[bad] = np.nan

    Xprecursor_full = np.concatenate(
        [Xmetal_center, Xcoligand, Xcomplex_level], axis=1)

    return Xprecursor_full


def build_fingerprint_features(df_merged):
    """
    Build fixed-component Morgan fingerprints for linker, modulator, and modulator equivalents.
    Also sets df_merged canonical/feat SMILES columns.
    Returns (X_linker, X_modulator, mod_eq, linker_col, mod_col).
    """
    from rdkit import rdBase
    rdBase.DisableLog("rdApp.error")
    rdBase.DisableLog("rdApp.warning")
    effective_modulator_view(df_merged, copy=False)

    for col in ["smiles_linker_1", "smiles_linker_2", "smiles_modulator", "smiles_precursor"]:
        raw = f"{col}_raw"
        can = f"{col}_canon"
        if col not in df_merged:
            df_merged[col] = None
        if raw not in df_merged.columns:
            df_merged[raw] = df_merged[col]
        df_merged[can] = df_merged[col].apply(canonicalize_smiles_keep)

    def pick_featurizable_smiles(row, base_col):
        if base_col == "smiles_modulator" and row.get("free_modulator_presence") == "absent_explicit_zero":
            return None  # Recorded/raw aliases must not resurrect an absent free modulator.
        can = row.get(f"{base_col}_canon", None)
        raw = row.get(f"{base_col}_raw", None)
        fp_can, ok_can = morgan_fp_numpy(can)
        if ok_can:
            return can
        fp_raw, ok_raw = morgan_fp_numpy(raw)
        return raw if ok_raw else None

    df_merged["smiles_linker_1_feat"] = df_merged.apply(lambda r: pick_featurizable_smiles(r, "smiles_linker_1"), axis=1)
    df_merged["smiles_modulator_feat"] = df_merged.apply(lambda r: pick_featurizable_smiles(r, "smiles_modulator"), axis=1)

    X_linker = np.stack([morgan_fp_numpy(s)[0] for s in df_merged["smiles_linker_1_feat"].tolist()])
    X_modulator = np.stack([morgan_fp_numpy(s)[0] for s in df_merged["smiles_modulator_feat"].tolist()])

    if "equivalents" in df_merged.columns:
        mod_eq = pd.to_numeric(df_merged["equivalents"], errors="coerce").to_numpy().reshape(-1, 1)
    else:
        mod_eq = np.full((len(df_merged), 1), np.nan, dtype=float)

    def _pick_first_existing(cols):
        for c in cols:
            if c in df_merged.columns:
                return c
        return None

    linker_col = _pick_first_existing(["smiles_linker_1_feat", "smiles_linker_1", "smileslinker1feat", "smileslinker1"])
    mod_col    = _pick_first_existing(["smiles_modulator_feat", "smiles_modulator", "smilesmodulatorfeat", "smilesmodulator"])

    return X_linker, X_modulator, mod_eq, linker_col, mod_col



def _multiply_present_descriptors(weights, descriptors):
    """Known zero weights contribute zero; other missing values stay missing."""
    weights = np.asarray(weights, dtype=float)
    descriptors = np.asarray(descriptors, dtype=float)
    output = np.zeros(np.broadcast_shapes(weights.shape, descriptors.shape), dtype=float)
    np.multiply(weights, descriptors, out=output, where=weights != 0)
    return output

def build_mordred_rac_features(df_merged, fp_cols, num_descriptors, calc):
    """
    Build Mordred RAC descriptors for modulator and per-ligand precursor blocks.
    Returns (X_modulator_rac_aug, X_precursor_lig_rac_aug, X_precursor_perlig_rac).
    """
    def _pick_first_existing(cols):
        for c in cols:
            if c in df_merged.columns:
                return c
        return None

    mod_smiles_col = _pick_first_existing([
        "smiles_modulator_feat", "smiles_modulator_canon", "smiles_modulator"
    ])
    if mod_smiles_col is None:
        raise KeyError("Could not find a modulator SMILES column in df_merged.")

    # Modulator RACs (cached per SMILES)
    from smiles_cache import get_smiles_cache
    _smi_cache = get_smiles_cache()
    NS_MORD = descriptor_cache_namespace("mordred_rac_science_v1")

    mod_out = []
    for smi in df_merged[mod_smiles_col]:
        cached = _smi_cache.get(NS_MORD, smi)
        if cached is None:
            cached = get_mordred_racs_smiles_with_stats(smi)
            _smi_cache.set(NS_MORD, smi, cached)
        mod_out.append(cached)

    X_modulator_rac = np.stack([t[0] for t in mod_out])
    mod_rac_any_bad = np.array([t[1] for t in mod_out], dtype=float).reshape(-1, 1)
    mod_rac_frac_bad = np.array([t[2] for t in mod_out], dtype=float).reshape(-1, 1)

    X_modulator_rac_aug = np.concatenate([X_modulator_rac, mod_rac_any_bad, mod_rac_frac_bad], axis=1)

    # Precursor-ligand RACs: weighted sum
    inventory_cols = [c for c in df_merged.columns if c.startswith("Total_")]

    mod_smiles_unique = (
        df_merged[mod_smiles_col].fillna("").astype(str).map(str.strip).unique()
    )
    mod_total_cols = set(f"Total_{s}" for s in mod_smiles_unique if s and s.lower() != "none")
    precursor_ligand_cols = [c for c in inventory_cols if c not in mod_total_cols]

    token_to_vec = {}
    token_to_any = {}
    token_to_frac = {}

    n = len(df_merged)
    X_precursor_lig_rac = np.zeros((n, num_descriptors), dtype=float)

    prec_rac_missing_any_wsum = np.zeros((n, 1), dtype=float)
    prec_rac_missing_frac_wsum = np.zeros((n, 1), dtype=float)
    prec_total_counts = np.zeros((n, 1), dtype=float)

    for col in precursor_ligand_cols:
        token = col.replace("Total_", "")
        smi = _normalize_inventory_token(token)
        if smi is None:
            continue

        counts = pd.to_numeric(df_merged[col], errors="coerce").to_numpy().reshape(-1, 1)
        if np.allclose(counts, 0.0):
            continue

        if smi not in token_to_vec:
            cached = _smi_cache.get(NS_MORD, smi)
            if cached is None:
                cached = get_mordred_racs_smiles_with_stats(smi)
                _smi_cache.set(NS_MORD, smi, cached)
            v, a, f = cached
            token_to_vec[smi] = v
            token_to_any[smi] = a
            token_to_frac[smi] = f

        vec = token_to_vec[smi]
        X_precursor_lig_rac += _multiply_present_descriptors(counts, vec.reshape(1, -1))

        prec_total_counts += counts
        prec_rac_missing_any_wsum += _multiply_present_descriptors(counts, token_to_any[smi])
        prec_rac_missing_frac_wsum += _multiply_present_descriptors(counts, token_to_frac[smi])

    prec_rac_missing_frac_wavg = prec_rac_missing_frac_wsum / np.clip(prec_total_counts, 1.0, None)

    X_precursor_lig_rac_aug = np.concatenate(
        [X_precursor_lig_rac, prec_rac_missing_any_wsum, prec_rac_missing_frac_wavg],
        axis=1
    )

    # Per-ligand RAC block (indexed by fp_cols)
    n_fp_lig = len(fp_cols)
    D = num_descriptors

    if n_fp_lig > 0:
        rac_cache = {}
        for col in fp_cols:
            token = col.replace('Total_', '')
            smi   = normalize_inventory_token(token)

            if smi is None:
                rac_cache[col] = (np.zeros(D, dtype=float), 1.0, 1.0)
                continue

            cached = _smi_cache.get(NS_MORD, smi)
            if cached is None:
                cached = get_mordred_racs_smiles_with_stats(smi)
                _smi_cache.set(NS_MORD, smi, cached)
            vec, any_bad, frac_bad = cached
            rac_cache[col] = (vec, float(any_bad), float(frac_bad))

        count_matrix_rac = np.column_stack([
            pd.to_numeric(df_merged[col], errors='coerce').to_numpy()
            for col in fp_cols
        ])

        rac_matrix  = np.vstack([rac_cache[col][0] for col in fp_cols])
        any_bad_arr = np.array([rac_cache[col][1] for col in fp_cols], dtype=float)
        frac_bad_arr= np.array([rac_cache[col][2] for col in fp_cols], dtype=float)

        presence = (((count_matrix_rac > 0) | np.isnan(count_matrix_rac))).astype(float)

        rac_expanded     = _multiply_present_descriptors(presence[:, :, np.newaxis], rac_matrix[np.newaxis, :, :])

        any_bad_expanded  = _multiply_present_descriptors(presence, any_bad_arr[np.newaxis, :])
        frac_bad_expanded = _multiply_present_descriptors(presence, frac_bad_arr[np.newaxis, :])
        count_expanded    = count_matrix_rac

        per_lig_rac_3d = np.concatenate(
            [rac_expanded,
             any_bad_expanded[:, :, np.newaxis],
             frac_bad_expanded[:, :, np.newaxis],
             count_expanded[:, :, np.newaxis]],
            axis=2
        )

        X_precursor_perlig_rac = per_lig_rac_3d.reshape(n, n_fp_lig * (D + 3))
    else:
        X_precursor_perlig_rac = np.zeros((n, 0), dtype=float)

    bad_rac = ~np.isfinite(X_precursor_perlig_rac)
    if bad_rac.any():
        X_precursor_perlig_rac[bad_rac] = np.nan

    return X_modulator_rac_aug, X_precursor_lig_rac_aug, X_precursor_perlig_rac


def build_precursor_full_block(df_merged):
    """
    Build the full precursor block (Blocks A+B+C from cell 16).
    Returns Xprecursor_full.
    """
    return build_precursor_auxiliary_features(df_merged)


def build_physicochem_features(df_merged, linker_col, mod_col):
    """
    Build physicochemical descriptors for linker and modulator.
    Returns (X_linker_phys10, X_modulator_phys10).
    """
    X_linker_phys10 = np.stack(df_merged[linker_col].apply(get_physicochem_10).values)
    X_modulator_phys10 = np.stack(df_merged[mod_col].apply(get_physicochem_10).values)
    return X_linker_phys10, X_modulator_phys10


def build_tep_features(df_merged, linker_col, mod_col, fp_cols):
    """
    Build TEP (Tolman Electronic Parameter) features for modulator, linker,
    and per-ligand precursor blocks.
    Returns (X_modulator_tep, X_linker_tep, X_precursor_perlig_tep).
    """
    from smiles_cache import get_smiles_cache
    _smi_cache = get_smiles_cache()
    NS_TEP = descriptor_cache_namespace("tep_science_v1")

    def _tep_cached(smi):
        val = _smi_cache.get(NS_TEP, smi)
        if val is None:
            val = get_tepid_value(smi)
            _smi_cache.set(NS_TEP, smi, val)
        return val

    X_modulator_tep = np.stack(df_merged[mod_col].apply(_tep_cached).values)
    X_linker_tep = np.stack(df_merged[linker_col].apply(_tep_cached).values)

    n = len(df_merged)
    n_fp_lig = len(fp_cols)

    if n_fp_lig > 0:
        tep_cache = {}
        for col in fp_cols:
            token = col.replace('Total_', '')
            smi   = normalize_inventory_token(token)

            if smi is None:
                tep_cache[col] = (0.0, 1.0)
                continue

            cached = _smi_cache.get(NS_TEP, smi)
            if cached is None:
                cached = get_tepid_value(smi)
                _smi_cache.set(NS_TEP, smi, cached)
            tep_cache[col] = (float(cached[0]), float(cached[1]))

        count_matrix_tep = np.column_stack([
            pd.to_numeric(df_merged[col], errors='coerce').to_numpy()
            for col in fp_cols
        ])

        tep_vals  = np.array([tep_cache[col][0] for col in fp_cols], dtype=float)
        miss_flags = np.array([tep_cache[col][1] for col in fp_cols], dtype=float)

        presence = (((count_matrix_tep > 0) | np.isnan(count_matrix_tep))).astype(float)

        tep_block    = _multiply_present_descriptors(presence, tep_vals[np.newaxis, :])
        miss_block   = _multiply_present_descriptors(presence, miss_flags[np.newaxis, :])
        count_block  = count_matrix_tep

        per_lig_tep_3d = np.stack(
            [tep_block, miss_block, count_block], axis=2
        )
        X_precursor_perlig_tep = per_lig_tep_3d.reshape(n, n_fp_lig * 3)
    else:
        X_precursor_perlig_tep = np.zeros((n, 0), dtype=float)

    bad_tep = ~np.isfinite(X_precursor_perlig_tep)
    if bad_tep.any():
        X_precursor_perlig_tep[bad_tep] = np.nan

    return X_modulator_tep, X_linker_tep, X_precursor_perlig_tep


def build_steric_features(df_merged, fp_cols):
    """
    Build steric features (cone angle, buried volume) for modulator, linker,
    and per-ligand precursor blocks.
    Returns (df_merged_with_sterics, X_precursor_perlig_steric).
    """
    from sklearn.impute import SimpleImputer

    map_sterics_processed(df_merged, "smiles_modulator", "modulator", "modulator_sterics_smiles")
    map_sterics_processed(df_merged, "smiles_linker_1", "linker1", "linker1_sterics_smiles", extra_remove={"Sn", "Si"})
    map_sterics_processed(df_merged, "smiles_precursor", "precursor", "precursor_sterics_smiles")

    steric_cols = [
        "modulator_cone_angle", "modulator_buried_vol",
        "linker1_cone_angle", "linker1_buried_vol",
    ]

    # Missing steric values are imputed only inside the fitted training fold.

    # Per-ligand sterics block
    n = len(df_merged)
    n_fp_lig = len(fp_cols)

    if n_fp_lig > 0:
        from smiles_cache import get_smiles_cache
        _smi_cache = get_smiles_cache()
        NS_STERIC = descriptor_cache_namespace("steric_science_v1")

        steric_cache = {}

        for col in fp_cols:
            token = col.replace('Total_', '')
            smi   = normalize_inventory_token(token)

            if smi is None:
                steric_cache[col] = (0.0, 0.0, 0.0)
                continue

            disk_val = _smi_cache.get(NS_STERIC, smi)
            if disk_val is not None:
                steric_cache[col] = disk_val
                continue

            processed_smi = process_for_sterics(smi, extra_remove=None)

            if processed_smi is None or ('P' not in processed_smi and 'p' not in processed_smi):
                result = (0.0, 0.0, 0.0)
            else:
                cone, buried = get_phosphine_sterics(processed_smi)
                if np.isnan(cone) or np.isnan(buried):
                    result = (np.nan, np.nan, 1.0)
                else:
                    result = (float(cone), float(buried), 0.0)

            _smi_cache.set(NS_STERIC, smi, result)
            steric_cache[col] = result

        count_matrix_steric = np.column_stack([
            pd.to_numeric(df_merged[col], errors='coerce').to_numpy()
            for col in fp_cols
        ])

        cone_arr    = np.array([steric_cache[col][0] for col in fp_cols], dtype=float)
        buried_arr  = np.array([steric_cache[col][1] for col in fp_cols], dtype=float)
        missing_arr = np.array([steric_cache[col][2] for col in fp_cols], dtype=float)

        presence = (((count_matrix_steric > 0) | np.isnan(count_matrix_steric))).astype(float)

        cone_block    = _multiply_present_descriptors(presence, cone_arr[np.newaxis, :])
        buried_block  = _multiply_present_descriptors(presence, buried_arr[np.newaxis, :])
        missing_block = _multiply_present_descriptors(presence, missing_arr[np.newaxis, :])
        count_block   = count_matrix_steric

        per_lig_steric_3d = np.stack(
            [cone_block, buried_block, missing_block, count_block],
            axis=2
        )

        X_precursor_perlig_steric = per_lig_steric_3d.reshape(n, n_fp_lig * 4)
    else:
        X_precursor_perlig_steric = np.zeros((n, 0), dtype=float)

    bad_steric = ~np.isfinite(X_precursor_perlig_steric)
    if bad_steric.any():
        X_precursor_perlig_steric[bad_steric] = np.nan

    return df_merged, X_precursor_perlig_steric



def _cached_descriptor_plan(cache, namespace, values):
    """Plan one computation per exact input, in first-occurrence order.

    Strings retain their exact contents. A blank string is distinct from an
    unknown scalar; neither is replaced with a molecular identity. Missing
    scalars need stable typed keys because NaN is not equal to itself and
    pandas.NA cannot participate in ordinary equality tests. Descriptor
    functions still receive the original first-occurring value.
    """
    unique = {}
    rows = [None] * len(values)
    for position, value in enumerate(values):
        if isinstance(value, str):
            key = value
        else:
            missing = pd.isna(value)
            if not np.isscalar(missing):
                raise TypeError('Molecular descriptor inputs must be scalar values.')
            kind = 'missing_scalar' if bool(missing) else 'scalar'
            key = (kind, type(value).__module__, type(value).__qualname__)
            if not bool(missing):
                key += (value,)
        if key not in unique:
            unique[key] = [value, cache.get(namespace, key), []]
        unique[key][2].append(position)

    new_values, new_keys, new_positions = [], [], []
    for key, (value, cached, positions) in unique.items():
        if cached is None:
            new_values.append(value)
            new_keys.append(key)
            new_positions.append(positions)
        else:
            for position in positions:
                rows[position] = cached
    return rows, new_values, new_keys, new_positions


def _fill_cached_descriptor_rows(cache, namespace, rows, keys, positions, matrix):
    """Publish complete unique rows and scatter them without reordering."""
    if len(matrix) != len(keys):
        raise ValueError('Descriptor output rows do not match unique inputs.')
    for key, indices, row in zip(keys, positions, matrix):
        cache.set(namespace, key, row)
        for position in indices:
            rows[position] = row

def build_chemberta_block(df_merged, linker_col, mod_col):
    """
    Build ChemBERTa-2 + extended RDKit feature block for linker and modulator.
    Returns (X_chemberta_block, chemberta_feature_names_all).

    Per-SMILES results are cached in checkpoints/smiles_cache.pkl so that
    transformer inference is only run for SMILES not seen in previous runs.
    """
    from smiles_cache import get_smiles_cache
    cache = get_smiles_cache()
    NS = descriptor_cache_namespace("chemberta_science_v1")

    _ROLES = [("linker", linker_col), ("mod", mod_col)]
    chemberta_feature_names_all = []
    blocks = []

    for role, col in _ROLES:
        smi_list = df_merged[col].tolist()
        n = len(smi_list)

        cached_rows, new_smiles, new_keys, new_positions = _cached_descriptor_plan(
            cache, NS, smi_list)

        if new_smiles:
            print(f"  [smiles_cache] chemberta/{role}: "
                  f"{len(new_smiles)} new unique inputs for "
                  f"{sum(map(len, new_positions))}/{n} rows")
            bert_n  = chemberta_batch(new_smiles)
            extrd_n = np.stack([get_ext_rdkit(s) for s in new_smiles])
            shape_n = np.stack([get_3d_shape(s) for s in new_smiles])
            vsa_n   = np.stack([get_vsa_descriptors(s) for s in new_smiles])
            comp_n  = np.stack([get_composition(s) for s in new_smiles])
            maccs_n = np.stack([get_maccs(s) for s in new_smiles])
            frags_n = np.stack([get_key_fragments(s) for s in new_smiles])

            block_n = np.hstack([bert_n, extrd_n, shape_n, vsa_n,
                                  comp_n, maccs_n, frags_n])
            block_n = np.where(np.isfinite(block_n), block_n, np.nan)

            _fill_cached_descriptor_rows(
                cache, NS, cached_rows, new_keys, new_positions, block_n)
        else:
            print(f"  [smiles_cache] chemberta/{role}: all {n} from cache")

        block = np.stack(cached_rows)
        blocks.append(block)

        role_names = (
            [f"{role}_bert_{i}" for i in range(BERT_DIM)]
            + [f"{role}_{n_}"   for n_ in _EXT_RDKIT_BASE_NAMES]
            + [f"{role}_{n_}"   for n_ in SHAPE_3D_NAMES]
            + [f"{role}_{n_}"   for n_ in VSA_NAMES]
            + [f"{role}_{n_}"   for n_ in COMPOSITION_NAMES]
            + [f"{role}_{n_}"   for n_ in MACCS_NAMES]
            + [f"{role}_{n_}"   for n_ in FRAGMENT_NAMES]
        )
        chemberta_feature_names_all.extend(role_names)

    X_chemberta_block = np.hstack(blocks)
    return X_chemberta_block, chemberta_feature_names_all


def build_g14_features(df_merged, linker_col, mod_col):
    """
    Build G14 hub topology and SMARTS features for linker and modulator.
    Returns (X_g14_block, g14_feature_names).
    """
    from smiles_cache import get_smiles_cache
    _smi_cache = get_smiles_cache()
    NS_HUB    = "g14_hub_v1"
    NS_SMARTS = descriptor_cache_namespace("g14_smarts_v1")

    def _hub_cached(smi):
        val = _smi_cache.get(NS_HUB, smi)
        if val is None:
            val = get_g14_hub_topology(smi)
            _smi_cache.set(NS_HUB, smi, val)
        return val

    def _smarts_cached(smi):
        val = _smi_cache.get(NS_SMARTS, smi)
        if val is None:
            val = get_g14_smarts_features(smi)
            _smi_cache.set(NS_SMARTS, smi, val)
        return val

    X_linker_g14hub = np.stack(df_merged[linker_col].apply(_hub_cached).values)
    X_mod_g14hub    = np.stack(df_merged[mod_col].apply(_hub_cached).values)
    X_linker_g14s   = np.stack(df_merged[linker_col].apply(_smarts_cached).values)
    X_mod_g14s      = np.stack(df_merged[mod_col].apply(_smarts_cached).values)

    X_g14_block = np.concatenate(
        [X_linker_g14hub, X_mod_g14hub, X_linker_g14s, X_mod_g14s], axis=1
    )

    g14_feature_names = (
        [f'linker_{n}' for n in G14_HUB_NAMES] +
        [f'mod_{n}'    for n in G14_HUB_NAMES] +
        [f'linker_{n}' for n in ALL_G14_SMARTS_NAMES] +
        [f'mod_{n}'    for n in ALL_G14_SMARTS_NAMES]
    )

    bad = ~np.isfinite(X_g14_block)
    if bad.any():
        X_g14_block[bad] = 0.0

    return X_g14_block, g14_feature_names


def build_ttp_features(df_merged, linker_col):
    """
    Build Tetratopic Phosphine (TTP) topology features for linker.
    Returns (Xlinker_ttp, ttp_feature_names).
    """
    _linker_col = next(
        (c for c in ['smiles_linker_1_feat', 'smiles_linker_1_canon', 'smiles_linker_1']
         if c in df_merged.columns), None
    )
    if _linker_col is None:
        _linker_col = linker_col

    from smiles_cache import get_smiles_cache
    _smi_cache = get_smiles_cache()
    NS_TTP = descriptor_cache_namespace("ttp_v1")

    def _ttp_cached(smi):
        val = _smi_cache.get(NS_TTP, smi)
        if val is None:
            val = get_ttp_features(smi)
            _smi_cache.set(NS_TTP, smi, val)
        return val

    Xlinker_ttp = np.stack(df_merged[_linker_col].apply(_ttp_cached).values)

    bad = ~np.isfinite(Xlinker_ttp)
    if bad.any():
        Xlinker_ttp[bad] = 0.0

    return Xlinker_ttp, TTP_FEATURE_NAMES


def build_linker_extra_features(df_merged, linker_col):
    """
    Build extra linker features: EState FP, graph topological descriptors,
    topological torsion FP, and atom-pair FP.
    Returns (X_linker_extra, linker_extra_names).
    """
    _linker_col = next(
        (c for c in ['smiles_linker_1_feat', 'smiles_linker_1_canon', 'smiles_linker_1']
         if c in df_merged.columns), None
    )
    if _linker_col is None:
        _linker_col = linker_col

    Xlinker_topo = np.stack(df_merged[_linker_col].apply(get_graph_topo_descriptors).values)
    Xlinker_tor = np.stack(df_merged[_linker_col].apply(get_torsion_fp).values)
    Xlinker_ap = np.stack(df_merged[_linker_col].apply(get_atom_pair_fp).values)
    Xlinker_estate = np.stack(df_merged[_linker_col].apply(get_estate_fp).values)

    X_linker_extra = np.concatenate([Xlinker_estate, Xlinker_topo, Xlinker_tor, Xlinker_ap], axis=1)

    bad = ~np.isfinite(X_linker_extra)
    if bad.any():
        X_linker_extra[bad] = 0.0

    return X_linker_extra


def build_halide_block(df_merged, df_inventory):
    """
    Build halide feature block from inventory.
    Returns Xhalide_full.
    """
    I_cols  = ['Total_I', 'Total_[I]',  'Total_[I-]']
    Br_cols = ['Total_Br', 'Total_[Br-]']
    Cl_cols = ['Total_Cl', 'Total_[Cl-]']

    I_cols  = [c for c in I_cols  if c in df_inventory.columns]
    Br_cols = [c for c in Br_cols if c in df_inventory.columns]
    Cl_cols = [c for c in Cl_cols if c in df_inventory.columns]

    df_inventory.loc[:, 'halide_I_count']  = df_inventory[I_cols].sum(axis=1, skipna=False)  if I_cols  else 0.0
    df_inventory.loc[:, 'halide_Br_count'] = df_inventory[Br_cols].sum(axis=1, skipna=False) if Br_cols else 0.0
    df_inventory.loc[:, 'halide_Cl_count'] = df_inventory[Cl_cols].sum(axis=1, skipna=False) if Cl_cols else 0.0
    df_inventory.loc[:, 'halide_count']   = (df_inventory['halide_I_count'] +
                                              df_inventory['halide_Br_count'] +
                                              df_inventory['halide_Cl_count'])
    df_inventory.loc[:, 'halide_present'] = (df_inventory['halide_count'] > 0).astype(float).mask(df_inventory['halide_count'].isna())

    def _halide_type(row):
        if pd.isna(row['halide_count']): return np.nan
        if row['halide_I_count']  > 0: return 1.0
        if row['halide_Br_count'] > 0: return 2.0
        if row['halide_Cl_count'] > 0: return 3.0
        return 0.0

    df_inventory.loc[:, 'halide_type'] = df_inventory.apply(_halide_type, axis=1)

    Xhalide_full = (
        pd.DataFrame({'experiment_id': df_merged['experiment_id'].values})
        .merge(df_inventory[['experiment_id'] + HALIDE_FEAT_COLS],
               on='experiment_id', how='left')
        [HALIDE_FEAT_COLS]
        .values.astype(float)
    )

    return Xhalide_full


def build_drfp_block(df_merged):
    """
    Build DRFP (Differential Reaction Fingerprint) block.
    Returns (X_drfp, drfp_feature_names).

    Results are cached per reaction-SMILES string so DrfpEncoder.encode is
    only called for reaction combinations not seen in previous runs.
    """
    from smiles_cache import get_smiles_cache
    cache = get_smiles_cache()
    NS = descriptor_cache_namespace("drfp_science_v1")

    def make_rxn_smiles(row):
        parts = []
        for col in ['smiles_precursor', 'smiles_linker_1', 'smiles_linker_2', 'smiles_modulator']:
            s_can = row.get(f'{col}_canon')
            s_raw = row.get(col)
            val = s_can if pd.notna(s_can) and str(s_can).strip() else s_raw
            if pd.notna(val) and str(val).strip():
                parts.append(str(val).strip())
        return '.'.join(parts) + '>>' if parts else '>>'

    effective = effective_modulator_view(df_merged)
    rxn_smiles_list = effective.apply(make_rxn_smiles, axis=1).tolist()
    n = len(rxn_smiles_list)

    cached_rows, new_rxns, new_keys, new_positions = _cached_descriptor_plan(
        cache, NS, rxn_smiles_list)

    if new_rxns:
        print(f"  [smiles_cache] drfp: {len(new_rxns)} new unique inputs for "
              f"{sum(map(len, new_positions))}/{n} rows")
        new_fps = np.array([encode_graph_reaction(rxn) for rxn in new_rxns], dtype=np.float32)
        _fill_cached_descriptor_rows(
            cache, NS, cached_rows, new_keys, new_positions, new_fps)
    else:
        print(f"  [smiles_cache] drfp: all {n} from cache")

    X_drfp = np.stack(cached_rows).astype(np.float32)

    assert X_drfp.shape == (n, 2048), f"Unexpected DRFP shape: {X_drfp.shape}"
    assert np.isfinite(X_drfp).all(), "Non-finite values in X_drfp"

    drfp_feature_names = [f'drfp_{i}' for i in range(2048)]
    return X_drfp, drfp_feature_names


def _soap_with_cache(role: str, smiles_series: "pd.Series") -> tuple:
    """Run run_soap_block, skipping SMILES already in the persistent cache.

    Returns (X_soap, feature_names) with the same shape as the full series.
    """
    from smiles_cache import get_smiles_cache
    cache = get_smiles_cache()
    NS = descriptor_cache_namespace(f"soap_{role}_science_v1")
    NS_NAMES = descriptor_cache_namespace(f"soap_{role}_names_science_v1")

    smi_list = smiles_series.tolist()
    n = len(smi_list)

    cached_rows, new_smiles, new_keys, new_positions = _cached_descriptor_plan(
        cache, NS, smi_list)

    feature_names = cache.get(NS_NAMES, "__names__") or []

    if new_smiles:
        new_series = pd.Series(new_smiles, dtype=object)
        print(f"  [smiles_cache] soap/{role}: "
              f"{len(new_smiles)} new unique inputs for "
              f"{sum(map(len, new_positions))}/{n} rows")
        new_matrix, feature_names = run_soap_block(role, new_series)
        cache.set(NS_NAMES, "__names__", feature_names)
        _fill_cached_descriptor_rows(
            cache, NS, cached_rows, new_keys, new_positions, new_matrix)
    else:
        print(f"  [smiles_cache] soap/{role}: all {n} from cache")

    return np.stack(cached_rows), feature_names


def build_soap_block(df_merged, linker_col):
    """
    Build SOAP (Smooth Overlap of Atomic Positions) 3D descriptor block
    for precursor sterics and linker.
    Returns (X_soap_precursor, X_soap_linker, soap_all_names).

    Per-SMILES SOAP vectors are cached in checkpoints/smiles_cache.pkl.
    """
    slatm_src_col = 'precursor_sterics_smiles'
    X_soap_precursor, soap_precursor_names = _soap_with_cache(
        'precursor', df_merged[slatm_src_col]
    )
    X_soap_linker, soap_linker_names = _soap_with_cache(
        'linker', df_merged[linker_col]
    )
    soap_all_names = soap_precursor_names + soap_linker_names
    return X_soap_precursor, X_soap_linker, soap_all_names


class _FeatureShape:
    """Catalogue-only dimensions; never retains a descriptor matrix."""

    def __init__(self, shape):
        self.shape = tuple(shape)

    def __array__(self, dtype=None, copy=None):
        raise TypeError('Catalogue shapes do not contain descriptor values.')


class _LigandFingerprintColumns:
    """The existing per-ligand FP/count block, generated a few columns at a time."""

    def __init__(self, fingerprints, counts, n_rows):
        self.fingerprints = fingerprints
        self.counts = counts
        self.shape = (n_rows, len(fingerprints) * 2049)

    def __array__(self, dtype=None, copy=None):
        raise TypeError('Per-ligand fingerprints require bounded column slices.')

    def __getitem__(self, key):
        rows, columns = key
        indices = np.arange(*columns.indices(self.shape[1]))
        ligand, component = np.divmod(indices, 2049)
        counts = self.counts[rows][:, ligand]
        present = ((counts > 0) | np.isnan(counts)).astype(float)
        values = present * self.fingerprints[ligand, np.minimum(component, 2047)][None, :]
        count_columns = component == 2048
        values[:, count_columns] = counts[:, count_columns]
        return values


class _RawFeatureDiskWriter:
    """Append feature columns to one anonymous file without full-width copies.

    The returned float64 memmap has Fortran storage. Logical rows and feature
    order match eager assembly. Serving must preserve its existing C-order
    scored-row matrix when filtering this intermediate representation.
    """

    def __init__(self, n_rows, *, scratch_dir=None, block_bytes=8 * 1024 * 1024):
        import os
        from pathlib import Path
        import tempfile

        if type(n_rows) is not int or n_rows < 1:
            raise ValueError('Bounded feature assembly requires at least one row.')
        if type(block_bytes) is not int or block_bytes < 8:
            raise ValueError('Feature write budget must be an integer of at least eight bytes.')
        self.n_rows = n_rows
        self.width = 0
        self.block_bytes = block_bytes
        self.scratch_dir = os.fspath(scratch_dir or os.environ.get('COMPASS_SCRATCH_DIR') or tempfile.gettempdir())
        os.makedirs(self.scratch_dir, exist_ok=True)
        # A RAM-backed temporary directory defeats the storage bound. The
        # deployment preflight checks this too; direct CLI calls need the same
        # property when opting into disk-backed feature assembly.
        mountinfo = Path('/proc/self/mountinfo')
        if mountinfo.is_file():
            target = str(Path(self.scratch_dir).resolve())
            longest, filesystem = -1, None
            for line in mountinfo.read_text().splitlines():
                before, after = line.split(' - ', 1)
                mount = before.split()[4].replace('\\040', ' ').replace('\\011', '\t').replace('\\134', '\\')
                if (target == mount or target.startswith(mount.rstrip('/') + '/')) and len(mount) > longest:
                    longest, filesystem = len(mount), after.split()[0]
            if filesystem in {'tmpfs', 'ramfs', 'devtmpfs'}:
                raise OSError('Bounded feature assembly requires disk-backed COMPASS_SCRATCH_DIR.')
        self._file = tempfile.TemporaryFile(prefix='compass-raw-features-', dir=self.scratch_dir)

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self._file.close()

    def _release_written_pages(self):
        import errno
        import os

        self._file.flush()
        (getattr(os, 'fdatasync', None) or os.fsync)(self._file.fileno())
        if hasattr(os, 'posix_fadvise') and hasattr(os, 'POSIX_FADV_DONTNEED'):
            try:
                os.posix_fadvise(self._file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError as error:
                if error.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                    raise

    def append(self, values, *, normalize_nonfinite=True):
        import errno
        import os
        import shutil

        shape = tuple(values.shape)
        if len(shape) != 2 or shape[0] != self.n_rows or shape[1] < 0:
            raise ValueError('Descriptor block rows do not match bounded assembly.')
        width = int(shape[1])
        if not width:
            return _FeatureShape(shape)
        additional = self.n_rows * width * 8
        reserve = 64 * 1024 * 1024
        if shutil.disk_usage(self.scratch_dir).free < additional + reserve:
            raise OSError('Insufficient disk space for bounded raw feature assembly.')
        offset = self.n_rows * self.width * 8
        self._file.truncate(offset + additional)
        if hasattr(os, 'posix_fallocate'):
            try:
                os.posix_fallocate(self._file.fileno(), offset, additional)
            except OSError as error:
                if error.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                    raise
        self._file.seek(offset)
        columns_per_chunk = max(1, self.block_bytes // (self.n_rows * 8))
        rows_per_chunk = max(1, self.block_bytes // 8)
        for first in range(0, width, columns_per_chunk):
            last = min(first + columns_per_chunk, width)
            # Multiple-column chunks contain all rows. If even one column
            # exceeds the budget, stream that column in contiguous row chunks.
            for start in range(0, self.n_rows, rows_per_chunk):
                stop = min(start + rows_per_chunk, self.n_rows)
                block = np.array(values[start:stop, first:last].T, dtype=float, order='C', copy=True)
                if normalize_nonfinite:
                    block[~np.isfinite(block)] = np.nan
                self._file.write(memoryview(block).cast('B'))
        self.width += width
        self._release_written_pages()
        return _FeatureShape(shape)

    def finish(self):
        if not self.width:
            return np.empty((self.n_rows, 0), dtype=float, order='F')
        self._release_written_pages()
        return np.memmap(self._file, mode='r+', dtype=float,
                         shape=(self.n_rows, self.width), order='F')


def assemble_raw_features_bounded(df_merged, df_inventory, *, schema=None,
                                  scratch_dir=None, block_bytes=8 * 1024 * 1024):
    """Return only ``(raw_memmap, merged_records, schema)`` for fresh serving.

    Descriptor builders, values, row order, feature order and schema follow
    :func:`assemble_features`. Blocks spill to one disk file and are released
    after use. The historical eager API and its retained legacy tuple remain
    unchanged. No descriptor, row or feature is dropped to save memory.
    """
    validate_experiment_ids(df_merged)
    validate_experiment_ids(df_inventory)
    df_merged = effective_modulator_view(df_merged)
    df_inventory = df_inventory.copy()
    if schema is not None and schema.get('schema_version') != SCIENTIFIC_SCHEMA_VERSION:
        raise ValueError('Unsupported raw feature schema version.')
    all_inventory_columns = sorted(c for c in df_merged if c.startswith('Total_'))
    aggregate_inventory_metadata = {}
    validated_absent_fragments = _fragment_registry_tokens(() if schema is None else
        schema.get('inventory_aggregate_metadata', {}).get('validated_unsupported_fragments', ()))
    if schema is not None:
        frozen_fragments = {normalize_inventory_token(column[len('Total_'):])
                            for column in schema['inventory_columns']}
        if not validated_absent_fragments.issubset(frozen_fragments):
            raise ValueError('Absent-fragment registry contains a token outside the frozen inventory.')
    aggregate_inventory = build_inventory_aggregate(
        df_merged, all_inventory_columns, metadata=aggregate_inventory_metadata,
        validated_absent_fragments=validated_absent_fragments)
    inventory_columns = sorted(all_inventory_columns) if schema is None else list(schema['inventory_columns'])
    for column in inventory_columns:
        if column not in df_merged:
            df_merged[column] = 0.0
    n = len(df_merged)
    with _RawFeatureDiskWriter(n, scratch_dir=scratch_dir, block_bytes=block_bytes) as writer:
        X_linker, X_modulator, mod_eq, linker_col, mod_col = build_fingerprint_features(df_merged)
        X_linker = writer.append(X_linker)
        X_modulator = writer.append(X_modulator)
        mod_eq = writer.append(mod_eq)

        fp_cols, num_cols, fp_cache = [], [], {}
        for col in inventory_columns:
            smi_token = normalize_inventory_token(col.replace('Total_', ''))
            if smi_token is None:
                num_cols.append(col)
                continue
            fp_vec, ok = morgan_fp_numpy(smi_token, n_bits=2048)
            if not ok:
                num_cols.append(col)
                continue
            fp_cache[col] = fp_vec
            fp_cols.append(col)
        if fp_cols:
            fp_matrix = np.vstack([fp_cache[col] for col in fp_cols])
            count_matrix = np.column_stack([
                pd.to_numeric(df_merged[col], errors='coerce').to_numpy() for col in fp_cols])
            X_precursor_perlig = writer.append(_LigandFingerprintColumns(fp_matrix, count_matrix, n))
            del fp_matrix, count_matrix
        else:
            X_precursor_perlig = writer.append(np.empty((n, 0), dtype=float))
        del fp_cache
        Xinventorynumeric = (np.column_stack([
            pd.to_numeric(df_merged[col], errors='coerce').to_numpy() for col in num_cols])
            if num_cols else np.empty((n, 0), dtype=float))
        Xinventorynumeric = writer.append(Xinventorynumeric)

        from config import PROCESS_COLS
        process_cols_present = list(PROCESS_COLS) if schema is None else list(schema['process_columns'])
        for column in process_cols_present:
            if column not in df_merged:
                df_merged[column] = np.nan
        X_process = writer.append(df_merged[process_cols_present].apply(pd.to_numeric, errors='coerce').to_numpy())

        X_modulator_rac_aug, X_precursor_lig_rac_aug, X_precursor_perlig_rac = \
            build_mordred_rac_features(df_merged, fp_cols, num_descriptors, calc)
        X_modulator_rac_aug = writer.append(X_modulator_rac_aug)
        del X_precursor_lig_rac_aug

        # The augmented return is unused in eager assembly, but this call also
        # populates oxidation, electron and CBC columns for later builders.
        build_metal_features(df_merged)
        from featurization import get_metal_descriptors, lookup_metal_descriptors
        metal_descriptor_cache = {sym: get_metal_descriptors(sym) for sym in TARGET_METALS}
        zero_descriptor = get_metal_descriptors('XYZ')
        metal_descriptor_names = list(next(iter(metal_descriptor_cache.values())).keys())
        metal_ohe_df = pd.get_dummies(df_merged['metal_atom'].fillna('Unknown'), prefix='metal_is')
        for sym in TARGET_METALS:
            if f'metal_is_{sym}' not in metal_ohe_df:
                metal_ohe_df[f'metal_is_{sym}'] = 0
        ohe_cols = sorted([f'metal_is_{sym}' for sym in TARGET_METALS] + ['metal_is_Unknown'])
        X_metal_ohe = metal_ohe_df.reindex(columns=ohe_cols, fill_value=0)[ohe_cols].values.astype(float)
        metal_descriptor_rows = df_merged['metal_atom'].apply(
            lambda value: lookup_metal_descriptors(value, metal_descriptor_cache, zero_descriptor))
        X_metal = np.array([[row[name] for name in metal_descriptor_names]
                           for row in metal_descriptor_rows], dtype=float)
        X_metal[~np.isfinite(X_metal)] = np.nan
        X_metal_block = writer.append(np.hstack([X_metal, X_metal_ohe]))
        del X_metal, X_metal_ohe

        Xprecursor_full = writer.append(build_precursor_full_block(df_merged))
        X_precursor_perlig_rac = writer.append(X_precursor_perlig_rac)
        X_linker_phys10, X_modulator_phys10 = build_physicochem_features(df_merged, linker_col, mod_col)
        X_linker_phys10 = writer.append(X_linker_phys10)
        X_modulator_phys10 = writer.append(X_modulator_phys10)
        X_modulator_tep, X_linker_tep, X_precursor_perlig_tep = build_tep_features(df_merged, linker_col, mod_col, fp_cols)
        X_modulator_tep = writer.append(X_modulator_tep)
        X_linker_tep = writer.append(X_linker_tep)
        X_precursor_perlig_tep = writer.append(X_precursor_perlig_tep)
        df_merged, X_precursor_perlig_steric = build_steric_features(df_merged, fp_cols)
        X_precursor_perlig_steric = writer.append(X_precursor_perlig_steric)
        X_chemberta_block, chemberta_names = build_chemberta_block(df_merged, linker_col, mod_col)
        X_chemberta_block = writer.append(X_chemberta_block)
        X_g14_block, g14_names = build_g14_features(df_merged, linker_col, mod_col)
        X_g14_block = writer.append(X_g14_block)
        Xlinker_ttp, _ = build_ttp_features(df_merged, linker_col)
        Xlinker_ttp = writer.append(Xlinker_ttp)
        X_linker_extra = writer.append(build_linker_extra_features(df_merged, linker_col))
        Xhalide_full = writer.append(build_halide_block(df_merged, df_inventory))
        X_drfp, _ = build_drfp_block(df_merged)
        X_drfp = writer.append(X_drfp)
        X_soap_precursor, X_soap_linker, soap_names = build_soap_block(df_merged, linker_col)
        X_soap_precursor = writer.append(X_soap_precursor)
        X_soap_linker = writer.append(X_soap_linker)

        catalog_args = dict(
            X_linker=X_linker, X_modulator=X_modulator, mod_eq=mod_eq,
            X_precursor_perlig=X_precursor_perlig, Xinventorynumeric=Xinventorynumeric,
            X_process=X_process, fp_cols=fp_cols, num_descriptors=num_descriptors,
            ohe_cols=ohe_cols, process_cols_present=process_cols_present, n_clusters=0,
            X_modulator_rac_aug=X_modulator_rac_aug, X_metal_block=X_metal_block,
            Xprecursor_full=Xprecursor_full, X_precursor_perlig_rac=X_precursor_perlig_rac,
            X_linker_phys10=X_linker_phys10, X_modulator_phys10=X_modulator_phys10,
            X_modulator_tep=X_modulator_tep, X_linker_tep=X_linker_tep,
            X_precursor_perlig_tep=X_precursor_perlig_tep,
            X_precursor_perlig_steric=X_precursor_perlig_steric,
            X_chemberta_block=X_chemberta_block, chemberta_names=chemberta_names,
            X_g14_block=X_g14_block, g14_names=g14_names, Xlinker_ttp=Xlinker_ttp,
            X_linker_extra=X_linker_extra, Xhalide_full=Xhalide_full, X_drfp=X_drfp,
            X_soap_precursor=X_soap_precursor, X_soap_linker=X_soap_linker,
            soap_names=soap_names, vt_mask=np.ones(writer.width, dtype=bool),
            kmeans_prepended_to_vt=False, append_process=False)
        names, groups = build_feature_catalog(X_final=_FeatureShape((n, writer.width)), **catalog_args)
        discrete, _ = build_discrete_mask(**catalog_args)
        metal_center_binary = {f'prec_metal_center_{i}' for i in (18, 19, 20, 25, 26, 27, 28, 29, 30, 31)}
        for index, name in enumerate(names):
            if name in metal_center_binary or name.endswith(('_missing', '_miss', '_any_bad', '_anybad', '_available', '_conformer_failed')) or '_is_' in name or name.startswith('metal_is_'):
                discrete[index] = True
        aggregate_names = [f'inventory_aggregate_fp_{i}' for i in range(2048)] + [f'inventory_aggregate_{name}' for name in _PHYSCHEM_NAMES] + ['inventory_aggregate_count']
        # Eager assembly appends the aggregate after its nonfinite cleanup.
        writer.append(aggregate_inventory, normalize_nonfinite=False)
        del aggregate_inventory
        names += aggregate_names
        groups += ['Inventory Aggregate'] * len(aggregate_names)
        discrete = np.r_[discrete, np.zeros(len(aggregate_names), dtype=bool)]
        metadata = {'schema_version': SCIENTIFIC_SCHEMA_VERSION,
            'feature_names': names, 'feature_groups': groups, 'discrete_mask': discrete,
            'process_columns': process_cols_present, 'inventory_columns': inventory_columns,
            'fp_columns': fp_cols, 'ratio_basis': 'precursor_molecule_per_linker',
            'inventory_basis': 'per_precursor_molecule',
            'historical_ratio_basis': 'unverified_for_multinuclear_precursors',
            'historical_modulator_equivalent_basis': 'unverified_outside_documented_Au_campaign',
            'basis_dependent_features': ['modulator_inventory_counts', 'per_ligand_count_columns', 'weighted_inventory_aggregate', 'weighted_ligand_rac', 'halide_counts'],
            'historical_unknown_inventory_count_rows': int(df_merged[all_inventory_columns].isna().any(axis=1).sum()),
            'multinuclear_precursor_rows': sum(precursor_graph(value)['metal_count'] > 1 for value in df_merged['smiles_precursor']),
            'inventory_policy': 'frozen_vocabulary_plus_all_ligand_aggregate',
            'inventory_descriptor_absence_policy': 'confirmed_zero_count_or_presence_contributes_zero',
            'free_modulator_presence_policy': MODULATOR_PRESENCE_POLICY,
            'free_modulator_presence_counts': df_merged['free_modulator_presence'].value_counts().to_dict(),
            'recorded_modulator_identity_preserved': True,
            'inventory_aggregate_metadata': aggregate_inventory_metadata,
            'molecular_quality': molecular_quality_records(df_merged)}
        if len(names) != writer.width or len(discrete) != len(names) or len(set(names)) != len(names):
            raise ValueError('Raw descriptor metadata are not an exact unique schema.')
        if schema is not None:
            if names != list(schema['feature_names']) or not np.array_equal(discrete, schema['discrete_mask']):
                raise ValueError('Target descriptor schema differs from fitted training schema.')
        return writer.finish(), df_merged, metadata


def assemble_features(df_merged, df_inventory, *, return_metadata=False, schema=None):
    """
    Master assembly function: calls all build_* functions in order,
    assembles and returns the full feature matrix X_final.

    Returns a tuple:
        (X_final, df_merged, fp_cols, num_descriptors, calc,
         linker_col, mod_col, process_cols_present, X_process,
         X_linker, X_modulator, mod_eq, X_precursor_perlig, Xinventorynumeric)
    """
    validate_experiment_ids(df_merged)
    validate_experiment_ids(df_inventory)
    df_merged = effective_modulator_view(df_merged)
    df_inventory = df_inventory.copy()
    if schema is not None and schema.get('schema_version') != SCIENTIFIC_SCHEMA_VERSION:
        raise ValueError('Unsupported raw feature schema version.')
    all_inventory_columns = sorted(c for c in df_merged if c.startswith('Total_'))
    aggregate_inventory_metadata = {}
    validated_absent_fragments = _fragment_registry_tokens(() if schema is None else
        schema.get('inventory_aggregate_metadata', {}).get('validated_unsupported_fragments', ()))
    if schema is not None:
        frozen_fragments = {normalize_inventory_token(column[len('Total_'):])
                            for column in schema['inventory_columns']}
        if not validated_absent_fragments.issubset(frozen_fragments):
            raise ValueError('Absent-fragment registry contains a token outside the frozen inventory.')
    aggregate_inventory = build_inventory_aggregate(
        df_merged, all_inventory_columns, metadata=aggregate_inventory_metadata,
        validated_absent_fragments=validated_absent_fragments)
    inventory_columns = sorted(all_inventory_columns) if schema is None else list(schema['inventory_columns'])
    for column in inventory_columns:
        if column not in df_merged:
            df_merged[column] = 0.0  # Known ligand structurally absent in this recipe.
    # ── 1. Fingerprint features + col selection ────────────────────────────
    X_linker, X_modulator, mod_eq, linker_col, mod_col = build_fingerprint_features(df_merged)

    # ── 2. Per-ligand fingerprint block setup ─────────────────────────────
    inventory_cols = inventory_columns

    precursor_ligand_cols = inventory_cols

    FP_NBITS  = 2048
    fp_cols   = []
    num_cols  = []
    fp_cache  = {}

    for col in precursor_ligand_cols:
        token     = col.replace('Total_', '')
        smi_token = normalize_inventory_token(token)

        if smi_token is None:
            num_cols.append(col)
            continue

        fp_vec, ok = morgan_fp_numpy(smi_token, n_bits=FP_NBITS)
        if not ok:
            num_cols.append(col)
            continue

        fp_cache[col] = fp_vec
        fp_cols.append(col)

    n = len(df_merged)
    n_fp_lig = len(fp_cols)

    if n_fp_lig > 0:
        fp_matrix = np.vstack([fp_cache[col] for col in fp_cols])

        count_matrix = np.column_stack([
            pd.to_numeric(df_merged[col], errors='coerce').to_numpy()
            for col in fp_cols
        ])

        fp_presence = (((count_matrix > 0) | np.isnan(count_matrix))).astype(float)
        fp_expanded = fp_presence[:, :, np.newaxis] * fp_matrix[np.newaxis, :, :]

        count_expanded = count_matrix[:, :, np.newaxis]
        per_ligand_block = np.concatenate(
            [fp_expanded, count_expanded], axis=2
        )

        X_precursor_perlig = per_ligand_block.reshape(n, n_fp_lig * (FP_NBITS + 1))
    else:
        X_precursor_perlig = np.zeros((n, 0), dtype=float)

    if len(num_cols) > 0:
        Xinventorynumeric = np.column_stack([
            pd.to_numeric(df_merged[col], errors='coerce').to_numpy()
            for col in num_cols
        ])
    else:
        Xinventorynumeric = np.zeros((n, 0), dtype=float)

    bad = ~np.isfinite(X_precursor_perlig)
    if bad.any():
        X_precursor_perlig[bad] = np.nan

    # ── 3. Process variables ──────────────────────────────────────────────
    from config import PROCESS_COLS
    process_cols = PROCESS_COLS
    process_cols_present = list(process_cols) if schema is None else list(schema['process_columns'])
    for column in process_cols_present:
        if column not in df_merged:
            df_merged[column] = np.nan
    X_process = df_merged[process_cols_present].apply(pd.to_numeric, errors="coerce").to_numpy()

    # ── 4. Initial X_features assembly ───────────────────────────────────
    X_features = np.concatenate(
        [X_linker, X_modulator, mod_eq,
         X_precursor_perlig,
         Xinventorynumeric,
         X_process],
        axis=1
    )

    # ── 5. Mordred RAC features ───────────────────────────────────────────
    X_modulator_rac_aug, X_precursor_lig_rac_aug, X_precursor_perlig_rac = \
        build_mordred_rac_features(df_merged, fp_cols, num_descriptors, calc)

    # ── 6. Initial X_final with metal block ───────────────────────────────
    X_metal_block_aug, metal_names_aug = build_metal_features(df_merged)

    # Keep X_metal_block (just continuous + OHE, without aug extras) for older concat
    from featurization import get_metal_descriptors, lookup_metal_descriptors

    metal_ohe_df = pd.get_dummies(
        df_merged['metal_atom'].fillna('Unknown'),
        prefix='metal_is'
    )
    for sym in TARGET_METALS:
        col = f'metal_is_{sym}'
        if col not in metal_ohe_df.columns:
            metal_ohe_df[col] = 0
    ohe_cols = sorted([f'metal_is_{sym}' for sym in TARGET_METALS] + ['metal_is_Unknown'])
    metal_ohe_df = metal_ohe_df.reindex(columns=ohe_cols, fill_value=0)
    metal_ohe_df = metal_ohe_df[ohe_cols]
    X_metal_ohe = metal_ohe_df.values.astype(float)

    metal_descriptor_cache = {
    sym: get_metal_descriptors(sym) for sym in TARGET_METALS
    }
    zero_descriptor = get_metal_descriptors("XYZ")
    metal_descriptor_names = list(next(iter(metal_descriptor_cache.values())).keys())

    metal_ohe_df = pd.get_dummies(
        df_merged['metal_atom'].fillna('Unknown'),
        prefix='metal_is'
    )
    for sym in TARGET_METALS:
        col = f'metal_is_{sym}'
        if col not in metal_ohe_df.columns:
            metal_ohe_df[col] = 0
    ohe_cols = sorted([f'metal_is_{sym}' for sym in TARGET_METALS] + ['metal_is_Unknown'])
    metal_ohe_df = metal_ohe_df.reindex(columns=ohe_cols, fill_value=0)
    metal_ohe_df = metal_ohe_df[ohe_cols]
    X_metal_ohe = metal_ohe_df.values.astype(float)

    metal_descriptor_rows = df_merged['metal_atom'].apply(
        lambda s: lookup_metal_descriptors(s, metal_descriptor_cache, zero_descriptor)
    )

    X_metal = np.array([
        [row[name] for name in metal_descriptor_names]
        for row in metal_descriptor_rows
    ], dtype=float)

    bad = ~np.isfinite(X_metal)
    if bad.any():
        X_metal[bad] = np.nan

    X_metal_block = np.hstack([X_metal, X_metal_ohe])

    X_final = np.concatenate([
        X_features,
        X_modulator_rac_aug,
        X_metal_block
    ], axis=1)

    # ── 7. Precursor full block ───────────────────────────────────────────
    Xprecursor_full = build_precursor_full_block(df_merged)
    X_final = np.concatenate([X_final, Xprecursor_full], axis=1)

    # ── 8. Per-ligand RAC ─────────────────────────────────────────────────
    X_final = np.concatenate([X_final, X_precursor_perlig_rac], axis=1)

    # ── 9. Physicochemical features ───────────────────────────────────────
    X_linker_phys10, X_modulator_phys10 = build_physicochem_features(df_merged, linker_col, mod_col)
    X_final = np.concatenate([X_final, X_linker_phys10, X_modulator_phys10], axis=1)

    # ── 10. TEP features ──────────────────────────────────────────────────
    X_modulator_tep, X_linker_tep, X_precursor_perlig_tep = \
        build_tep_features(df_merged, linker_col, mod_col, fp_cols)
    X_final = np.concatenate(
        [X_final, X_modulator_tep, X_linker_tep, X_precursor_perlig_tep],
        axis=1
    )

    # ── 11. Steric features ───────────────────────────────────────────────
    df_merged, X_precursor_perlig_steric = build_steric_features(df_merged, fp_cols)
    X_final = np.concatenate([X_final, X_precursor_perlig_steric], axis=1)

    # ── 12. ChemBERTa block ───────────────────────────────────────────────
    X_chemberta_block, chemberta_names = build_chemberta_block(df_merged, linker_col, mod_col)
    X_final = np.concatenate([X_final, X_chemberta_block], axis=1)

    # ── 13. G14 features ──────────────────────────────────────────────────
    X_g14_block, g14_names = build_g14_features(df_merged, linker_col, mod_col)
    X_final = np.concatenate([X_final, X_g14_block], axis=1)

    # ── 14. TTP features ──────────────────────────────────────────────────
    Xlinker_ttp, _ = build_ttp_features(df_merged, linker_col)
    X_final = np.concatenate([X_final, Xlinker_ttp], axis=1)

    # ── 15. Linker extra features ─────────────────────────────────────────
    X_linker_extra = build_linker_extra_features(df_merged, linker_col)
    X_final = np.concatenate([X_final, X_linker_extra], axis=1)

    # ── 16. Halide block ──────────────────────────────────────────────────
    Xhalide_full = build_halide_block(df_merged, df_inventory)
    X_final = np.concatenate([X_final, Xhalide_full], axis=1)

    # ── 17. DRFP block ────────────────────────────────────────────────────
    X_drfp, _ = build_drfp_block(df_merged)
    X_final = np.concatenate([X_final, X_drfp], axis=1)

    # ── 18. SOAP block ────────────────────────────────────────────────────
    X_soap_precursor, X_soap_linker, soap_names = build_soap_block(df_merged, linker_col)
    X_final = np.concatenate([X_final, X_soap_precursor, X_soap_linker], axis=1)

    # Raw descriptors retain unknown values for training-only imputation.
    X_final[~np.isfinite(X_final)] = np.nan
    catalog_args = dict(
        X_linker=X_linker, X_modulator=X_modulator, mod_eq=mod_eq,
        X_precursor_perlig=X_precursor_perlig, Xinventorynumeric=Xinventorynumeric,
        X_process=X_process, fp_cols=fp_cols, num_descriptors=num_descriptors,
        ohe_cols=ohe_cols, process_cols_present=process_cols_present, n_clusters=0,
        X_modulator_rac_aug=X_modulator_rac_aug, X_metal_block=X_metal_block,
        Xprecursor_full=Xprecursor_full, X_precursor_perlig_rac=X_precursor_perlig_rac,
        X_linker_phys10=X_linker_phys10, X_modulator_phys10=X_modulator_phys10,
        X_modulator_tep=X_modulator_tep, X_linker_tep=X_linker_tep,
        X_precursor_perlig_tep=X_precursor_perlig_tep,
        X_precursor_perlig_steric=X_precursor_perlig_steric,
        X_chemberta_block=X_chemberta_block, chemberta_names=chemberta_names,
        X_g14_block=X_g14_block, g14_names=g14_names, Xlinker_ttp=Xlinker_ttp,
        X_linker_extra=X_linker_extra, Xhalide_full=Xhalide_full, X_drfp=X_drfp,
        X_soap_precursor=X_soap_precursor, X_soap_linker=X_soap_linker,
        soap_names=soap_names, vt_mask=np.ones(X_final.shape[1], dtype=bool),
        kmeans_prepended_to_vt=False, append_process=False)
    names, groups = build_feature_catalog(X_final=X_final, **catalog_args)
    discrete, _ = build_discrete_mask(**catalog_args)
    # These slots are explicit indicators in get_metal_center_block, not
    # continuous elemental properties or ligand counts. Their type is fixed
    # by the scientific schema, never inferred from observed unique values.
    metal_center_binary = {f'prec_metal_center_{i}'
                           for i in (18, 19, 20, 25, 26, 27, 28, 29, 30, 31)}
    for index, name in enumerate(names):
        if name in metal_center_binary or name.endswith(('_missing', '_miss', '_any_bad', '_anybad', '_available', '_conformer_failed')) or '_is_' in name or name.startswith('metal_is_'):
            discrete[index] = True
    # Fixed aggregate preserves unseen ligand chemistry under a frozen vocabulary.
    aggregate_names = [f'inventory_aggregate_fp_{i}' for i in range(2048)] + [f'inventory_aggregate_{n}' for n in _PHYSCHEM_NAMES] + ['inventory_aggregate_count']
    X_final = np.column_stack([X_final, aggregate_inventory])
    names += aggregate_names
    groups += ['Inventory Aggregate'] * len(aggregate_names)
    discrete = np.r_[discrete, np.zeros(len(aggregate_names), dtype=bool)]
    metadata = {'schema_version': SCIENTIFIC_SCHEMA_VERSION,
        'feature_names': names, 'feature_groups': groups, 'discrete_mask': discrete,
        'process_columns': process_cols_present, 'inventory_columns': inventory_columns,
        'fp_columns': fp_cols, 'ratio_basis': 'precursor_molecule_per_linker',
        'inventory_basis': 'per_precursor_molecule',
        'historical_ratio_basis': 'unverified_for_multinuclear_precursors',
        'historical_modulator_equivalent_basis': 'unverified_outside_documented_Au_campaign',
        'basis_dependent_features': ['modulator_inventory_counts', 'per_ligand_count_columns', 'weighted_inventory_aggregate', 'weighted_ligand_rac', 'halide_counts'],
        'historical_unknown_inventory_count_rows': int(df_merged[all_inventory_columns].isna().any(axis=1).sum()),
        'multinuclear_precursor_rows': sum(precursor_graph(value)['metal_count'] > 1 for value in df_merged['smiles_precursor']),
        'inventory_policy': 'frozen_vocabulary_plus_all_ligand_aggregate',
        'inventory_descriptor_absence_policy': 'confirmed_zero_count_or_presence_contributes_zero',
        'free_modulator_presence_policy': MODULATOR_PRESENCE_POLICY,
        'free_modulator_presence_counts': df_merged['free_modulator_presence'].value_counts().to_dict(),
        'recorded_modulator_identity_preserved': True,
        'inventory_aggregate_metadata': aggregate_inventory_metadata,
        'molecular_quality': molecular_quality_records(df_merged)}
    if len(names) != X_final.shape[1] or len(discrete) != len(names) or len(set(names)) != len(names):
        raise ValueError('Raw descriptor metadata are not an exact unique schema.')
    if schema is not None:
        if names != list(schema['feature_names']) or not np.array_equal(discrete, schema['discrete_mask']):
            raise ValueError('Target descriptor schema differs from fitted training schema.')
    legacy = (X_final, df_merged, fp_cols, num_descriptors, calc,
              linker_col, mod_col, process_cols_present, X_process,
              X_linker, X_modulator, mod_eq, X_precursor_perlig, Xinventorynumeric)
    return (legacy, metadata) if return_metadata else legacy


# ---
# Feature name / group catalog for SHAP
# ---

_PHYSCHEM_NAMES = [
    'MolWt', 'MolLogP', 'TPSA', 'NumRotatableBonds',
    'NumHAcceptors', 'NumHDonors', 'MaxPartialCharge_clean',
    'HallKierAlpha', 'NumAromaticRings', 'MaxPartialCharge_missing',
]

_METAL_DESC_NAMES = [
    'metal_atomic_number', 'metal_period', 'metal_group',
    'metal_en_pauling', 'metal_en_allen',
    'metal_covalent_radius_pm', 'metal_atomic_radius_pm',
    'metal_vdw_radius_pm',
    'metal_ionization_energy1_eV', 'metal_ionization_energy2_eV',
    'metal_electron_affinity_eV', 'metal_nvalence',
    'metal_max_oxidation_state', 'metal_min_oxidation_state',
    'metal_common_oxidation_states_count', 'metal_mendeleev_number',
    'metal_hardness_eV', 'metal_dipole_polarizability_bohr3',
    'metal_missing_flag',
]

_TOPO_NAMES = [
    'BalabanJ', 'BertzCT', 'Chi0', 'Chi1', 'Chi2n', 'Chi3n',
    'Kappa1', 'Kappa2', 'Kappa3', 'WienerIndex',
    'Fsp3', 'FractionCSP3', 'LabuteASA', 'topo_missing',
]

_INTERACTION_NAMES = [
    'proc_int:temp_x_metal_ratio',
    'proc_int:temp_x_rxn_hours',
    'proc_int:metal_ratio_x_rxn_hours',
    'proc_int:temp_sq',
    'proc_int:metal_ratio_sq',
    'proc_int:hightemp_flag',
]


def build_feature_catalog(
    X_final, X_linker, X_modulator, mod_eq,
    X_precursor_perlig, Xinventorynumeric, X_process,
    fp_cols, num_descriptors, ohe_cols,
    process_cols_present, n_clusters,
    X_modulator_rac_aug, X_metal_block,
    Xprecursor_full, X_precursor_perlig_rac,
    X_linker_phys10, X_modulator_phys10,
    X_modulator_tep, X_linker_tep, X_precursor_perlig_tep,
    X_precursor_perlig_steric,
    X_chemberta_block, chemberta_names,
    X_g14_block, g14_names,
    Xlinker_ttp,
    X_linker_extra,
    Xhalide_full,
    X_drfp,
    X_soap_precursor, X_soap_linker, soap_names,
    vt_mask,
    kmeans_prepended_to_vt: bool = True,
    append_process: bool = True,
):
    """Build feature name and group arrays for the full X_cv matrix.

    Parameters correspond to the arrays produced during assemble_features()
    and the subsequent dimensionality reduction steps.

    ``kmeans_prepended_to_vt`` must mirror how vt was fit: True for the
    legacy ``apply_variance_threshold`` path (KMeans OHE pre-pended before
    VT), False for the leakage-free ``apply_variance_threshold_no_kmeans``
    path (KMeans is fold-local inside the pipeline, so vt_mask covers
    chemistry features only and X_cv carries no cluster OHE columns).

    Returns
    -------
    names  : list[str]  — feature names for X_cv columns
    groups : list[str]  — feature group labels for X_cv columns
    """
    names = []
    groups = []

    def _push(n_list, g_label):
        names.extend(n_list)
        groups.extend([g_label] * len(n_list))

    n_fp_lig = len(fp_cols)

    # ── X_features block (concat step 4 in assemble_features) ──
    # 1. Linker Morgan FP
    _push([f'linker_fp_{i:04d}' for i in range(X_linker.shape[1])],
          "Linker Morgan FP")
    # 2. Modulator Morgan FP
    _push([f'mod_fp_{i:04d}' for i in range(X_modulator.shape[1])],
          "Modulator Morgan FP")
    # 3. Modulator equivalents
    _push(['mod_equivalents'], "Modulator Equiv.")
    # 4. Per-ligand precursor FP
    for j, col in enumerate(fp_cols):
        token = col.replace('Total_', '')
        _push([f'perlig_{token}_fp_{i:04d}' for i in range(2048)] + [f'perlig_{token}_count'],
              "Precursor Ligand FP")
    # 5. Inventory numeric
    _push([f'inv_num_{i}' for i in range(Xinventorynumeric.shape[1])],
          "Inventory Numeric")
    # 6. Process variables (raw, in X_features)
    _push([f'proc_raw:{c}' for c in process_cols_present],
          "Process Variables (raw)")

    # ── Mordred RAC block ──
    _push([f'mod_rac_{i}' for i in range(num_descriptors)]
          + ['mod_rac_any_bad', 'mod_rac_frac_bad'],
          "Modulator RAC")

    # ── Metal block (continuous descriptors + OHE) ──
    _push(_METAL_DESC_NAMES, "Metal Center (mendeleev)")
    _push(list(ohe_cols), "Metal Center (mendeleev)")

    # ── Precursor full block (metal center + coligand + complex) ──
    _push([f'prec_metal_center_{i}' for i in range(METAL_BLOCK_DIM)],
          "Metal Precursor Complex")
    _push([f'prec_coligand_{i}' for i in range(COLIGAND_BLOCK_DIM)],
          "Metal Precursor Complex")
    _push([f'prec_complex_{i}' for i in range(COMPLEX_BLOCK_DIM)],
          "Metal Precursor Complex")

    # ── Per-ligand RAC ──
    D = num_descriptors
    for j, col in enumerate(fp_cols):
        token = col.replace('Total_', '')
        _push([f'perlig_{token}_rac_{i}' for i in range(D)]
              + [f'perlig_{token}_rac_anybad', f'perlig_{token}_rac_fracbad',
                 f'perlig_{token}_rac_count'],
              "Precursor Ligand RAC")

    # ── Physicochem ──
    _push([f'linker_{n}' for n in _PHYSCHEM_NAMES], "Linker Physchem/FP")
    _push([f'mod_{n}' for n in _PHYSCHEM_NAMES], "Mod Physchem/FP")

    # ── TEP ──
    _push(['mod_tep_val', 'mod_tep_missing'], "Ligand TEP (Electronic)")
    _push(['linker_tep_val', 'linker_tep_missing'], "Ligand TEP (Electronic)")
    for j, col in enumerate(fp_cols):
        token = col.replace('Total_', '')
        _push([f'perlig_{token}_tep_val', f'perlig_{token}_tep_miss',
               f'perlig_{token}_tep_count'],
              "Ligand TEP (Electronic)")

    # ── Steric ──
    for j, col in enumerate(fp_cols):
        token = col.replace('Total_', '')
        _push([f'perlig_{token}_cone_angle', f'perlig_{token}_buried_vol',
               f'perlig_{token}_steric_miss', f'perlig_{token}_steric_count'],
              "Ligand Sterics")

    # ── ChemBERTa block ──
    # chemberta_names already has per-role names from build_chemberta_block()
    # Split into groups: linker bert / linker physchem-fp / mod bert / mod physchem-fp
    per_mol = len(chemberta_names) // 2
    for i, n in enumerate(chemberta_names[:per_mol]):
        names.append(n)
        groups.append("Linker ChemBERT" if i < BERT_DIM else "Linker Physchem/FP")
    for i, n in enumerate(chemberta_names[per_mol:]):
        names.append(n)
        groups.append("Mod ChemBERT" if i < BERT_DIM else "Mod Physchem/FP")

    # ── G14 ──
    n_hub = len(G14_HUB_NAMES)
    n_smarts = len(ALL_G14_SMARTS_NAMES)
    for i, n in enumerate(g14_names):
        names.append(n)
        # First 2*n_hub are hub features, rest are SMARTS
        groups.append("G14 Hub Topology" if i < 2 * n_hub else "G14 Hub SMARTS")

    # ── TTP ──
    _push(list(TTP_FEATURE_NAMES), "Linker TTP")

    # ── Linker extra (EState 79, Topo 14, Torsion 1024, AtomPair 2048) ──
    _push([f'linker_estate_{i}' for i in range(79)], "Linker EState")
    _push([f'linker_{n}' for n in _TOPO_NAMES], "Linker Topological")
    _push([f'linker_torsion_{i:04d}' for i in range(1024)], "Linker Torsion FP")
    _push([f'linker_atompair_{i:04d}' for i in range(2048)], "Linker Atom-Pair FP")

    # ── Halide ──
    _push(list(HALIDE_FEAT_COLS), "Halide Features")

    # ── DRFP ──
    _push([f'drfp_{i}' for i in range(2048)], "Reaction FP (DRFP)")

    # ── SOAP ──
    n_soap_prec = X_soap_precursor.shape[1]
    n_soap_link = X_soap_linker.shape[1]
    _push([f'soap_precursor_{i}' for i in range(n_soap_prec)], "3D SOAP (Precursor)")
    _push([f'soap_linker_{i}' for i in range(n_soap_link)], "3D SOAP (Linker)")

    # ── KMeans cluster OHE (only if pre-pended to VT input by
    #    apply_variance_threshold; the leakage-free path adds them
    #    fold-locally inside the pipeline so they are NOT in vt_mask). ──
    if kmeans_prepended_to_vt:
        _push([f'kmeans_cluster_{i}' for i in range(n_clusters)],
              "KMeans Cluster OHE")

    # Sanity check vs VT-input width
    n_vt_input = X_final.shape[1] + (n_clusters if kmeans_prepended_to_vt else 0)
    if len(names) != n_vt_input:
        raise ValueError("Feature catalog width does not match the raw representation.")

    # ── Apply VT mask ──
    names_arr = np.array(names, dtype=object)
    groups_arr = np.array(groups, dtype=object)
    vt_names = list(names_arr[vt_mask])
    vt_groups = list(groups_arr[vt_mask])

    if not append_process:
        return vt_names, vt_groups

    # ── Append process (normalized) + interactions ──
    vt_names += [f'proc:{c}' for c in process_cols_present]
    vt_groups += ['Process Variables'] * len(process_cols_present)

    vt_names += _INTERACTION_NAMES
    vt_groups += ['Process Interactions'] * len(_INTERACTION_NAMES)

    return vt_names, vt_groups


def build_discrete_mask(
    X_linker, X_modulator, mod_eq,
    X_precursor_perlig, Xinventorynumeric, X_process,
    fp_cols, num_descriptors, ohe_cols,
    process_cols_present, n_clusters,
    X_modulator_rac_aug, X_metal_block,
    Xprecursor_full, X_precursor_perlig_rac,
    X_linker_phys10, X_modulator_phys10,
    X_modulator_tep, X_linker_tep, X_precursor_perlig_tep,
    X_precursor_perlig_steric,
    X_chemberta_block, chemberta_names,
    X_g14_block, g14_names,
    Xlinker_ttp,
    X_linker_extra,
    Xhalide_full,
    X_drfp,
    X_soap_precursor, X_soap_linker, soap_names,
    vt_mask,
    kmeans_prepended_to_vt: bool = True,
    append_process: bool = True,
):
    """Build a boolean mask: True = discrete/binary, False = continuous.

    Mirrors the exact block ordering in build_feature_catalog so index i
    in the mask corresponds to the same column as index i in the name array.
    After construction the VT mask is applied, then process-variable and
    interaction columns are appended (all continuous except the high-temp flag).
    ``kmeans_prepended_to_vt`` must match the value passed to
    build_feature_catalog (see that function's docstring).

    Returns
    -------
    discrete : np.ndarray[bool]  — length matches X_cv columns
    """
    mask_parts: list[np.ndarray] = []

    def _d(n):
        """n discrete (True) entries."""
        mask_parts.append(np.ones(n, dtype=bool))

    def _c(n):
        """n continuous (False) entries."""
        mask_parts.append(np.zeros(n, dtype=bool))

    n_fp_lig = len(fp_cols)

    # ── X_features block ──
    # 1. Linker Morgan FP — binary
    _d(X_linker.shape[1])
    # 2. Modulator Morgan FP — binary
    _d(X_modulator.shape[1])
    # 3. Modulator equivalents — continuous
    _c(mod_eq.shape[1])
    # 4. Per-ligand precursor: 2048 binary FP + 1 continuous count each
    for _ in range(n_fp_lig):
        _d(2048)   # fingerprint bits
        _c(1)      # count
    # 5. Inventory numeric — continuous
    _c(Xinventorynumeric.shape[1])
    # 6. Process variables (raw) — continuous
    _c(len(process_cols_present))

    # ── Mordred RAC block — continuous descriptors + 2 QA cols ──
    _c(num_descriptors + 2)

    # ── Metal block: continuous descriptors + OHE (discrete) ──
    n_metal_desc = len(_METAL_DESC_NAMES)
    n_metal_ohe = len(ohe_cols)
    _c(n_metal_desc)   # mendeleev descriptors
    _d(n_metal_ohe)    # metal OHE

    # ── Precursor full block (metal center + coligand + complex) — continuous ──
    _c(METAL_BLOCK_DIM + COLIGAND_BLOCK_DIM + COMPLEX_BLOCK_DIM)

    # ── Per-ligand RAC — continuous (descriptors + QA + count) ──
    for _ in range(n_fp_lig):
        _c(num_descriptors + 3)

    # ── Physicochemical — continuous ──
    _c(X_linker_phys10.shape[1])
    _c(X_modulator_phys10.shape[1])

    # ── TEP — continuous ──
    _c(X_modulator_tep.shape[1])
    _c(X_linker_tep.shape[1])
    for _ in range(n_fp_lig):
        _c(3)   # tep_val, miss_flag, count

    # ── Steric — continuous ──
    for _ in range(n_fp_lig):
        _c(4)   # cone_angle, buried_vol, miss, count

    # ── ChemBERTa block (linker + modulator) ──
    # Per molecule: BERT_DIM(cont) + ExtRDKit(cont) + Shape3D(cont)
    #   + VSA(cont) + Composition(cont) + MACCS(discrete) + Fragments(discrete)
    from config import BERT_DIM
    _per_mol_cont = BERT_DIM + _N_TOTAL + len(SHAPE_3D_NAMES) + len(VSA_NAMES) + len(COMPOSITION_NAMES)
    _per_mol_disc = len(MACCS_NAMES) + len(FRAGMENT_NAMES)
    for _ in range(2):  # linker, modulator
        _c(_per_mol_cont)
        _d(_per_mol_disc)

    # ── G14 block ──
    # Hub topology features — mostly continuous (counts, fractions, etc.)
    # but binary flags (g14hub_present, isSi/Ge/Sn/Pb, missing) are discrete.
    # SMARTS pattern counts — discrete (integer match counts, mostly 0/1).
    # For simplicity: hub = continuous, SMARTS = discrete
    n_hub = len(G14_HUB_NAMES)
    n_smarts = len(ALL_G14_SMARTS_NAMES)
    _c(n_hub)      # linker hub
    _c(n_hub)      # modulator hub
    _d(n_smarts)   # linker SMARTS
    _d(n_smarts)   # modulator SMARTS

    # ── TTP — continuous ──
    _c(len(TTP_FEATURE_NAMES))

    # ── Linker extra: EState(79, discrete) + Topo(14, cont)
    #    + Torsion(1024, discrete) + AtomPair(2048, discrete) ──
    _c(79)     # EState sums are real-valued descriptors
    _c(14)     # topological descriptors
    _d(1024)   # torsion FP
    _d(2048)   # atom-pair FP

    # ── Halide — continuous (counts & type encoding) ──
    _c(len(HALIDE_FEAT_COLS))

    # ── DRFP — discrete (binary fingerprint) ──
    _d(2048)

    # ── SOAP — continuous ──
    _c(X_soap_precursor.shape[1])
    _c(X_soap_linker.shape[1])

    # ── KMeans cluster OHE — discrete (only if pre-pended to VT input) ──
    if kmeans_prepended_to_vt:
        _d(n_clusters)

    # Concatenate all parts
    full_mask = np.concatenate(mask_parts)

    # Apply VT mask (same as feature catalog)
    vt_only_discrete = full_mask[vt_mask]

    if not append_process:
        return vt_only_discrete, vt_only_discrete.copy()

    # Full X_cv mask: VT features + process (continuous) + interactions
    cv_discrete = np.concatenate([
        vt_only_discrete,
        # Process (normalized) — continuous
        np.zeros(len(process_cols_present), dtype=bool),
        # Interactions — 5 continuous + 1 discrete (high-temp flag)
        np.array([False, False, False, False, False, True], dtype=bool),
    ])

    return cv_discrete, vt_only_discrete

def _fragment_registry_tokens(values):
    """Validate registry structure without assigning chemical validity."""
    if isinstance(values, (str, bytes, dict)):
        raise ValueError('Validated absent-fragment registry must be a sequence of molecular tokens.')
    try:
        values = list(values)
    except TypeError as error:
        raise ValueError('Validated absent-fragment registry must be a sequence of molecular tokens.') from error
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError('Validated absent-fragment registry must contain molecular token strings.')
    return set(values)


def build_inventory_aggregate(df, inventory_columns, *, metadata=None, validated_absent_fragments=()):
    """Amount-weighted ligand features with explicit structural missingness.

    A fragment derived from a validated precursor can retain recorded bonds
    that standalone organic descriptors cannot represent. Its active rows
    keep the known count and missing descriptor values. No alternative
    fragment structure or charge is invented. A frozen training registry
    validates only structurally absent, all-zero columns in subsets or new
    recipes. Positive or unknown counts always require a current parent.
    """
    output = np.zeros((len(df), 2048 + 10 + 1), dtype=float)
    unavailable_rows = np.zeros(len(df), dtype=bool)
    unavailable_columns = 0
    validated_absent_fragments = _fragment_registry_tokens(validated_absent_fragments)
    # Keep frozen validation when an absent inventory column was omitted from
    # this input frame. Later schema alignment may reinsert the zero column.
    validated_unsupported_fragments = set(validated_absent_fragments)
    parent_cache = {}

    def derived_from_parent(position, smiles):
        if 'smiles_precursor' not in df:
            return False
        parent = df['smiles_precursor'].iloc[position]
        if parent not in parent_cache:
            parent_cache[parent] = precursor_graph(parent)['ligand_graphs']
        return smiles in parent_cache[parent]

    for column in inventory_columns:
        smiles = normalize_inventory_token(column[len('Total_'):])
        if smiles is None:
            raise ValueError('Inventory fragment cannot be represented as a molecular graph.')
        counts = pd.to_numeric(df[column], errors='coerce').to_numpy(dtype=float)
        if np.isinf(counts).any() or (counts < 0).any():
            raise ValueError('Known inventory counts must be finite and nonnegative.')
        output[np.isnan(counts)] = np.nan
        active = counts > 0
        fp, ok = morgan_fp_numpy(smiles)
        if not ok:
            relevant = np.flatnonzero(active | np.isnan(counts))
            if relevant.size:
                verified = all(derived_from_parent(int(row), smiles) for row in relevant)
            else:
                # A valid training fragment can be absent from every row in a
                # subset. The schema registry supplies its prior validation;
                # arbitrary unregistered invalid tokens still fail closed.
                verified = smiles in validated_absent_fragments or any(
                    derived_from_parent(row, smiles) for row in range(len(df)))
            if not verified:
                raise ValueError('Unavailable inventory fragment is not derived from its validated precursor graph.')
            validated_unsupported_fragments.add(smiles)
            output[active, :-1] = np.nan
            output[active, -1] += counts[active]
            unavailable_rows |= active
            unavailable_columns += 1
            continue
        properties = np.asarray(get_physicochem_10(smiles), dtype=float)
        vector = np.r_[fp, properties, 1.0]
        output[active] += counts[active, None] * vector[None, :]
    if metadata is not None:
        metadata.update({
            'unsupported_fragment_policy': 'validated_parent_fragment_missing_descriptors_known_count_retained',
            'untraceable_fragment_policy': 'reject',
            'structural_absence_policy': 'known_zero_count_contributes_zero',
            'unknown_count_policy': 'aggregate_and_count_remain_missing',
            'all_zero_fragment_validation': 'current_parent_or_frozen_schema_registry',
            'validated_unsupported_fragments': sorted(validated_unsupported_fragments),
            'unavailable_fragment_columns': int(unavailable_columns),
            'rows_with_unavailable_fragment_descriptors': int(unavailable_rows.sum()),
        })
    return output


def encode_graph_reaction(reaction):
    """DRFP 0.2.6 shingling/hash/fold with the shared coordination parser.

    The dependency silently skips molecules rejected by organic sanitation;
    this implementation retains supported metal graphs or fails explicitly.
    """
    sides = reaction.split('>')
    if len(sides) != 3:
        raise ValueError('DRFP requires a reaction-formatted string.')
    left = '.'.join(s for s in sides[:2] if s)
    shingles = []
    for side in (left, sides[2]):
        values = set()
        for smiles in side.split('.'):
            if not smiles:
                continue
            mol = molecular_graph(smiles)
            values.update(DrfpEncoder.shingling_from_mol(mol, radius=3, rings=True, min_radius=0))
        shingles.append(values)
    hashed = DrfpEncoder.hash(list(shingles[0].symmetric_difference(shingles[1])))
    return DrfpEncoder.fold(hashed, length=2048)[0]


def molecular_quality_records(df):
    records = []
    for _, row in df.iterrows():
        quality = {}
        for name in ('smiles_precursor', 'smiles_linker_1', 'smiles_linker_2', 'smiles_modulator'):
            value = row.get(name)
            if value is None or pd.isna(value) or not str(value).strip():
                quality[name] = {'status': 'absent', 'sanitize_flags': 0}
            else:
                quality[name] = canonical_molecular_identity(value)[1]
        records.append(quality)
    return records


@lru_cache(maxsize=32)
def descriptor_cache_namespace(block):
    import hashlib
    import importlib.metadata
    import json
    from pathlib import Path
    root = Path(__file__).parent
    identity = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                for name in ('feature_assembly.py', 'featurization.py', 'scientific_contracts.py',
                             'modulator_presence.py', 'data_processing.py', 'config.py')}
    for package in ('numpy', 'rdkit', 'mendeleev', 'mordred', 'morfeus-ml', 'dscribe', 'ase', 'drfp', 'torch', 'transformers'):
        try:
            identity[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            identity[package] = None
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return f'{block}:{digest}'
