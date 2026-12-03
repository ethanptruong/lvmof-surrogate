"""
bo_featurize.py - Target-chemistry re-featurization for BO recommend mode.

When the user provides a novel target linker + precursor (and optionally
modulator) SMILES at BO recommend time, this module runs the full 12-block
featurization pipeline on those SMILES and projects the result into the same
X_cv feature space the surrogate was trained on.

This replaces the previous "nearest-neighbor template" shortcut, which fed
the surrogate a proxy chemistry instead of the user's actual target - fine
for in-distribution targets, but wrong when the goal is novel-chemistry
discovery.

Pipeline:
    target SMILES → 1-row df_merged (schema matches training)
                  → 1-row df_inventory (target ligands)
                  → assemble_features(...) → X_final_target  (1 × n_raw)
                  → transform_variance_threshold(..., fitted) → X_vt_target
                  → pad process+interaction slots with zeros
                  → return (1, n_X_cv_features) row

The process/interaction slots are intentionally zero - CandidateFeaturizer
overwrites them per-candidate based on the BO-proposed knobs, so any value
placed here is ignored downstream.
"""


from __future__ import annotations


from collections import OrderedDict
import zlib

import numpy as np
import pandas as pd

from config import COLMAP, PROCESS_COLS


# Reasonable defaults for process columns in the target row. These are
# placeholders - CandidateFeaturizer overwrites them per BO candidate.
# They only need to be numeric and non-NaN so assemble_features doesn't choke.



from chemistry_contract import chemistry_feature_mask, chemistry_cosine_similarities


def _canonical_smiles(value, *, required):
    if value is None or (not isinstance(value, str) and pd.isna(value)) or str(value).strip() == "":
        if required:
            raise ValueError("Required target molecular identity is missing.")
        return None
    from scientific_contracts import canonical_molecular_identity
    canonical, _quality = canonical_molecular_identity(str(value).strip())
    return canonical


def _refresh_condition_missingness(values):
    """Derive condition QA flags with the observed-data missingness policy.

    Restrict this shared operation to temperature and duration. Candidate
    solvent arithmetic is already fixed by the canonical recipe contract.
    Caller-supplied QA flags never override the recorded condition values.
    """
    from data_processing import fix_missingness
    conditions = {name: values.get(name, np.nan)
                  for name in ("temperature_k", "reaction_hours")}
    derived = fix_missingness(pd.DataFrame([conditions])).iloc[0].to_dict()
    return {**values, **derived}

def _build_target_df_merged(
    precursor_smiles, linker_smiles, modulator_smiles,
    df_merged_train, df_inventory_train, *, process_values=None, precursor_iupac=None,
):
    """Build a target from a blank schema, with explicit recipe values first."""
    from data_processing import build_inventory
    from modulator_presence import resolve_modulator_presence
    precursor = _canonical_smiles(precursor_smiles, required=True)
    linker = _canonical_smiles(linker_smiles, required=True)
    modulator = _canonical_smiles(modulator_smiles, required=False)
    values = dict(process_values or {})
    equivalents = float(values.get("equivalents", 0.0 if modulator is None else np.nan))
    ratio = float(values.get("metal_over_linker_ratio", np.nan))
    if not np.isfinite(equivalents) or equivalents < 0:
        raise ValueError("Target equivalents must be explicitly finite and nonnegative.")
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("Target precursor/linker molecular ratio must be explicitly positive.")
    if modulator is None and equivalents != 0:
        raise ValueError("An absent modulator requires zero equivalents.")
    requested_modulator = modulator
    modulator, presence = resolve_modulator_presence({**values, "equivalents": equivalents,
                                                      "smiles_modulator": requested_modulator})
    row = {str(column): np.nan for column in df_merged_train.columns}
    row.update({str(column): np.nan for column in PROCESS_COLS})
    row.update(values)
    row[COLMAP["id"]] = "BO_TARGET_ROW"
    identities = {
        COLMAP["precursor"]: precursor, COLMAP["linker1"]: linker,
        COLMAP.get("linker2", "smiles_linker_2"): None, COLMAP["modulator"]: modulator,
    }
    for column, value in identities.items():
        for suffix in ("", "_raw", "_canon", "_feat"):
            row[column + suffix] = value
    row["smiles_modulator_recorded"] = requested_modulator
    row["free_modulator_presence"] = presence
    row["precursor_iupac_standardized"] = precursor_iupac if precursor_iupac else None
    row["equivalents"] = equivalents
    row["metal_over_linker_ratio"] = ratio
    if modulator is None:
        for column in ("mod_conc", "umol_modulator", "modulator_umol"):
            row[column] = 0.0
    for column in list(row):
        if column.startswith("Total_"):
            row[column] = 0.0
    inventory = build_inventory(pd.DataFrame([row]), strict_amounts=True)
    if len(inventory) != 1 or not isinstance(inventory.iloc[0].get("metal_atom"), str):
        raise ValueError("The selected precursor has no recognized metal identity.")
    inventory_row = inventory.iloc[0]
    row["metal_atom"] = inventory_row["metal_atom"]
    for column in inventory:
        if column.startswith("Total_"):
            row[column] = float(inventory_row[column])
    # Preserve all new fragments for the fixed aggregate representation. The
    # frozen per-fragment vocabulary is aligned by assemble_features(schema=).
    known = {c for c in df_merged_train if str(c).startswith("Total_")}
    novel = [c for c in inventory if c.startswith("Total_") and c not in known and inventory_row[c] > 0]
    warnings = []
    if novel:
        warnings.append(f"{len(novel)} new ligand fragment(s) use the fixed aggregate inventory representation.")
    return pd.DataFrame([_refresh_condition_missingness(row)]), inventory, warnings



def _assemble_target(precursor, linker, modulator, df_train, df_inventory, *, schema, process_values, precursor_iupac):
    from feature_assembly import assemble_features
    target, inventory, warnings = _build_target_df_merged(
        precursor, linker, modulator, df_train, df_inventory,
        process_values=process_values, precursor_iupac=precursor_iupac,
    )
    assembled, actual = assemble_features(target, inventory, schema=schema, return_metadata=True)
    matrix = np.asarray(assembled[0], dtype=float)
    if actual["feature_names"] != list(schema["feature_names"]) or matrix.shape != (1, len(schema["feature_names"])):
        raise ValueError("Target descriptor names/order/width differ from the training schema.")
    if np.isinf(matrix).any():
        raise ValueError("Target descriptors contain infinite values.")
    return matrix[0], warnings

def featurize_target_chemistry(
    precursor_smiles, linker_smiles, modulator_smiles,
    df_merged_train, df_inventory_train, fitted_vt=None, n_X_cv_features=None, *,
    schema=None, process_values=None, precursor_iupac=None,
):
    """Return (raw target row, warnings) with an exact authoritative schema."""
    if schema is None:
        raise ValueError("Target featurization requires the current raw feature schema; legacy VT padding is disabled.")
    if fitted_vt is not None:
        raise ValueError("Global fitted variance/preprocessing transforms are not valid for raw target features.")
    row, warnings = _assemble_target(
        precursor_smiles, linker_smiles, modulator_smiles, df_merged_train, df_inventory_train,
        schema=schema, process_values=process_values or {}, precursor_iupac=precursor_iupac,
    )
    if n_X_cv_features is not None and len(row) != int(n_X_cv_features):
        raise ValueError("Target feature width differs from the requested raw representation.")
    return row, warnings



class TargetRecipeFeaturizer:
    """Bounded recipe features with dose-dependent chemistry-template caching.

    Static molecular descriptors are reused only for identical requested
    chemistry and identical equivalents/precursor ratio. All raw process and
    COSMO fields are then written from the actual canonical recipe. The raw
    schema has no globally normalized/interacted process block.
    """

    # cache_bytes optionally bounds retained template payloads, using lossless
    # compression when smaller than the original float64 bytes. LRU metadata
    # is separately bounded by cache_rows. None preserves the original raw-array
    # cache; a zero-byte budget disables template retention.

    def __init__(self, precursor_smiles, linker_smiles, modulator_smiles,
                 df_merged_train, df_inventory_train, *, schema,
                 process_values=None, precursor_iupac=None, cosmo_mixer=None,
                 cache_rows=256, cache_bytes=None):
        if cache_bytes is not None and (type(cache_bytes) is not int or cache_bytes < 0):
            raise ValueError("Template cache byte budget must be a nonnegative integer or None.")
        self.precursor = _canonical_smiles(precursor_smiles, required=True)
        self.linker = _canonical_smiles(linker_smiles, required=True)
        self.modulator = _canonical_smiles(modulator_smiles, required=False)
        from scientific_contracts import canonical_molecular_identity
        self.identity_quality_ = {
            role: canonical_molecular_identity(value)[1]
            for role, value in (("precursor", self.precursor), ("linker", self.linker), ("modulator", self.modulator))
            if value is not None
        }
        self.df_train = df_merged_train.iloc[:0].copy()
        self.df_inventory = df_inventory_train.iloc[:0].copy()
        self.schema = schema
        self.feature_names = list(schema["feature_names"])
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("Duplicate raw feature names are invalid.")
        if schema.get("inventory_basis") != "per_precursor_molecule" or schema.get("ratio_basis") != "precursor_molecule_per_linker":
            raise ValueError("Target recipe inventory requires an explicit molecular amount basis.")
        self.defaults = dict(process_values or {})
        self.precursor_iupac = precursor_iupac
        self.cosmo_mixer = cosmo_mixer
        self.cache_rows = max(1, int(cache_rows))
        self.cache_bytes = cache_bytes
        self.template_cache_bytes_ = 0
        self._templates = OrderedDict()
        self._cosmo = OrderedDict()
        self.warnings_ = []
        self._process_indices = {name[9:]: i for i, name in enumerate(self.feature_names) if name.startswith("proc_raw:")}
        if any(name.startswith(("proc:", "proc_int:")) for name in self.feature_names):
            raise ValueError("Raw target schema must not contain globally normalized process features.")

    def _template_payload_bytes(self, entry):
        return np.asarray(entry).nbytes if self.cache_bytes is None else len(entry[1])

    def _remember_template(self, key, row):
        if self.cache_bytes == 0:
            return
        if self.cache_bytes is None:
            entry, size = row, np.asarray(row).nbytes
        else:
            values = np.ascontiguousarray(row, dtype=np.float64)
            if values.shape != (len(self.feature_names),):
                raise ValueError("Cached template dimensions differ from the raw schema.")
            compressed = zlib.compress(memoryview(values).cast("B"), level=1)
            if len(compressed) < values.nbytes:
                entry, size = (True, compressed), len(compressed)
            else:
                size = values.nbytes
                if size > self.cache_bytes:
                    return
                # Owned immutable bytes do not retain an oversized backing
                # array through a sliced template's base reference.
                entry = (False, values.tobytes(order="C"))
            if size > self.cache_bytes:
                return
        # Do not evict useful entries for a template which cannot fit. Once
        # admitted, evict before insertion so retained payloads stay bounded.
        while self._templates and (len(self._templates) >= self.cache_rows or
                (self.cache_bytes is not None and self.template_cache_bytes_ + size > self.cache_bytes)):
            _, discarded = self._templates.popitem(last=False)
            self.template_cache_bytes_ -= self._template_payload_bytes(discarded)
        self._templates[key] = entry
        self.template_cache_bytes_ += size

    def _recall_template(self, key):
        entry = self._templates[key]
        self._templates.move_to_end(key)
        if self.cache_bytes is None:
            return entry
        compressed, payload = entry
        raw = zlib.decompress(payload) if compressed else payload
        if len(raw) != len(self.feature_names) * np.dtype(np.float64).itemsize:
            raise ValueError("Cached template byte length differs from the raw schema.")
        # No numeric reconstruction: signed zeros and NaN payload bits survive.
        return np.frombuffer(raw, dtype=np.float64)

    def _recipe_values(self, recipe):
        from recipe_contract import canonical_mixture, canonicalize_recipes
        values = dict(self.defaults)
        values.update(recipe)
        canonical = canonicalize_recipes(pd.DataFrame([values]), modulator_present=self.modulator is not None,
                                        deduplicate=False).iloc[0].to_dict()
        for column in ("temperature_k", "equivalents", "linker_conc", "phi_1", "metal_conc", "mod_conc",
                       "total_conc", "umol_linker", "umol_metal_precursor", "umol_modulator"):
            if column in values and not np.isclose(float(values[column]), float(canonical[column]), rtol=0.0, atol=1e-12):
                raise ValueError("Canonical recipe arithmetic must be fixed before featurization: " + column)
        values.update(canonical)
        first, second, fraction = canonical_mixture(values.get("solvent_1"), values.get("solvent_2"), values.get("phi_1", 1.0))
        values.update(solvent_1=first, solvent_2=second, phi_1=fraction,
                      solvent_1_fraction=fraction, solvent_2_fraction=1.0-fraction, solvent_3_fraction=0.0)
        if self.cosmo_mixer is not None:
            key = (first, second, fraction)
            if key not in self._cosmo:
                self._cosmo[key] = dict(self.cosmo_mixer.compute(first, second, fraction))
                if len(self._cosmo) > 512:
                    self._cosmo.popitem(last=False)
            values.update(self._cosmo[key])
        return _refresh_condition_missingness(values)

    def __call__(self, recipes):
        matrix = np.empty((len(recipes), len(self.feature_names)), dtype=float)
        for offset, (_, recipe) in enumerate(recipes.iterrows()):
            values = self._recipe_values(recipe.to_dict())
            key = (float(values["equivalents"]), float(values["metal_over_linker_ratio"]))
            if key not in self._templates:
                row, warnings = _assemble_target(
                    self.precursor, self.linker, self.modulator, self.df_train, self.df_inventory,
                    schema=self.schema, process_values=values, precursor_iupac=self.precursor_iupac,
                )
                self._remember_template(key, row)
                for warning in warnings:
                    if warning not in self.warnings_:
                        self.warnings_.append(warning)
            else:
                row = self._recall_template(key)
            matrix[offset] = row
            for column, index in self._process_indices.items():
                value = values.get(column, np.nan)
                matrix[offset, index] = np.nan if value is None or pd.isna(value) else float(value)
        if np.isinf(matrix).any():
            raise ValueError("Recipe descriptors contain infinite values.")
        return matrix

def chemistry_similarity_to_training(template_row, X_cv_train, n_chem_features=None, *, chemistry_mask=None, schema=None):
    """Maximum fixed-feature cosine; no reliability or coverage interpretation."""
    if chemistry_mask is None:
        if schema is not None:
            chemistry_mask = chemistry_feature_mask(schema)
        elif n_chem_features is not None:
            width = np.asarray(X_cv_train).shape[1]
            n = int(n_chem_features)
            if n <= 0 or n > width:
                raise ValueError("Invalid explicit chemistry feature prefix.")
            chemistry_mask = np.arange(width) < n
        else:
            raise ValueError("Chemical similarity requires an explicit fixed chemistry mask or schema.")
    return float(chemistry_cosine_similarities(template_row, X_cv_train, chemistry_mask).max())
