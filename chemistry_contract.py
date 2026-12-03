"""Fixed chemical feature selection for descriptive similarity only."""
from __future__ import annotations

import warnings
import numpy as np


_STATIC_GROUPS = {
    "Linker Morgan FP", "Modulator Morgan FP", "Modulator RAC",
    "Metal Center (mendeleev)", "Metal Precursor Complex", "Linker Physchem/FP",
    "Mod Physchem/FP", "Ligand TEP (Electronic)", "Linker ChemBERT", "Mod ChemBERT",
    "G14 Hub Topology", "G14 Hub SMARTS", "Linker TTP", "Linker EState",
    "Linker Topological", "Linker Torsion FP", "Linker Atom-Pair FP",
    "Reaction FP (DRFP)", "3D SOAP (Precursor)", "3D SOAP (Linker)",
}

# Storage limits only; these do not select descriptors or training rows.
_MEDIAN_BLOCK_COLUMNS = 128
_COSINE_BATCH_ROWS = 8


def chemistry_feature_mask(schema):
    """Select fixed molecular descriptors, excluding dose/inventory/process fields."""
    names = list(schema.get("feature_names", ()))
    groups = list(schema.get("feature_groups", ()))
    if not names or len(names) != len(groups) or len(set(names)) != len(names):
        raise ValueError("Chemical similarity requires an exact named feature schema.")
    mask = np.asarray([
        group in _STATIC_GROUPS and not name.startswith(("proc:", "proc_raw:", "proc_int:", "perlig_", "inv_num_", "inventory_"))
        and name != "mod_equivalents"
        for name, group in zip(names, groups)
    ], dtype=bool)
    if not mask.any():
        raise ValueError("Schema contains no identified dose-independent chemistry features.")
    return mask


def chemistry_cosine_similarities(target, training, chemistry_mask):
    """Fixed-mask cosine, including zero bits and train-median missing-value fill.

    Raw descriptor units are retained. This is a descriptive representation
    comparison, with no error calibration or prediction-reliability threshold.

    Keep the raw matrix borrowed, including read-only float32 memory maps.
    Owned float64 matrices contain at most 128 selected columns for medians
    or 8 training rows for cosine evaluation. The row norm also allocates a
    same-sized square buffer. No full training-width dtype conversion occurs.
    Fortran-order batches retain the dense implementation's norm reduction
    layout; BLAS dot products can differ at floating-point rounding precision
    when the matrix row count changes.
    """
    target = np.asarray(target, dtype=float).reshape(-1)
    training = np.asarray(training)
    mask = np.asarray(chemistry_mask, dtype=bool)
    if training.ndim != 2 or target.shape != (training.shape[1],) or mask.shape != target.shape:
        raise ValueError("Target, training matrix, and chemical mask must share an exact schema.")
    if not mask.any() or len(training) == 0:
        raise ValueError("Chemical similarity requires nonempty training rows and selected features.")
    selected = np.flatnonzero(mask)
    vector = np.array(target[mask], copy=True)
    if np.isinf(vector).any():
        raise ValueError("Infinite chemical descriptors are invalid.")

    fill = np.empty(len(selected), dtype=float)
    for start in range(0, len(selected), _MEDIAN_BLOCK_COLUMNS):
        stop = min(start + _MEDIAN_BLOCK_COLUMNS, len(selected))
        # Advanced column indexing owns its result. Conversion and median
        # partitioning therefore touch only this block, never the input map.
        block = np.asarray(training[:, selected[start:stop]], dtype=float, order="F")
        if np.isinf(block).any():
            raise ValueError("Infinite chemical descriptors are invalid.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fill[start:stop] = np.nanmedian(block, axis=0, overwrite_input=True)
        del block
    fill[~np.isfinite(fill)] = 0.0
    np.copyto(vector, fill, where=np.isnan(vector))
    target_norm = np.linalg.norm(vector)
    result = np.empty(len(training), dtype=float)
    for start in range(0, len(training), _COSINE_BATCH_ROWS):
        stop = min(start + _COSINE_BATCH_ROWS, len(training))
        block = np.asarray(training[start:stop, selected], dtype=float, order="F")
        np.copyto(block, fill, where=np.isnan(block))
        if len(training) > 1 and len(block) == 1:
            # A single-row array is C-contiguous as well as F-contiguous.
            # The extra zero row keeps its norm on the original strided-axis
            # reduction path instead of switching to contiguous pairwise sum.
            padded = np.zeros((2, len(selected)), dtype=float, order="F")
            padded[0] = block[0]
            block = padded
            del padded
        train_norm = np.linalg.norm(block, axis=1)
        denominator = target_norm * train_norm
        similarities = np.clip(np.divide(block @ vector, denominator,
            out=np.zeros(len(block), dtype=float), where=denominator > 0.0), -1.0, 1.0)
        result[start:stop] = similarities[:stop - start]
        # Release each owned row matrix before the next gather/conversion.
        del block
    return result
