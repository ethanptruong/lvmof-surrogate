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
    """
    target = np.asarray(target, dtype=float).reshape(-1)
    training = np.asarray(training, dtype=float)
    mask = np.asarray(chemistry_mask, dtype=bool)
    if training.ndim != 2 or target.shape != (training.shape[1],) or mask.shape != target.shape:
        raise ValueError("Target, training matrix, and chemical mask must share an exact schema.")
    if not mask.any() or len(training) == 0:
        raise ValueError("Chemical similarity requires nonempty training rows and selected features.")
    train = np.array(training[:, mask], copy=True)
    vector = np.array(target[mask], copy=True)
    if np.isinf(train).any() or np.isinf(vector).any():
        raise ValueError("Infinite chemical descriptors are invalid.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fill = np.nanmedian(train, axis=0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    train = np.where(np.isnan(train), fill, train)
    vector = np.where(np.isnan(vector), fill, vector)
    target_norm = np.linalg.norm(vector)
    train_norm = np.linalg.norm(train, axis=1)
    denominator = target_norm * train_norm
    return np.clip(np.divide(train @ vector, denominator,
                             out=np.zeros(len(train), dtype=float), where=denominator > 0.0), -1.0, 1.0)
