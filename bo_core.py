"""
bo_core.py - Bayesian Optimization components for the LVMOF-Surrogate pipeline.

Classes:
  SolventMixer           - COSMO property vectors for binary solvent mixtures
  SearchSpace            - LHS candidate generation over continuous + discrete params
  RegressionSurrogate    - wraps RF/XGB regressor, exposes (mu, sigma)
  XGBoostBootstrapEnsemble - M bootstrap XGB regressors for uncertainty
  OrdinalBOObjective     - raw 0-9 pxrd_score objective, LFBO label generation
  EIAcquisition          - Expected Improvement
  LFBOAcquisition        - LFBO-EI classifier (Song et al.)
  _consensus_acquisition - EI ∩ LFBO rank-intersection; falls back to LFBO
  ThompsonSamplingAcquisition - sample from RF tree ensemble
  BatchSelector          - constant_liar and kriging_believer
  CandidateFeaturizer    - fixed chemistry + process params → full feature matrix
  BOLoop                 - simulation, recommendation, and batch modes
  BOCheckpointer         - save/load BO state
"""

import os
import errno
import shutil
import tempfile
import warnings
from itertools import combinations

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import StratifiedShuffleSplit, GroupShuffleSplit
from xgboost import XGBClassifier, XGBRegressor

from config import (
    RANDOM_STATE,
    BO_LFBO_GAMMA,
    BO_EI_XI,
    BO_N_ITERATIONS,
    BO_BATCH_SIZE,
    BO_INIT_FRACTION,
    BO_CHECKPOINT_DIR,
    BO_EPSILON_GREEDY,
    BO_N_LHS_SAMPLES,
    BO_BOOTSTRAP_M,
    BO_CONTROLLABLE_PARAMS,
    BO_OPTIONAL_PARAMS,
    BO_LINKER_CONC_CLIP_PERCENTILES,
    BO_LOG_SCALE_PARAMS,
    TOTAL_VOLUME_ML,
    XGB_FIXED,
    BO_LFBO_ADAPTIVE_GAMMA,
    BO_CLUSTER_DIV_LAMBDA,
    BO_TAIL_WEIGHT_ENABLED,
    BO_TAIL_WEIGHT_THRESHOLD,
    BO_TAIL_WEIGHT_ALPHA,
    BO_TAIL_WEIGHT_MIN_FREQ,
)
from cosmo_features import (
    load_cosmo_index,
    load_sigma_profile,
    compute_sigma_moments,
    CosmoMixer,
)


# Keep small runs in RAM. Wide candidate pools use an anonymous disk-backed
# array so the kernel can reclaim their pages while the model is running.
# This changes storage only, never the candidate count, dtype, or row order.
_MATRIX_RAM_LIMIT_BYTES = 64 * 1024 * 1024
_PREDICTION_BATCH_ROWS = 256
_RAW_FEATURE_BATCH_BYTES = 64 * 1024 * 1024


def _bounded_empty(shape, dtype=float):
    dtype = np.dtype(dtype)
    n_bytes = int(np.prod(shape)) * dtype.itemsize
    if n_bytes <= _MATRIX_RAM_LIMIT_BYTES:
        return np.empty(shape, dtype=dtype)

    scratch_dir = os.environ.get("COMPASS_SCRATCH_DIR") or tempfile.gettempdir()
    os.makedirs(scratch_dir, exist_ok=True)
    available = shutil.disk_usage(scratch_dir).free
    reserve = 64 * 1024 * 1024
    if available < n_bytes + reserve:
        raise OSError(
            "Insufficient temporary disk space for the full candidate pool: "
            f"need {n_bytes + reserve:,} bytes including reserve, "
            f"available {available:,}."
        )
    # TemporaryFile is unlinked on Unix. Its mapping stays valid after the
    # descriptor closes and is removed automatically even if a worker dies.
    with tempfile.TemporaryFile(prefix="compass-matrix-", dir=scratch_dir) as fh:
        fh.truncate(n_bytes)
        if hasattr(os, "posix_fallocate"):
            try:
                os.posix_fallocate(fh.fileno(), 0, n_bytes)
            except OSError as exc:
                if exc.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                    raise
        return np.memmap(fh, mode="r+", dtype=dtype, shape=shape)


def _row_slice(X, start, stop):
    return X.iloc[start:stop] if hasattr(X, "iloc") else X[start:stop]


def _raw_feature_batch_rows(X):
    """Size raw inference blocks without materializing a lazy input matrix.

    Budget at least float64 bytes per element because scientific transforms
    convert raw numeric inputs to that dtype. Compact classifier prediction
    retains its separate 256-row batching policy.
    """
    shape = getattr(X, "shape", ())
    if len(shape) != 2 or shape[1] <= 0 or len(X) == 0:
        # Leave empty and malformed feature validation to the fitted pipeline,
        # preserving its established errors and empty-prediction behavior.
        return _PREDICTION_BATCH_ROWS
    itemsize = max(np.dtype(float).itemsize,
                   np.dtype(getattr(X, "dtype", float)).itemsize)
    row_bytes = int(shape[1]) * itemsize
    if row_bytes > _RAW_FEATURE_BATCH_BYTES:
        raise MemoryError("One complete raw feature row exceeds the 64 MiB inference workset.")
    if min(len(X), _PREDICTION_BATCH_ROWS) * row_bytes <= _RAW_FEATURE_BATCH_BYTES:
        return _PREDICTION_BATCH_ROWS
    return min(_PREDICTION_BATCH_ROWS, _RAW_FEATURE_BATCH_BYTES // row_bytes)


def _log_acquisition_phase(phase, shape):
    """Emit coarse resource markers without input structures or source text."""
    import time
    try:
        import resource
        peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        with open("/proc/self/statm", encoding="ascii") as fh:
            resident_pages = int(fh.read().split()[1])
        rss_mib = resident_pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 ** 2)
        usage = f" rss_mib={rss_mib:.1f} peak_mib={peak_mib:.1f}"
    except (ImportError, OSError, ValueError, IndexError):
        usage = ""
    print(f"[recommend_resource] time={time.time():.3f} phase={phase}"
          f"{usage} rows={shape[0]} columns={shape[1]}", flush=True)


def _log_acquisition_labels(mode, labels, tau, gamma, *, fallback_ei):
    """Record label counts and the effective EI branch in the private job log."""
    print(f"[acquisition_labels] mode={mode} observed_rows={len(labels)}"
          f" positive_rows={int(labels.sum())} tau={float(tau):.12g}"
          f" gamma={float(gamma):.12g} fallback_ei={int(fallback_ei)}",
          flush=True)


def _predict_positive_probability(classifier, X, positive_index):
    values = np.empty(len(X), dtype=float)
    for start in range(0, len(X), _PREDICTION_BATCH_ROWS):
        stop = min(start + _PREDICTION_BATCH_ROWS, len(X))
        values[start:stop] = classifier.predict_proba(
            _row_slice(X, start, stop)
        )[:, positive_index]
    return values


def _transform_candidate_matrix(surrogate, X):
    """Transform a pool once without retaining full-width intermediates."""
    if len(X) == 0:
        return surrogate._transform_features(_row_slice(X, 0, 0))
    transformed = None
    batch_rows = _raw_feature_batch_rows(X)
    for start in range(0, len(X), batch_rows):
        stop = min(start + batch_rows, len(X))
        batch = surrogate._transform_features(_row_slice(X, start, stop))
        if transformed is None:
            transformed = _bounded_empty((len(X), batch.shape[1]), batch.dtype)
        transformed[start:stop] = batch
    if isinstance(transformed, np.memmap):
        transformed.flush()
    return transformed


# ---
# Phosphine-based stoichiometric ratio
# ---
def count_phosphines(smiles):
    """Count phosphorus atoms in a SMILES string.

    Uses sanitize=False as fallback so organometallic SMILES
    (Rh, Ir, Pd complexes) that fail RDKit valence checks can
    still be atom-counted.
    """
    from rdkit import Chem
    if not smiles or (isinstance(smiles, float) and np.isnan(smiles)):
        return 0
    smi = str(smiles).strip()
    if not smi:
        return 0
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        mol = Chem.MolFromSmiles(smi, sanitize=False)
    if mol is None:
        return 0
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 15)


def compute_stoichiometric_ratio(precursor_smi, linker_smi):
    """Compute metal/linker molar ratio from phosphine counts.

    ratio = P_count(linker) / P_count(precursor)

    If the linker has 4 phosphines and the precursor has 2, the ratio
    is 2 - meaning 2 mol metal per 1 mol linker are needed to satisfy
    all phosphine binding sites.

    Returns the ratio (float), or None if either molecule has 0
    phosphines (e.g. metal salts without phosphine ligands).
    """
    p_precursor = count_phosphines(precursor_smi)
    p_linker = count_phosphines(linker_smi)
    if p_precursor > 0 and p_linker > 0:
        return p_linker / p_precursor
    return None


# ---
# SolventMixer
# ---
class SolventMixer:
    """Compute COSMO property vectors for any binary solvent mixture.

    Reuses cosmo_features.py functions for sigma profile loading and moment
    computation.  For mixtures, linearly interpolates sigma profiles by
    mole fraction (Vcosmo-based proxy).
    """

    PURE_SOLVENTS = [
        "DICHLOROMETHANE", "TOLUENE", "TETRAHYDROFURAN",
        "N,N-DIMETHYLFORMAMIDE", "CHLOROFORM", "BENZENE",
        "ACETONITRILE", "ETHANOL",
    ]

    RATIOS = [(1, 0), (1, 1), (1, 2), (1, 3), (1, 4)]

    def __init__(self, index_path, cosmo_folder):
        self.index_map, self.bp_map, self.vcosmo_map, self.lnpvap_map = (
            load_cosmo_index(index_path)
        )
        self.profiles = {}
        for name in self.PURE_SOLVENTS:
            idx = self.index_map.get(name)
            if idx is not None:
                prof = load_sigma_profile(idx, cosmo_folder)
                if prof is not None:
                    self.profiles[name] = prof

    def get_cosmo_vector(self, solvent_a, solvent_b=None, ratio=(1, 0)):
        """Return full COSMO property dict for a (possibly mixed) solvent."""
        if solvent_b is None or ratio == (1, 0):
            prof = self.profiles[solvent_a]
            moments = compute_sigma_moments(
                prof["sigma"].values, prof["area"].values
            )
            moments["Mix_Vcosmo"] = self.vcosmo_map.get(solvent_a, np.nan)
            moments["Mix_lnPvap"] = self.lnpvap_map.get(solvent_a, np.nan)
            moments["solvent_1"] = solvent_a
            moments["solvent_2"] = None
            moments["ratio"] = ratio
            vol_a, vol_b = ratio
            moments["solvent_1_fraction"] = 1.0
            moments["solvent_2_fraction"] = 0.0
            return moments

        vol_a, vol_b = ratio
        total = vol_a + vol_b

        vc_a = self.vcosmo_map.get(solvent_a, 1.0)
        vc_b = self.vcosmo_map.get(solvent_b, 1.0)
        proxy_a = (vol_a / total) / vc_a
        proxy_b = (vol_b / total) / vc_b
        frac_a = proxy_a / (proxy_a + proxy_b)
        frac_b = 1.0 - frac_a

        mix_area = (
            frac_a * self.profiles[solvent_a]["area"].values
            + frac_b * self.profiles[solvent_b]["area"].values
        )
        sigma_axis = self.profiles[solvent_a]["sigma"].values

        moments = compute_sigma_moments(sigma_axis, mix_area)
        moments["Mix_Vcosmo"] = (
            frac_a * self.vcosmo_map.get(solvent_a, 0.0)
            + frac_b * self.vcosmo_map.get(solvent_b, 0.0)
        )
        moments["Mix_lnPvap"] = (
            frac_a * self.lnpvap_map.get(solvent_a, 0.0)
            + frac_b * self.lnpvap_map.get(solvent_b, 0.0)
        )
        moments["solvent_1"] = solvent_a
        moments["solvent_2"] = solvent_b
        moments["ratio"] = ratio
        moments["solvent_1_fraction"] = vol_a / total
        moments["solvent_2_fraction"] = vol_b / total
        return moments

    def enumerate_all(self):
        """Generate all ~204 solvent compositions with precomputed COSMO vectors."""
        compositions = []
        available = [s for s in self.PURE_SOLVENTS if s in self.profiles]

        # Pure solvents
        for solvent in available:
            compositions.append(self.get_cosmo_vector(solvent))

        # Binary mixtures
        for a, b in combinations(available, 2):
            for ratio in self.RATIOS[1:]:  # skip (1,0) = pure
                compositions.append(self.get_cosmo_vector(a, b, ratio))
                # Reversed order for asymmetric ratios
                if ratio[0] != ratio[1]:
                    compositions.append(self.get_cosmo_vector(b, a, ratio))

        return compositions


# ---
# Leakage-free chemistry groups for BO evaluation
# ---

def compute_chemistry_groups(df, linker_col="smiles_linker_1", min_group_size=None):
    """Canonical precursor/two-linker groups, with no outcome-dependent merging."""
    from scientific_contracts import canonical_chemistry_groups
    if linker_col != "smiles_linker_1":
        raise ValueError("Chemical grouping requires the declared precursor/two-linker schema.")
    groups, identities = canonical_chemistry_groups(df)
    names = [f"chemistry_group_{index}" for index in range(len(identities))]
    return groups, names


# ---
# SearchSpace
# ---
class SearchSpace:
    """Generate candidate parameter sets: LHS over continuous params × solvent pairs.

    phi_1 (solvent_1 volume fraction) is now a continuous BO parameter in the LHS;
    the solvent_mixer is used only to enumerate (sol1, sol2) pairs whose COSMO
    features are computed on-the-fly by CandidateFeaturizer.

    By default (observed_pairs_only=False) the search space includes every
    single-solvent option and every binary combination that can be formed from
    the individual solvents the lab has ever used, as long as both solvents have
    COSMO profiles.  Pass observed_pairs_only=True to restrict candidates to
    exactly the (sol1, sol2) co-occurrences seen in the training data.
    """

    def __init__(self, train_df=None, solvent_mixer=None, extra_params=None,
                 observed_pairs_only=False,
                 linker_umol_bounds=None, total_volume_ml=None):
        all_params = dict(BO_CONTROLLABLE_PARAMS)
        if extra_params:
            all_params.update(extra_params)

        self.bounds = {}
        for param, static_bounds in all_params.items():
            if static_bounds is None and train_df is not None:
                lo_pct, hi_pct = BO_LINKER_CONC_CLIP_PERCENTILES
                vals = train_df[param].dropna()
                self.bounds[param] = (
                    float(np.percentile(vals, lo_pct)),
                    float(np.percentile(vals, hi_pct)),
                )
            elif static_bounds is not None:
                self.bounds[param] = static_bounds
            else:
                self.bounds[param] = (1.0, 100.0)  # fallback

        # Intersect linker_conc bounds with the µmol hard constraint BEFORE LHS
        # sampling so the LHS distribution isn't distorted by a post-hoc clip.
        if (linker_umol_bounds is not None and total_volume_ml
                and total_volume_ml > 0 and "linker_conc" in self.bounds):
            umol_lo, umol_hi = linker_umol_bounds
            conc_lo_umol = float(umol_lo) / float(total_volume_ml)
            conc_hi_umol = float(umol_hi) / float(total_volume_ml)
            pct_lo, pct_hi = self.bounds["linker_conc"]
            new_lo = max(pct_lo, conc_lo_umol)
            new_hi = min(pct_hi, conc_hi_umol)
            if new_hi <= new_lo:
                print(f"  [SearchSpace] WARNING: linker µmol bounds "
                      f"[{umol_lo:.1f},{umol_hi:.1f}] at V={total_volume_ml} mL "
                      f"are incompatible with data percentile bounds "
                      f"[{pct_lo:.3g},{pct_hi:.3g}] - keeping µmol-derived bounds.")
                new_lo, new_hi = conc_lo_umol, conc_hi_umol
            if (new_lo, new_hi) != (pct_lo, pct_hi):
                print(f"  [SearchSpace] linker_conc bounds tightened from "
                      f"[{pct_lo:.3g},{pct_hi:.3g}] to [{new_lo:.3g},{new_hi:.3g}] "
                      f"(µmol constraint [{umol_lo:.1f},{umol_hi:.1f}] / "
                      f"V={total_volume_ml} mL).")
            self.bounds["linker_conc"] = (new_lo, new_hi)

        self.solvent_mixer = solvent_mixer
        if solvent_mixer is not None and train_df is not None:
            if observed_pairs_only:
                self.solvent_pairs = self._enumerate_observed_pairs(train_df, solvent_mixer)
            else:
                self.solvent_pairs = self._enumerate_all_pairs(train_df, solvent_mixer)
        else:
            self.solvent_pairs = [{"solvent_1": "", "solvent_2": ""}]

    def _enumerate_all_pairs(self, train_df, solvent_mixer):
        """All single-solvent + binary combinations from individually-used solvents.

        Any solvent seen in any column of train_df that also has a COSMO profile
        is included.  Binary pairs are formed as all unordered combinations of
        those solvents (sol1 < sol2 alphabetically to avoid duplicates).
        """
        import itertools
        solvents = sorted(solvent_mixer.available_solvents_from_df(train_df))
        if not solvents:
            return [{"solvent_1": "", "solvent_2": ""}]
        pairs = [{"solvent_1": s, "solvent_2": ""} for s in solvents]
        for s1, s2 in itertools.combinations(solvents, 2):
            pairs.append({"solvent_1": s1, "solvent_2": s2})
        print(f"  [SearchSpace] {len(solvents)} lab solvents → "
              f"{len(solvents)} single + {len(pairs) - len(solvents)} binary = "
              f"{len(pairs)} solvent combinations")
        return pairs

    def _enumerate_observed_pairs(self, train_df, solvent_mixer):
        """Build unique (sol1, sol2) pairs observed together in training data."""
        available = set(solvent_mixer.available_solvents_from_df(train_df))
        seen = set()
        pairs = []
        for _, row in train_df.iterrows():
            sol1 = str(row.get("solvent_1", "")).strip().upper()
            sol2 = str(row.get("solvent_2", "")).strip().upper()
            if sol2 in ("", "NAN", "NONE"):
                sol2 = ""
            if not sol1 or sol1 not in available:
                continue
            if sol2 and sol2 not in available:
                sol2 = ""
            key = (sol1, sol2)
            if key not in seen:
                seen.add(key)
                pairs.append({"solvent_1": sol1, "solvent_2": sol2})
        return pairs if pairs else [{"solvent_1": "", "solvent_2": ""}]

    def generate_lhs_candidates(self, n_samples=BO_N_LHS_SAMPLES, seed=RANDOM_STATE,
                                override_bounds=None):
        """Generate LHS candidates over continuous params × solvent pairs.

        phi_1 is sampled as a continuous variable in the LHS alongside other
        process parameters; it is NOT fixed per solvent pair.

        Parameters
        ---
        override_bounds : dict or None - param → (lo, hi) to use instead of
            self.bounds (e.g. trust region bounds).  Any param not in
            override_bounds falls back to self.bounds.
        """
        rng = np.random.RandomState(seed)
        n_params = len(self.bounds)

        # Resolve effective bounds (trust region overrides where provided)
        effective_bounds = {}
        for param, full_bound in self.bounds.items():
            if override_bounds is not None and param in override_bounds:
                effective_bounds[param] = override_bounds[param]
            else:
                effective_bounds[param] = full_bound

        # Simple LHS
        lhs_samples = np.zeros((n_samples, n_params))
        for j in range(n_params):
            perm = rng.permutation(n_samples)
            lhs_samples[:, j] = (perm + rng.uniform(size=n_samples)) / n_samples

        # Scale to effective bounds
        param_names = list(self.bounds.keys())
        candidates = {}
        for j, param in enumerate(param_names):
            lo, hi = effective_bounds[param]
            if param in BO_LOG_SCALE_PARAMS and lo > 0 and hi > 0:
                candidates[param] = np.exp(
                    lhs_samples[:, j] * (np.log(hi) - np.log(lo)) + np.log(lo)
                )
            else:
                candidates[param] = lhs_samples[:, j] * (hi - lo) + lo

        lhs_df = pd.DataFrame(candidates)

        # Cross LHS samples with solvent pairs
        all_candidates = []
        for pair in self.solvent_pairs:
            chunk = lhs_df.copy()
            chunk["solvent_1"] = pair["solvent_1"]
            chunk["solvent_2"] = pair["solvent_2"]
            all_candidates.append(chunk)

        return pd.concat(all_candidates, ignore_index=True)


# ---
# Tail-reweighted sample weights
# ---
def _compute_tail_weights(y, threshold=None, alpha=None, min_freq=None):
    """Inverse-frequency sample weights that up-weight rare high-y rows.

    The raw pxrd_score distribution is skewed toward 0-3, but BO only cares
    about distinguishing the 7-9 region.  Standard MSE regression lets the
    0-3 mass dominate the loss; weighting tail rows by the inverse of their
    frequency refocuses surrogate capacity on the crystallinity-hit region.

    Rows with y >= threshold are weighted by (1 / freq_of_their_bin) ** alpha.
    Rows below threshold get weight 1.  Weights are renormalized so their
    mean is 1, preserving the effective learning-rate / regularization scale.

    Parameters
    ---
    y : array-like of floats (raw pxrd_score, 0-9)
    threshold, alpha, min_freq : overrides for config defaults.

    Returns
    ---
    np.ndarray of sample weights, same length as y, mean ~ 1.
    """
    if threshold is None:
        threshold = BO_TAIL_WEIGHT_THRESHOLD
    if alpha is None:
        alpha = BO_TAIL_WEIGHT_ALPHA
    if min_freq is None:
        min_freq = BO_TAIL_WEIGHT_MIN_FREQ

    y = np.asarray(y, dtype=float)
    n = len(y)
    if n == 0 or alpha <= 0:
        return np.ones(n, dtype=float)

    # Bin into integer pxrd_score slots 0..10 (11 bins covers 0-9 with headroom)
    bins = np.clip(np.round(y).astype(int), 0, 10)
    counts = np.bincount(bins, minlength=11).astype(float)
    freq = counts[bins] / float(n)
    freq = np.clip(freq, min_freq, None)

    w = np.where(y >= threshold, (1.0 / freq) ** alpha, 1.0)
    mean_w = float(w.mean()) if w.mean() > 0 else 1.0
    return w / mean_w


# ---
# RegressionSurrogate
# ---
class RegressionSurrogate:
    """Wraps a fitted regression pipeline, exposes (mu, sigma) predictions.

    For RF: inter-tree variance (SMAC approach).
    For XGB: uses XGBoostBootstrapEnsemble externally.

    Sigma calibration
    ---
    Raw inter-tree / bootstrap variance systematically underestimates true
    predictive uncertainty (captures epistemic but not aleatoric variance).
    On first fit, K-fold CV estimates a multiplicative scaling factor so that
    z = (y - mu) / (sigma * scale) ~ N(0, 1), which EI assumes.
    """

    def __init__(self, pipeline, model_type="rf", *, calibration_mode="group", calibration_folds=5):
        if calibration_mode not in ("group", "row", "disabled"):
            raise ValueError("Calibration mode must be group, row, or disabled.")
        self.pipeline = pipeline
        self.model_type = model_type
        self.bootstrap_ensemble = None
        self.sigma_scale_ = None
        self.calibration_mode = calibration_mode
        self.calibration_folds = int(calibration_folds)
        if self.calibration_folds < 2:
            raise ValueError("At least two calibration folds are required.")
        self.calibration_ = {"status": "unavailable", "reason": "not_fitted", "scale": None,
                             "quantity": "ensemble_spread", "coverage_guarantee": False}
        self.calibration_status_ = "unavailable"
        self.use_tail_weights = True

    def _tail_weights_for(self, y):
        """Return sample_weight array for raw y, or None if disabled."""
        if not (self.use_tail_weights and BO_TAIL_WEIGHT_ENABLED
                and BO_TAIL_WEIGHT_ALPHA > 0):
            return None
        return _compute_tail_weights(y)

    def _regressor_step_name(self):
        """Name of the final pipeline step - used to route sample_weight."""
        return self.pipeline.steps[-1][0]

    def fit(self, X, y, *, groups=None, calibrate=True):
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or len(y) != len(X) or not len(y) or not np.isfinite(y).all():
            raise ValueError("Regression observations must be finite and aligned with feature rows.")
        if groups is not None and len(groups) != len(y):
            raise ValueError("Calibration groups must align with training observations.")
        self.sigma_scale_ = None
        self.calibration_ = {"status": "unavailable", "reason": "calibration_disabled", "scale": None,
                             "quantity": "ensemble_spread", "coverage_guarantee": False}
        self.calibration_status_ = "unavailable"
        weights = self._tail_weights_for(y)
        fit_kwargs = {} if weights is None else {self._regressor_step_name() + "__sample_weight": weights}
        self.pipeline.fit(X, y, **fit_kwargs)
        if self.bootstrap_ensemble is not None:
            self.bootstrap_ensemble.fit(self._transform_features(X), y, sample_weight=weights)
        if calibrate and self.calibration_mode != "disabled":
            self._calibrate_sigma(X, y, self.calibration_folds, groups=groups)
        return self

    # -- sigma calibration ---


    def _calibration_targets(self, y, train_indices, validation_indices):
        return y[train_indices], y[validation_indices]

    def _calibrate_sigma(self, X, y, n_splits=5, *, groups=None):
        """Estimate a spread correction with explicit failure and split metadata.

        RMS standardized residuals retain bias. The resulting calibration-fit
        coverage is descriptive and does not constitute independent validation.
        """
        from sklearn.model_selection import KFold, GroupKFold
        from uncertainty_calibration import summarize_spread_calibration
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.sigma_scale_ = None
        split_kind = "held_out_chemistry_groups" if self.calibration_mode == "group" else "shuffled_rows_within_observed_population"
        unavailable = {"status": "unavailable", "scale": None, "quantity": "ensemble_spread",
                       "coverage_guarantee": False, "split_kind": split_kind, "n_calibration": 0}
        if groups is not None:
            groups = np.asarray(groups)
            if groups.ndim != 1 or len(groups) != len(y) or pd.isna(groups).any():
                raise ValueError("Calibration needs one nonmissing chemical group per row.")
        if self.calibration_mode == "group":
            if groups is None:
                self.calibration_ = {**unavailable, "reason": "group_labels_required"}
                self.calibration_status_ = "unavailable"
                return
            count = len(np.unique(groups))
            if count < 2:
                self.calibration_ = {**unavailable, "reason": "fewer_than_two_chemistry_groups"}
                self.calibration_status_ = "unavailable"
                return
            splitter = GroupKFold(n_splits=min(int(n_splits), count))
            splits = splitter.split(X, y, groups)
        else:
            if len(y) < 2:
                self.calibration_ = {**unavailable, "reason": "insufficient_training_rows"}
                self.calibration_status_ = "unavailable"
                return
            splitter = KFold(n_splits=min(int(n_splits), len(y)), shuffle=True, random_state=RANDOM_STATE)
            splits = splitter.split(X, y)
        observed, means, spreads = [], [], []
        failures = []
        fold_records = []
        for train_indices, validation_indices in splits:
            try:
                training_y, validation_y = self._calibration_targets(y, train_indices, validation_indices)
                pipeline = clone(self.pipeline)
                weights = self._tail_weights_for(training_y)
                options = {} if weights is None else {self._regressor_step_name() + "__sample_weight": weights}
                pipeline.fit(X[train_indices], training_y, **options)
                validation_X = X[validation_indices]
                train_X = X[train_indices]
                regressor = pipeline.steps[-1][1]
                for _, step in pipeline.steps[:-1]:
                    validation_X = step.transform(validation_X)
                    train_X = step.transform(train_X)
                if self.model_type == "rf" and hasattr(regressor, "estimators_"):
                    predictions = np.asarray([t.predict(validation_X) for t in regressor.estimators_])
                    mean, spread = predictions.mean(axis=0), predictions.std(axis=0)
                elif self.model_type == "xgb" and self.bootstrap_ensemble is not None:
                    bootstrap = XGBoostBootstrapEnsemble(self.bootstrap_ensemble.base_params,
                        M=self.bootstrap_ensemble.M, random_state=self.bootstrap_ensemble.random_state)
                    bootstrap.fit(train_X, training_y, sample_weight=weights)
                    mean, spread = bootstrap.predict(validation_X)
                else:
                    raise ValueError("Configured model has no ensemble-spread estimator.")
                observed.extend(np.asarray(validation_y, dtype=float).tolist())
                means.extend(np.asarray(mean, dtype=float).tolist())
                spreads.extend(np.asarray(spread, dtype=float).tolist())
                record = {"train_rows": int(len(train_indices)), "validation_rows": int(len(validation_indices))}
                if groups is not None:
                    overlap = np.intersect1d(groups[train_indices], groups[validation_indices])
                    record["overlapping_groups"] = int(len(overlap))
                    if self.calibration_mode == "group" and len(overlap):
                        raise RuntimeError("Calibration group leakage detected.")
                fold_records.append(record)
            except Exception as exc:
                failures.append(type(exc).__name__)
        self.calibration_ = summarize_spread_calibration(
            observed, means, spreads, split_kind=split_kind,
            failed_folds=len(failures), expected_rows=len(y))
        self.calibration_["folds"] = fold_records
        self.calibration_["fold_error_types"] = sorted(set(failures))
        self.calibration_status_ = self.calibration_["status"]
        if self.calibration_status_ == "estimated":
            self.sigma_scale_ = float(self.calibration_["scale"])
        print(f"[Surrogate] spread calibration status={self.calibration_status_} "
              f"n={len(observed)} failed_folds={len(failures)}")

    # -- core methods ---

    def _get_regressor(self):
        """Extract the final regressor from the pipeline."""
        for name, step in reversed(self.pipeline.steps):
            if isinstance(step, (RandomForestRegressor, XGBRegressor)):
                return step
        raise ValueError("No regressor found in pipeline")

    def _transform_features(self, X):
        """Transform X through all pipeline steps except the final regressor."""
        Xt = X
        for name, step in self.pipeline.steps:
            if isinstance(step, (RandomForestRegressor, XGBRegressor)):
                break
            Xt = step.transform(Xt)
        return Xt

    def predict(self, X):
        """Return (mu, sigma) without transforming the full pool at once.

        Every fitted preprocessing step acts independently on rows. Keep
        the same trees, bootstrap models, row order, and calibrated scale;
        only bound the temporary matrices used during inference. Raw blocks
        are capped by bytes as well as rows; compact inputs retain 256 rows.
        """
        n_rows = len(X)
        mu = None
        sigma = None
        reg = self._get_regressor()
        scale = self.sigma_scale_ if self.sigma_scale_ is not None else 1.0
        batch_rows = _raw_feature_batch_rows(X)

        for start in range(0, n_rows, batch_rows):
            stop = min(start + batch_rows, n_rows)
            X_batch = X.iloc[start:stop] if hasattr(X, "iloc") else X[start:stop]
            Xt = self._transform_features(X_batch)

            if self.model_type == "rf":
                # Inter-tree variance (SMAC, Hutter et al.). Keep the same
                # reduction as before to preserve mean/std numerics.
                predictions = np.array(
                    [tree.predict(Xt) for tree in reg.estimators_]
                )
                batch_mu = predictions.mean(axis=0)
                batch_sigma = predictions.std(axis=0)
            elif self.model_type == "xgb" and self.bootstrap_ensemble is not None:
                batch_mu, batch_sigma = self.bootstrap_ensemble.predict(Xt)
            else:
                batch_mu = reg.predict(Xt)
                batch_sigma = np.zeros_like(batch_mu)

            calibrated_sigma = batch_sigma * scale
            if mu is None:
                # XGBoost returns float32 while sklearn RF returns float64.
                # Preserve those dtypes as well as values: later acquisition
                # arithmetic must use the same precision as the full call.
                mu = np.empty(n_rows, dtype=np.asarray(batch_mu).dtype)
                sigma = np.empty(n_rows, dtype=np.asarray(calibrated_sigma).dtype)
            mu[start:stop] = batch_mu
            sigma[start:stop] = calibrated_sigma

        return ((np.empty(0, dtype=float), np.empty(0, dtype=float))
                if mu is None else (mu, sigma))

    def predict_mean(self, X):
        mu, _ = self.predict(X)
        return mu


class RankingRegressionSurrogate(RegressionSurrogate):
    """RF/XGB surrogate trained on rank-normalized targets.

    For ordinal objectives (0-9 pxrd_score), standard MSE regression treats
    all adjacent score gaps equally.  In reality the difference between
    score=8 and score=9 (rare highly-crystalline materials) matters far more
    than between score=1 and score=2.

    Rank normalization maps all scores to a uniform [0, 1] space so the
    surrogate focuses on *relative ordering* rather than exact magnitude.
    Acquisition functions then compute improvement in rank space, which
    directly reflects "find something better than current best."

    The raw_to_rank() method converts f_best from raw score space to rank
    space for use with the EI acquisition function.

    Reference: "Ranking over Regression for BO and Molecule Selection,"
               APL Machine Learning 3(3), 2024.
    """

    def __init__(self, pipeline, model_type="rf", **kwargs):
        super().__init__(pipeline, model_type, **kwargs)
        self._y_train_raw = None
        self.use_tail_weights = False


    @staticmethod
    def _rank_targets(y):
        from scipy.stats import rankdata
        y = np.asarray(y, dtype=float)
        return (rankdata(y, method="average") - 1.0) / max(len(y)-1, 1)


    @staticmethod
    def _training_cdf(values, training):
        ordered = np.sort(np.asarray(training, dtype=float))
        values = np.asarray(values, dtype=float)
        left = np.searchsorted(ordered, values, side="left")
        right = np.searchsorted(ordered, values, side="right")
        return np.clip((left + right - 1.0) / (2.0 * max(len(ordered)-1, 1)), 0.0, 1.0)

    def fit(self, X, y, *, groups=None, calibrate=True):
        self._y_train_raw = np.asarray(y, dtype=float).copy()
        if not np.isfinite(self._y_train_raw).all():
            raise ValueError("Rank targets must be finite.")
        return super().fit(X, self._rank_targets(y), groups=groups, calibrate=calibrate)



    def _calibration_targets(self, y, train_indices, validation_indices):
        raw = self._y_train_raw
        if raw is None:
            raise ValueError("Ranking calibration requires the original training outcomes.")
        train = raw[train_indices]
        return self._rank_targets(train), self._training_cdf(raw[validation_indices], train)

    def raw_to_rank(self, raw_score):
        if self._y_train_raw is None:
            raise ValueError("Ranking model must be fitted before mapping raw utility.")
        return float(self._training_cdf([raw_score], self._y_train_raw)[0])


# ---
# XGBoostBootstrapEnsemble
# ---
class XGBoostBootstrapEnsemble:
    """M bootstrap XGBoost regressors for uncertainty estimation.

    Inter-tree variance is invalid for boosting (trees are correlated),
    so we train M models on bootstrap samples (Hyperboost, Danjou et al.).
    """

    def __init__(self, base_params, M=BO_BOOTSTRAP_M, random_state=RANDOM_STATE):
        self.base_params = base_params
        self.M = M
        self.random_state = random_state
        self.models = []

    def fit(self, X, y, sample_weight=None):
        rng = np.random.RandomState(self.random_state)
        n = len(y)
        self.models = []
        xgb_reg_fixed = {k: v for k, v in XGB_FIXED.items() if k not in ("eval_metric", "random_state")}
        xgb_reg_fixed["eval_metric"] = "rmse"
        sw_arr = (np.asarray(sample_weight, dtype=float)
                  if sample_weight is not None else None)
        for i in range(self.M):
            idx = rng.choice(n, size=n, replace=True)
            model = XGBRegressor(
                **self.base_params,
                **xgb_reg_fixed,
                random_state=self.random_state + i,
            )
            X_boot = X[idx] if isinstance(X, np.ndarray) else X.iloc[idx]
            y_boot = y[idx]
            if sw_arr is not None:
                model.fit(X_boot, y_boot, sample_weight=sw_arr[idx])
            else:
                model.fit(X_boot, y_boot)
            self.models.append(model)
        return self

    def predict(self, X):
        preds = np.array([m.predict(X) for m in self.models])
        return preds.mean(axis=0), preds.std(axis=0)


# ---
# OrdinalBOObjective
# ---
class OrdinalBOObjective:
    """Raw 0-9 pxrd_score as BO objective + LFBO label generation."""

    def __init__(self, gamma=BO_LFBO_GAMMA):
        self.gamma = gamma


    def get_lfbo_training_design(self, y_observed):
        from lfbo_reference import published_lfbo_design
        return published_lfbo_design(y_observed, self.gamma)

    def get_lfbo_labels(self, y_observed):
        """Expanded labels/weights: positive copies followed by all negatives."""
        _, labels, weights, metadata = self.get_lfbo_training_design(y_observed)
        return labels, metadata["threshold"], weights

    @staticmethod
    def is_degenerate(labels):
        return len(np.unique(labels)) < 2


# ---
# Acquisition Functions
# ---
class EIAcquisition:
    """Expected Improvement using regression surrogate mean/variance."""

    def __init__(self, xi=BO_EI_XI):
        self.xi = float(xi)

    def score(self, mu, sigma, f_best):
        mu, sigma = np.broadcast_arrays(np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float))
        if not (np.isfinite(mu).all() and np.isfinite(sigma).all() and np.isfinite(f_best)):
            raise ValueError("EI requires finite means, spreads, and reference utility.")
        if (sigma < 0).any():
            raise ValueError("EI spread must be nonnegative.")
        improvement = mu - float(f_best) - self.xi
        result = np.maximum(improvement, 0.0)
        positive = sigma > 0.0
        z = np.divide(improvement, sigma, out=np.zeros_like(improvement), where=positive)
        result = np.where(positive, improvement * norm.cdf(z) + sigma * norm.pdf(z), result)
        return np.maximum(result, 0.0)


class LFBOAcquisition:
    """LFBO-EI acquisition function (Song et al., ICML 2022).

    Trains an RF classifier on binary labels z_i = I[y_i >= tau] with
    improvement weights max(y_i - tau, eps) for the positive class,
    recovering Expected Improvement from the density-ratio framework.

    adaptive_gamma
        When True, gamma anneals from gamma_init toward 0.10 as observations
        accumulate, focusing the elite threshold progressively on the top
        candidates rather than holding it fixed at the initial 25% quantile.
    """

    def __init__(self, gamma=BO_LFBO_GAMMA, random_state=RANDOM_STATE,
                 adaptive_gamma=BO_LFBO_ADAPTIVE_GAMMA, *,
                 representation="surrogate", zero_utility_policy="equal_priority"):
        if representation not in ("surrogate", "raw"):
            raise ValueError("LFBO representation must be 'surrogate' or explicit 'raw'.")
        if zero_utility_policy not in ("equal_priority", "ei"):
            raise ValueError("Unknown LFBO zero-utility policy.")
        self.gamma_init = float(gamma)
        self.random_state = int(random_state)
        self.adaptive_gamma = bool(adaptive_gamma)
        self.representation = representation
        self.zero_utility_policy = zero_utility_policy
        self.clf = RandomForestClassifier(n_estimators=100, max_depth=5,
                                          random_state=random_state, n_jobs=1)
        self.fallback_ei = EIAcquisition()
        self.metadata_ = {}
        self.effective_method_ = None
        self.fallback_reason_ = None

    # -- helpers ---

    def _gamma_t(self, n_observed):
        if not self.adaptive_gamma:
            return self.gamma_init
        return max(0.10, self.gamma_init / (1.0 + n_observed / 50.0))

    # -- main ---


    def _training_design(self, y_observed, gamma):
        from lfbo_reference import published_lfbo_design
        return published_lfbo_design(y_observed, gamma)


    def _method_name(self):
        return "lfbo"

    def score(self, X_observed, y_observed, X_candidates, surrogate=None, *, predictions=None):
        if len(X_observed) != len(y_observed):
            raise ValueError("LFBO features and observations must be aligned.")
        gamma = self._gamma_t(len(y_observed))
        indices, labels, sample_weight, design = self._training_design(y_observed, gamma)
        method = self._method_name()
        degenerate = len(np.unique(labels)) < 2
        use_ei = degenerate and self.zero_utility_policy == "ei"
        self.metadata_ = {
            **design, "requested_method": method, "effective_method": method,
            "status": "degenerate" if degenerate else "fitted",
            "degeneracy_reason": "no_positive_utility" if degenerate else None,
            "fallback_reason": None, "representation": self.representation,
            "random_seed": self.random_state, "zero_utility_policy": self.zero_utility_policy,
            "classifier": {"kind": "random_forest", "n_estimators": 100, "max_depth": 5, "n_jobs": 1},
            "score_semantics": "weighted_classifier_priority_not_success_probability",
        }
        self.effective_method_ = method
        self.fallback_reason_ = None
        observed_labels = (np.asarray(y_observed, dtype=float) >= design["threshold"] if method == "lfbo_legacy" else np.asarray(y_observed, dtype=float) > design["threshold"])
        _log_acquisition_labels(method, observed_labels, design["threshold"], gamma, fallback_ei=use_ei)
        if degenerate:
            if use_ei:
                if surrogate is None:
                    raise ValueError("Explicit EI fallback requires a fitted regression surrogate.")
                mu, sigma = surrogate.predict(X_candidates) if predictions is None else predictions
                best = float(np.max(y_observed))
                if isinstance(surrogate, RankingRegressionSurrogate):
                    best = surrogate.raw_to_rank(best)
                self.effective_method_ = "ei"
                self.fallback_reason_ = "explicit_zero_utility_policy"
                self.metadata_.update(effective_method="ei", fallback_reason=self.fallback_reason_)
                return self.fallback_ei.score(mu, sigma, best)
            self.metadata_["tie_policy"] = "seeded_selection_among_equal_priorities"
            return np.zeros(len(X_candidates), dtype=float)

        if self.representation == "surrogate":
            if surrogate is None or not callable(getattr(surrogate, "_transform_features", None)):
                raise ValueError("LFBO surrogate representation requires a fitted preprocessing pipeline.")
            observed = _transform_candidate_matrix(surrogate, X_observed)
            candidates = _transform_candidate_matrix(surrogate, X_candidates)
            self.metadata_["representation"] = "fitted_surrogate_feature_pipeline"
        else:
            observed, candidates = X_observed, X_candidates
            self.metadata_["representation"] = "explicit_raw_features"
        if observed.shape[1] != candidates.shape[1]:
            raise ValueError("LFBO observation and candidate representations disagree.")
        self.metadata_["input_columns"] = int(X_observed.shape[1])
        self.metadata_["classifier_columns"] = int(observed.shape[1])
        design_X = _bounded_empty((len(indices), observed.shape[1]), dtype=np.float32)
        for start in range(0, len(indices), _PREDICTION_BATCH_ROWS):
            stop = min(start + _PREDICTION_BATCH_ROWS, len(indices))
            block = observed.iloc[indices[start:stop]] if hasattr(observed, "iloc") else observed[indices[start:stop]]
            design_X[start:stop] = block
        if not np.isfinite(design_X).all():
            raise ValueError("LFBO requires finite transformed features.")
        _log_acquisition_phase("acquisition_classifier_fit", design_X.shape)
        self.clf.fit(design_X, labels, sample_weight=sample_weight)
        _log_acquisition_phase("acquisition_classifier_predict", candidates.shape)
        return _predict_positive_probability(self.clf, candidates, list(self.clf.classes_).index(1))



class LegacyLFBOAcquisition(LFBOAcquisition):
    """Named historical comparator. Not published LFBO-EI and never a default."""

    def __init__(self, gamma=BO_LFBO_GAMMA, random_state=RANDOM_STATE,
                 adaptive_gamma=BO_LFBO_ADAPTIVE_GAMMA, *, representation="raw"):
        super().__init__(gamma, random_state, adaptive_gamma,
                         representation=representation, zero_utility_policy="ei")

    def _method_name(self):
        return "lfbo_legacy"

    def _training_design(self, y_observed, gamma):
        y = np.asarray(y_observed, dtype=float)
        if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
            raise ValueError("Legacy LFBO requires finite observations.")
        tau = float(np.quantile(y, 1.0 - gamma))
        labels = (y >= tau).astype(int)
        weights = np.where(labels == 1, np.maximum(y - tau, 1e-6), 1.0)
        if labels.sum():
            weights = np.where(labels == 1, weights / weights[labels == 1].mean(), 1.0)
        metadata = {
            "formula_version": "compass-legacy-exclusive-negatives-epsilon-ties-v1",
            "utility": "historical_positive_improvement_with_epsilon",
            "threshold": tau, "gamma": float(gamma), "observed_rows": int(len(y)),
            "positive_rows": int(labels.sum()), "negative_reference_rows": int((labels == 0).sum()),
            "tie_policy": "positive_epsilon", "weight_normalization": "positive_class_mean_only",
        }
        return np.arange(len(y)), labels, weights, metadata

class LFBOSSLAcquisition:
    """Reserved experimental method, disabled until a versioned evaluation exists."""

    def __init__(self, *args, **kwargs):
        self.metadata_ = {
            "requested_method": "lfbo_ssl", "effective_method": None,
            "status": "disabled", "reason": "experimental_pseudo_label_policy_not_validated",
        }

    def score(self, *args, **kwargs):
        raise ValueError(
            "LFBO-SSL is disabled pending a separately versioned evaluation and "
            "a bounded total pseudo-label-weight policy. Select published LFBO."
        )


class ThompsonSamplingAcquisition:
    """Thompson Sampling: sample one tree from RF regressor ensemble."""

    def __init__(self, random_state=RANDOM_STATE):
        self.rng = np.random.RandomState(random_state)
        self.tree_index_ = None

    def score(self, surrogate, X_candidates, *, predictions=None):
        regressor = surrogate._get_regressor()
        if not isinstance(regressor, RandomForestRegressor) or not hasattr(regressor, "estimators_"):
            raise ValueError("Random-tree acquisition requires a fitted regression forest.")
        self.tree_index_ = int(self.rng.randint(len(regressor.estimators_)))
        tree = regressor.estimators_[self.tree_index_]
        result = np.empty(len(X_candidates), dtype=float)
        for start in range(0, len(X_candidates), _PREDICTION_BATCH_ROWS):
            stop = min(start + _PREDICTION_BATCH_ROWS, len(X_candidates))
            features = surrogate._transform_features(_row_slice(X_candidates, start, stop))
            result[start:stop] = tree.predict(features)
        return result


# ---
# BatchSelector
# ---
class BatchSelector:
    """Batch selection via Constant Liar, Kriging Believer, or Diverse Greedy."""

    # Process-parameter columns used for diversity distance.
    _PROC_COLS = ["temperature_k", "linker_conc", "equivalents", "metal_over_linker_ratio",
                  "reaction_hours", "total_solvent_volume_ml"]


    @staticmethod
    def _choose(scores, rng):
        finite = np.isfinite(scores)
        if not finite.any():
            raise ValueError("No remaining eligible unique candidate.")
        best = np.max(scores[finite])
        return int(rng.choice(np.flatnonzero(finite & (scores == best))))

    @staticmethod
    def diverse_greedy(surrogate, X_train, y_train, X_candidates, candidates_df,
                       acquisition_name, batch_size, diversity_lambda=.3, acq_vals=None, **acq_kwargs):
        from recipe_contract import canonical_mixture, physical_recipe_keys
        n = len(X_candidates)
        if not 0.0 <= float(diversity_lambda) <= 1.0 or int(batch_size) < 1:
            raise ValueError("Invalid diversity weight or batch size.")
        if acq_vals is None:
            acq_vals = _compute_acquisition(acquisition_name, surrogate, X_train, y_train, X_candidates, **acq_kwargs)
        acquisition = np.asarray(acq_vals, dtype=float)
        if acquisition.shape != (n,) or not np.isfinite(acquisition).all():
            raise ValueError("Batch acquisition values must be finite and aligned.")
        eligible = np.asarray(acq_kwargs.get("feasible_mask", np.ones(n, dtype=bool)), dtype=bool)
        if eligible.shape != (n,):
            raise ValueError("Candidate feasibility mask is misaligned.")
        if candidates_df is not None:
            if len(candidates_df) != n:
                raise ValueError("Recipe and feature rows are misaligned.")
            keys = physical_recipe_keys(candidates_df)
            columns = [c for c in BatchSelector._PROC_COLS if c in candidates_df]
            process = candidates_df[columns].to_numpy(dtype=float) if columns else np.zeros((n, 1))
            mixtures = []
            for _, row in candidates_df.iterrows():
                first, second, fraction = canonical_mixture(row["solvent_1"], row.get("solvent_2"), row.get("phi_1", 1.0))
                mixtures.append({first: fraction, **({second: 1.0-fraction} if second else {})})
        else:
            keys = np.asarray(acq_kwargs.get("recipe_keys", np.arange(n)), dtype=object)
            if surrogate is not None and callable(getattr(surrogate, "_transform_features", None)):
                process = _transform_candidate_matrix(surrogate, X_candidates)
            else:
                process = np.asarray(X_candidates, dtype=float)
            mixtures = None
        if len(np.unique(keys[eligible])) < int(batch_size):
            raise ValueError("Requested batch exceeds the number of eligible distinct recipes.")
        if not np.isfinite(process).all():
            raise ValueError("Diversity distances require finite transformed features.")
        lower = process.min(axis=0)
        scale = process.max(axis=0) - lower
        process = (process - lower) / np.where(scale > 0.0, scale, 1.0)
        width = max(1, process.shape[1])
        denominator = float(np.ptp(acquisition))
        normalized = (acquisition - acquisition.min()) / (denominator if denominator > 0 else 1.0)

        def distance(a, b):
            numeric = float(np.linalg.norm(process[a] - process[b]) / np.sqrt(width))
            if mixtures is None:
                return numeric
            components = set(mixtures[a]) | set(mixtures[b])
            composition = .5 * sum(abs(mixtures[a].get(s, 0)-mixtures[b].get(s, 0)) for s in components)
            return .5 * numeric + .5 * composition

        rng = np.random.RandomState(acq_kwargs.get("random_state", RANDOM_STATE))
        chosen, combined = [], np.full(n, np.nan)
        blocked = ~eligible.copy()
        for _ in range(int(batch_size)):
            if not chosen:
                scores = normalized.copy()
            else:
                diversity = np.asarray([min(distance(i, j) for j in chosen) for i in range(n)])
                scores = (1.0-diversity_lambda)*normalized + diversity_lambda*diversity
            scores[blocked] = -np.inf
            index = BatchSelector._choose(scores, rng)
            chosen.append(index)
            combined[index] = scores[index]
            blocked |= keys == keys[index]
        return chosen, combined


    @staticmethod
    def _fantasy(surrogate, X_train, y_train, X_candidates, acquisition_name,
                 batch_size, *, lie=None, **kwargs):
        import copy
        # Fantasy fitting must not mutate the scientific model used for displayed
        # predictions, explanations, or calibration diagnostics.
        working = copy.deepcopy(surrogate)
        X_aug = np.asarray(X_train, dtype=float).copy()
        y_aug = np.asarray(y_train, dtype=float).copy()
        keys = np.asarray(kwargs.get("recipe_keys", np.arange(len(X_candidates))), dtype=object)
        eligible = np.asarray(kwargs.get("feasible_mask", np.ones(len(X_candidates), dtype=bool)), dtype=bool)
        if keys.shape != (len(X_candidates),) or eligible.shape != keys.shape:
            raise ValueError("Fantasy batch recipe identifiers or constraints are misaligned.")
        if int(batch_size) > len(np.unique(keys[eligible])):
            raise ValueError("Requested fantasy batch exceeds distinct eligible recipes.")
        penalties = np.asarray(kwargs.get("feasibility_weights", np.ones(len(X_candidates))), dtype=float)
        if penalties.shape != keys.shape or not np.isfinite(penalties).all() or (penalties < 0).any():
            raise ValueError("Invalid recipe feasibility weights.")
        selected, blocked = [], ~eligible.copy()
        rng = np.random.RandomState(kwargs.get("random_state", RANDOM_STATE))
        trace = kwargs.get("batch_metadata")
        for step in range(int(batch_size)):
            local = dict(kwargs)
            report = {}
            local.update(metadata=report, random_state=int(kwargs.get("random_state", RANDOM_STATE))+step)
            # Precomputed predictions and a fitted classifier describe the
            # original observations, not the current fantasy training data.
            for stale in ("predictions", "lfbo_instance", "lfbo_ssl_instance"):
                local.pop(stale, None)
            scores = _compute_acquisition(acquisition_name, working, X_aug, y_aug, X_candidates, **local)
            scores = scores * penalties
            scores[blocked] = -np.inf
            index = BatchSelector._choose(scores, rng)
            selected.append(index)
            blocked |= keys == keys[index]
            new_X = np.asarray(_row_slice(X_candidates, index, index+1), dtype=float)
            if lie is None:
                value = float(working.predict_mean(new_X)[0])
                if isinstance(working, RankingRegressionSurrogate):
                    value = float(np.quantile(working._y_train_raw, np.clip(value, 0.0, 1.0)))
                value = float(np.clip(np.round(value), 0.0, 9.0))
                report["fantasy_policy"] = "mean_projected_to_ordinal_score"
            else:
                value = float(lie)
                report["fantasy_policy"] = "fixed_raw_utility"
            report.update(batch_step=step, selected_index=index, fantasy_utility=value,
                          fantasy_calibration_disabled=True)
            if trace is not None:
                trace.append(report)
            if step + 1 < int(batch_size):
                X_aug = np.vstack([X_aug, new_X])
                y_aug = np.append(y_aug, value)
                working.fit(X_aug, y_aug, calibrate=False)
        return selected

    @staticmethod
    def constant_liar(surrogate, X_train, y_train, X_candidates, acquisition_fn,
                      acquisition_name, batch_size, f_best=None, **kwargs):
        value = float(np.max(y_train) if f_best is None else f_best)
        return BatchSelector._fantasy(surrogate, X_train, y_train, X_candidates,
                                      acquisition_name, batch_size, lie=value, **kwargs)

    @staticmethod
    def kriging_believer(surrogate, X_train, y_train, X_candidates, acquisition_fn,
                        acquisition_name, batch_size, **kwargs):
        return BatchSelector._fantasy(surrogate, X_train, y_train, X_candidates,
                                      acquisition_name, batch_size, **kwargs)


def _compute_acquisition(name, surrogate, X_train, y_train, X_candidates, **kwargs):
    """Score candidates and fill the optional JSON-native ``metadata`` mapping."""
    predictions = kwargs.get("predictions")
    report = {"requested_method": name, "effective_method": name,
              "fallback_reason": None, "random_seed": int(kwargs.get("random_state", RANDOM_STATE))}
    if name == "ei":
        mu, sigma = surrogate.predict(X_candidates) if predictions is None else predictions
        best = float(kwargs.get("f_best", np.max(y_train)))
        if isinstance(surrogate, RankingRegressionSurrogate):
            best = surrogate.raw_to_rank(best)
        scores = EIAcquisition(xi=kwargs.get("xi", BO_EI_XI)).score(mu, sigma, best)
        report.update(formula_version="gaussian-ei-v1", representation="regression_mean_and_ensemble_spread",
                      uncertainty_semantics="ensemble_spread_not_validated_predictive_distribution")
    elif name in ("lfbo", "lfbo_legacy"):
        cls = LegacyLFBOAcquisition if name == "lfbo_legacy" else LFBOAcquisition
        instance = kwargs.get("lfbo_instance")
        if instance is None or (name == "lfbo_legacy") != isinstance(instance, LegacyLFBOAcquisition):
            options = {"gamma": kwargs.get("gamma", BO_LFBO_GAMMA),
                       "random_state": kwargs.get("random_state", RANDOM_STATE),
                       "adaptive_gamma": kwargs.get("lfbo_adaptive_gamma", BO_LFBO_ADAPTIVE_GAMMA),
                       "representation": kwargs.get("representation", "raw" if name == "lfbo_legacy" else "surrogate")}
            if name == "lfbo":
                options["zero_utility_policy"] = kwargs.get("zero_utility_policy", "equal_priority")
            instance = cls(**options)
        scores = instance.score(X_train, y_train, X_candidates, surrogate=surrogate, predictions=predictions)
        report.update(instance.metadata_)
    elif name == "lfbo_ssl":
        return LFBOSSLAcquisition().score()
    elif name == "consensus":
        components = {}
        local = dict(kwargs)
        local["component_metadata"] = components
        local.pop("metadata", None)
        scores = _consensus_acquisition(surrogate, X_train, y_train, X_candidates, **local)
        report.update(formula_version="experimental-rank-consensus-v1", status="experimental", components=components)
    elif name == "thompson":
        if not getattr(surrogate, "model_type", None) == "rf":
            raise ValueError("Tree-sampling acquisition requires a random-forest surrogate.")
        sampler = ThompsonSamplingAcquisition(random_state=kwargs.get("random_state", RANDOM_STATE))
        scores = sampler.score(surrogate, X_candidates, predictions=predictions)
        report["sampled_tree_index"] = sampler.tree_index_
        report.update(formula_version="random-forest-tree-sampling-v1",
                      score_semantics="random_tree_prediction_not_posterior_sample")
    elif name == "random":
        scores = np.random.RandomState(kwargs.get("random_state", RANDOM_STATE)).uniform(size=len(X_candidates))
        report.update(formula_version="seeded-uniform-priority-v1")
    else:
        raise ValueError(f"Unknown acquisition: {name}")
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(X_candidates),) or not np.isfinite(scores).all():
        raise ValueError("Acquisition returned invalid or nonfinite candidate scores.")
    report["constant_scores"] = bool(len(scores) == 0 or np.ptp(scores) == 0)
    if kwargs.get("metadata") is not None:
        kwargs["metadata"].clear()
        kwargs["metadata"].update(report)
    return scores


def _consensus_acquisition(surrogate, X_train, y_train, X_candidates, *, top_k_frac=.10, **kwargs):
    """Explicit experimental rank consensus, with component provenance."""
    from scipy.stats import rankdata
    n = len(X_candidates)
    if not 0.0 < float(top_k_frac) <= 1.0:
        raise ValueError("Consensus top fraction must be in (0,1].")
    if n == 0:
        return np.empty(0, dtype=float)
    reports, values = {}, {}
    options = dict(kwargs)
    options.pop("metadata", None)
    options.pop("component_metadata", None)
    for name in ("ei", "lfbo"):
        report = {}
        values[name] = _compute_acquisition(name, surrogate, X_train, y_train, X_candidates,
                                             metadata=report, **options)
        reports[name] = report
    ranks = {name: rankdata(score, method="average")/n for name, score in values.items()}
    rng = np.random.RandomState(kwargs.get("random_state", RANDOM_STATE))
    count = max(1, int(n*top_k_frac))
    sets = {}
    for name, score in values.items():
        permutation = rng.permutation(n)
        order = permutation[np.argsort(score[permutation], kind="stable")]
        sets[name] = set(order[-count:])
    result = ranks["lfbo"].copy()
    for index in sets["ei"] & sets["lfbo"]:
        result[index] = .5*(ranks["ei"][index]+ranks["lfbo"][index])+1.0
    if kwargs.get("component_metadata") is not None:
        kwargs["component_metadata"].update(reports)
    return result


# ---
# CandidateFeaturizer
# ---

class CandidateFeatureRows:
    """Build exact raw features only for bounded requested candidate rows.

    The small recipe frame is frozen when this view is constructed. It uses
    the same row builder as ``CandidateFeaturizer.featurize`` and retains no
    full raw feature matrix. Implicit NumPy conversion is rejected so a new
    caller cannot silently restore the full-pool memory/disk requirement.
    """

    ndim = 2
    dtype = np.dtype(float)

    def __init__(self, featurizer, candidates_df):
        self._featurizer = featurizer
        self._recipes = candidates_df.copy(deep=True)
        self.shape = (len(self._recipes), len(featurizer.X_names))

    def __len__(self):
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        raise TypeError("Raw candidate features require bounded row slices; full materialization is disabled.")

    def __getitem__(self, key):
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("Candidate feature indexing requires rows and columns.")
            rows, columns = key
        else:
            rows, columns = key, slice(None)
        scalar_row = isinstance(rows, (int, np.integer)) and not isinstance(rows, (bool, np.bool_))
        if scalar_row:
            block = self._recipes.iloc[[int(rows)]]
        else:
            block = self._recipes.iloc[rows]
        if not isinstance(block, pd.DataFrame):
            raise TypeError("Candidate rows require integer, slice, or positional-array indices.")
        if len(block) > _PREDICTION_BATCH_ROWS:
            raise ValueError(f"Candidate feature slices are limited to {_PREDICTION_BATCH_ROWS} rows.")
        values = (self._featurizer._featurize_rows(block) if len(block)
                  else np.empty((0, self.shape[1]), dtype=float))
        return values[0, columns] if scalar_row else values[:, columns]

class CandidateFeaturizer:
    """Convert BO knobs → full X_cv-compatible feature matrix.

    Uses X_names from the feature catalog to locate columns by name, so
    overrides are positionally correct regardless of which features survived
    the variance threshold.

    Handles four categories of derived features:
      1. Process knobs  - proc_raw:X (raw) + proc:X (MinMax-normalised)
      2. Solvent fractions - proc_raw/proc solvent_1/2_fraction from phi_1
      3. Concentration cols - total_conc / metal_conc / mod_conc / umol_* from linker_conc + ratio + equiv
      4. COSMO features   - computed on-the-fly via CosmoMixer from (sol1, sol2, phi_1)
      5. Interaction terms - recomputed from updated normalised process values
    """

    def __init__(self, template_row, X_names, X_cv, process_cols_present,
                 cosmo_mixer=None, total_volume_ml=TOTAL_VOLUME_ML, *,
                 schema=None, recipe_featurizer=None, process_bounds=None,
                 fixed_process=None, modulator_present=True):
        self.template_row = np.asarray(template_row, dtype=float).reshape(-1)
        self.X_names = list(X_names)
        self.process_cols_present = list(process_cols_present)
        self.cosmo_mixer = cosmo_mixer
        self.total_volume_ml = float(total_volume_ml)
        self.schema = schema
        self.recipe_featurizer = recipe_featurizer
        self.fixed_process = dict(fixed_process or {})
        self.modulator_present = bool(modulator_present)
        if len(self.X_names) != len(self.template_row) or len(set(self.X_names)) != len(self.X_names):
            raise ValueError("Candidate features require unique ordered names matching the target width.")
        if np.ndim(X_cv) != 2 or X_cv.shape[1] != len(self.X_names):
            raise ValueError("Training and target feature schemas disagree.")
        if any(str(name).startswith("chem_") for name in self.X_names):
            raise ValueError("Positional chemistry catalogs are not valid scientific feature schemas.")
        if schema is not None and list(schema.get("feature_names", ())) != self.X_names:
            raise ValueError("Candidate feature order differs from the authoritative raw schema.")
        if recipe_featurizer is not None and list(getattr(recipe_featurizer, "feature_names", ())) != self.X_names:
            raise ValueError("Recipe feature builder has a different ordered schema.")
        self._idx = {name: i for i, name in enumerate(self.X_names)}
        self._proc_scale = dict(process_bounds or {})
        normalized = [name[5:] for name in self.X_names if name.startswith("proc:")]
        for name in normalized:
            if name not in self._proc_scale:
                raise ValueError("Normalized process features require explicit fitted training bounds.")
        for name, bounds in self._proc_scale.items():
            if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[1] < bounds[0]:
                raise ValueError("Invalid fitted process normalization bounds.")
        dependent = any(name.startswith(("perlig_", "inv_num_", "inventory_")) for name in self.X_names)
        if dependent and recipe_featurizer is None:
            raise ValueError("Dose-dependent inventory descriptors require full recipe feature rebuilding.")

    # -- helpers ---

    def _norm(self, col, raw_val):
        return float(self._norm_arr(col, np.asarray([raw_val], dtype=float))[0])

    def _norm_arr(self, col, raw_vals):
        if col not in self._proc_scale:
            raise ValueError("Missing explicit fitted normalization range for process field " + col)
        lower, upper = self._proc_scale[col]
        raw = np.asarray(raw_vals, dtype=float)
        # Match un-clipped MinMaxScaler semantics. Extrapolation is visible.
        return (raw - lower) / (upper - lower if upper > lower else 1.0)

    def _set(self, X, key, vals):
        if key in self._idx:
            X[:, self._idx[key]] = vals

    def _set_proc(self, X, column, raw):
        self._set(X, "proc_raw:" + column, raw)
        if "proc:" + column in self._idx:
            self._set(X, "proc:" + column, self._norm_arr(column, raw))

    # -- main ---


    def lazy(self, candidates_df):
        """Return bounded row access for serving without a full raw pool."""
        return CandidateFeatureRows(self, candidates_df)

    def featurize(self, candidates_df):
        shape = (len(candidates_df), len(self.X_names))
        X = _bounded_empty(shape, dtype=float)
        for start in range(0, len(candidates_df), _PREDICTION_BATCH_ROWS):
            stop = min(start + _PREDICTION_BATCH_ROWS, len(candidates_df))
            X[start:stop] = self._featurize_rows(candidates_df.iloc[start:stop])
        if isinstance(X, np.memmap):
            X.flush()
        return X

    def _featurize_rows(self, candidates_df):
        if self.recipe_featurizer is not None:
            X = np.asarray(self.recipe_featurizer(candidates_df), dtype=float)
            if X.shape != (len(candidates_df), len(self.X_names)) or np.isinf(X).any():
                raise ValueError("Recipe feature builder returned an invalid raw matrix.")
            return X
        from recipe_contract import canonicalize_recipes
        values = candidates_df.copy()
        for column, value in self.fixed_process.items():
            if column not in values:
                values[column] = value
        canonical = canonicalize_recipes(values, modulator_present=self.modulator_present,
                                         total_volume_ml=self.total_volume_ml, deduplicate=False)
        # A caller must score the same already-rounded recipe that it exports.
        for column in ("temperature_k", "equivalents", "linker_conc", "phi_1"):
            if column in values and not np.array_equal(np.asarray(values[column], dtype=float), np.asarray(canonical[column], dtype=float)):
                raise ValueError("Canonicalize and round candidate recipes before featurization.")
        X = np.tile(self.template_row, (len(canonical), 1))
        for column in self.process_cols_present:
            raw = canonical[column].to_numpy(dtype=float) if column in canonical else np.full(len(canonical), np.nan)
            self._set_proc(X, column, raw)
        self._set(X, "mod_equivalents", canonical["equivalents"].to_numpy(dtype=float))
        if self.cosmo_mixer is not None:
            for offset, row in canonical.iterrows():
                for column, value in self.cosmo_mixer.compute(row["solvent_1"], row["solvent_2"], row["phi_1"]).items():
                    self._set_proc(X[offset:offset+1], column, np.asarray([value], dtype=float))
        if any(name.startswith("proc_int:") for name in self.X_names):
            t = self._norm_arr("temperature_k", canonical["temperature_k"].to_numpy())
            r = self._norm_arr("metal_over_linker_ratio", canonical["metal_over_linker_ratio"].to_numpy())
            h = self._norm_arr("reaction_hours", canonical["reaction_hours"].to_numpy())
            for name, value in {"temp_x_metal_ratio": t*r, "temp_x_rxn_hours": t*h,
                                "metal_ratio_x_rxn_hours": r*h, "temp_sq": t*t,
                                "metal_ratio_sq": r*r, "hightemp_flag": (t > .85).astype(float)}.items():
                self._set(X, "proc_int:" + name, value)
        return X


class FeasibilityScorer:
    """Soft feasibility priors based on MOF synthesis domain knowledge.

    Returns a score in [0, 1] for each candidate:
      1.0 = fully feasible
      0.0 = known infeasible (e.g., temperature above solvent boiling point)

    Encodes:
      - Temperature below solvent boiling point (with soft safety margin).
      Concentration bounds are already enforced by SearchSpace LHS bounds.

    Reference: Griffiths et al., "Bayesian Optimization with Known
    Experimental and Design Constraints for Chemistry,"
    Digital Discovery, 2022.
    """

    # Approximate boiling points (K) for solvents used in the candidate pool.
    SOLVENT_BP_K = {
        "DICHLOROMETHANE":       313.0,
        "TETRAHYDROFURAN":       339.0,
        "CHLOROFORM":            334.0,
        "ACETONITRILE":          355.0,
        "ETHANOL":               351.0,
        "BENZENE":               353.0,
        "TOLUENE":               384.0,
        "N,N-DIMETHYLFORMAMIDE": 426.0,
    }

    def __init__(self, temperature_margin_k=15.0, *, approved_temperature_bounds=None,
                 allowed_solvents=None, legacy_boiling_prior=False, approved_process_bounds=None):
        self.temperature_margin_k = float(temperature_margin_k)
        self.approved_temperature_bounds = approved_temperature_bounds
        self.approved_process_bounds = dict(approved_process_bounds or {})
        self.allowed_solvents = None if allowed_solvents is None else {str(s).strip().upper() for s in allowed_solvents}
        self.legacy_boiling_prior = bool(legacy_boiling_prior)
        self.metadata_ = {"status": "explicit_constraints_only", "chemical_feasibility_validated": False,
                          "vessel_pressure_validated": False, "legacy_boiling_prior": self.legacy_boiling_prior}

    def score(self, candidates_df):
        from recipe_contract import canonical_mixture
        values = np.ones(len(candidates_df), dtype=float)
        for i, (_, row) in enumerate(candidates_df.iterrows()):
            temperature = float(row["temperature_k"])
            if not np.isfinite(temperature) or temperature <= 0:
                raise ValueError("Recipe temperature must be finite and positive.")
            first, second, fraction = canonical_mixture(row["solvent_1"], row.get("solvent_2"), row.get("phi_1", 1.0))
            components = [first] + ([second] if second else [])
            if self.allowed_solvents is not None and any(s not in self.allowed_solvents for s in components):
                values[i] = 0.0
            if self.approved_temperature_bounds is not None:
                lower, upper = self.approved_temperature_bounds
                if not (np.isfinite(lower) and np.isfinite(upper) and lower <= upper):
                    raise ValueError("Approved temperature bounds are invalid.")
                if not lower <= temperature <= upper:
                    values[i] = 0.0
            for column, bounds in self.approved_process_bounds.items():
                if bounds is None:
                    continue
                lower, upper = map(float, bounds)
                if not (np.isfinite(lower) and np.isfinite(upper) and lower <= upper):
                    raise ValueError("Approved process bounds are invalid.")
                if column not in row or not np.isfinite(float(row[column])):
                    raise ValueError("An approved process constraint lacks a finite recipe value.")
                if not lower <= float(row[column]) <= upper:
                    values[i] = 0.0
            if self.legacy_boiling_prior:
                if any(s not in self.SOLVENT_BP_K for s in components):
                    raise ValueError("Legacy boiling prior has no value for a selected solvent.")
                # A conservative component-wise prior, not a mixture boiling point.
                limit = min(self.SOLVENT_BP_K[s] for s in components) - self.temperature_margin_k
                values[i] *= float(np.exp(-max(0.0, temperature-limit) / 15.0))
        return values


# ---
# NeighborhoodTemplateSelector
# ---
class NeighborhoodTemplateSelector:
    """Find structurally similar past experiments to seed a trust region center.

    Two-stage similarity pipeline
    ---
    Stage 1 - Morgan fingerprint (ECFP4) Tanimoto on linker + precursor SMILES.
      Fast initial lookup.  Used to find the single nearest-neighbor experiment
      whose full feature row becomes the chemistry reference vector, and to
      provide a fallback similarity score when the chemistry feature matrix
      is not available.

      Limitation: ECFP4 treats hub-element identity (C vs Si vs Sn) as a hard
      difference, so a C-triphos and Si-triphos will score low even though they
      are topologically analogous.

    Stage 2 - Chemistry feature cosine similarity on X_cv (surrogate features).
      Restricts X_cv to chemistry-only columns (excludes Process / Interaction /
      Unknown groups) and computes L2-normalised cosine similarity between the
      nearest-neighbor row from Stage 1 and every other experiment.

      Why this is better for linker comparison:
        • TTP features encode hub element, arm type, arm length, topicity - so a
          Si-triphos and C-triphos with the same arm structure score high.
        • G14 features explicitly encode Si/Ge/Sn hub presence and geometry.
        • ChemBERTa embeddings capture learned chemical context (element-aware).
        • DRFP encodes reaction-level structural similarity.
      Together these capture the "same topology, different hub" relationship that
      ECFP4 misses.

    The final neighbor weight combines both stages with a configurable blend:
      weight = (α × fp_sim + (1-α) × feat_sim) × (score + 1)

    References: Schmid et al. (2025) arXiv:2502.18966 (Curried BO);
                Felton et al. (2023) ACS Central Science (MTBO for reactions).
    """

    # Maps BO controllable param names → df_merged column names
    _PARAM_TO_COL = {
        "equivalents":             "equivalents",
        "temperature_k":           "temperature_k",
        "linker_conc":             "linker_conc",
        "phi_1":                   "solvent_1_fraction",
        "metal_over_linker_ratio": "metal_over_linker_ratio",
    }

    # Feature groups that represent process / non-chemistry information.
    # Must match the exact labels emitted by build_feature_catalog().
    # "Unknown" is intentionally excluded: when the catalog is missing and all
    # cols default to "Unknown", we want the full vector used for cosine sim
    # rather than zero chemistry cols.
    #
    # Modulator-descriptor blocks are excluded from the chemistry similarity
    # because modulator presence is a process decision (you choose whether to
    # add it during synthesis). Including them caused same-linker/precursor
    # rows with different modulator usage to land far apart in cosine space -
    # the Mordred RAC block for the modulator scales with equivalents and can
    # reach magnitudes ~1e4, dominating the cosine. Stage-1 Morgan FP already
    # represents modulator chemistry separately with weight=0.10.

    def __init__(
        self,
        df_train,
        X_cv,
        X_groups,
        linker_col="smiles_linker_1",
        precursor_col="smiles_precursor",
        modulator_col="smiles_modulator",
        score_col="pxrd_score",
        fp_blend=0.3,
        linker_weight=0.35,
        precursor_weight=0.55,
        modulator_weight=0.10,
        top_k=15,
        min_similarity=0.05,
        fp_radius=2,
        fp_nbits=2048,
        success_threshold=5,
        hub_strat_threshold=0.85,
        *, X_names=None, chemistry_mask=None,
    ):
        """
        Parameters
        ----------
        df_train             : DataFrame — training experiments (rows match X_cv)
        X_cv                 : ndarray (n, d) — full feature matrix from checkpoint
        X_groups             : list[str] len d — feature group labels per column
        linker_col           : str — SMILES column for the linker in df_train
        precursor_col        : str — SMILES column for the precursor in df_train
        modulator_col        : str — SMILES column for the modulator in df_train
        score_col            : str — outcome column
        fp_blend             : float in [0,1] — weight given to Morgan FP similarity
                               vs chemistry feature cosine similarity (default 0.3).
                               Lower = trust the surrogate features more.
        linker_weight        : float — weight for linker in FP similarity (default 0.35)
        precursor_weight     : float — weight for precursor in FP similarity (default 0.55).
                               Higher than linker weight because metal identity
                               is the dominant determinant of MOF assembly
                               conditions (T, conc, equiv transfer poorly across
                               metals but well across linkers for a fixed metal).
        modulator_weight     : float — weight for modulator in FP similarity (default 0.10).
                               Only applied when a target modulator SMILES is provided.
                               Weights are renormalized when modulator is absent.
        top_k                : int — number of neighbors to return
        min_similarity       : float — minimum combined similarity to include
        fp_radius            : int — Morgan FP radius (2 = ECFP4)
        fp_nbits             : int — Morgan FP bit vector length
        success_threshold    : int — minimum pxrd_score to count as a "success"
                               for center computation (default 5). Only successes
                               anchor the trust region center; all hub-matched
                               experiments inform the spread.
        hub_strat_threshold  : float — mean pairwise FP similarity threshold above
                               which hub-element stratification is triggered
                               (default 0.85). When neighbors are nearly identical
                               by fingerprint, hub atom becomes the discriminator.
                               Disabled automatically when FP diversity is high
                               (e.g. a new linker class with no prior history).
        """
        self.df            = df_train.copy().reset_index(drop=True)
        self.linker_col    = linker_col
        self.precursor_col = precursor_col
        self.modulator_col = modulator_col
        self.score_col     = score_col
        self.fp_blend      = float(fp_blend)
        self.linker_weight    = linker_weight
        self.precursor_weight = precursor_weight
        self.modulator_weight = modulator_weight
        self.top_k          = top_k
        self.min_similarity = min_similarity
        self.fp_radius = fp_radius
        self.fp_nbits  = fp_nbits
        self.success_threshold   = success_threshold
        self.hub_strat_threshold = hub_strat_threshold

        # ── Stage 1: pre-compute Morgan fingerprints ──────────────────────────
        self._linker_fps    = [self._to_fp(s) for s in
                               df_train[linker_col].fillna("")]
        self._precursor_fps = [self._to_fp(s) for s in
                               df_train[precursor_col].fillna("")]
        mod_col_data = (df_train[modulator_col].fillna("")
                        if modulator_col in df_train.columns
                        else pd.Series([""] * len(df_train)))
        self._modulator_fps = [self._to_fp(s) for s in mod_col_data]

        # ── Hub element pre-computation ────────────────────────────────────────
        self._hub_elements = [
            self._detect_hub(s) for s in df_train[linker_col].fillna("")
        ]
        hub_counts = {}
        for h in self._hub_elements:
            hub_counts[h] = hub_counts.get(h, 0) + 1
        print(f"[NeighborhoodTemplate] Hub distribution in training data: "
              + ", ".join(f"{k}={v}" for k, v in sorted(hub_counts.items())))

        from chemistry_contract import chemistry_feature_mask
        if np.ndim(X_cv) != 2 or len(X_cv) != len(self.df):
            raise ValueError("Neighborhood rows and feature matrix are not aligned.")
        if chemistry_mask is None:
            if X_names is None:
                raise ValueError("Neighborhood similarity requires an exact named chemistry schema.")
            chemistry_mask = chemistry_feature_mask({"feature_names": X_names, "feature_groups": X_groups})
        self._chem_mask = np.asarray(chemistry_mask, dtype=bool)
        if self._chem_mask.shape != (X_cv.shape[1],) or not self._chem_mask.any():
            raise ValueError("Invalid fixed chemical feature mask.")
        if not 0.0 <= self.fp_blend <= 1.0:
            raise ValueError("Fingerprint blending weight must be in [0,1].")
        self._X_raw = X_cv
        self.metadata_ = {}

    # -- helpers ---

    def _to_fp(self, smiles):
        if smiles is None or pd.isna(smiles) or not str(smiles).strip():
            return None
        from scientific_contracts import molecular_graph
        from rdkit.Chem import AllChem
        mol = molecular_graph(smiles)
        return AllChem.GetMorganFingerprintAsBitVect(mol, radius=self.fp_radius, nBits=self.fp_nbits)

    def _tanimoto(self, fp1, fp2):
        if fp1 is None or fp2 is None:
            return 0.0
        from rdkit.DataStructs import TanimotoSimilarity
        return float(TanimotoSimilarity(fp1, fp2))

    def _fp_similarity(self, tgt_linker_fp, tgt_precursor_fp, tgt_modulator_fp=None):
        """Return per-experiment combined Morgan FP similarity array.

        When tgt_modulator_fp is None the linker/precursor weights are
        renormalized to sum to 1 so the absence of a modulator target
        doesn't artificially deflate all similarity scores.
        """
        use_mod = tgt_modulator_fp is not None
        if use_mod:
            lw = self.linker_weight
            pw = self.precursor_weight
            mw = self.modulator_weight
        else:
            total = self.linker_weight + self.precursor_weight
            lw = self.linker_weight / total
            pw = self.precursor_weight / total
            mw = 0.0

        sims = np.zeros(len(self.df))
        for i in range(len(self.df)):
            l = self._tanimoto(tgt_linker_fp,    self._linker_fps[i])
            p = self._tanimoto(tgt_precursor_fp, self._precursor_fps[i])
            m = self._tanimoto(tgt_modulator_fp, self._modulator_fps[i]) if use_mod else 0.0
            sims[i] = lw * l + pw * p + mw * m
        return sims


    def _fp_component_similarities(self, target_fps):
        """Describe each molecular role; missing components are unavailable."""
        training = {"linker": self._linker_fps, "precursor": self._precursor_fps,
                    "modulator": self._modulator_fps}
        components = {}
        for role, target_fp in target_fps.items():
            values = np.full(len(self.df), np.nan, dtype=float)
            if target_fp is not None:
                for index, training_fp in enumerate(training[role]):
                    if training_fp is not None:
                        values[index] = self._tanimoto(target_fp, training_fp)
            components[role] = values
        return components


    def _fingerprint_metadata(self, target_fps, components, fp_sims, ref_idx):
        """Separate independent role maxima from one joint-match comparison."""
        weights = {"linker": float(self.linker_weight),
                   "precursor": float(self.precursor_weight),
                   "modulator": float(self.modulator_weight)}
        if target_fps["modulator"] is None:
            total = weights["linker"] + weights["precursor"]
            weights = {"linker": weights["linker"] / total,
                       "precursor": weights["precursor"] / total, "modulator": 0.0}
        summaries, same_neighbor = {}, {}
        for role, values in components.items():
            available = np.isfinite(values)
            count = int(available.sum())
            summaries[role] = {
                "status": ("target_absent" if target_fps[role] is None else
                           "available" if count else "training_unavailable"),
                "maximum_similarity": float(values[available].max()) if count else None,
                "available_training_rows": count,
            }
            same_neighbor[role] = float(values[ref_idx]) if available[ref_idx] else None
        return {
            "metric": "morgan_tanimoto", "radius": int(self.fp_radius),
            "n_bits": int(self.fp_nbits), "weights": weights,
            "maxima_scope": "independent_rows_per_component",
            "missing_training_component_policy": "zero_contribution_to_joint_score",
            "components": summaries,
            "nearest_joint_match": {
                "selection_basis": "weighted_fingerprint_similarity",
                "weighted_similarity": float(fp_sims[ref_idx]),
                "components": same_neighbor,
            },
            "predictive_reliability_validated": False,
        }

    def _feat_similarity(self, target_features):
        from chemistry_contract import chemistry_cosine_similarities
        if target_features is None:
            raise ValueError("Neighborhood feature similarity requires the actual target descriptor row.")
        return chemistry_cosine_similarities(target_features, self._X_raw, self._chem_mask)

    @staticmethod
    def _detect_hub(smiles):
        """Detect the hub atom/group from a linker SMILES.

        Checks for Group 14 heteroatoms first (unambiguous), then the
        adamantane cage (tricyclic carbon scaffold), then defaults to 'C'.

        Returns one of: 'Sn', 'Ge', 'Si', 'adamantane', 'C', 'unknown'
        """
        try:
            from rdkit import Chem
            from scientific_contracts import molecular_graph
            mol = molecular_graph(smiles)
            if mol is None:
                return "unknown"
            atomic_nums = {atom.GetAtomicNum() for atom in mol.GetAtoms()}
            if 50 in atomic_nums:   # Sn
                return "Sn"
            if 32 in atomic_nums:   # Ge
                return "Ge"
            if 14 in atomic_nums:   # Si
                return "Si"
            # Adamantane cage: tricyclic bridged carbon scaffold
            adm = Chem.MolFromSmarts("C1C2CC3CC1CC(C2)C3")
            if adm and mol.HasSubstructMatch(adm):
                return "adamantane"
            return "C"
        except Exception:
            return "unknown"

    def _mean_pairwise_fp_sim(self, indices):
        """Mean pairwise Tanimoto FP similarity among a set of linker indices."""
        from rdkit.DataStructs import TanimotoSimilarity
        fps = [self._linker_fps[i] for i in indices
               if self._linker_fps[i] is not None]
        if len(fps) < 2:
            return 0.0
        total, count = 0.0, 0
        for i in range(len(fps)):
            for j in range(i + 1, len(fps)):
                total += TanimotoSimilarity(fps[i], fps[j])
                count += 1
        return total / count if count > 0 else 0.0

    # -- main ---

    def select(self, target_linker_smiles, target_precursor_smiles,
               search_bounds, target_modulator_smiles=None, *, target_features=None):
        """Find similar experiments and return weighted process center + spread.

        Parameters
        ----------
        target_linker_smiles    : str — SMILES of the target linker
        target_precursor_smiles : str — SMILES of the target precursor
        search_bounds           : dict — param → (lo, hi) from SearchSpace.bounds
        target_modulator_smiles : str or None — SMILES of the modulator (optional).
                                  When provided, modulator Tanimoto similarity
                                  is included in the neighbor search with weight
                                  self.modulator_weight.

        Returns
        -------
        center      : dict — param → weighted-mean process condition value
        spread      : dict — param → weighted std (seeds trust region radius)
        neighbors   : DataFrame — top-k neighbors with similarity scores
        ref_idx     : int — dataset index of nearest-neighbor (chemistry template)
        """
        tgt_linker_fp    = self._to_fp(target_linker_smiles)
        tgt_precursor_fp = self._to_fp(target_precursor_smiles)
        tgt_modulator_fp = (self._to_fp(target_modulator_smiles)
                            if target_modulator_smiles else None)

        if tgt_linker_fp is None or tgt_precursor_fp is None:
            raise ValueError("Neighborhood selection requires both target linker and precursor identities.")
        if tgt_modulator_fp is not None:
            print(f"[NeighborhoodTemplate] Modulator included in similarity "
                  f"(weight={self.modulator_weight:.2f})")

        # Stage 1: Morgan FP similarity for all experiments
        fp_sims = self._fp_similarity(tgt_linker_fp, tgt_precursor_fp,
                                      tgt_modulator_fp)

        # Stage 1b: find the single nearest neighbor by FP similarity.
        # Retain its index for diagnostics only; never substitute its chemistry.
        ref_idx  = int(np.argmax(fp_sims))
        ref_fp   = float(fp_sims[ref_idx])
        print(f"[NeighborhoodTemplate] Stage-1 nearest neighbor idx={ref_idx} "
              f"(fp_sim={ref_fp:.3f})")

        # Stage 2: direct target-to-training feature cosine.
        feat_sims = self._feat_similarity(target_features)

        # Blend the two similarity signals
        combined_sims = (self.fp_blend * fp_sims +
                         (1.0 - self.fp_blend) * np.clip(feat_sims, 0.0, 1.0))

        target_fps = {"linker": tgt_linker_fp, "precursor": tgt_precursor_fp,
                      "modulator": tgt_modulator_fp}
        component_sims = self._fp_component_similarities(target_fps)
        self.metadata_ = {"similarity_reference": "requested_target", "fp_blend": self.fp_blend,
                          "max_feature_similarity": float(np.max(feat_sims)),
                          "min_similarity": self.min_similarity, "validated_error_threshold": False,
                          "fingerprint": self._fingerprint_metadata(target_fps, component_sims, fp_sims, ref_idx)}

        # Build neighbor DataFrame
        scores = pd.to_numeric(
            self.df[self.score_col], errors="raise").values
        if not np.isfinite(scores).all():
            raise ValueError("Neighborhood outcomes must be finite completed observations.")

        rows = []
        for i in range(len(self.df)):
            entry = {
                "fp_sim":      float(fp_sims[i]),
                "linker_fp_sim": float(component_sims["linker"][i]),
                "precursor_fp_sim": float(component_sims["precursor"][i]),
                "modulator_fp_sim": float(component_sims["modulator"][i]),
                "feat_sim":    float(feat_sims[i]),
                "combined_sim": float(combined_sims[i]),
                "score":       float(scores[i]),
            }
            for param, (lo, hi) in search_bounds.items():
                col = self._PARAM_TO_COL.get(param, param)
                val = pd.to_numeric(
                    self.df.iloc[i].get(col, np.nan), errors="coerce")
                entry[param] = float(
                    np.clip(val if np.isfinite(val) else (lo + hi) / 2, lo, hi))
            rows.append(entry)

        sim_df = pd.DataFrame(rows)
        sim_df = sim_df[sim_df["combined_sim"] >= self.min_similarity]

        if len(sim_df) == 0:
            print(f"[NeighborhoodTemplate] No neighbors above "
                  f"min_similarity={self.min_similarity}. "
                  "Falling back to global search.")
            return None, None, None, ref_idx

        sim_df = sim_df.nlargest(self.top_k, "combined_sim").copy()
        sim_df["hub_elem"] = [self._hub_elements[i] for i in sim_df.index]

        # ── Hub element stratification (auto-triggered) ────────────────────────
        # When all top-k neighbors look nearly identical by Morgan FP (typical
        # for phosphine linker datasets where only the hub atom changes), FP
        # similarity can no longer discriminate hub types.  We detect this by
        # measuring mean pairwise FP similarity among the neighbors: if it
        # exceeds hub_strat_threshold, stratify by hub element so that Sn
        # experiments inform the Sn center, Si inform the Si center, etc.
        target_hub    = self._detect_hub(target_linker_smiles)
        mean_pair_sim = self._mean_pairwise_fp_sim(list(sim_df.index))
        stratify      = mean_pair_sim >= self.hub_strat_threshold

        if stratify:
            hub_matched = sim_df[sim_df["hub_elem"] == target_hub]
            if len(hub_matched) >= 2:
                print(f"[NeighborhoodTemplate] Hub stratification ACTIVE "
                      f"(mean_pair_fp={mean_pair_sim:.3f} ≥ {self.hub_strat_threshold}) | "
                      f"target_hub={target_hub} | "
                      f"{len(hub_matched)}/{len(sim_df)} hub-matched neighbors")
                spread_pool = hub_matched          # spread = uncertainty within hub class
            else:
                print(f"[NeighborhoodTemplate] Hub stratification triggered "
                      f"(mean_pair_fp={mean_pair_sim:.3f}) but only "
                      f"{len(hub_matched)} {target_hub}-hub experiments found — "
                      "falling back to all neighbors")
                hub_matched = sim_df
                spread_pool = sim_df
        else:
            print(f"[NeighborhoodTemplate] Hub stratification OFF "
                  f"(mean_pair_fp={mean_pair_sim:.3f} < {self.hub_strat_threshold})")
            hub_matched = sim_df
            spread_pool = sim_df

        # ── Success-only center ────────────────────────────────────────────────
        # Anchor the trust region center only on successful experiments
        # (score >= success_threshold) to avoid pulling the starting point
        # toward failure conditions.  All hub-matched experiments inform the
        # spread (wider spread = more uncertainty = larger trust region).
        success_pool = hub_matched[
            hub_matched["score"] >= self.success_threshold
        ]
        if len(success_pool) >= 2:
            center_pool = success_pool
            print(f"[NeighborhoodTemplate] Center anchored on "
                  f"{len(success_pool)} successes (score≥{self.success_threshold})")
        else:
            center_pool = hub_matched
            print(f"[NeighborhoodTemplate] Fewer than 2 successes found — "
                  "using all hub-matched neighbors for center")

        # ── Weighted center (success pool) and spread (full hub pool) ──────────
        center_pool = center_pool.copy()
        center_pool["weight"] = (
            center_pool["combined_sim"] * (center_pool["score"] + 1.0)
        )
        if center_pool["weight"].sum() <= 0:
            center_pool["weight"] = 1.0

        center = {}
        spread = {}
        for param, (lo, hi) in search_bounds.items():
            # center: weighted mean over successes
            vals_c = center_pool[param].values.astype(float)
            w_c    = center_pool["weight"].values
            wmean  = float(np.average(vals_c, weights=w_c))
            center[param] = float(np.clip(wmean, lo, hi))

            # spread: std over the full hub-matched pool (includes failures)
            vals_s = spread_pool[param].values.astype(float)
            wstd   = float(np.std(vals_s)) if len(vals_s) > 1 else 0.0
            spread[param] = wstd

        print(
            f"[NeighborhoodTemplate] {len(sim_df)} neighbors | "
            f"fp_sim {sim_df['fp_sim'].min():.2f}–{sim_df['fp_sim'].max():.2f} | "
            f"feat_sim {sim_df['feat_sim'].min():.2f}–"
            f"{sim_df['feat_sim'].max():.2f}"
        )
        print("[NeighborhoodTemplate] Process center: "
              + "  ".join(f"{p}={v:.3g}" for p, v in center.items()))

        return center, spread, sim_df, ref_idx


# ---
# TrustRegion
# ---
class TrustRegion:
    """TuRBO-style adaptive trust region for recommend mode.

    Maintains a hyperrectangle in process-parameter space, centered on the
    best observed conditions.  The region expands after consecutive successes
    (new best found) and shrinks after consecutive failures.

    Designed for non-GP surrogates (RF/XGB): the region geometry is defined
    as a symmetric fraction of the full parameter range, not using GP
    lengthscales.  The success/failure counter rule follows TuRBO directly.

    Reference: Eriksson et al. (2019) NeurIPS - "Scalable Global Optimization
    via Local Bayesian Optimization."  arXiv:1910.01739.
    """

    def __init__(
        self,
        center,
        full_bounds,
        length=0.8,
        length_min=0.1,
        length_max=1.6,
        success_tol=3,
        failure_tol=3,
        param_scales=None,
    ):
        """
        Parameters
        ---
        center      : dict - param → initial center value
        full_bounds : dict - param → (lo, hi) global bounds from SearchSpace
        length      : float - initial TR length as fraction of full range [0,1]
        length_min  : float - restart threshold
        length_max  : float - maximum allowed length
        success_tol : int   - consecutive successes before expanding
        failure_tol : int   - consecutive failures before shrinking
        """
        self.center      = dict(center)
        self.full_bounds = dict(full_bounds)
        self.length      = float(length)
        self.length_min  = float(length_min)
        self.length_max  = float(length_max)
        self.success_tol = int(success_tol)
        self.failure_tol = int(failure_tol)
        self._successes  = 0
        self._failures   = 0
        self._best_score = -np.inf
        # Per-parameter scale factors: param → float in [0.5, 2.0].
        # Narrow-spread parameters (tightly clustered neighbours) get scale < 1;
        # wide-spread parameters get scale > 1 to explore further.
        self.param_scales = dict(param_scales) if param_scales is not None else {}

    def update(self, new_best_score):
        """Assimilate one newly completed linked result's score.

        Updates success/failure counters and adjusts the trust region length.
        Prints a message when the region expands or shrinks.
        """
        if new_best_score > self._best_score + 1e-6:
            self._successes += 1
            self._failures   = 0
            self._best_score = float(new_best_score)
        else:
            self._failures  += 1
            self._successes  = 0

        if self._successes >= self.success_tol:
            self.length = min(self.length * 2.0, self.length_max)
            self._successes = 0
            print(f"[TrustRegion] Expanded  → length={self.length:.3f}  "
                  f"(best={self._best_score:.1f})")

        if self._failures >= self.failure_tol:
            self.length = self.length / 2.0
            self._failures = 0
            print(f"[TrustRegion] Shrunk    → length={self.length:.3f}  "
                  f"(best={self._best_score:.1f})")
            if self.length < self.length_min:
                print("[TrustRegion] Below minimum — resetting length to 0.8.")
                self.length = 0.8

    def recenter(self, new_center):
        """Move the trust region to track a new best point."""
        for param in self.center:
            if param in new_center:
                self.center[param] = float(new_center[param])

    def get_bounds(self):
        """Return the current trust region as clipped (lo, hi) per parameter.

        Each parameter's half-width is scaled by its param_scale factor:
          scale < 1 → narrower search (tightly clustered neighbours)
          scale > 1 → wider search  (neighbours spread across the range)
        """
        tr_bounds = {}
        for param, (lo, hi) in self.full_bounds.items():
            scale = self.param_scales.get(param, 1.0)
            half  = self.length * scale * (hi - lo) / 2.0
            ctr   = self.center.get(param, (lo + hi) / 2.0)
            tr_lo = float(np.clip(ctr - half, lo, hi))
            tr_hi = float(np.clip(ctr + half, lo, hi))
            if tr_lo >= tr_hi:
                tr_lo, tr_hi = lo, hi
            tr_bounds[param] = (tr_lo, tr_hi)
        return tr_bounds

    def to_dict(self):
        return {
            "center":       self.center,
            "full_bounds":  self.full_bounds,
            "length":       self.length,
            "length_min":   self.length_min,
            "length_max":   self.length_max,
            "success_tol":  self.success_tol,
            "failure_tol":  self.failure_tol,
            "_successes":   self._successes,
            "_failures":    self._failures,
            "_best_score":  self._best_score,
            "param_scales": self.param_scales,
        }

    @classmethod
    def from_dict(cls, d):
        tr = cls(
            center=d["center"],
            full_bounds=d["full_bounds"],
            length=d["length"],
            length_min=d["length_min"],
            length_max=d["length_max"],
            success_tol=d["success_tol"],
            failure_tol=d["failure_tol"],
            param_scales=d.get("param_scales", {}),
        )
        tr._successes  = d["_successes"]
        tr._failures   = d["_failures"]
        tr._best_score = d["_best_score"]
        return tr


# ---
# BOCheckpointer
# ---
class BOCheckpointer:
    """Save/load BO state (iteration, history, selected indices)."""

    def __init__(self, checkpoint_dir=BO_CHECKPOINT_DIR):
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

    def _path(self, name):
        return os.path.join(self.checkpoint_dir, f"{name}.pkl")

    def save(self, name, state):
        # Readers keep seeing the previous complete checkpoint until the
        # replacement is fully written. A failed save must not truncate BO
        # history or expose a partial pickle to the Record Result page.
        path = self._path(name)
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{os.path.basename(path)}.", suffix=".tmp",
            dir=self.checkpoint_dir,
        )
        try:
            with os.fdopen(descriptor, "wb") as fh:
                joblib.dump(state, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(temporary, path)
        finally:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass

    def load(self, name):
        path = self._path(name)
        if os.path.exists(path):
            return joblib.load(path)
        return None


# ---
# BOLoop
# ---
# Acquisition → batch strategy compatibility
# ---
#
# Constant Liar (CL) and Kriging Believer (KB) work by hallucinating an
# observation at each selected point and refitting the regression surrogate.
# The updated (mu, sigma) naturally deflates acquisition scores near
# already-selected points.
#
#   CL  hallucinates f_best (pessimistic) → more diverse/exploratory batches.
#   KB  hallucinates mu(x)  (optimistic)  → more exploitative batches
#       concentrated near the predicted optimum.
#
# This mechanism only works for acquisition functions that consume the
# regression surrogate's (mu, sigma).  Classifier-based (LFBO) and
# surrogate-independent (random) acquisitions ignore the refitted surrogate,
# so CL/KB produce near-identical batch members.  Thompson Sampling has a
# natural parallel mechanism (independent tree draws).
#
# Use CL when you want the batch to spread across the search space
# (early exploration, high uncertainty).
# Use KB when you trust the surrogate and want to exploit the predicted
# optimum region more aggressively (later in the campaign).
#
# References:
#   Ginsbourger et al. (2010) - CL/KB for parallel BO
#   Oliveira, Tiao & Ramos (NeurIPS 2022) - CL/KB failure with BORE
#   Kandasamy et al. (AISTATS 2018) - parallel Thompson Sampling

# Valid batch strategies per acquisition function.
VALID_BATCH_STRATEGIES = {
    "ei":        ["constant_liar", "kriging_believer"],
    "lfbo":      ["diverse_greedy"],
    "lfbo_legacy": ["diverse_greedy"],
    "lfbo_ssl":  ["diverse_greedy"],
    "consensus": ["diverse_greedy"],
    "thompson":  ["diverse_greedy"],
    "random":    ["diverse_greedy"],
}

# Default batch strategy when none is explicitly requested.
DEFAULT_BATCH_STRATEGY = {
    "ei":        "kriging_believer",
    "lfbo":      "diverse_greedy",
    "lfbo_legacy": "diverse_greedy",
    "lfbo_ssl":  "diverse_greedy",
    "consensus": "diverse_greedy",
    "thompson":  "diverse_greedy",
    "random":    "diverse_greedy",
}


def resolve_batch_strategy(acquisition_name, requested_strategy=None):
    """Return a valid batch strategy for the given acquisition function.

    If *requested_strategy* is valid for *acquisition_name*, it is returned
    unchanged.  Otherwise a warning is printed and the default for that
    acquisition is used.
    """
    valid = VALID_BATCH_STRATEGIES.get(acquisition_name)
    default = DEFAULT_BATCH_STRATEGY.get(acquisition_name, "diverse_greedy")

    if valid is None:
        return requested_strategy or default

    if requested_strategy is None or requested_strategy not in valid:
        if requested_strategy is not None:
            print(f"[BO] WARNING: batch_strategy='{requested_strategy}' is "
                  f"incompatible with acquisition='{acquisition_name}'. "
                  f"Valid options: {valid}. "
                  f"Auto-selecting '{default}'.")
        return default

    return requested_strategy


def make_init_pool_split(X, y_raw, init_fraction=BO_INIT_FRACTION,
                         groups=None, random_state=RANDOM_STATE):
    """Stratified init/pool split used by BO simulation AND the standalone
    calibration mode - keeping them identical means a calibration-only run
    reproduces exactly the split a simulate run would evaluate on.

    When chemistry groups are available, take init_fraction of EACH cluster
    (score-stratified within the cluster where possible).  This guarantees
    every chemistry family is represented in the initial training set while
    holding back the rest of each cluster as the oracle pool.

    Why not GroupShuffleSplit (entire clusters in/out)?  Too extreme - the
    surrogate has zero signal from pool clusters, making generalisation
    unrealistically hard.  The per-cluster split mirrors the real lab
    situation: you have done some experiments with each linker type and
    want to know which remaining experiments to run next.

    Why not plain StratifiedShuffleSplit (score only)?  Both init and pool
    contain the same chemistry families, so the surrogate can trivially
    interpolate within a known cluster → inflated AF/EF.

    Returns (init_idx, pool_idx, groups, n_clusters); groups/n_clusters are
    None when no chemistry groups were provided.
    """
    X = np.asarray(X, dtype=float)
    y_raw = np.asarray(y_raw, dtype=float)
    y_binned = np.clip(y_raw.astype(int), 0, 9)

    if groups is not None:
        groups = np.asarray(groups, dtype=int)
        n_clusters = int(groups.max()) + 1

        init_list, pool_list = [], []
        for cid in range(n_clusters):
            c_idx = np.where(groups == cid)[0]
            if len(c_idx) < 2:
                # Cluster too small to split - put entirely in init
                init_list.extend(c_idx.tolist())
                continue
            y_c = y_binned[c_idx]
            try:
                sss_c = StratifiedShuffleSplit(
                    n_splits=1, train_size=init_fraction,
                    random_state=random_state
                )
                i_init, i_pool = next(sss_c.split(c_idx, y_c))
            except ValueError:
                # Score stratification failed - random split within cluster
                rng_c = np.random.RandomState(random_state + cid)
                perm = rng_c.permutation(len(c_idx))
                n_init = max(1, int(len(c_idx) * init_fraction))
                i_init, i_pool = perm[:n_init], perm[n_init:]
            init_list.extend(c_idx[i_init].tolist())
            pool_list.extend(c_idx[i_pool].tolist())

        init_idx = np.array(init_list, dtype=int)
        pool_idx = np.array(pool_list, dtype=int)

        # Diagnostics per cluster
        print(f"[BO simulation] Per-cluster stratified split "
              f"({init_fraction:.0%} init / {1 - init_fraction:.0%} pool "
              f"from each of {n_clusters} clusters):")
        for cid in range(n_clusters):
            n_init_c = int((groups[init_idx] == cid).sum())
            n_pool_c = int((groups[pool_idx] == cid).sum())
            print(f"    cluster {cid}: init={n_init_c}  pool={n_pool_c}")
        print(f"  Total: init={len(init_idx)}  pool={len(pool_idx)}")
    else:
        n_clusters = None
        sss = StratifiedShuffleSplit(
            n_splits=1, train_size=init_fraction,
            random_state=random_state
        )
        init_idx, pool_idx = next(sss.split(X, y_binned))
        print("[BO simulation] No chemistry groups - using score-stratified split.")

    return init_idx, pool_idx, groups, n_clusters


class BOLoop:
    """Main BO loop for simulation, recommendation, and batch modes."""

    def __init__(
        self,
        surrogate,
        acquisition_name="lfbo",
        batch_strategy=None,
        batch_size=BO_BATCH_SIZE,
        n_iterations=BO_N_ITERATIONS,
        epsilon_greedy=BO_EPSILON_GREEDY,
        random_state=RANDOM_STATE,
        lfbo_adaptive_gamma=BO_LFBO_ADAPTIVE_GAMMA,
    ):
        self.surrogate = surrogate
        self.acquisition_name = acquisition_name
        self.batch_strategy = resolve_batch_strategy(
            acquisition_name, batch_strategy
        )
        self.batch_size = batch_size
        self.n_iterations = n_iterations
        self.epsilon_greedy = epsilon_greedy
        self.rng = np.random.RandomState(random_state)
        self.random_state = random_state
        self.lfbo_adaptive_gamma = lfbo_adaptive_gamma

        # Pre-allocate LFBO acquisition so the RF classifier object is
        # reused across iterations instead of re-created every call.
        self._lfbo = LFBOAcquisition(
            gamma=BO_LFBO_GAMMA,
            random_state=random_state,
            adaptive_gamma=lfbo_adaptive_gamma,
        ) if acquisition_name in ("lfbo", "consensus") else None

        self._lfbo_ssl = LFBOSSLAcquisition(
            gamma=BO_LFBO_GAMMA,
            random_state=random_state,
            adaptive_gamma=lfbo_adaptive_gamma,
        ) if acquisition_name == "lfbo_ssl" else None

    def run_simulation(self, X, y_raw, init_fraction=BO_INIT_FRACTION,
                       groups=None,
                       cluster_div_lambda=BO_CLUSTER_DIV_LAMBDA):
        """Sequential BO with oracle pool.

        Parameters
        ---
        X : array-like, shape (n, d) - full feature matrix
        y_raw : array-like, shape (n,) - raw 0-9 pxrd_score
        init_fraction : float - fraction for initial training set
        groups : array-like int (n,), optional - KMeans chemistry cluster labels.
            When provided, two things happen:
            1. Init split is stratified by (score, cluster) jointly, guaranteeing
               every chemistry cluster appears in the initial training set.  This
               prevents the surrogate from starting blind to entire chemical families
               (a common source of local-minima trapping on poor random inits).
            2. A cluster diversity penalty is applied to acquisition scores at each
               iteration, discouraging consecutive selections from the same cluster.
               Penalty: acq *= 1 / (1 + lambda * excess_selections / expected)
               where excess = max(0, actual - expected_per_cluster).
        cluster_div_lambda : float - strength of diversity penalty (default 2.0).
            0 disables it; higher values push more aggressively toward unexplored clusters.

        Returns
        ---
        history : dict with keys 'iterations', 'best_so_far', 'selected_indices',
                  'y_selected', 'init_indices', 'pool_indices'
        """
        X = np.asarray(X, dtype=float)
        y_raw = np.asarray(y_raw, dtype=float)

        init_idx, pool_idx, groups, n_clusters = make_init_pool_split(
            X, y_raw, init_fraction=init_fraction, groups=groups,
            random_state=self.random_state,
        )

        return self._run_loop(X, y_raw, init_idx, pool_idx,
                              groups=groups, n_clusters=n_clusters,
                              cluster_div_lambda=cluster_div_lambda)

    # -- Core BO loop (shared by run_simulation and run_simulation_loco) ----

    def _run_loop(self, X, y_raw, init_idx, pool_idx, *,
                  groups=None, n_clusters=None, cluster_div_lambda=0.0,
                  quiet=False):
        """Execute the sequential BO loop given pre-computed init/pool splits.

        Parameters
        ----------
        X, y_raw          : full feature matrix and raw scores
        init_idx, pool_idx: integer arrays of global indices
        groups             : optional cluster labels (int array, len n)
        n_clusters         : number of distinct clusters
        cluster_div_lambda : diversity penalty strength (0 = disabled)
        quiet              : suppress per-iteration printing
        """
        n = len(y_raw)

        # Diagnostic
        high_count = (y_raw[init_idx] >= 7).sum()
        if high_count < 3:
            warnings.warn(
                f"Initial set has only {high_count} examples with score >= 7. "
                "Surrogate may lack signal for high-quality outcomes."
            )

        X_train = X[init_idx].copy()
        y_train = y_raw[init_idx].copy()
        pool_mask = np.zeros(n, dtype=bool)
        pool_mask[pool_idx] = True

        history = {
            "iterations": [],
            "acquisition_metadata": [],
            "best_so_far": [],
            "selected_indices": [],
            "y_selected": [],
            "init_indices": init_idx.tolist() if hasattr(init_idx, 'tolist') else list(init_idx),
            "pool_indices": pool_idx.tolist() if hasattr(pool_idx, 'tolist') else list(pool_idx),
        }

        f_best = float(y_train.max()) if len(y_train) > 0 else 0.0
        n_iters = min(self.n_iterations, int(pool_mask.sum()))
        if not quiet:
            print(f"[BO simulation] init={len(init_idx)}, pool={pool_mask.sum()}, "
                  f"f_best_init={f_best:.1f}")

        from collections import Counter
        cluster_counts = Counter()

        for it in range(n_iters):
            remaining = np.where(pool_mask)[0]
            if len(remaining) == 0:
                if not quiet:
                    print(f"[BO] Pool exhausted at iteration {it}")
                break

            fit_indices = np.r_[init_idx, np.asarray(history["selected_indices"], dtype=int)]
            fit_groups = np.asarray(groups)[fit_indices] if groups is not None else None
            # Published LFBO uses a direct classifier, not spread-based scores.
            # Skip unused calibration explicitly, never reuse an earlier scalar.
            needs_spread = self.acquisition_name in ("ei", "consensus", "lfbo_legacy")
            self.surrogate.fit(X_train, y_train, groups=fit_groups, calibrate=needs_spread)
            X_pool = X[remaining]

            acquisition_metadata = {"effective_method": "epsilon_greedy_random", "random_seed": self.random_state}

            # Epsilon-greedy exploration
            if self.rng.uniform() < self.epsilon_greedy:
                sel_local = self.rng.randint(len(remaining))
            else:
                acq_kwargs = {
                    "f_best": f_best,
                    "gamma": BO_LFBO_GAMMA,
                    "random_state": self.random_state + it,
                    "lfbo_adaptive_gamma": self.lfbo_adaptive_gamma,
                    "lfbo_instance": self._lfbo,
                    "metadata": acquisition_metadata,
                }
                acq_vals = _compute_acquisition(
                    self.acquisition_name, self.surrogate,
                    X_train, y_train, X_pool, **acq_kwargs
                )

                # Cluster diversity penalty
                if groups is not None and cluster_div_lambda > 0 and n_clusters:
                    total_selected = max(len(history["selected_indices"]), 1)
                    expected = total_selected / n_clusters
                    penalties = np.ones(len(remaining))
                    for j, idx in enumerate(remaining):
                        k = int(groups[idx])
                        excess = max(0.0, cluster_counts[k] - expected)
                        penalties[j] = 1.0 / (
                            1.0 + cluster_div_lambda * excess / (expected + 1e-9)
                        )
                    acq_vals = acq_vals * penalties

                sel_local = BatchSelector._choose(acq_vals, self.rng)

            sel_global = remaining[sel_local]
            oracle_y = y_raw[sel_global]

            X_train = np.vstack([X_train, X[sel_global:sel_global+1]])
            y_train = np.append(y_train, oracle_y)
            pool_mask[sel_global] = False
            f_best = max(f_best, oracle_y)

            if groups is not None:
                cluster_counts[int(groups[sel_global])] += 1

            history["acquisition_metadata"].append(dict(acquisition_metadata))
            history["iterations"].append(it)
            history["best_so_far"].append(f_best)
            history["selected_indices"].append(int(sel_global))
            history["y_selected"].append(float(oracle_y))

            if not quiet and (it + 1) % 10 == 0:
                print(f"  iter {it+1:3d}/{n_iters} | "
                      f"selected y={oracle_y:.0f} | f_best={f_best:.0f} | "
                      f"pool={pool_mask.sum()}")

        return history

    def run_simulation_loco(self, X, y_raw, groups, held_out_cluster,
                            max_pool_frac=0.30):
        """Leave-one-cluster-out BO simulation.

        Init = all experiments from clusters != held_out_cluster.
        Pool = all experiments from the held-out cluster.
        Cluster diversity penalty is disabled (irrelevant when pool is
        a single cluster).

        Parameters
        ---
        max_pool_frac : float - cap iterations at this fraction of the pool
            size so that small clusters are evaluated under the same budget
            pressure as large ones (default 0.30 = match the 30/70 split).
            Without this, a cluster of 25 experiments tested over 50 iterations
            exhausts the entire pool, inflating hit-discovery rate and AF.

        Returns the same history dict as run_simulation.
        """
        X = np.asarray(X, dtype=float)
        y_raw = np.asarray(y_raw, dtype=float)
        groups = np.asarray(groups, dtype=int)

        init_idx = np.where(groups != held_out_cluster)[0]
        pool_idx = np.where(groups == held_out_cluster)[0]

        # Cap iterations to avoid exhausting small pools
        budget = max(1, int(len(pool_idx) * max_pool_frac))
        orig_iters = self.n_iterations
        self.n_iterations = min(self.n_iterations, budget)

        print(f"[LOCO] Held-out cluster {held_out_cluster}: "
              f"init={len(init_idx)} (other clusters), "
              f"pool={len(pool_idx)} (cluster {held_out_cluster}), "
              f"budget={self.n_iterations} iters "
              f"({max_pool_frac:.0%} of pool)")

        history = self._run_loop(X, y_raw, init_idx, pool_idx,
                                 groups=None, n_clusters=None,
                                 cluster_div_lambda=0.0)
        self.n_iterations = orig_iters
        return history

    def run_batch(self, X, y_raw, init_fraction=BO_INIT_FRACTION, groups=None):
        """Batch BO simulation using constant_liar or kriging_believer.

        Returns history dict similar to run_simulation but with batch selections.
        """
        X = np.asarray(X, dtype=float)
        y_raw = np.asarray(y_raw, dtype=float)
        n = len(y_raw)

        y_binned = np.clip(y_raw.astype(int), 0, 9)
        if groups is not None:
            groups = np.asarray(groups, dtype=int)
            n_clusters = int(groups.max()) + 1
            init_list, pool_list = [], []
            for cid in range(n_clusters):
                c_idx = np.where(groups == cid)[0]
                if len(c_idx) < 2:
                    init_list.extend(c_idx.tolist())
                    continue
                y_c = y_binned[c_idx]
                try:
                    sss_c = StratifiedShuffleSplit(
                        n_splits=1, train_size=init_fraction,
                        random_state=self.random_state
                    )
                    i_init, i_pool = next(sss_c.split(c_idx, y_c))
                except ValueError:
                    rng_c = np.random.RandomState(self.random_state + cid)
                    perm = rng_c.permutation(len(c_idx))
                    n_init = max(1, int(len(c_idx) * init_fraction))
                    i_init, i_pool = perm[:n_init], perm[n_init:]
                init_list.extend(c_idx[i_init].tolist())
                pool_list.extend(c_idx[i_pool].tolist())
            init_idx = np.array(init_list, dtype=int)
            pool_idx = np.array(pool_list, dtype=int)
            print(f"[BO batch] Per-cluster stratified split: "
                  f"init={len(init_idx)} pool={len(pool_idx)} "
                  f"({n_clusters} clusters)")
        else:
            sss = StratifiedShuffleSplit(
                n_splits=1, train_size=init_fraction, random_state=self.random_state
            )
            init_idx, pool_idx = next(sss.split(X, y_binned))

        X_train = X[init_idx].copy()
        y_train = y_raw[init_idx].copy()
        pool_mask = np.ones(n, dtype=bool)
        pool_mask[init_idx] = False

        history = {
            "iterations": [],
            "acquisition_metadata": [],
            "best_so_far": [],
            "selected_indices": [],
            "y_selected": [],
            "init_indices": init_idx.tolist(),
            "pool_indices": pool_idx.tolist(),
        }

        f_best = y_train.max()
        n_batch_iters = self.n_iterations // self.batch_size

        print(f"[BO batch] init={len(init_idx)}, pool={pool_mask.sum()}, "
              f"batch_size={self.batch_size}, batch_iters={n_batch_iters}")

        for batch_it in range(n_batch_iters):
            remaining = np.where(pool_mask)[0]
            if len(remaining) < self.batch_size:
                print(f"[BO] Pool too small at batch iteration {batch_it}")
                break

            fit_indices = np.r_[init_idx, np.asarray(history["selected_indices"], dtype=int)]
            fit_groups = np.asarray(groups)[fit_indices] if groups is not None else None
            # Published LFBO uses a direct classifier, not spread-based scores.
            # Skip unused calibration explicitly, never reuse an earlier scalar.
            needs_spread = self.acquisition_name in ("ei", "consensus", "lfbo_legacy")
            self.surrogate.fit(X_train, y_train, groups=fit_groups, calibrate=needs_spread)
            X_pool = X[remaining]

            acquisition_metadata = {}
            acq_kwargs = {
                "f_best": f_best,
                "gamma": BO_LFBO_GAMMA,
                "random_state": self.random_state + batch_it,
                "lfbo_adaptive_gamma": self.lfbo_adaptive_gamma,
                "lfbo_instance": self._lfbo,
                    "metadata": acquisition_metadata,
                "lfbo_ssl_instance": self._lfbo_ssl,
            }

            current_batch_size = min(self.batch_size, len(remaining))
            if self.batch_strategy == "diverse_greedy":
                local_indices, _ = BatchSelector.diverse_greedy(
                    self.surrogate, X_train, y_train, X_pool,
                    None, self.acquisition_name, current_batch_size,
                    **acq_kwargs,
                )
            elif self.batch_strategy == "constant_liar":
                local_indices = BatchSelector.constant_liar(
                    self.surrogate, X_train, y_train, X_pool,
                    None, self.acquisition_name, current_batch_size,
                    **acq_kwargs,
                )
            else:  # kriging_believer
                local_indices = BatchSelector.kriging_believer(
                    self.surrogate, X_train, y_train, X_pool,
                    None, self.acquisition_name, current_batch_size,
                    **acq_kwargs,
                )

            history["acquisition_metadata"].append(dict(acquisition_metadata))
            for sel_local in local_indices:
                sel_global = remaining[sel_local]
                oracle_y = y_raw[sel_global]

                X_train = np.vstack([X_train, X[sel_global:sel_global+1]])
                y_train = np.append(y_train, oracle_y)
                pool_mask[sel_global] = False
                f_best = max(f_best, oracle_y)

                history["iterations"].append(batch_it)
                history["best_so_far"].append(f_best)
                history["selected_indices"].append(int(sel_global))
                history["y_selected"].append(float(oracle_y))

            if (batch_it + 1) % 5 == 0:
                print(f"  batch {batch_it+1:3d}/{n_batch_iters} | "
                      f"f_best={f_best:.0f} | pool={pool_mask.sum()}")

        return history

    def run_recommend(self, X_train, y_train, candidates_df, candidate_features, *, groups=None):
        """One-shot ranking for fixed chemistry.

        Parameters
        ----------
        X_train : array — full training feature matrix
        y_train : array — raw 0-9 scores
        candidates_df : DataFrame — candidate process params (from SearchSpace)
        candidate_features : array — featurized candidates (from CandidateFeaturizer)

        Returns
        -------
        results_df : DataFrame with columns for params + predictions + acquisition
        """
        # Fit surrogate
        self.surrogate.fit(X_train, y_train, groups=groups)
        mu, sigma = self.surrogate.predict(candidate_features)

        self.last_acquisition_metadata_ = {}
        acq_kwargs = {
            "f_best": y_train.max(),
            "metadata": self.last_acquisition_metadata_,
            "gamma": BO_LFBO_GAMMA,
            "random_state": self.random_state,
            "lfbo_instance": self._lfbo,
            "lfbo_ssl_instance": self._lfbo_ssl,
        }
        acq_vals = _compute_acquisition(
            self.acquisition_name, self.surrogate,
            X_train, y_train, candidate_features, **acq_kwargs
        )

        results = candidates_df.copy()
        results["pxrd_predicted"] = mu
        results["uncertainty"] = sigma
        results["acquisition_value"] = acq_vals

        results = results.sort_values("acquisition_value", ascending=False)
        return results
