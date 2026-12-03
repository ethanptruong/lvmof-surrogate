# COMPASS / LVMOF-Surrogate

COMPASS prioritizes synthesis conditions using molecular descriptors, recorded process variables, and historical PXRD screening scores. The repository includes a Streamlit interface, prediction pipelines, grouped validation, and Bayesian optimization. Predicted scores support experimental prioritization; they do not establish MOF identity or guarantee convergence to a crystalline material.

## Current source defaults

| Setting | Default |
| --- | --- |
| Displayed score predictor | Random forest with mutual-information feature selection, `rf_mi` |
| Score-regression weights | Unweighted; `BO_TAIL_WEIGHT_ENABLED=False`, effective alpha `0` |
| Acquisition | Published LFBO expected-improvement weighting, `lfbo` |
| LFBO gamma | `0.15`, fixed; adaptive gamma disabled |
| Batch selection | Three recipes, `diverse_greedy` |
| Diversity weight | `0.3` |
| Planned reaction duration | 72 hours |
| Planned solvent volume | 2 mL |
| Fixed metal-to-linker ratio | 1 when ratio search is disabled |
| Interactive spread calibration | Disabled for published LFBO; retained for acquisitions using spread |

Definitions are in [config.py](config.py), [main.py](main.py), and [bo_core.py](bo_core.py). Duration, volume, ratio, and target chemistry describe the planned experiment and require explicit values appropriate to the lab workflow. Retained alpha `0.5` is inactive while score weighting is disabled. Regression weighting and LFBO acquisition weighting are separate policies.

### LFBO weighting and ties

[lfbo_reference.py](lfbo_reference.py) preserves the authors' positive-utility weights, all-observation negative reference, and complete weight normalization, with signs adapted from minimization to score maximization. A separate random-forest acquisition classifier uses the fitted regression pipeline's feature representation. This adapts the published weighting without reproducing every benchmark setting.

Strict threshold ties contribute zero positive utility. If no observation exceeds the threshold, every candidate receives acquisition priority zero. Batch selection then uses seeded tie handling and diversity. Metadata labels this route `no_positive_utility` with `equal_priority`; no implicit EI fallback occurs. Such a batch represents exploration without a learned LFBO ranking. LFBO-SSL and rank-target recommendation are disabled pending separate validation.

## Distinct prediction outputs

| Output | Meaning |
| --- | --- |
| Ordinal classifier | Three score categories: 0–2, 3–5, and 6–9. Classifier validation applies to this task. |
| Displayed PXRD prediction | Regression estimate on the recorded 0–9 screening-score scale. Validate with held-out raw-score errors. |
| LFBO acquisition value | Weighted-classifier priority for selecting experiments, not a probability of successful synthesis. |
| Ensemble spread and chemistry similarity | Model and descriptor diagnostics, without an established calibrated interval or success probability. |

The BO screening-hit threshold of 7 differs from the ordinal classifier's upper-category boundary of 6. Neither threshold establishes framework structure or phase purity.

## Validation scope

[publication_validation.py](publication_validation.py) implements nested grouped prediction validation. Groups use canonical precursor identity and the unordered linker pair, defined independently of outcomes in [scientific_contracts.py](scientific_contracts.py). Whole groups stay outside their training partition. Imputation, variance filtering, learned representations, and MI selection fit within the relevant training fold; parameter selection uses inner folds. The default nested run uses three outer and three inner folds and evaluates ordinal classification and raw-score regression separately. Current prediction pipelines omit the archived fixed-target SMOTE step.

These groups do not reconstruct missing campaign, operator, or chronology information. Grouped validation measures a specified chemistry holdout, not automatically an independent laboratory campaign. Warm-start finite-pool replay within represented chemistry and prediction on withheld chemistry groups require separate reports. Neither retrospective task establishes prospective optimization success.

Fresh runs record input, code, feature-schema, and environment identities. Recommendation models fit current data per request. Feature caches and tuned settings require compatible provenance; incompatible tuning checkpoints fall back to declared settings. Archived metrics do not automatically validate a new serving fit.

Published LFBO does not use regression spread to select its batch. Interactive LFBO therefore fits the prediction pipeline once and reports raw ensemble spread. The five additional diagnostic calibration fits remain part of explicit validation rather than each recommendation request. Other acquisition modes retain their existing calibration behavior.

Raw features are assembled into disk-backed arrays and loaded through read-only memory maps. Preprocessing uses bounded column blocks while retaining the original row order, feature schema, statistics, and selection rules. `COMPASS_SCRATCH_DIR` selects the scratch directory; large arrays require disk-backed storage with adequate free space. This reduces temporary RAM allocations without reducing the dataset, candidate pool, or selected features. Hardware sizing still requires a completed recommendation on the deployment's data and machine type.

## Private inputs and installation

The public source does not supply the laboratory experiment workbook or a ready-to-use trained scientific system. A working installation requires:

- An experiment workbook matching [config.py](config.py) and the data contracts. The default path is `data/Experiments_with_Calculated_Properties_no_linker.xlsx`; `--data` selects another workbook. Experiment identifiers must be nonblank and unique. Recorded PXRD outcomes must be integers from 0 through 9; missing outcomes remain missing.
- The COSMO solvent index `data/VT-2005_Sigma_Profile_Database_Index_v2.xlsx` and matching profiles in `data/solvent_cosmo/`.
- The configured TEP model and ChemBERTa resources. Source code checks the TEP model checksum and selects a fixed ChemBERTa revision. First use requires local resources or access to their configured download locations.
- Python and native scientific dependencies. The [Dockerfile](Dockerfile) uses Python 3.12 and CPU PyTorch. [requirements.txt](requirements.txt) lists the scientific and web packages; not every dependency is pinned.

For the local installation script:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
bash install.sh
```

[install.sh](install.sh) installs Mordred with `--no-deps`, restores the project's NumPy pin, and selects PyTorch's CUDA 12.6 wheel index. The Dockerfile supplies the CPU installation path and required Linux libraries. Installing `requirements.txt` alone omits the separately installed Mordred and PyTorch components.

## Usage

Run commands from the repository root with dependencies and private inputs available.

```bash
# Web interface
streamlit run app/streamlit_app.py

# Refresh features without independent validation or parameter tuning
python main.py --data path/to/experiments.xlsx --skip-tuning

# Run fresh nested classification and regression validation
python main.py --data path/to/experiments.xlsx

# Generate a recommendation using source defaults
python main.py --data path/to/experiments.xlsx --bo --bo-mode recommend \
  --bo-precursor 'PRECURSOR_SMILES' --bo-linker 'LINKER_SMILES' \
  --bo-reaction-hours 72 --bo-total-volume-ml 2 --bo-metal-over-linker 1
```

Replace the uppercase SMILES placeholders with the intended structures. Add `--bo-modulator` for a modulator, `--bo-campaign` for the campaign name, and `--bo-observed-pairs` to restrict solvent pairs to pairs present in training records. `--bo-preview` records a preview without updating campaign state or making the preview eligible for result assimilation. Protocol-driven validation uses `publication_validation.py --data-file ... --protocol ... --output-dir ... --mode ...`; `validate_protocol` defines the accepted schema.

Validation artifacts are written under `docs/validation/`. Recommendations export scored recipes and metadata under `docs/`, with operational history under `checkpoints/`. These outputs contain laboratory data and belong in private storage.

## Laboratory result loop

### Recorded-data analysis view

Source workbooks remain unchanged during training and validation. When complete
component volumes agree with the recorded total, fraction truncation bounded at
0.001 is reconciled from those volumes in a copied analysis view. Material
composition conflicts still fail validation. Missing solvent information remains
missing and receives the existing fold-local missingness treatment.

Training eligibility excludes only the documented unsupported neutral
tetravalent B(F)4 motif connected through fluorine to a metal. The recorded graph
is never repaired or fitted, and other molecular parsing defects remain errors.
Eligibility uses molecular inputs without reading outcomes. Private feature and
recommendation receipts record source, eligible and scored counts, excluded
records, fraction transformations and input identities. Workbook changes during
a recommendation invalidate the result. These operational checks do not establish
predictive accuracy on the current serving population.

Canonical recipes are scored after rounding and enforcement of declared process bounds. Selected recipes are distinct within a batch. **Automatic exclusion across batches is not implemented.** Compare proposed recipes against pending and completed experiments before execution.

Record the executed recipe and measured outcome with a unique experiment identifier. Recommendation-linked outcomes also require the recommendation request identifier, campaign identifier, recommended recipe identifier, and completed status. The result interface preserves the proposed recipe and records execution changes. Campaign updates consume eligible completed results once; previews and unlinked rows do not advance campaign state. Changes or removal of an already assimilated result require an explicit campaign reset and replay.

## Legacy documentation and figures

The previous public README is preserved byte-for-byte in [docs/archive/README_legacy.md](docs/archive/README_legacy.md). **Every result, numerical performance claim, and figure referenced by the archive is a legacy artifact and does not validate the current implementation or defaults.** The archive retains its original relative figure paths. Historical UMAP/KMeans grouping, SMOTE descriptions, model comparisons, and optimization claims are not the current validation specification.

## LFBO primary references

- Song, J., Yu, L., Neiswanger, W., and Ermon, S. [A General Recipe for Likelihood-free Bayesian Optimization](https://proceedings.mlr.press/v162/song22b.html). ICML 2022, PMLR 162, 20384–20404.
- [Authors' LFBO implementation](https://github.com/lfbo-ml/lfbo). The weighting adaptation records [model.py at commit 7d3364dd0eeab5ac2cfcfcb17c02473d89146195](https://github.com/lfbo-ml/lfbo/blob/7d3364dd0eeab5ac2cfcfcb17c02473d89146195/model.py) as its source and retains the upstream MIT notice in `lfbo_reference.py`.
