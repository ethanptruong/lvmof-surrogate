"""Documentation of the corrected serving and validation paths."""
from __future__ import annotations
import os
import sys
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import streamlit as st
from app.ui.components import page_header
st.set_page_config(page_title="Model Documentation · COMPASS", layout="wide")
page_header("Model documentation", caption="What each number measures and which evidence supports its use.")
st.info("The corrected implementation is a research screening tool. Current target-level reliability and prospective optimization benefit are unvalidated unless a matching archived evaluation explicitly reports those results.")
st.subheader("Prediction target")
st.markdown("""
The regression predictor estimates the laboratory's operational PXRD score from 0 to 9.
A score is an ordinal screening observation. Equal score increments do not represent equal
changes in crystalline fraction. Score 0 records no product. Missing outcomes remain unscored.
The separate classification task uses categories 0–2, 3–5 and 6–9. Retrospective hit analyses
use their declared threshold, currently score 7 or above. These are different endpoints.
Diffraction order alone does not establish MOF connectivity, phase purity, porosity or function.
""")
st.subheader("Current default configuration")
st.markdown("""
**RF+MI is the default representation.** The displayed 0–9 score uses unweighted
regression. Published LFBO acquisition weights remain unchanged and rank expected
improvement separately from the displayed score.

RF+CL+MI remains an available research alternative. The previous alpha 0.5 score
weighting is retained for explicit research comparisons, with weighting disabled
for ordinary score prediction. The reference LFBO gamma is fixed at 0.15; batch
size is 3 and the diversity coefficient is 0.3. These are evaluated baseline choices,
not evidence of globally optimal settings.

Planned duration remains an explicit prospective input. Missing historical
measurement or provenance information remains unknown rather than reconstructed.
""")
st.subheader("Feature and model pipeline")
st.markdown("""
The application validates record IDs, score ranges, molecular graphs and ordered feature names.
Molecular descriptors, fingerprint bits, precursor metadata, solvent properties and raw process
values form a fixed schema. Data-dependent imputation, filtering, scaling and feature selection
are fitted inside each training fold. Discrete versus continuous feature types are explicit.
The contrastive representation uses categorical outcome labels separately from the regressor's raw score target.
A recommendation uses the selected regression variant. Classification figures describe a separate task.
""")
st.subheader("Published LFBO and batch selection")
st.markdown("""
**LFBO is the default.** The published expected-improvement construction uses
improvement-weighted positive copies and negative reference copies of every observed point.
The acquisition classifier receives the selected regression pipeline's fitted representation.
Its output is a ranking priority, not a calibrated probability of synthesis success.
When no positive improvement utility exists, all acquisition priorities are equal; the recorded
seed and batch rule resolve ties. No hidden switch to Expected Improvement occurs for this case.
The historical LFBO weighting is named `lfbo_legacy` in research code. LFBO-SSL is disabled
until a separate method specification and matched validation support its use.

The default batch rule combines acquisition ranking with diversity between canonical recipes.
Other supported rules record their actual scoring method. These choices are optimization heuristics
requiring comparison under a declared experimental budget; their names do not establish an advantage.
The EI option applies a Gaussian formula to ensemble spread without a validated predictive distribution.
The member-sampling option draws a forest tree or bootstrap model. This is a heuristic, not a calibrated
posterior sample. These limitations apply even when an acquisition returns a precise numerical priority.
""")
st.subheader("Ensemble spread and similarity")
st.markdown("""
For a random forest, ensemble spread describes variation across tree predictions. For XGBoost,
spread describes variation across bootstrap models. A fitted scaling factor is reported as such.
Interactive published-LFBO recommendations report raw spread. LFBO selection does not use spread,
so diagnostic calibration fits run through explicit validation rather than every recommendation.
Neither quantity independently separates measurement noise from model error or establishes a prediction interval.
A low spread does not prove familiarity with the target. A large spread does not prove novelty.

Chemistry similarity is a descriptive comparison in a fixed feature space, with zero bits retained.
Fingerprint similarities and feature cosine are different metrics. No low/medium/high reliability
bands are displayed without measured relationships to withheld-chemistry prediction errors.
Separate linker, precursor and modulator Tanimoto maxima describe each role. Independent maxima
refer to potentially different training rows; the comparison at the highest weighted fingerprint
match uses a single shared row. Neither comparison establishes joint synthesis compatibility.
""")
st.subheader("Recipes and campaign state")
st.markdown("""
A valid precursor and linker are required. A blank modulator means zero modulator dose.
Duration, solvent volume and any fixed metal:linker ratio are explicit inputs.
Recipes are rounded to the declared bench resolution, mixture components are canonicalized,
and duplicate physical recipes are removed before featurization and scoring.
The results table and CSV retain those exact scored recipes.

Record the recipe executed at the bench on **Record Result**. Proposed values and execution
overrides remain separate. A changed recipe does not inherit the original model prediction.
A request identifier links a completed experiment to its originating recommendation.
Only new, completed, matched results update the campaign search region, once per result ID.
Repeating a request does not count as experimental failure. Preview requests do not update
scientific state. Different target identities or declared search policies have separate state.
Numerical bounds and the solvent domain are part of campaign identity. Changing either starts
a separate search history; completed results are not automatically migrated between domains.
""")
st.subheader("Evidence and validation")
st.markdown("""
**Within-family replay** places observations from represented chemistry families in both
initial training and the candidate pool. This measures selection among remaining recorded
experiments. It does not establish performance on a new precursor or linker family.

**Withheld-chemistry validation** holds out canonical precursor–linker groups. Hyperparameter
selection uses inner folds of the outer training data. Raw records, split IDs, feature schema,
model choices, code identity and per-row predictions are archived with each evaluation.
All-zero-spread mistakes remain in the interval-coverage denominator.
Spread scaling is fitted inside each outer training partition. Raw and scaled coverage, width
and bias are then measured on the untouched outer test groups. The 1- and 2-spread bands have
no assigned nominal probability. These diagnostics describe their archived model and score-weight
policies. An archived result does not establish a newly fitted model's or a new target's reliability.

**Prospective optimization** requires a traceable sequence of requests, executed experiments
and measured outcomes under a declared budget. Retrospective enrichment is not elapsed-time savings.
Repeated seeds measure variation within the specified replay; they are not independent laboratory campaigns.
Nonsignificant paired comparisons do not establish equivalence. Reported comparisons include
paired effects, direct statistical tails and the declared multiple-testing adjustment.
""")
st.subheader("Repeated syntheses and repeated measurements")
st.markdown("""
An independently repeated synthesis retains its own experiment ID and outcome, even when
every recorded condition matches an earlier run. Duplicate record IDs are rejected; identical
recipes across distinct experiments are retained. Keeping only the highest outcome would
replace observed reproducibility with a selected best-case response.

Repeated PXRD measurements of one physical sample are measurements within one synthesis,
not additional independent synthesis outcomes. Uncertain historical records need source-record
review; identical conditions alone do not establish accidental duplication.

The grouped validation keeps the same canonical precursor-linker group within one fold,
including repeated recipes. The current retrospective replay selects recorded experiments,
so its hit count is not a count of distinct successful recipes. Frequently repeated conditions
receive greater representation in record-level training and evaluation. Recipe-balanced
sensitivity analyses require a separately declared policy and sufficiently complete recipe metadata.
""")
st.subheader("Reading the evidence page")
st.markdown("""
**Model Confidence** distinguishes archived evaluations by data, feature and code identities.
Matching identities establish provenance, not predictive validity. Classification discrimination,
regression error and interval coverage are separate measurements. Historical plots from the old
pipeline remain historical artifacts and do not validate the corrected serving model.
SHAP attribution explains a predictor's fitted response; it does not establish a causal chemical mechanism.
""")
st.markdown("[Published LFBO, Song et al. (2022)](https://proceedings.mlr.press/v162/song22b.html) · [Regression calibration, Kuleshov et al. (2018)](https://proceedings.mlr.press/v80/kuleshov18a.html)")
