"""Recommend page - the primary chemist workflow.

Wizard layout:
  Step 1 - target chemistry (linker / precursor / modulator SMILES)
  Step 2 - batch size slider
  Step 3 - advanced options (collapsible)
  Then: Get Recommendations button -> background BO run -> friendly results table.
"""

from __future__ import annotations

import os
import re
import sys

# Path bootstrap
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.services import bo_runner, data_writer  # noqa: E402
from app.ui.components import (page_header, render_recommendations_table,
                                show_log_panel, smiles_input)  # noqa: E402
from config import BO_BATCH_SIZE, BO_DEFAULT_SURROGATE  # noqa: E402

st.set_page_config(page_title="Recommend \u00b7 COMPASS",
                   layout="wide")

page_header(
    "Recommend Experiments",
    caption="Get the next batch of synthesis conditions",
)


def _follow_replacement(current):
    """Follow only a finite, valid chain of saved recommendation replacements."""
    original = current
    seen = {current.job_id}
    for _ in range(8):
        if not current.cancelled or not current.restarted_as:
            return current
        replacement = bo_runner.load_job(current.restarted_as)
        if (replacement is None or replacement.kind != "recommend"
                or replacement.job_id in seen
                or bo_runner.get_recommend_request(replacement.job_id) is None):
            return original
        seen.add(replacement.job_id)
        current = replacement
    return original

# Keep a durable job reference in the URL so a refresh or a new Streamlit
# session reconnects to the same calculation instead of starting another.
for _key in ("rec_status", "rec_csv", "rec_meta", "rec_finished_job_id"):
    st.session_state.setdefault(_key, None)
bo_runner.resume_pending_cancellations()
_job_id = st.query_params.get("job")
_status = st.session_state.get("rec_status")
if _job_id and (_status is None or _status.job_id != _job_id):
    _status = bo_runner.load_job(_job_id)
    if _status is not None and _status.kind != "recommend":
        _status = None
    st.session_state["rec_status"] = _status
    st.session_state["rec_csv"] = None
    st.session_state["rec_meta"] = None
    st.session_state["rec_finished_job_id"] = None
    if _status is None:
        st.error("Saved run unavailable. Start a new recommendation below.")
if _status is not None:
    bo_runner.refresh_status(_status)
    _replacement = _follow_replacement(_status)
    if _replacement.job_id != _status.job_id:
        _status = _replacement
        st.session_state["rec_status"] = _status
        st.session_state["rec_csv"] = None
        st.session_state["rec_meta"] = None
        st.session_state["rec_finished_job_id"] = None
        st.query_params["job"] = _status.job_id

_surrogate_options = ["rf_mi", "rf_cl_mi", "xgb_mi", "xgb_cl_mi", "rf_cl_only", "xgb_cl_only"]
_acq_options = ["lfbo", "ei", "thompson", "random"]
_acq_labels = {"lfbo": "LFBO (published weighting)", "ei": "EI (ensemble spread heuristic)",
               "thompson": "Ensemble member sampling (heuristic)", "random": "Uniform random priority"}
_supported_acquisitions = tuple(_acq_options)
_historical_request = bo_runner.get_recommend_request(_status.job_id) if _status is not None else None
_historical_acquisition = (_historical_request or {}).get("bo_acquisition")
if isinstance(_historical_acquisition, str) and _historical_acquisition not in _acq_options:
    _acq_options.append(_historical_acquisition)  # Preserve the identity of an old saved run.

_form_defaults = {
    "rec_batch_size": int(BO_BATCH_SIZE),
    "rec_surrogate": BO_DEFAULT_SURROGATE if BO_DEFAULT_SURROGATE in _surrogate_options else "rf_mi",
    "rec_acquisition": bo_runner.RECOMMEND_DEFAULT_ACQUISITION,
    "rec_feasibility": False, "rec_observed_pairs": True, "rec_include_mlr": False,
    "rec_duration": 72.0, "rec_volume": 2.0, "rec_ratio": 1.0,
    "rec_campaign": "default", "rec_preview": False,
}
for _key, _value in _form_defaults.items():
    st.session_state.setdefault(_key, _value)
if _status is not None and st.session_state.get("rec_hydrated_job_id") != _status.job_id:
    _saved = bo_runner.get_recommend_request(_status.job_id)
    if _saved is not None:
        for _field, _argument in (("rec_linker", "bo_linker"),
                                 ("rec_precursor", "bo_precursor"),
                                 ("rec_modulator", "bo_modulator")):
            _value = _saved.get(_argument)
            if _value is None or isinstance(_value, str):
                st.session_state[_field] = _value or ""
        _batch = _saved.get("bo_batch_size")
        if type(_batch) is int and _batch > 0:
            st.session_state["rec_batch_size"] = _batch
        for _field, _argument, _options in (("rec_surrogate", "bo_surrogate", _surrogate_options),
                                            ("rec_acquisition", "bo_acquisition", _acq_options)):
            if _saved.get(_argument) in _options:
                st.session_state[_field] = _saved[_argument]
        for _field, _argument in (("rec_feasibility", "bo_feasibility"),
                                 ("rec_observed_pairs", "bo_observed_pairs"),
                                 ("rec_include_mlr", "bo_include_mlr")):
            if type(_saved.get(_argument)) is bool:
                st.session_state[_field] = _saved[_argument]
        for _field, _argument in (("rec_duration", "bo_reaction_hours"),
                                 ("rec_volume", "bo_total_volume_ml"),
                                 ("rec_ratio", "bo_metal_over_linker")):
            _value = _saved.get(_argument)
            if isinstance(_value, (int, float)) and _value > 0:
                st.session_state[_field] = float(_value)
        if isinstance(_saved.get("bo_campaign"), str):
            st.session_state["rec_campaign"] = _saved["bo_campaign"]
        st.session_state["rec_preview"] = bool(_saved.get("bo_preview", False))
        st.session_state["rec_hydrated_job_id"] = _status.job_id
_job_running = _status is not None and _status.running

# -- Step 1: target chemistry ---
st.subheader("Target Chemistry")
st.caption("Paste SMILES strings below. The 2D structures appear next to each "
           "field")

linker_check    = smiles_input("Linker SMILES",    key="rec_linker",
                                required=True,
                                help_text="The organic linker (e.g. a phosphine ligand).")
precursor_check = smiles_input("Metal Precursor SMILES", key="rec_precursor",
                                required=True,
                                help_text="The metal precursor complex.")
modulator_check = smiles_input("Modulator SMILES", key="rec_modulator",
                                required=False,
                                help_text="Optional - leave blank for none.")

chemistry_inputs_ok = (
    (linker_check.ok and not linker_check.is_blank)
    and (precursor_check.ok and not precursor_check.is_blank)
    and (modulator_check.is_blank or modulator_check.ok)
)
any_chemistry = not (linker_check.is_blank
                     and precursor_check.is_blank
                     and modulator_check.is_blank)

st.divider()

# -- Step 2: batch size ---
st.subheader("Number of Recommendations")
batch_size = st.slider("Batch size", min_value=1,
                       max_value=max(10, st.session_state["rec_batch_size"]),
                       key="rec_batch_size", step=1,
                       help="The model will recommend this many synthesis "
                            "conditions to try in parallel.")

st.divider()

# -- Step 3: advanced options ---
with st.expander("Advanced Options", expanded=False):
    col_a, col_b = st.columns(2)
    with col_a:
        surrogate = st.selectbox(
            "Surrogate model",
            options=_surrogate_options, key="rec_surrogate",
            help="Selects the regression predictor and the fitted representation used by published LFBO. Current predictive reliability is unvalidated.",
        )
        acquisition = st.selectbox(
            "Acquisition function",
            options=_acq_options,
            key="rec_acquisition",
            format_func=lambda value: _acq_labels.get(value, value),
            help="Published LFBO expected-improvement weighting is the default. Priorities are ranking values, not success probabilities. LFBO-SSL is disabled pending validation.",
        )
    with col_b:
        feasibility = True
        st.caption("Declared process bounds are enforced after recipe rounding. This checks numerical constraints, not chemical compatibility or vessel suitability.")
        observed_pairs = st.checkbox(
            "Restrict to observed solvent pairs",
            key="rec_observed_pairs",
            help="Limit the search to solvent pairs that appear together in "
                 "the training data. This is recommended because COMPASS can recommend solvents that we know we have",
        )
        include_mlr = st.checkbox(
            "Include precursor:linker molecular ratio in search",
            key="rec_include_mlr",
            help="Otherwise use the explicit fixed ratio below. No stoichiometry is inferred from the molecular graph.",
        )

st.subheader("Planned experiment")
_duration_col, _volume_col, _ratio_col = st.columns(3)
with _duration_col:
    reaction_hours = st.number_input("Reaction duration (h)", min_value=0.1, key="rec_duration", step=1.0)
with _volume_col:
    total_volume_ml = st.number_input("Total solvent volume (mL)", min_value=0.1, key="rec_volume", step=0.1)
with _ratio_col:
    metal_over_linker = st.number_input("Fixed precursor molecules per linker", min_value=0.01,
                                      key="rec_ratio", step=0.1, disabled=include_mlr)
campaign_name = st.text_input("Campaign name", key="rec_campaign",
    help="Search state is separate for each canonical target and declared search policy.")
preview = st.checkbox("Preview only", key="rec_preview",
    help="Generate scored recipes without changing scientific campaign state. Preview picks are excluded from result assimilation.")
st.caption("Scores prioritize screening. Ensemble spread and chemistry similarity are not validated success probabilities or prediction intervals.")
st.divider()

# -- Action button ---
disabled_reason = None
if _job_running:
    disabled_reason = "A recommendation is already running. Progress appears below."
elif acquisition not in _supported_acquisitions:
    disabled_reason = "This saved acquisition is historical and disabled for new requests. Select a supported method above."
elif not chemistry_inputs_ok:
    disabled_reason = "Fix the SMILES errors above to continue."
elif not any_chemistry:
    disabled_reason = "Provide valid linker and metal precursor SMILES."

go = st.button("Get recommendations", type="primary",
               disabled=bool(disabled_reason), width="stretch")
if disabled_reason:
    st.caption(f":orange[{disabled_reason}]")

if go:
    try:
        new_status = bo_runner.start_recommend(
            linker_smiles=linker_check.canonical or linker_check.raw or None,
            precursor_smiles=precursor_check.canonical or precursor_check.raw or None,
            modulator_smiles=modulator_check.canonical or modulator_check.raw or None,
            batch_size=batch_size,
            surrogate=surrogate,
            acquisition=acquisition,
            feasibility=feasibility,
            observed_pairs=observed_pairs,
            include_mlr=include_mlr, reaction_hours=reaction_hours, total_volume_ml=total_volume_ml,
            metal_over_linker=metal_over_linker, campaign=campaign_name, preview=preview,
        )
    except Exception as exc:
        st.error(f"Unable to start recommendation: {exc}")
    else:
        st.session_state["rec_csv"] = None
        st.session_state["rec_meta"] = None
        st.session_state["rec_finished_job_id"] = None
        st.session_state["rec_status"] = new_status
        st.query_params["job"] = new_status.job_id
        st.rerun()

status: bo_runner.RunStatus | None = st.session_state.get("rec_status")


@st.fragment(run_every=("2s" if status is not None and status.running else
                        "5s" if status is not None and status.cancelled else None))
def _render_run_progress() -> None:
    current = st.session_state.get("rec_status")
    if current is None:
        return
    bo_runner.refresh_status(current)
    st.divider()
    st.subheader("Run progress")
    if current.running:
        st.status(current.phase, state="running")
        st.caption("Calculation runs in the background. Refreshing this page reconnects to the same run.")
        if st.button("Stop calculation", key=f"stop_{current.job_id}",
                     disabled=current.cancel_requested):
            try:
                st.session_state["rec_status"] = bo_runner.cancel_job(current.job_id)
            except (OSError, ValueError, RuntimeError) as exc:
                st.error(f"Unable to stop this calculation: {exc}")
            else:
                st.rerun()
        if current.cancel_requested:
            st.caption("Stopping calculation. A new run becomes available after shutdown.")
        if current.cancel_error:
            st.error(current.cancel_error)
    elif current.cancelled:
        st.status("Calculation cancelled", state="complete")
        st.caption("Inputs and the run log are saved. Earlier completed results are preserved.")
        if current.restarted_as:
            replacement = _follow_replacement(current)
            if replacement.job_id != current.job_id:
                st.rerun()
    elif current.error is None:
        st.status("Recommendations ready", state="complete")
    else:
        st.status("Recommendation failed", state="error")
        st.error(current.error)
    st.caption(f"Elapsed: {current.elapsed_seconds:.0f} s")
    show_log_panel(current.log)

    if not current.running and st.session_state["rec_finished_job_id"] != current.job_id:
        if current.cancelled:
            st.session_state["rec_csv"] = None
            st.session_state["rec_meta"] = None
        elif current.error is None and isinstance(current.result, dict):
            st.session_state["rec_csv"] = current.result.get("csv_path")
            st.session_state["rec_meta"] = current.result.get("meta")
        st.session_state["rec_finished_job_id"] = current.job_id
        # One full rerun publishes results and re-enables the start button.
        # Subsequent renders are static; active runs only rerender this panel.
        st.rerun()


_render_run_progress()

# -- Scientific descriptors: never convert heuristic values into reliability bands.
meta = st.session_state.get("rec_meta")
if meta:
    st.divider()
    st.info("Predictive reliability for this serving model and target is unvalidated. Ensemble spread is a descriptive model disagreement, not a confidence interval.")
    sim = meta.get("similarity") or {}
    if sim.get("max_sim") is not None:
        st.write(f"Maximum fixed-feature cosine: {sim['max_sim']:.3f}")
        st.caption(f"Descriptive representation similarity. Selected neighbors: {sim.get('neighbors', 'unavailable')}. No reliability bands have been validated.")
    fingerprint = sim.get("fingerprint") or {}
    if fingerprint:
        component_rows = []
        component_values = fingerprint.get("components") or {}
        joint_values = (fingerprint.get("nearest_joint_match") or {}).get("components") or {}
        for role, label in (("linker", "Linker"), ("precursor", "Metal precursor"), ("modulator", "Modulator")):
            maximum = (component_values.get(role) or {}).get("maximum_similarity")
            same_neighbor = joint_values.get(role)
            component_rows.append({
                "Component": label,
                "Independent maximum Tanimoto": "Unavailable" if maximum is None else f"{maximum:.3f}",
                "At highest weighted fingerprint match": "Unavailable" if same_neighbor is None else f"{same_neighbor:.3f}",
            })
        st.dataframe(pd.DataFrame(component_rows), hide_index=True, width="stretch")
        st.caption(
            f"Morgan fingerprints: radius {fingerprint.get('radius', 'unavailable')}, "
            f"{fingerprint.get('n_bits', 'unavailable')} bits. Independent maxima refer to potentially different training rows. "
            "The last column uses one shared row selected by weighted fingerprint similarity. "
            "Missing components are unavailable. These scores describe molecular representations, not predictive reliability."
        )
    cal = meta.get("calibration") or {}
    spread_label = "Raw ensemble spread" if cal.get("quantity") == "ensemble_spread" else "Ensemble spread"
    st.caption(f"{spread_label}. Scaling status: {cal.get('status', 'unavailable')}. Independent coverage validation: {cal.get('coverage_validation', 'unavailable')}.")
    acquisition_meta = meta.get("acquisition") or {}
    if acquisition_meta:
        st.write(f"Scoring method: {acquisition_meta.get('effective_method', 'unavailable')} | Representation: {acquisition_meta.get('representation', 'unavailable')}")
        if acquisition_meta.get("degeneracy_reason"):
            st.info("No positive observed improvement utility was available. Equal acquisition priorities were resolved by the recorded seed and batch rule.")
        if acquisition_meta.get("fallback_reason"):
            st.info(f"Method changed: {acquisition_meta['fallback_reason']}")
    campaign_meta = meta.get("campaign") or {}
    st.caption(f"New completed results assimilated: {campaign_meta.get('completed_results_assimilated', 0)}. Repeating a request without a new linked outcome does not update the search region.")

# -- Results panel ---
csv_path = st.session_state.get("rec_csv")
if csv_path:
    st.divider()
    st.subheader("Recommendations")
    st.caption("These are the exact recipes scored by the model. Record the executed recipe and any changes on Record Result; the original prediction is not reassigned to an edited recipe.")
    render_recommendations_table(csv_path, top_n=10, editable=False)
    with open(csv_path, "rb") as _csv_file:
        st.download_button("Download scored recipes", _csv_file.read(),
                           file_name=os.path.basename(csv_path), mime="text/csv", width="stretch")

# -- SHAP explanation panel ---
_shap_meta = (meta or {}).get("shap_batch") if meta else None
if _shap_meta and _shap_meta.get("rows"):
    st.divider()
    st.subheader("Why these picks? (SHAP feature attribution)")
    st.caption(
        "For each recommendation, the features that most pushed the predicted "
        "crystallinity up (**+**, green) or down (**-**, red). SHAP values are "
        "in score units. These describe the regression predictor, not a causal chemical mechanism or the acquisition classifier."
    )
    for _row in _shap_meta["rows"]:
        _rank = _row.get("rank", "?")
        _desc = _row.get("row_descriptor") or {}
        _label_bits = []
        if "temperature_k" in _desc:
            _label_bits.append(f"T={_desc['temperature_k']}K")
        if "linker_conc" in _desc:
            _label_bits.append(f"linker_conc={_desc['linker_conc']}")
        if "solvent_1" in _desc:
            _s1 = _desc["solvent_1"]
            _s2 = _desc.get("solvent_2", "")
            _label_bits.append(f"{_s1}" + (f"/{_s2}" if _s2 and _s2 != "NA" else ""))
        _summary = " · ".join(str(b) for b in _label_bits)
        with st.expander(f"Rank {_rank} - {_summary}", expanded=(_rank == 1)):
            _contribs = _row.get("contributions") or []
            if not _contribs:
                st.caption("No attributions available.")
                continue
            _rows = []
            for c in _contribs:
                _rows.append({
                    "Feature":    c.get("name", "?"),
                    "SHAP":       c.get("shap_value", 0.0),
                    "Feature value": (f"{c['feature_value']:.3g}"
                                       if c.get("feature_value") is not None
                                       else "-"),
                })
            _df = pd.DataFrame(_rows)
            st.bar_chart(_df.set_index("Feature")["SHAP"])
            st.dataframe(_df, hide_index=True, width="stretch")
