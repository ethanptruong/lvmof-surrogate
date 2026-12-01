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
_acq_options = ["lfbo", "lfbo_ssl", "ei", "thompson", "consensus", "random"]
_form_defaults = {
    "rec_batch_size": int(BO_BATCH_SIZE),
    "rec_surrogate": BO_DEFAULT_SURROGATE if BO_DEFAULT_SURROGATE in _surrogate_options else "rf_mi",
    "rec_acquisition": bo_runner.RECOMMEND_DEFAULT_ACQUISITION,
    "rec_feasibility": False, "rec_observed_pairs": True, "rec_include_mlr": False,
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
    (linker_check.is_blank or linker_check.ok)
    and (precursor_check.is_blank or precursor_check.ok)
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
            help="Random forest variants are recommended for ranking quality.",
        )
        acquisition = st.selectbox(
            "Acquisition function",
            options=_acq_options,
            key="rec_acquisition",
            help="LFBO is the default and trains on observed experiments. "
                 "LFBO-SSL also trains on surrogate-labeled candidates "
                 "and requires more computation.",
        )
    with col_b:
        feasibility = st.checkbox(
            "Use feasibility prior",
            key="rec_feasibility",
            help="Penalises recommendations whose temperature exceeds the "
                 "solvent boiling point.",
        )
        observed_pairs = st.checkbox(
            "Restrict to observed solvent pairs",
            key="rec_observed_pairs",
            help="Limit the search to solvent pairs that appear together in "
                 "the training data. This is recommended because COMPASS can recommend solvents that we know we have",
        )
        include_mlr = st.checkbox(
            "Include metal:linker ratio in search",
            key="rec_include_mlr",
            help="Otherwise the metal:linker ratio is fixed by the SMILES "
                 "phosphine count.",
        )

st.divider()

# -- Action button ---
disabled_reason = None
if _job_running:
    disabled_reason = "A recommendation is already running. Progress appears below."
elif not chemistry_inputs_ok:
    disabled_reason = "Fix the SMILES errors above to continue."
elif not any_chemistry:
    disabled_reason = ("Provide at least one of linker / metal precursor / modulator "
                       "to target a specific chemistry.")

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
            include_mlr=include_mlr,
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

# -- Meta banners (similarity, calibration, layout) ---
meta = st.session_state.get("rec_meta")
if meta:
    st.divider()
    sim = meta.get("similarity")
    if sim:
        _ms = sim.get("max_sim")
        _lvl = sim.get("level")
        if _lvl == "low":
            st.error(
                f"**Extrapolation warning** - target chemistry has low "
                f"similarity to training data (max cosine = {_ms:.3f}). "
                f"The surrogate is extrapolating; these recommendations are "
                f"informed guesses and should be treated as exploratory."
            )
        elif _lvl == "medium":
            st.warning(
                f"Moderate similarity to training data "
                f"(max cosine = {_ms:.3f}). Some extrapolation risk - expect "
                f"wider error bars than the surrogate reports."
            )
        else:
            st.success(
                f"Target chemistry is close to training data "
                f"(max cosine = {_ms:.3f}) - surrogate predictions should be reliable."
            )
    cal = meta.get("calibration")
    if cal:
        _scale = cal.get("sigma_scale")
        _q = cal.get("quality")
        if _q == "poor":
            st.error(
                f"**Uncertainty poorly calibrated** (σ-scale = {_scale:.2f}). "
                f"The uncertainty column in the table is not trustworthy - "
                f"exploration vs. exploitation trade-off may be off. "
                f"Consider retraining the surrogate on more data."
            )
        elif _q == "ok":
            st.info(
                f"Uncertainty is roughly calibrated (σ-scale = {_scale:.2f}). "
                f"Treat the uncertainty column as an order-of-magnitude estimate."
            )
        # "good" → no banner; default state is fine.
    layout = meta.get("layout") or {}
    if not layout.get("ok", True):
        st.warning(layout.get("warning") or "Feature layout may be stale.")

# -- Results panel ---
csv_path = st.session_state.get("rec_csv")
if csv_path:
    st.divider()
    st.subheader("Recommendations")
    st.caption(
        "Edit any cell to override a synthesis condition, or use the trash "
        "icon (right edge of each row) to drop picks you won't pursue. "
        "Click **Save edits** to persist your changes \u2014 the Record-result "
        "page will then show the same edited batch."
    )
    edited_df = render_recommendations_table(csv_path, top_n=10)
    if edited_df is not None:
        # Iteration number is encoded in the CSV filename
        # (e.g. ``bo_recommendations_iter32.csv`` -> 32). Needed so we can
        # mirror edits back into ``recommend_state.pkl``.
        m = re.search(r"iter(\d+)", os.path.basename(csv_path))
        iteration = int(m.group(1)) if m else None

        col_save, col_dl = st.columns(2)
        with col_save:
            save_clicked = st.button(
                "Save edits",
                type="primary",
                width="stretch",
                disabled=iteration is None,
                help=("Overwrites the recommendations CSV with your edited "
                      "rows and updates the BO checkpoint so the same edits "
                      "appear on the Record-result page."),
            )
        with col_dl:
            st.download_button(
                "Download CSV",
                edited_df.to_csv(index=False).encode("utf-8"),
                file_name=os.path.basename(csv_path),
                mime="text/csv",
                width="stretch",
            )

        if save_clicked and iteration is not None:
            try:
                with bo_runner.compute_state_guard():
                    # Hold the compute guard across CSV and checkpoint edits.
                    original = pd.read_csv(csv_path)
                    original_ranks: set[int] = set()
                    if "batch_rank" in original.columns:
                        original_ranks = {
                            int(r) for r in original["batch_rank"].dropna().tolist()
                        }
                    kept_ranks: set[int] = set()
                    if "batch_rank" in edited_df.columns:
                        kept_ranks = {
                            int(r) for r in edited_df["batch_rank"].dropna().tolist()
                        }
                    dropped_ranks = original_ranks - kept_ranks
                    edited_df.to_csv(csv_path, index=False)
                    data_writer.update_recommendation_batch(
                        iteration, edited_df.to_dict(orient="records")
                    )
                    for r in dropped_ranks:
                        data_writer.discard_recommendation(iteration, r)
            except (data_writer.WriteError, bo_runner.ComputeBusyError) as exc:
                st.error(f"Unable to save edits: {exc}")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not save edits: {exc}")
            else:
                msg = f"Saved {len(edited_df)} edited recommendation(s)."
                if dropped_ranks:
                    msg += f" Discarded pick(s): {sorted(dropped_ranks)}."
                st.success(msg)

# -- SHAP explanation panel ---
_shap_meta = (meta or {}).get("shap_batch") if meta else None
if _shap_meta and _shap_meta.get("rows"):
    st.divider()
    st.subheader("Why these picks? (SHAP feature attribution)")
    st.caption(
        "For each recommendation, the features that most pushed the predicted "
        "crystallinity up (**+**, green) or down (**-**, red). SHAP values are "
        "in the same units as the crystallinity score."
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
