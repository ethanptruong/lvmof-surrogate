"""Explicit feature refresh and independent-validation actions."""
from __future__ import annotations
import os
import sys
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import streamlit as st
from app.services import trainer
from app.ui.components import page_header
from app.ui.job_progress import render_job_progress
st.set_page_config(page_title="Retrain Model · COMPASS", layout="wide")
page_header("Refresh data and evaluate", caption="Feature refresh and independent evaluation are separate operations.")
st.subheader("Refresh recorded experiments")
st.write("Rebuild raw features from the current workbook. Each recommendation fits its regression predictor on the current scored records. This action produces no new independent-accuracy claim.")
if st.button("Refresh features", type="primary"):
    st.session_state["science_refresh"] = trainer.start_update()
if st.session_state.get("science_refresh") is not None:
    render_job_progress(st.session_state["science_refresh"])
st.divider()
st.subheader("Fresh nested validation and parameter selection")
st.write("Run a new grouped outer evaluation with inner model selection. All learned transformations fit within training folds. Results, splits and provenance are archived under a new run identifier. Previous completed Optuna studies do not count as a fresh search.")
st.caption("This is a substantial computation. Completion time depends on the declared protocol and available compute. Performance is unvalidated until the run completes and its evidence is reviewed.")
if st.button("Run fresh nested evaluation"):
    st.session_state["science_validation"] = trainer.start_retune(skip_tuning=False)
if st.session_state.get("science_validation") is not None:
    render_job_progress(st.session_state["science_validation"])
