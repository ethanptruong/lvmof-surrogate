"""Provenance-aware evaluation evidence; no heuristic reliability labels."""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
import pandas as pd
import streamlit as st
from app.services.status import DATA_FILE, dataset_summary, list_calibration_plots
from app.services.evidence import evaluation_identity_matches
from app.ui.components import page_header
from scientific_provenance import input_identity, digest_json
st.set_page_config(page_title="Model Confidence · COMPASS", layout="wide")
page_header("Model evidence", caption="Validation population, measurements and provenance for each archived run.")
st.info("No target-level reliability claim follows from a similarity score or an ensemble-spread scaling factor. Correcting the implementation does not validate its predictions.")
dataset = dataset_summary()
st.metric("Recorded experiments", dataset.n_experiments)
st.caption("Dataset size is not a count of relevant independent examples for a particular target.")
current = input_identity(DATA_FILE) if Path(DATA_FILE).is_file() else None
schema_file = _ROOT / "checkpoints" / "feature_schema.json"
try:
    current_schema_hash = digest_json(json.loads(schema_file.read_text())) if schema_file.is_file() else None
except (OSError, ValueError):
    current_schema_hash = None
st.subheader("Corrected held-out evaluations")
artifacts = sorted((_ROOT / "docs" / "validation").glob("*/app_validation_summary.json"),
                   key=lambda path: path.stat().st_mtime, reverse=True)
if not artifacts:
    st.write("No completed, provenance-linked evaluation is available for the corrected implementation.")
else:
    selected = st.selectbox("Archived evaluation", artifacts, format_func=lambda path: path.parent.name)
    try:
        evidence = json.loads(selected.read_text())
    except (OSError, ValueError) as exc:
        st.error(f"The selected evidence file is unreadable: {exc}")
    else:
        matches = evaluation_identity_matches(evidence, current, current_schema_hash)
        st.dataframe(pd.DataFrame([{"Identity": key, "Matches current inputs": value} for key, value in matches.items()]),
                     hide_index=True, width="stretch")
        st.write("Evaluation population:", evidence.get("validation_population", "unspecified"))
        st.write("Split protocol:", evidence.get("split_protocol", "unspecified"))
        st.write("Run status:", evidence.get("status", "unspecified"))
        st.write("Protocol version:", evidence.get("protocol_version", "unrecorded"))
        st.caption("A missing identity is shown as unmatched. Matching archived inputs does not prove model validity.")
        st.markdown("**Classification measurements**")
        metrics = evidence.get("model_metrics")
        if isinstance(metrics, list):
            st.dataframe(pd.DataFrame(metrics), hide_index=True, width="stretch")
        elif isinstance(metrics, dict) and metrics:
            st.json(metrics)
        else:
            st.write("No aggregate metrics were attached to this completed run.")
        st.markdown("**Raw PXRD score regression measurements**")
        regression = evidence.get("regression_metrics")
        if isinstance(regression, dict) and regression:
            st.json(regression)
        else:
            st.write("No raw-score regression evaluation was attached to this run.")
        st.markdown("**Untouched test-fold ensemble-spread measurements**")
        uncertainty = evidence.get("uncertainty_metrics")
        if isinstance(uncertainty, dict) and uncertainty:
            st.json(uncertainty)
            st.caption("Spread scaling uses outer-training observations only. Coverage and width use the outer test groups. The 1- and 2-spread bands have no assigned nominal probability or new-target coverage guarantee.")
        else:
            st.write("No independent ensemble-spread evaluation was attached to this run.")
        st.caption("These measurements apply to this archived protocol. Identity matches do not establish interval coverage for a new target or prospective optimization benefit.")
        st.download_button("Download evaluation summary", selected.read_bytes(),
                           file_name=selected.parent.name + "_evaluation.json", mime="application/json")
st.subheader("Different evaluation questions")
st.markdown("""
- **Classification:** category discrimination and ordinal agreement on the declared held-out groups.
- **Regression:** raw-score errors, bias and ordering on the declared evaluation population.
- **Interval coverage:** observed containment and width, including zero-width mistakes. Classification probability calibration is a different analysis.
- **Replay:** prioritization among already recorded experiments under a frozen protocol.
- **New chemistry:** groups withheld by molecular identity, with an explicit definition of whether combinations or whole families are unseen.
- **Prospective work:** completed linked experiments under a declared budget and comparison policy.
""")
with st.expander("Historical and within-family diagnostic plots"):
    st.caption("These files are not provenance-matched evidence for the corrected serving model. Earlier plots used a different pipeline. Within-family replay plots do not establish novel-chemistry reliability.")
    plots = list_calibration_plots()
    if plots:
        selected_plot = st.selectbox("Diagnostic artifact", plots, format_func=os.path.basename)
        st.image(selected_plot, width="stretch")
        st.caption("Coverage compares nominal intervals with held-out outcomes in the plotted population. No Gaussian residual distribution or current-target validity is implied.")
    else:
        st.write("No diagnostic plot is available.")
