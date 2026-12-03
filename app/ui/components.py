"""Small reusable Streamlit fragments shared across pages."""

from __future__ import annotations

import os
from typing import Optional

import pandas as pd
import streamlit as st

from app.services.smiles_validator import SmilesCheck, render_png, validate
from app.ui.idle_browser import render_idle_browser
from app.ui.theme import friendly_columns

# ── Lab branding ─────────────────────────────────────────────────────────────
# Resolve the lab logo once at import time. The components module lives at
# ``app/ui/components.py``, so the project root is two parents up.
_PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
LAB_LOGO_PATH = os.path.join(_PROJECT_ROOT, "docs", "Picture2.png")


def page_header(title: str, *, caption: Optional[str] = None) -> None:
    """Render the lab logo + page title (+ optional caption) side-by-side.

    Used at the top of every page so the lab branding is consistent.  The
    logo lives at ``docs/Picture2.png`` under the project root; if it's
    missing the header still renders without it.
    """
    render_idle_browser()
    cols = st.columns([1, 6], vertical_alignment="center")
    with cols[0]:
        if os.path.exists(LAB_LOGO_PATH):
            st.image(LAB_LOGO_PATH, width=110)
    with cols[1]:
        st.title(title)
        if caption:
            st.caption(caption)


def smiles_input(label: str, key: str, *, required: bool, help_text: str = "") -> SmilesCheck:
    """Render one labelled SMILES box plus a 2D structure preview.

    Returns the SmilesCheck so the calling page can decide whether to enable
    its action button.
    """
    cols = st.columns([3, 1])
    with cols[0]:
        value = st.text_input(label, key=key, help=help_text or None,
                              placeholder="Paste SMILES here")
        check = validate(value)

        if check.is_blank:
            if required:
                st.caption(":red[Required]")
            else:
                st.caption("Optional - leave blank if not used.")
        elif not check.ok:
            st.error(check.error)
        else:
            st.success(f"Parsed: `{check.canonical}`")
            if check.quality == "coordination_valence":
                st.caption("Coordination-valence graph retained with its encoded bonds and charges; molecular identity metadata records this parser status.")

    with cols[1]:
        png = render_png(check, size_px=200)
        if png is not None:
            st.image(png, caption="2D structure", width="stretch")
        elif check.is_blank:
            st.caption("(no structure)")

    return check


def status_pill(label: str, *, ok: bool) -> None:
    """Small colored badge — green for OK, amber for warning."""
    color = "#16a34a" if ok else "#f59e0b"
    st.markdown(
        f'<span style="background:{color}22;color:{color};'
        f'padding:4px 12px;border-radius:999px;font-weight:600;'
        f'border:1px solid {color}55;">{label}</span>',
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, sub: str = "") -> None:
    """Three-line stat card used on the Home page."""
    st.markdown(
        f"""
        <div style="background:#f5f5f7;border-radius:12px;padding:16px 20px;
                    border:1px solid #e5e5ea;height:100%;">
            <div style="font-size:0.85rem;color:#6b7280;margin-bottom:4px;">{label}</div>
            <div style="font-size:1.6rem;font-weight:700;color:#1c1c1e;">{value}</div>
            <div style="font-size:0.85rem;color:#6b7280;margin-top:4px;">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_recommendations_table(
    csv_path: str,
    top_n: int = 10,
    *,
    editor_key: Optional[str] = None,
    editable: bool = True,
) -> Optional[pd.DataFrame]:
    """Editable BO recommendations table.

    Renders the recommendations CSV inside an ``st.data_editor`` so the
    chemist can tweak any synthesis condition or drop picks they don't
    intend to try (use the trash icon at the right of each row).  BO meta
    columns (rank, predicted score, uncertainty, acquisition value) are
    locked read-only so they can't drift away from what the surrogate
    actually said.

    The returned DataFrame reflects every edit and deletion the chemist
    made and keeps the original pipeline column names so callers can
    serialize it back to disk without re-translating headers.  Returns
    ``None`` if the CSV path doesn't exist.
    """
    import os
    if not csv_path or not os.path.exists(csv_path):
        st.info("No recommendation file to display yet.")
        return None

    df = pd.read_csv(csv_path).head(top_n)

    # Add a Celsius column next to temperature_k for easier reading.
    if "temperature_k" in df.columns and "temperature_c" not in df.columns:
        try:
            df.insert(
                df.columns.get_loc("temperature_k") + 1,
                "temperature_c",
                (df["temperature_k"].astype(float) - 273.15).round(1),
            )
        except Exception:
            pass

    # Build column_config so the editor shows friendly labels but the
    # underlying machine-readable column names stay intact for round-tripping.
    label_map = friendly_columns(df.columns)
    READ_ONLY_COLS = {
        "batch_rank", "pxrd_predicted", "uncertainty",
        "acquisition_value", "diversity_combined_score", "temperature_c",
    }
    column_config: dict = {}
    for col in df.columns:
        label = label_map.get(col, col)
        if col in READ_ONLY_COLS:
            column_config[col] = st.column_config.Column(label=label, disabled=True)
        else:
            column_config[col] = st.column_config.Column(label=label)

    if not editable:
        st.dataframe(df, width="stretch", hide_index=True, column_config=column_config)
        return df

    key = editor_key or f"rec_editor_{os.path.basename(csv_path)}"
    edited = st.data_editor(
        df,
        width="stretch",
        hide_index=True,
        num_rows="dynamic",
        column_config=column_config,
        key=key,
    )

    # Recompute the read-only Celsius column from any user edit to K so the
    # two stay in sync after the next rerun.
    if "temperature_k" in edited.columns and "temperature_c" in edited.columns:
        try:
            edited["temperature_c"] = (
                pd.to_numeric(edited["temperature_k"], errors="coerce") - 273.15
            ).round(1)
        except Exception:
            pass

    return edited


def about_panel() -> None:
    """Brief description of the current scientific workflow."""
    with st.expander("How COMPASS works"):
        st.markdown("""
COMPASS prioritizes synthesis recipes using historical PXRD screening records.
The regression model predicts the operational 0–9 score. Published LFBO uses
improvement-weighted positive examples and all-observation negative references
to rank canonical candidate recipes in the selected model representation.

A precursor, linker, optional modulator and explicit planned duration define a
request. Only completed linked laboratory results update campaign search state.
Preview requests do not count as experiments. Record execution changes separately
from the immutable recipes scored by the model.

Ensemble spread is model disagreement. Chemistry similarity is a representation
comparison. Neither is a validated probability of successful synthesis.
Model Confidence lists archived evaluations with their population and provenance.
Model Documentation distinguishes replay, withheld chemistry and prospective work.
        """)



def show_log_panel(log_lines: list[str], *, max_lines: int = 200, height: int = 280) -> None:
    """Render the streaming stdout buffer in a fixed-height scroll box."""
    text = "\n".join(log_lines[-max_lines:]) or "(no output yet)"
    st.code(text, language="text")
    st.caption(f"showing last {min(len(log_lines), max_lines)} of {len(log_lines)} lines")
    _ = height  # reserved for future use; st.code already auto-scrolls
