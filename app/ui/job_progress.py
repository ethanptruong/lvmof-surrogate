"""Nonblocking progress panels for the persistent compute workers."""

import streamlit as st

from app.services import bo_runner
from app.ui.components import show_log_panel


def render_job_progress(status: bo_runner.RunStatus) -> None:
    """Poll the saved status without keeping a Streamlit script in a loop."""
    bo_runner.refresh_status(status)

    @st.fragment(run_every="2s" if status.running else None)
    def _panel() -> None:
        bo_runner.refresh_status(status)
        if status.running:
            st.status(status.phase, state="running")
        elif status.error is None:
            st.status("Done", state="complete")
        else:
            st.status("Failed", state="error")
            st.error(f"Job failed: {status.error}")
        show_log_panel(status.log, max_lines=400)
        st.caption(f"Elapsed: {status.elapsed_seconds:.0f} s")

        terminal_key = f"job_finished_{status.job_id}"
        if not status.running and not st.session_state.get(terminal_key):
            st.session_state[terminal_key] = True
            st.rerun()

    _panel()
