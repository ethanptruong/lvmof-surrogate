"""Pause unattended browser tabs without leaving a reconnecting WebSocket.

Only the supervised deployment enables this helper. The idle document is served
by that supervisor and contains an explicit resume link, with no polling.
"""
from __future__ import annotations

import math
import os


def _idle_html(timeout_seconds: float) -> str:
    """Return trusted, fixed JavaScript; no browser or form values enter HTML."""
    milliseconds = int(timeout_seconds * 1000)
    return r"""<script>
(() => {
  const key = "__compassIdleBrowserV1";
  const timeout = TIMEOUT_MILLISECONDS;
  const previous = window[key];
  if (previous) {
    // Streamlit full reruns and fragment refreshes are not human activity.
    previous.setTimeout(timeout);
    return;
  }

  let lastActivity = Date.now();
  let timeoutMilliseconds = timeout;
  let leaving = false;
  let notice = null;
  let countdown = null;
  const listeners = [];

  const showCountdown = (remaining) => {
    if (remaining > 30000) {
      if (notice) notice.hidden = true;
      return;
    }
    if (!notice) {
      notice = document.createElement("div");
      notice.id = "compass-idle-countdown";
      notice.setAttribute("role", "status");
      notice.style.cssText = "position:fixed;bottom:1rem;left:1rem;right:1rem;z-index:1001;" +
        "max-width:42rem;margin:auto;padding:.8rem 1rem;background:#fff;color:#192539;" +
        "border:1px solid #185b98;border-radius:.4rem;box-shadow:0 2px 12px #0002;";
      countdown = document.createElement("span");
      const stay = document.createElement("button");
      stay.type = "button";
      stay.textContent = "Stay active";
      stay.style.cssText = "margin-left:1rem;padding:.4rem .7rem;cursor:pointer;";
      stay.addEventListener("click", humanActivity);
      notice.append(countdown, stay);
      document.body.append(notice);
    }
    countdown.textContent = "This tab pauses in " + Math.ceil(remaining / 1000) + " seconds.";
    notice.hidden = false;
  };

  const pause = () => {
    if (leaving) return;
    leaving = true;
    // Read the latest URL, including a job identifier added after submission.
    // The server separately validates this relative path before making a link.
    const resume = window.location.pathname + window.location.search;
    window.location.replace("/compass-idle?return=" + encodeURIComponent(resume));
  };

  const checkElapsed = () => {
    if (leaving) return true;
    const now = Date.now();
    // A local clock correction must not keep a tab alive indefinitely.
    if (now < lastActivity) lastActivity = now;
    if (now - lastActivity >= timeoutMilliseconds) {
      pause();
      return true;
    }
    showCountdown(timeoutMilliseconds - (now - lastActivity));
    return false;
  };

  const humanActivity = (event) => {
    if (!event.isTrusted || checkElapsed()) return;
    lastActivity = Date.now();
    if (notice) notice.hidden = true;
  };

  const resumeVisibility = (event) => {
    // Background timers are throttled or frozen. Check the old deadline before
    // treating a return to the tab as new activity.
    if (!event.isTrusted || checkElapsed()) return;
    if (document.visibilityState === "visible") {
      lastActivity = Date.now();
      if (notice) notice.hidden = true;
    }
  };

  const listen = (target, name, callback) => {
    target.addEventListener(name, callback, {capture: true, passive: true});
    listeners.push([target, name, callback]);
  };

  // Input within an unsubmitted Streamlit form still counts as activity.
  for (const name of ["pointerdown", "pointermove", "keydown", "input", "wheel", "touchstart"]) {
    listen(document, name, humanActivity);
  }
  listen(document, "visibilitychange", resumeVisibility);
  listen(window, "focus", resumeVisibility);
  listen(window, "pageshow", resumeVisibility);
  listen(document, "resume", checkElapsed);

  // No heartbeat, fetch, or rerun is sent to the server by this timer.
  const timer = window.setInterval(checkElapsed, 1000);
  window[key] = {
    setTimeout(value) {
      timeoutMilliseconds = value;
      checkElapsed();
    },
    dispose() {
      window.clearInterval(timer);
      for (const [target, name, callback] of listeners) {
        target.removeEventListener(name, callback, {capture: true});
      }
      if (notice) notice.remove();
      delete window[key];
    },
  };
})();
</script>""".replace("TIMEOUT_MILLISECONDS", str(milliseconds))


def render_idle_browser() -> None:
    """Install one main-document inactivity timer on each application page."""
    if not os.environ.get("COMPASS_RUNTIME_RUN_ID"):
        return
    timeout = float(os.environ.get("COMPASS_IDLE_TIMEOUT_SECONDS", "600"))
    if not math.isfinite(timeout) or timeout < 1:
        raise ValueError("COMPASS_IDLE_TIMEOUT_SECONDS must be finite and at least 1.")

    import streamlit as st

    if timeout % 60 == 0:
        count = int(timeout / 60)
        interval = f"{count} minute" + ("s" if count != 1 else "")
    else:
        interval = f"{timeout:g} seconds"
    st.caption(
        f"Inactive tabs pause after {interval}. Save form changes before leaving; "
        "running calculations continue."
    )
    # Streamlit 1.58, used by the deployed image, supports trusted JavaScript in
    # the main document here. An iframe cannot safely perform this navigation.
    st.html(_idle_html(timeout), unsafe_allow_javascript=True)
