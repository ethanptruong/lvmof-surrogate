"""Published LFBO-EI data construction, with maximization sign convention.

Source: lfbo-ml/lfbo, model.py Record.load_classification_data, commit
7d3364dd0eeab5ac2cfcfcb17c02473d89146195 (2022-06-30).
The authors minimize y; COMPASS maximizes its documented ordinal utility.
This adaptation reverses the inequality/improvement signs and preserves the
authors' complete two-stage weight normalization.

Upstream license notice for the adapted routine:
MIT License

Copyright (c) 2022 lfbo-ml

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations

import numpy as np


LFBO_FORMULA_VERSION = "song2022-ei-author-7d3364d-maximize-v1"
LFBO_SOURCE_URL = "https://github.com/lfbo-ml/lfbo/blob/7d3364dd0eeab5ac2cfcfcb17c02473d89146195/model.py"


def published_lfbo_design(y, gamma=0.15):
    """Return row indices, binary targets, weights, and JSON-native metadata.

    Positive inputs are copied once, then every observation is included as a
    negative reference. Strict ties have zero utility and no positive copy.
    Both class groups have equal total weight; total mean weight is one.
    Zero positive utility is explicit and is not repaired using epsilon labels.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or len(y) == 0 or not np.isfinite(y).all():
        raise ValueError("LFBO requires a nonempty finite one-dimensional outcome vector.")
    gamma = float(gamma)
    if not 0.0 < gamma < 1.0:
        raise ValueError("LFBO gamma must lie strictly between zero and one.")
    # Run the authors' quantile on the sign-reversed minimization target.
    # This also preserves floating-point interpolation at nonbinary gamma.
    minimization_y = -y
    threshold_min = float(np.quantile(minimization_y, gamma))
    tau = -threshold_min
    positive = np.flatnonzero(minimization_y < threshold_min)
    n_positive, n_observed = len(positive), len(y)
    metadata = {
        "formula_version": LFBO_FORMULA_VERSION,
        "source_url": LFBO_SOURCE_URL,
        "utility": "max(score-threshold,0)",
        "threshold": tau,
        "gamma": gamma,
        "observed_rows": n_observed,
        "positive_rows": n_positive,
        "negative_reference_rows": n_observed,
        "tie_policy": "zero_positive_utility",
        "weight_normalization": "positive_mean_then_equal_class_mass_then_total_mean",
    }
    if not n_positive:
        return np.arange(n_observed), np.zeros(n_observed, dtype=int), np.ones(n_observed), metadata
    positive_weights = (threshold_min - minimization_y)[positive]
    positive_weights = positive_weights / np.mean(positive_weights)
    total = n_positive + n_observed
    weights = np.concatenate([
        positive_weights * total / n_positive,
        np.ones(n_observed, dtype=float) * total / n_observed,
    ])
    weights = weights / np.mean(weights)
    indices = np.concatenate([positive, np.arange(n_observed)])
    labels = np.concatenate([np.ones(n_positive, dtype=int), np.zeros(n_observed, dtype=int)])
    metadata["positive_weight_total"] = float(weights[:n_positive].sum())
    metadata["negative_weight_total"] = float(weights[n_positive:].sum())
    return indices, labels, weights, metadata
