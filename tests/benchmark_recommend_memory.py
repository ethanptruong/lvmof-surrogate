"""Compare full-pool and bounded prediction with synthetic wide features.

Run from any directory:
    python tests/benchmark_recommend_memory.py

Each mode runs in a fresh subprocess. Output is JSON containing timings,
peak resident memory, environment versions, and result hashes. No lab data,
trained checkpoints, network access, or chemistry models are used.

The real RegressionSurrogate.predict definition is loaded from bo_core.py
without importing the unavailable chemistry stack. The 1024-row comparison
changes its batch constant in the in-memory AST only. The full-pool baseline
uses the previous prediction implementation.

This measures inference with a real scikit-learn forest and representative
row-wise preprocessing. It does not measure ChemBERTa, contrastive learning,
COSMO featurization, LFBO training, or production throughput.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
THREAD_LIMITS = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def benchmark(mode: str) -> dict:
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    tree = ast.parse((ROOT / "bo_core.py").read_text(encoding="utf-8"))
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "RegressionSurrogate")
    if mode == "1024":
        method = next(node for node in cls.body
                      if isinstance(node, ast.FunctionDef) and node.name == "predict")
        batch_constants = [node for node in ast.walk(method)
                           if isinstance(node, ast.Constant) and node.value == 256]
        if not batch_constants:
            raise RuntimeError("The current predict implementation no longer uses the expected 256-row constant.")
        for node in batch_constants:
            node.value = 1024
    namespace = {
        "np": np,
        "RandomForestRegressor": RandomForestRegressor,
        "XGBRegressor": type("UnusedXGBRegressor", (), {}),
    }
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "bo_core.py", "exec"), namespace)

    rng = np.random.RandomState(42)
    train = rng.normal(size=(256, 4096))
    y = train[:, 0] * 2 + train[:, 3] ** 2 + rng.normal(size=256) * 0.1
    pipeline = Pipeline([
        ("impute", SimpleImputer()),
        ("scale", StandardScaler()),
        ("vt", VarianceThreshold()),
        ("mi_proxy", SelectKBest(f_regression, k=256)),
        ("rf", RandomForestRegressor(n_estimators=100, max_depth=8,
                                     random_state=42, n_jobs=1)),
    ]).fit(train, y)
    surrogate = namespace["RegressionSurrogate"](pipeline)
    surrogate.sigma_scale_ = 1.7
    X = rng.normal(size=(4096, 4096))
    X[::97, 13] = np.nan
    baseline_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    seconds = []
    for _ in range(3):
        started = time.perf_counter()
        if mode == "full":
            Xt = surrogate._transform_features(X)
            regressor = surrogate._get_regressor()
            predictions = np.array([tree.predict(Xt) for tree in regressor.estimators_])
            mu = predictions.mean(axis=0)
            sigma = predictions.std(axis=0) * surrogate.sigma_scale_
            del Xt, predictions
        else:
            mu, sigma = surrogate.predict(X)
        seconds.append(time.perf_counter() - started)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; macOS reports bytes.
    rss_to_mib = 1024 * 1024 if sys.platform == "darwin" else 1024
    return {
        "mode": mode,
        "train_shape": list(train.shape),
        "pool_shape": list(X.shape),
        "selected_features": 256,
        "trees": 100,
        "seconds": seconds,
        "median_seconds": float(np.median(seconds)),
        "baseline_peak_mib": baseline_peak / rss_to_mib,
        "peak_mib": peak / rss_to_mib,
        "incremental_peak_mib": (peak - baseline_peak) / rss_to_mib,
        "output_sha256": hashlib.sha256(mu.tobytes() + sigma.tobytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("full", "256", "1024"))
    args = parser.parse_args()
    if args.mode is not None:
        print(json.dumps(benchmark(args.mode)))
        return

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")},
        "cpu_count": os.cpu_count(),
        "cpu_affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "benchmark_thread_limits": THREAD_LIMITS,
    }
    results = []
    for mode in ("full", "256", "1024"):
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--mode", mode],
            env={**os.environ, **THREAD_LIMITS}, cwd=ROOT,
            capture_output=True, text=True, timeout=55, check=True,
        )
        results.append(json.loads(completed.stdout))
    if len({row["output_sha256"] for row in results}) != 1:
        raise RuntimeError("Prediction outputs differ between benchmark modes.")
    print(json.dumps({"environment": environment, "results": results}, indent=2))


if __name__ == "__main__":
    main()
