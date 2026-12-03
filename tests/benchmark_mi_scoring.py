"""Compare exact MI scoring on public synthetic wide matrices.

Each timing and RSS measurement uses a fresh subprocess. Only synthetic
feature/target arrays are generated. Example:
    python tests/benchmark_mi_scoring.py --output /tmp/mi-benchmark.json
"""

import argparse
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time
import warnings


def make_data(rows, features, continuous):
    import numpy as np

    rng = np.random.RandomState(9201)
    X = np.empty((rows, features), dtype=np.float64)
    discrete_count = features - continuous
    binary_count = min(discrete_count, int(features * .75))
    count_end = min(discrete_count, binary_count + int(features * .125))
    for start in range(0, features, 256):
        end = min(features, start + 256)
        X[:, start:end] = rng.normal(size=(rows, end - start))
    for start, end, categories in ((0, binary_count, 2), (binary_count, count_end, 6)):
        for offset in range(start, end, 256):
            stop = min(end, offset + 256)
            X[:, offset:stop] = rng.randint(0, categories, size=(rows, stop - offset))
    # Public duplicate/constant cases expose score-tie differences.
    if binary_count > 3:
        X[:, 0] = 0
        X[:, 1] = 1
        X[:, 3] = X[:, 2]
    y = rng.randint(0, 10, size=rows)
    discrete = np.arange(features) < discrete_count
    return X, y, discrete, {
        "binary_columns": binary_count,
        "count_columns": count_end - binary_count,
        "high_cardinality_discrete_columns": discrete_count - count_end,
        "continuous_columns": continuous,
    }


def current_rss_mib():
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return None


def worker(args):
    import numpy as np
    import scipy
    import sklearn
    from sklearn.feature_selection import mutual_info_classif
    from test_mi_scoring import load_mi_definitions

    scorer = (mutual_info_classif if args.worker == "sklearn"
              else load_mi_definitions()["_mutual_info_classif_exact"])
    continuous = args.continuous if args.case == "mixed" else 0
    X, y, mask, composition = make_data(args.rows, args.features, continuous)
    initial_rss = current_rss_mib()
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        scores = scorer(X, y, discrete_features=mask, random_state=42)
    wall_seconds = time.perf_counter() - wall_start
    cpu_seconds = time.process_time() - cpu_start
    np.save(args.scores, scores)
    result = {
        "scorer": args.worker, "case": args.case,
        "shape": [args.rows, args.features], "dtype": str(X.dtype),
        "matrix_mib": X.nbytes / 1024 ** 2, "composition": composition,
        "wall_seconds": wall_seconds, "cpu_seconds": cpu_seconds,
        "rss_before_mib": initial_rss,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__,
        "platform": platform.system(), "architecture": platform.machine(),
    }
    print(json.dumps(result, sort_keys=True))


def benchmark(args):
    import numpy as np

    results = []
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                       PYTHONDONTWRITEBYTECODE="1")
    cases = [args.case] if args.case else ["all_discrete", "mixed"]
    with tempfile.TemporaryDirectory(prefix="compass-mi-benchmark-") as scratch:
        for case in cases:
            timings, arrays = {}, {}
            for mode in ("sklearn", "candidate"):
                score_path = Path(scratch) / f"{case}-{mode}.npy"
                command = [sys.executable, str(Path(__file__).resolve()),
                           "--worker", mode, "--case", case,
                           "--rows", str(args.rows), "--features", str(args.features),
                           "--continuous", str(args.continuous), "--scores", str(score_path)]
                completed = subprocess.run(command, env=environment, text=True,
                                           capture_output=True, timeout=180)
                if completed.returncode:
                    raise RuntimeError(f"{mode} failed: {completed.stderr[-3000:]}")
                timings[mode] = json.loads(completed.stdout)
                arrays[mode] = np.load(score_path)
            equal = np.array_equal(arrays["sklearn"], arrays["candidate"])
            case_result = {
                "case": case, "scores_exactly_equal": equal,
                "max_abs_score_difference": float(np.max(np.abs(arrays["sklearn"] - arrays["candidate"]))),
                "wall_speedup": timings["sklearn"]["wall_seconds"] / timings["candidate"]["wall_seconds"],
                "cpu_speedup": timings["sklearn"]["cpu_seconds"] / timings["candidate"]["cpu_seconds"],
                "peak_rss_reduction_mib": timings["sklearn"]["peak_rss_mib"] - timings["candidate"]["peak_rss_mib"],
                "runs": timings,
            }
            results.append(case_result)
            print(json.dumps(case_result, sort_keys=True), flush=True)
            if not equal:
                raise AssertionError("Candidate MI scores differ from sklearn")
    output = {"data": "public synthetic only", "seed": 9201,
              "thread_limits": 1, "results": results}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=775)
    parser.add_argument("--features", type=int, default=16447)
    parser.add_argument("--continuous", type=int, default=128)
    parser.add_argument("--case", choices=["all_discrete", "mixed"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=["sklearn", "candidate"], help=argparse.SUPPRESS)
    parser.add_argument("--scores", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rows < 10 or args.features < 4 or not 0 <= args.continuous <= args.features:
        parser.error("Require rows >= 10, features >= 4, and 0 <= continuous <= features")
    worker(args) if args.worker else benchmark(args)


if __name__ == "__main__":
    main()
