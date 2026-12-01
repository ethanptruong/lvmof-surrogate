"""Measure actual LFBO-SSL classifier work using public synthetic fixed chemistry.

Default: small parity check. Add --full for 18,000 candidate rows, 775 observed
rows and 16,447 columns, after the small check passes. Each layout runs in a
fresh subprocess. The reference is public commit 1a47091's C-order row fill;
the candidate is the current public bo_core.py. No production data is loaded.

Example:
  python tests/benchmark_acquisition_layout.py --full --output /tmp/lfbo-layout.json
"""

import argparse
import ast
import errno
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import types


ENTRY_TIME = time.perf_counter()
ROOT = Path(__file__).resolve().parents[1]
BASELINE_REVISION = "1a470916b7157c4108b801f7fa70fb961af5ef7d"
CASES = {
    "small": {"observed": 96, "candidates": 400, "features": 513, "process": 12},
    "full": {"observed": 775, "candidates": 18000, "features": 16447, "process": 32},
}


def snapshot():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    state = {"wall": time.perf_counter(), "cpu": time.process_time(),
             "user_cpu": usage.ru_utime, "system_cpu": usage.ru_stime,
             "peak_rss_mib": usage.ru_maxrss / 1024,
             "minor_faults": usage.ru_minflt, "major_faults": usage.ru_majflt}
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("VmRSS:"):
                state["rss_mib"] = int(line.split()[1]) / 1024
    proc_io = Path("/proc/self/io")
    if proc_io.exists():
        state["io"] = {key: int(value.strip()) for key, value in
                       (line.split(":", 1) for line in proc_io.read_text().splitlines())}
    return state


def difference(before, after):
    result = {key + "_seconds": after[key] - before[key]
              for key in ("wall", "cpu", "user_cpu", "system_cpu")}
    result.update({key: after[key] - before[key]
                   for key in ("minor_faults", "major_faults")})
    result["io_bytes_or_calls"] = {key: after["io"][key] - before["io"][key]
                                   for key in before.get("io", {})}
    return result


def load_acquisition(mode, revision):
    import numpy as np
    from scipy.stats import norm
    from sklearn.ensemble import RandomForestClassifier

    sys.path.insert(0, str(ROOT))
    import config

    if mode == "legacy_C":
        source = subprocess.check_output(["git", "show", f"{revision}:bo_core.py"],
                                         cwd=ROOT, text=True)
    else:
        source = (ROOT / "bo_core.py").read_text()
    tree = ast.parse(source)
    definitions = {node.name: node for node in tree.body
                   if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    wanted = {"OrdinalBOObjective", "EIAcquisition", "LFBOAcquisition", "LFBOSSLAcquisition"}
    while True:
        referenced = {node.id for name in wanted for node in ast.walk(definitions[name])
                      if isinstance(node, ast.Name)}
        expanded = wanted | (referenced & definitions.keys())
        if expanded == wanted:
            break
        wanted = expanded
    namespace = {"np": np, "norm": norm, "RandomForestClassifier": RandomForestClassifier,
                 "os": os, "errno": errno, "shutil": shutil, "tempfile": tempfile,
                 "_MATRIX_RAM_LIMIT_BYTES": 64 * 1024 ** 2,
                 "_PREDICTION_BATCH_ROWS": 256, "_ACQUISITION_COPY_COLUMNS": 256}
    for name in ("BO_LFBO_GAMMA", "RANDOM_STATE", "BO_LFBO_ADAPTIVE_GAMMA", "BO_EI_XI"):
        namespace[name] = getattr(config, name)
    selected = [node for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted]
    exec(compile(ast.Module(body=selected, type_ignores=[]), "public_bo_core", "exec"), namespace)
    return namespace, hashlib.sha256(source.encode()).hexdigest()


def anonymous_matrix(shape, directory):
    import numpy as np

    size = int(np.prod(shape)) * 8
    with tempfile.TemporaryFile(prefix="synthetic-candidates-", dir=directory) as handle:
        handle.truncate(size)
        if hasattr(os, "posix_fallocate"):
            os.posix_fallocate(handle.fileno(), 0, size)
        return np.memmap(handle, mode="r+", dtype=np.float64, shape=shape, order="C")


def make_fixture(spec, directory):
    import numpy as np

    rows, candidates, features, process = (spec[name] for name in
                                          ("observed", "candidates", "features", "process"))
    chemistry = features - process
    rng = np.random.RandomState(6501)
    groups = 24
    fingerprints = int(chemistry * .75)
    templates = rng.normal(size=(groups, chemistry))
    templates[:, :fingerprints] = rng.binomial(1, .12, size=(groups, fingerprints))
    observed_groups = rng.randint(0, groups, size=rows)
    observed_process = rng.uniform(-1., 1., size=(rows, process))
    candidate_process = rng.uniform(-1., 1., size=(candidates, process))
    X_observed = np.empty((rows, features), dtype=np.float64)
    for start in range(0, chemistry, 256):
        stop = min(chemistry, start + 256)
        X_observed[:, start:stop] = templates[observed_groups, start:stop]
    X_observed[:, chemistry:] = observed_process
    X_candidates = anonymous_matrix((candidates, features), directory)
    for start in range(0, candidates, 256):
        stop = min(candidates, start + 256)
        X_candidates[start:stop, :chemistry] = templates[0]
        X_candidates[start:stop, chemistry:] = candidate_process[start:stop]
    X_candidates.flush()
    chemistry_effect = rng.uniform(-1.4, 1.4, size=groups)
    y = np.rint(np.clip(4.8 + 2.4 * observed_process[:, 0]
                       + 1.8 * observed_process[:, 1] + chemistry_effect[observed_groups]
                       + rng.normal(scale=.5, size=rows), 0., 9.))
    mu = np.clip(5.1 + 3.2 * candidate_process[:, 0] + 2.2 * candidate_process[:, 1], 0., 9.)
    sigma = .2 + 1.3 * np.abs(candidate_process[:, 2])
    return X_observed, y, X_candidates, (mu, sigma)


def array_hash(array):
    import numpy as np

    array = np.asarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(array.shape).encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def tree_hash(classifier):
    """Hash all logical tree fields, excluding structured-dtype padding bytes."""
    digest = hashlib.sha256()
    attributes = ("children_left", "children_right", "feature", "threshold",
                  "impurity", "n_node_samples", "weighted_n_node_samples",
                  "value", "missing_go_to_left")
    for estimator in classifier.estimators_:
        tree = estimator.tree_
        digest.update(json.dumps([estimator.random_state, tree.node_count, tree.max_depth]).encode())
        for name in attributes:
            digest.update(name.encode())
            digest.update(array_hash(getattr(tree, name)).encode())
    digest.update(array_hash(classifier.classes_).encode())
    return digest.hexdigest()


def worker(args):
    import numpy as np
    import scipy
    import sklearn
    import joblib

    if joblib.cpu_count() != 1:
        raise RuntimeError("Benchmark requires one effective joblib CPU for exact probability hashes")
    spec = CASES[args.case]
    namespace, source_hash = load_acquisition(args.mode, args.baseline_revision)
    acquisition = namespace["LFBOSSLAcquisition"]()
    params = acquisition.clf.get_params()
    if (params["n_estimators"], params["max_depth"], params["n_jobs"]) != (100, 5, -1):
        raise AssertionError("Unexpected public LFBO-SSL classifier defaults")
    result = {
        "status": "running", "mode": args.mode, "case": args.case, "shape": spec,
        "source_sha256": source_hash, "baseline_public_revision": args.baseline_revision,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "effective_joblib_cpus": joblib.cpu_count(),
        "configured_n_jobs": params["n_jobs"], "tree_count": params["n_estimators"],
        "snapshots": {}, "startup_seconds": time.perf_counter() - ENTRY_TIME,
    }

    def mark(name):
        result["snapshots"][name] = snapshot()
        args.worker_result.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({"benchmark_phase": name, "mode": args.mode,
                          "rss_mib": result["snapshots"][name].get("rss_mib")}), flush=True)

    def no_fallback(*unused_args, **unused_kwargs):
        raise AssertionError("Benchmark unexpectedly entered an LFBO/EI fallback")

    namespace["LFBOAcquisition"].score = no_fallback
    acquisition.fallback_ei.score = no_fallback
    mark("input_begin")
    with tempfile.TemporaryDirectory(prefix="lfbo-layout-data-", dir=args.scratch_dir) as directory:
        os.environ["COMPASS_SCRATCH_DIR"] = directory
        required = (spec["candidates"] * spec["features"] * 8
                    + (spec["observed"] + spec["candidates"]) * spec["features"] * 4
                    + 256 * 1024 ** 2)
        if shutil.disk_usage(directory).free < required:
            raise OSError("Insufficient scratch disk for benchmark matrices")
        X_observed, y, X_candidates, predictions = make_fixture(spec, directory)
        mark("input_ready")

        original_allocate = namespace["_bounded_empty"]

        def measured_allocate(*positional, **keyword):
            mark("allocation_begin")
            matrix = original_allocate(*positional, **keyword)
            mark("allocation_end")
            return matrix

        namespace["_bounded_empty"] = measured_allocate
        original_fit = acquisition.clf.fit
        fit_count = 0

        def measured_fit(X, labels, **keyword):
            nonlocal fit_count
            fit_count += 1
            result["training_matrix"] = {
                "shape": list(X.shape), "dtype": str(X.dtype),
                "c_contiguous": bool(X.flags.c_contiguous),
                "f_contiguous": bool(X.flags.f_contiguous),
                "memmap": isinstance(X, np.memmap), "mib": X.nbytes / 1024 ** 2,
            }
            result["training_labels_sha256"] = array_hash(labels)
            result["training_weights_sha256"] = array_hash(keyword["sample_weight"])
            if X.nbytes <= 16 * 1024 ** 2:
                result["small_training_values_sha256"] = array_hash(X)
            if list(np.unique(labels)) != [0, 1]:
                raise AssertionError("Degenerate classifier training labels")
            mark("fit_begin")
            fitted = original_fit(X, labels, **keyword)
            mark("fit_end")
            return fitted

        acquisition.clf.fit = measured_fit
        original_predict = namespace["_predict_positive_probability"]

        def measured_predict(*positional, **keyword):
            mark("predict_begin")
            values = original_predict(*positional, **keyword)
            mark("predict_end")
            return values

        namespace["_predict_positive_probability"] = measured_predict
        mark("acquisition_begin")
        scores = acquisition.score(X_observed, y, X_candidates,
                                   surrogate=types.SimpleNamespace(predict=no_fallback),
                                   predictions=predictions)
        mark("acquisition_end")
        if fit_count != 1 or len(acquisition.clf.estimators_) != 100:
            raise AssertionError("The complete LFBO-SSL classifier did not train")
        diagnostics = acquisition.last_diagnostics
        if not (0 < diagnostics["n_observed_pos"] < spec["observed"]
                and 0 < diagnostics["n_pseudo_pos"] < spec["candidates"]):
            raise AssertionError("Observed or pseudo labels lack both classes")
        if not np.all(np.isfinite(scores)) or np.ptp(scores) <= 0:
            raise AssertionError("Acquisition values are degenerate")
        result.update({"status": "complete", "diagnostics": diagnostics,
                       "fitted_trees_sha256": tree_hash(acquisition.clf),
                       "acquisition_scores_sha256": array_hash(scores),
                       "unique_acquisition_values": int(len(np.unique(scores))),
                       "peak_rss_mib": snapshot()["peak_rss_mib"]})
        boundaries = {"input_generation": ("input_begin", "input_ready"),
                      "matrix_allocation": ("allocation_begin", "allocation_end"),
                      "matrix_fill_and_labels": ("allocation_end", "fit_begin"),
                      "classifier_fit": ("fit_begin", "fit_end"),
                      "classifier_predict": ("predict_begin", "predict_end"),
                      "acquisition_total": ("acquisition_begin", "acquisition_end")}
        result["phases"] = {name: difference(result["snapshots"][start], result["snapshots"][end])
                            for name, (start, end) in boundaries.items()}
        args.worker_result.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"benchmark_status": "complete", "mode": args.mode,
                      "case": args.case, "phases": result["phases"]}), flush=True)


def benchmark(args):
    output = {"data": "public synthetic only", "seed": 6501,
              "baseline_public_revision": args.baseline_revision,
              "limits": "Local RAM is not constrained to 2 GB; these runs do not establish Fly paging behavior.",
              "cases": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, LOKY_MAX_CPU_COUNT="1", OPENBLAS_NUM_THREADS="1",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                       PYTHONDONTWRITEBYTECODE="1")
    cases = ["small", "full"] if args.full else ["small"]
    for case in cases:
        case_result = {"case": case, "runs": {}}
        for mode in ("legacy_C", "candidate_F"):
            result_file = args.output.with_name(f"{args.output.stem}-{case}-{mode}.json")
            log_file = result_file.with_suffix(".log")
            command = [sys.executable, str(Path(__file__).resolve()), "--mode", mode,
                       "--case", case, "--worker-result", str(result_file),
                       "--baseline-revision", args.baseline_revision]
            if args.scratch_dir:
                command.extend(["--scratch-dir", str(args.scratch_dir)])
            print(json.dumps({"benchmark_status": "starting", "case": case, "mode": mode}), flush=True)
            with log_file.open("w") as log:
                try:
                    completed = subprocess.run(command, env=environment, stdout=log,
                                               stderr=subprocess.STDOUT, timeout=args.timeout)
                    status = "complete" if completed.returncode == 0 else "failed"
                except subprocess.TimeoutExpired:
                    status = "timeout"
            result = json.loads(result_file.read_text()) if result_file.exists() else {}
            if status != "complete":
                result["status"] = status
            case_result["runs"][mode] = result
            print(json.dumps({"benchmark_status": status, "case": case, "mode": mode,
                              "peak_rss_mib": result.get("peak_rss_mib"),
                              "phases": result.get("phases")}), flush=True)
        before, after = (case_result["runs"][mode] for mode in ("legacy_C", "candidate_F"))
        complete = before.get("status") == after.get("status") == "complete"
        keys = ["fitted_trees_sha256", "acquisition_scores_sha256",
                "training_labels_sha256", "training_weights_sha256"]
        if case == "small":
            keys.append("small_training_values_sha256")
        case_result["exact_parity"] = complete and all(before.get(key) == after.get(key) for key in keys)
        case_result["compared_hashes"] = keys
        if complete:
            case_result["acquisition_wall_speedup"] = (
                before["phases"]["acquisition_total"]["wall_seconds"]
                / after["phases"]["acquisition_total"]["wall_seconds"])
        output["cases"].append(case_result)
        args.output.write_text(json.dumps(output, indent=2) + "\n")
        print(json.dumps({"case": case, "exact_parity": case_result["exact_parity"],
                          "acquisition_wall_speedup": case_result.get("acquisition_wall_speedup")}), flush=True)
        if not case_result["exact_parity"]:
            raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("/tmp/lfbo-layout-benchmark.json"))
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--scratch-dir", type=Path)
    parser.add_argument("--baseline-revision", default=BASELINE_REVISION)
    parser.add_argument("--mode", choices=["legacy_C", "candidate_F"], help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=list(CASES), help=argparse.SUPPRESS)
    parser.add_argument("--worker-result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    worker(args) if args.mode else benchmark(args)


if __name__ == "__main__":
    main()
