"""Exact LFBO-SSL storage parity with real sklearn trees and synthetic inputs.

Run under the deployed NumPy/sklearn versions for the deployment gate. The AST
loader avoids importing unrelated chemistry, torch, and transformer packages.
"""

import ast
from contextlib import redirect_stdout
import errno
import io
import os
from pathlib import Path
import runpy
import shutil
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier


ROOT = Path(__file__).resolve().parents[1]


def load_acquisition_namespace(source=None):
    source = Path(source or os.environ.get("COMPASS_ACQUISITION_SOURCE", ROOT / "bo_core.py"))
    tree = ast.parse(source.read_text(encoding="utf-8"))
    definitions = {
        node.name: node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    }
    wanted = {
        "_bounded_empty", "_stack_acquisition_features", "_log_acquisition_phase",
        "_log_acquisition_labels", "LFBOSSLAcquisition", "LFBOAcquisition",
    }
    while True:
        referenced = {
            node.id for name in wanted for node in ast.walk(definitions[name])
            if isinstance(node, ast.Name)
        }
        expanded = wanted | (referenced & definitions.keys())
        if expanded == wanted:
            break
        wanted = expanded
    namespace = runpy.run_path(str(ROOT / "config.py"))
    namespace.update({
        "np": np, "pd": pd, "os": os, "errno": errno, "shutil": shutil,
        "tempfile": tempfile, "norm": norm,
        "RandomForestClassifier": RandomForestClassifier,
        "_MATRIX_RAM_LIMIT_BYTES": 64 * 1024 * 1024,
        "_PREDICTION_BATCH_ROWS": 256,
        "_ACQUISITION_COPY_COLUMNS": 256,
    })
    selected = [node for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted]
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), "exec"), namespace)
    return namespace


def legacy_c_stack(namespace, observed, candidates):
    """The preceding public implementation: full-width row tiles, C order."""
    result = namespace["_bounded_empty"](
        (len(observed) + len(candidates), candidates.shape[1]), dtype=np.float32
    )
    for offset, block in ((0, observed), (len(observed), candidates)):
        for start in range(0, len(block), namespace["_PREDICTION_BATCH_ROWS"]):
            stop = min(start + namespace["_PREDICTION_BATCH_ROWS"], len(block))
            result[offset + start:offset + stop] = (
                block.iloc[start:stop] if hasattr(block, "iloc") else block[start:stop]
            )
    if isinstance(result, np.memmap):
        result.flush()
    return result


class TrackedMatrix:
    """Reject full-width conversion and record positional two-axis reads."""

    def __init__(self, values, dataframe=False):
        self.values = values
        self.shape = values.shape
        self.reads = []
        if dataframe:
            self.iloc = self

    def __len__(self):
        return len(self.values)

    def __array__(self, *args, **kwargs):
        raise AssertionError("The entire source matrix must not be converted")

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 2:
            raise AssertionError("Expected bounded row and column slices")
        rows, columns = key
        self.reads.append((rows.start, rows.stop, columns.start, columns.stop))
        if hasattr(self.values, "iloc"):
            return self.values.iloc[key]
        return self.values[key]


class AcquisitionLayoutTests(unittest.TestCase):
    def test_allocator_preserves_default_and_explicit_orders_in_ram_and_memmap(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"COMPASS_SCRATCH_DIR": directory}
        ):
            for mapped in (False, True):
                namespace = load_acquisition_namespace()
                namespace["_MATRIX_RAM_LIMIT_BYTES"] = 0 if mapped else 10 ** 6
                for order in (None, "C", "F"):
                    with self.subTest(mapped=mapped, order=order):
                        kwargs = {} if order is None else {"order": order}
                        matrix = namespace["_bounded_empty"]((17, 19), np.float32, **kwargs)
                        self.assertEqual(isinstance(matrix, np.memmap), mapped)
                        self.assertEqual(matrix.dtype, np.dtype(np.float32))
                        self.assertEqual(matrix.flags.f_contiguous, order == "F")
                        self.assertEqual(matrix.flags.c_contiguous, order != "F")
                        matrix[:] = np.arange(matrix.size).reshape(matrix.shape)
                        np.testing.assert_array_equal(matrix, np.arange(matrix.size).reshape(matrix.shape))
                        if mapped:
                            matrix._mmap.close()
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_invalid_allocator_order_fails_before_file_or_directory_operations(self):
        namespace = load_acquisition_namespace()
        namespace["_MATRIX_RAM_LIMIT_BYTES"] = 0
        with patch.object(os, "makedirs") as mkdir, patch.object(tempfile, "TemporaryFile") as file:
            with self.assertRaises(ValueError):
                namespace["_bounded_empty"]((17, 19), np.float32, order="invalid")
        mkdir.assert_not_called()
        file.assert_not_called()

    def test_column_tiles_preserve_every_value_and_bound_dataframe_conversions(self):
        rng = np.random.RandomState(13)
        original_observed = rng.normal(size=(19, 531))
        original_candidates = rng.normal(size=(529, 531))
        original_observed[0, 0] = 2 ** 24 + 1
        original_candidates[2, 1] = np.nan
        for dataframe in (False, True):
            for mapped in (False, True):
                with self.subTest(dataframe=dataframe, mapped=mapped):
                    namespace = load_acquisition_namespace()
                    namespace["_MATRIX_RAM_LIMIT_BYTES"] = 0 if mapped else 10 ** 9
                    observed = original_observed[:, ::-1]
                    candidates = original_candidates[:, ::-1]
                    if dataframe:
                        observed = pd.DataFrame(observed, index=np.arange(len(observed))[::-1])
                        candidates = pd.DataFrame(candidates, index=np.arange(len(candidates))[::-1] + 1000)
                    else:
                        observed.setflags(write=False)
                        candidates.setflags(write=False)
                    tracked_observed = TrackedMatrix(observed, dataframe=dataframe)
                    tracked_candidates = TrackedMatrix(candidates, dataframe=dataframe)
                    expected = np.concatenate((np.asarray(observed), np.asarray(candidates))).astype(np.float32)
                    with tempfile.TemporaryDirectory() as directory, patch.dict(
                        os.environ, {"COMPASS_SCRATCH_DIR": directory}
                    ):
                        result = namespace["_stack_acquisition_features"](
                            tracked_observed, tracked_candidates
                        )
                        np.testing.assert_array_equal(result, expected)
                        self.assertTrue(result.flags.f_contiguous)
                        self.assertEqual(isinstance(result, np.memmap), mapped)
                        for tracked in (tracked_observed, tracked_candidates):
                            for row, stop, column, column_stop in tracked.reads:
                                self.assertLessEqual(stop - row, 256)
                                self.assertLessEqual(column_stop - column, 256)
                            starts = [read[2] for read in tracked.reads]
                            self.assertEqual(starts, sorted(starts))
                            self.assertEqual(set(starts), {0, 256, 512})
                        if mapped:
                            result._mmap.close()

    def test_float32_and_memmap_sources_keep_row_column_order_and_input_values(self):
        namespace = load_acquisition_namespace()
        rng = np.random.RandomState(19)
        observed = np.asfortranarray(rng.normal(size=(31, 37)).astype(np.float32))
        observed_before = observed.copy()
        with tempfile.TemporaryDirectory() as directory:
            source_path = Path(directory) / "synthetic-candidates.bin"
            candidates = np.memmap(source_path, mode="w+", shape=(277, 37), dtype=np.float64)
            candidates[:] = rng.normal(size=candidates.shape)
            candidates.flush()
            candidates_before = candidates.copy()
            expected = np.concatenate((observed, candidates)).astype(np.float32)
            candidates.setflags(write=False)
            actual = namespace["_stack_acquisition_features"](observed, candidates)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(observed, observed_before)
            np.testing.assert_array_equal(candidates, candidates_before)
            self.assertFalse(candidates.flags.writeable)
            candidates._mmap.close()

    def test_exact_forest_probabilities_weights_and_acquisition_ram_and_memmap(self):
        rng = np.random.RandomState(23)
        observed = rng.normal(size=(61, 41))
        candidates = rng.normal(size=(277, 41))
        observed[:, 3:28] = candidates[:, 3:28] = np.arange(25)
        targets = (np.arange(len(observed)) % 10).astype(float)
        predictions = (np.linspace(0.0, 9.0, len(candidates)),
                       0.1 + np.abs(candidates[:, 1]))
        for mapped in (False, True):
            for dataframe in (False, True):
                with self.subTest(mapped=mapped, dataframe=dataframe):
                    reference_ns = load_acquisition_namespace()
                    candidate_ns = load_acquisition_namespace()
                    reference_ns["_stack_acquisition_features"] = (
                        lambda left, right: legacy_c_stack(reference_ns, left, right)
                    )
                    for namespace in (reference_ns, candidate_ns):
                        namespace["_MATRIX_RAM_LIMIT_BYTES"] = 0 if mapped else 10 ** 9
                    left = pd.DataFrame(observed) if dataframe else observed
                    right = pd.DataFrame(candidates) if dataframe else candidates
                    acquisitions = []
                    outputs = []
                    fits = []
                    with tempfile.TemporaryDirectory() as directory, patch.dict(
                        os.environ, {"COMPASS_SCRATCH_DIR": directory}
                    ), redirect_stdout(io.StringIO()):
                        for namespace in (reference_ns, candidate_ns):
                            acquisition = namespace["LFBOSSLAcquisition"](
                                gamma=0.15, random_state=42, adaptive_gamma=False
                            )
                            # Fixed scheduling isolates storage parity from the
                            # forest's preexisting parallel accumulation order.
                            acquisition.clf.set_params(n_jobs=1)
                            fit = acquisition.clf.fit

                            def capture(matrix, labels, sample_weight, fit=fit):
                                fits.append((matrix.copy(), labels.copy(), sample_weight.copy(),
                                             matrix.flags.f_contiguous, isinstance(matrix, np.memmap)))
                                return fit(matrix, labels, sample_weight=sample_weight)

                            acquisition.clf.fit = capture
                            outputs.append(acquisition.score(
                                left, targets, right, surrogate=object(), predictions=predictions
                            ))
                            acquisitions.append(acquisition)
                    np.testing.assert_array_equal(outputs[0], outputs[1])
                    for i in range(3):
                        np.testing.assert_array_equal(fits[0][i], fits[1][i])
                    self.assertEqual(fits[0][3:], (False, mapped))
                    self.assertEqual(fits[1][3:], (True, mapped))
                    old, new = (item.clf for item in acquisitions)
                    self.assertEqual(len(old.estimators_), 100)
                    for old_tree, new_tree in zip(old.estimators_, new.estimators_):
                        self.assertEqual(old_tree.random_state, new_tree.random_state)
                        for attribute in ("children_left", "children_right", "feature", "threshold",
                                          "impurity", "n_node_samples", "weighted_n_node_samples",
                                          "value", "missing_go_to_left"):
                            np.testing.assert_array_equal(getattr(old_tree.tree_, attribute),
                                                          getattr(new_tree.tree_, attribute))
                    np.testing.assert_array_equal(old.predict_proba(candidates), new.predict_proba(candidates))
                    self.assertEqual(acquisitions[0].last_diagnostics, acquisitions[1].last_diagnostics)

    def test_degenerate_label_fallback_is_explicit_and_never_allocates_or_fits(self):
        namespace = load_acquisition_namespace()
        namespace["_stack_acquisition_features"] = Mock(side_effect=AssertionError("Unexpected allocation"))
        acquisition = namespace["LFBOSSLAcquisition"](gamma=0.15)
        acquisition.clf.fit = Mock(side_effect=AssertionError("Unexpected fit"))
        targets = np.array([0.0] * 18 + [7.0, 9.0])
        candidates = np.ones((29, 7))
        predictions = (np.linspace(0, 9, 29), np.ones(29))
        output = io.StringIO()
        with redirect_stdout(output):
            actual = acquisition.score(np.ones((20, 7)), targets, candidates,
                                       surrogate=object(), predictions=predictions)
        expected = namespace["EIAcquisition"]().score(*predictions, targets.max())
        np.testing.assert_array_equal(actual, expected)
        namespace["_stack_acquisition_features"].assert_not_called()
        acquisition.clf.fit.assert_not_called()
        self.assertIn("mode=lfbo_ssl observed_rows=20 positive_rows=20", output.getvalue())
        self.assertIn("fallback_ei=1", output.getvalue())
        self.assertNotIn("phase=acquisition_classifier", output.getvalue())

    def test_prediction_phase_is_emitted_only_after_successful_classifier_fit(self):
        namespace = load_acquisition_namespace()
        acquisition = namespace["LFBOSSLAcquisition"](gamma=0.15)
        acquisition.clf.fit = Mock(side_effect=RuntimeError("synthetic fit failure"))
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaisesRegex(RuntimeError, "synthetic fit failure"):
            acquisition.score(
                np.ones((20, 7)), np.arange(20) % 10, np.ones((29, 7)),
                surrogate=object(), predictions=(np.linspace(0, 9, 29), np.ones(29)),
            )
        self.assertIn("phase=acquisition_matrix_prepare", output.getvalue())
        self.assertIn("phase=acquisition_classifier_fit", output.getvalue())
        self.assertNotIn("phase=acquisition_classifier_predict", output.getvalue())


if __name__ == "__main__":
    unittest.main()
