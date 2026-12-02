"""Synthetic raw-feature cache recovery and row/schema integrity regressions."""
import ast
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import joblib
import numpy as np
import pandas as pd

from scientific_contracts import validate_pxrd_scores
from scientific_provenance import (SCIENCE_VERSION, atomic_joblib, digest_json,
                                   validated_feature_bundle)


ROOT = Path(__file__).resolve().parents[1]


def definitions(filename, names, namespace):
    tree = ast.parse((ROOT / filename).read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise AssertionError("Missing tested source definitions")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ROOT / filename), "exec"), namespace)
    return namespace


class RawFeatureCacheTests(unittest.TestCase):
    def fixture(self):
        schema = {"feature_names": ["linker_fp_0000", "proc_raw:temperature_k"],
                  "feature_groups": ["Linker Morgan FP", "Process Variables (raw)"],
                  "discrete_mask": np.array([True, False]), "process_columns": ["temperature_k"]}
        merged = pd.DataFrame({"experiment_id": ["synthetic-a", "synthetic-b", "synthetic-c"],
                               "pxrd_score": [0., np.nan, 8.]})
        inventory = merged[["experiment_id"]].copy()
        inventory["Total_synthetic"] = [1., 2., np.nan]
        identity = {"science_version": SCIENCE_VERSION, "data_sha256": "synthetic-data",
                    "code_sha256": "synthetic-code", "environment": {"numpy": "fixture"}}
        bundle = {"schema": SCIENCE_VERSION, "bundle_version": 1, "provenance": identity,
                  "X_cv": np.array([[1., 310.], [0., np.nan]]),
                  "y_raw": np.array([0., 8.]), "y_remapped": np.array([0, 2]),
                  "df_merged": merged, "mask": np.array([True, False, True]),
                  "feature_schema": schema, "feature_schema_sha256": digest_json(schema),
                  "df_inventory": inventory}
        return bundle

    def namespace(self, directory):
        directory = Path(directory)
        namespace = {"np": np, "os": os, "joblib": joblib,
                     "CHECKPOINT_DIR": str(directory), "FEATURES_CKPT": str(directory / "features.pkl"),
                     "_load": lambda path: joblib.load(path) if Path(path).exists() else None,
                     "load_data": Mock(side_effect=AssertionError("Unexpected feature regeneration"))}
        definitions("dimensionality.py", {"prepare_labels", "remap_score"}, namespace)
        return definitions("main.py", {"_featurize_fresh"}, namespace)

    def call(self, namespace, identity):
        with patch("scientific_provenance.input_identity", return_value=copy.deepcopy(identity)), \
             patch("scientific_provenance.completed_input_identity", return_value=copy.deepcopy(identity)), \
             contextlib.redirect_stdout(io.StringIO()):
            return namespace["_featurize_fresh"]("synthetic.xlsx")

    def assert_companions(self, directory, expected):
        metadata = joblib.load(Path(directory) / "feature_schema.pkl")
        self.assertEqual(digest_json(metadata["schema"]), expected["feature_schema_sha256"])
        self.assertEqual(metadata["provenance"], expected["provenance"])
        pd.testing.assert_frame_equal(metadata["df_inventory"], expected["df_inventory"])
        exported = json.loads((Path(directory) / "feature_schema.json").read_text())
        self.assertEqual(digest_json(exported), expected["feature_schema_sha256"])

    def test_cache_hit_recovers_missing_and_same_width_stale_companions(self):
        expected = self.fixture()
        for stale in (False, True):
            with self.subTest(stale=stale), tempfile.TemporaryDirectory() as directory:
                namespace = self.namespace(directory)
                atomic_joblib(namespace["FEATURES_CKPT"], expected)
                if stale:
                    atomic_joblib(Path(directory) / "feature_schema.pkl", {
                        "schema": {"feature_names": ["wrong-a", "wrong-b"]},
                        "provenance": {"data_sha256": "old"}, "df_inventory": pd.DataFrame()})
                    (Path(directory) / "feature_schema.json").write_text("incomplete JSON")
                actual = self.call(namespace, expected["provenance"])
                np.testing.assert_array_equal(actual[0], expected["X_cv"])
                np.testing.assert_array_equal(actual[1], expected["y_raw"])
                namespace["load_data"].assert_not_called()
                self.assert_companions(directory, expected)

    def test_interrupted_companion_write_recovers_without_repeating_features(self):
        expected = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            namespace = self.namespace(directory)
            frame = expected["df_merged"]
            namespace.update(load_data=Mock(return_value=frame), add_solvent_cosmo_features=lambda frame:frame,
                build_inventory=lambda frame:expected["df_inventory"], merge_data=lambda frame, inventory:frame,
                fix_missingness=lambda frame:frame,
                assemble_features=lambda frame, inventory, **kwargs:
                    ((np.array([[1., 310.], [1., 320.], [0., np.nan]]), frame), expected["feature_schema"]))
            def interrupted(path, payload):
                if Path(path).name == "feature_schema.pkl":
                    raise OSError("synthetic companion interruption")
                return atomic_joblib(path, payload)
            with patch("scientific_provenance.atomic_joblib", side_effect=interrupted), \
                 patch("smiles_cache.get_smiles_cache", return_value=types.SimpleNamespace(flush=Mock())):
                with self.assertRaisesRegex(OSError, "companion interruption"):
                    self.call(namespace, expected["provenance"])
            saved = joblib.load(namespace["FEATURES_CKPT"])
            validated_feature_bundle(saved, provenance=expected["provenance"])
            namespace["load_data"].side_effect = AssertionError("Interrupted cache recovery refit features")
            self.call(namespace, expected["provenance"])
            self.assertEqual(namespace["load_data"].call_count, 1)
            self.assert_companions(directory, expected)

    def test_matching_but_incomplete_or_corrupt_bundle_fails_before_companion_writes(self):
        def missing_inventory(bundle): bundle.pop("df_inventory")
        def wrong_mask(bundle): bundle["mask"] = np.array([True, True, False])
        def wrong_scores(bundle): bundle["y_raw"] = np.array([0., 7.])
        def wrong_categories(bundle): bundle["y_remapped"] = np.array([0, 1])
        def wrong_schema(bundle): bundle["feature_schema"]["feature_names"][0] = "other"
        def wrong_inventory(bundle): bundle["df_inventory"] = bundle["df_inventory"].iloc[::-1]
        for corrupt in (missing_inventory, wrong_mask, wrong_scores, wrong_categories, wrong_schema, wrong_inventory):
            with self.subTest(corruption=corrupt.__name__), tempfile.TemporaryDirectory() as directory:
                bundle = self.fixture(); corrupt(bundle)
                namespace = self.namespace(directory)
                atomic_joblib(namespace["FEATURES_CKPT"], bundle)
                with patch("scientific_provenance.atomic_joblib") as binary, \
                     patch("scientific_provenance.atomic_json") as metadata:
                    with self.assertRaises(ValueError): self.call(namespace, bundle["provenance"])
                binary.assert_not_called(); metadata.assert_not_called()
                namespace["load_data"].assert_not_called()

    def test_provenance_change_invalidates_bundle_instead_of_reusing_old_features(self):
        bundle = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            namespace = self.namespace(directory)
            atomic_joblib(namespace["FEATURES_CKPT"], bundle)
            current = {**bundle["provenance"], "data_sha256": "different-input"}
            with self.assertRaisesRegex(AssertionError, "Unexpected feature regeneration"):
                self.call(namespace, current)
            namespace["load_data"].assert_called_once_with("synthetic.xlsx")

    def test_unidentifiable_cache_is_not_silently_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace = self.namespace(directory)
            atomic_joblib(namespace["FEATURES_CKPT"], ["not", "a", "bundle"])
            with self.assertRaisesRegex(ValueError, "identifiable"):
                self.call(namespace, self.fixture()["provenance"])

    def test_atomic_binary_failure_preserves_the_previous_complete_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pkl"
            atomic_joblib(path, {"version": 1})
            original = path.read_bytes()
            def interrupted(payload, stream):
                stream.write(b"partial")
                raise OSError("synthetic binary interruption")
            with patch("joblib.dump", side_effect=interrupted), self.assertRaises(OSError):
                atomic_joblib(path, {"version": 2})
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(joblib.load(path), {"version": 1})
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertFalse(list(Path(directory).glob("*.tmp")))


if __name__ == "__main__":
    unittest.main()
