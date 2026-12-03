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
                                   validated_feature_bundle, archive_legacy_feature_cache,
                                   file_digest)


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
                               "pxrd_score": [0., np.nan, 8.],
                               "smiles_precursor": ["[Cu+2]", "[Cu+2]", "[Cu+2]"],
                               "smiles_linker_1": ["CC", "CC", "CC"],
                               "smiles_modulator": [None, None, None],
                               "modulator_equiv": [0., 0., 0.]})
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
                     "_load": lambda path, **kwargs: joblib.load(path, **kwargs) if Path(path).exists() else None,
                     "load_data": Mock(side_effect=AssertionError("Unexpected feature regeneration"))}
        definitions("dimensionality.py", {"prepare_labels", "remap_score"}, namespace)
        return definitions("main.py", {"_featurize_fresh", "_prepare_scored_raw_features"}, namespace)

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
                )
            def interrupted(path, payload):
                if Path(path).name == "feature_schema.pkl":
                    raise OSError("synthetic companion interruption")
                return atomic_joblib(path, payload)
            with patch("scientific_provenance.atomic_joblib", side_effect=interrupted), \
                 patch("smiles_cache.get_smiles_cache", return_value=types.SimpleNamespace(flush=Mock())), \
                 patch("feature_assembly.assemble_raw_features_bounded", return_value=(
                    np.array([[1., 310.], [1., 320.], [0., np.nan]]), frame, expected["feature_schema"])):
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

    def legacy_fixture(self):
        current = self.fixture()
        return {"schema": "v2_no_kmeans", "fingerprint": (123, 456),
                "X_cv": current["X_cv"], "y_raw": current["y_raw"],
                "y_remapped": current["y_remapped"], "df_merged": current["df_merged"],
                "mask": current["mask"], "process_cols_present": [],
                "df_inventory": current["df_inventory"], "fitted_vt": {},
                "n_raw_features": 2, "n_chem_features": 2}

    def test_known_legacy_cache_is_preserved_and_never_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace = self.namespace(directory)
            legacy = self.legacy_fixture()
            path = Path(namespace["FEATURES_CKPT"])
            atomic_joblib(path, legacy)
            original = path.read_bytes()
            with self.assertRaisesRegex(AssertionError, "Unexpected feature regeneration"):
                self.call(namespace, self.fixture()["provenance"])
            backups = list((Path(directory)/"legacy_feature_caches").glob("*.pkl"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_bytes(), original)
            self.assertEqual(path.read_bytes(), original)
            namespace["load_data"].assert_called_once_with("synthetic.xlsx")
            # Repeated migration is idempotent; replacing the cache does not
            # alter the old inode preserved by the archive.
            self.assertEqual(archive_legacy_feature_cache(path, legacy), backups[0])
            atomic_joblib(path, self.fixture())
            self.assertEqual(backups[0].read_bytes(), original)
            self.assertNotEqual(file_digest(path), file_digest(backups[0]))

    def test_malformed_legacy_and_archive_collision_fail_before_regeneration(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace = self.namespace(directory)
            legacy = self.legacy_fixture(); legacy.pop("fitted_vt")
            atomic_joblib(namespace["FEATURES_CKPT"], legacy)
            with self.assertRaisesRegex(ValueError, "recognized legacy"):
                self.call(namespace, self.fixture()["provenance"])
            namespace["load_data"].assert_not_called()
            legacy = self.legacy_fixture()
            path = Path(namespace["FEATURES_CKPT"])
            atomic_joblib(path, legacy)
            archive = Path(directory)/"legacy_feature_caches"
            archive.mkdir(exist_ok=True)
            (archive/("features-v2_no_kmeans-"+file_digest(path)+".pkl")).write_bytes(b"wrong bytes")
            with self.assertRaisesRegex(ValueError, "changed during archival"):
                self.call(namespace, self.fixture()["provenance"])
            namespace["load_data"].assert_not_called()

    def test_bounded_scored_row_filter_matches_boolean_selection_and_c_layout(self):
        frame = pd.DataFrame({"pxrd_score": [0., np.nan, 5., 9., np.nan]})
        values = np.arange(5*11, dtype=float).reshape(5,11)
        values[2,4] = np.nan
        with tempfile.TemporaryDirectory() as directory:
            namespace = self.namespace(directory)
            for source in (values, np.asfortranarray(values), values[:, ::2]):
                expected, scores, mask = namespace["prepare_labels"](frame, source)
                actual, actual_scores, actual_mask = namespace["_prepare_scored_raw_features"](
                    frame, source, block_bytes=80)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(actual_scores, scores)
                np.testing.assert_array_equal(actual_mask, mask)
                self.assertTrue(actual.flags.c_contiguous)
            with patch("bo_core._MATRIX_RAM_LIMIT_BYTES", 1), \
                 patch.dict(os.environ, {"COMPASS_SCRATCH_DIR": directory}):
                actual, _, _ = namespace["_prepare_scored_raw_features"](frame, np.asfortranarray(values), block_bytes=80)
                self.assertIsInstance(actual, np.memmap)
                self.assertTrue(actual.flags.c_contiguous)
                np.testing.assert_array_equal(actual, values[np.isfinite(frame.pxrd_score)])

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
