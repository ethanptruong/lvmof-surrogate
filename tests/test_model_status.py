"""Home readiness must agree with the scientific serving-parameter gate."""

import copy
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from app.services import status
from scientific_provenance import (SCIENCE_VERSION, digest_json, input_identity,
                                   validated_parameter_checkpoint)


ROOT = Path(__file__).resolve().parents[1]


class ParameterSelectionTests(unittest.TestCase):
    def setUp(self):
        self.schema = {"feature_names": ["synthetic"], "discrete_mask": [False]}
        self.provenance = {"data_sha256": "data", "code_sha256": "code"}
        self.checkpoint = {
            "science_version": SCIENCE_VERSION,
            "schema_sha256": digest_json(self.schema),
            "provenance": self.provenance,
            "best_rf_mi_params": {"n_estimators": 11},
        }

    def select(self, checkpoint, name="rf_mi"):
        return validated_parameter_checkpoint(
            checkpoint, schema=self.schema, provenance=self.provenance,
            surrogate_name=name,
        )

    def test_only_selected_models_present_in_matching_checkpoint_are_tuned(self):
        selected, metadata = self.select(self.checkpoint)
        self.assertIs(selected, self.checkpoint)
        self.assertEqual(metadata["source"], "matching_tuning_checkpoint")
        selected, metadata = self.select(self.checkpoint, "rf_cl_mi")
        self.assertEqual(selected, {})
        self.assertEqual(metadata["reason"], "no_parameters_for_selected_model")

    def test_malformed_checkpoints_and_selected_parameters_use_declared_defaults(self):
        for checkpoint in ([], "checkpoint", 42, np.array([1, 2])):
            with self.subTest(checkpoint=repr(checkpoint)):
                selected, metadata = self.select(checkpoint)
                self.assertEqual(selected, {})
                self.assertEqual(metadata["reason"], "invalid_tuning_checkpoint")
        for parameters in ({}, None, [], 42, {"": 3}, {1: 3}):
            with self.subTest(parameters=parameters):
                checkpoint = {**self.checkpoint, "best_rf_mi_params": parameters}
                selected, metadata = self.select(checkpoint)
                self.assertEqual(selected, {})
                self.assertEqual(metadata["reason"], "invalid_selected_model_parameters")

    def test_absent_checkpoint_and_unknown_models_do_not_raise(self):
        for checkpoint in (None, {}):
            selected, metadata = self.select(checkpoint)
            self.assertEqual(selected, {})
            self.assertEqual(metadata, {"source": "declared_defaults", "reason": "no_tuning_checkpoint"})
        for name in ("unknown_model", [], 42):
            selected, metadata = self.select(self.checkpoint, name)
            self.assertEqual(selected, {})
            self.assertEqual(metadata["reason"], "unknown_surrogate")

    def test_whole_checkpoint_callers_remain_supported(self):
        selected, metadata = validated_parameter_checkpoint(
            self.checkpoint, schema=self.schema, provenance=self.provenance)
        self.assertIs(selected, self.checkpoint)
        self.assertEqual(metadata["source"], "matching_tuning_checkpoint")

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("rdkit"),
                         "Serving construction requires the scientific runtime")
    def test_inference_uses_the_same_selected_model_gate(self):
        import main

        metadata = {"schema": self.schema, "provenance": self.provenance}
        with patch.object(main, "_load", return_value=metadata):
            tuned = main._resolve_surrogate("rf_mi", self.checkpoint)
            fallback = main._resolve_surrogate("rf_cl_mi", self.checkpoint)
        self.assertEqual(tuned.parameter_selection_, self.select(self.checkpoint, "rf_mi")[1])
        self.assertEqual(fallback.parameter_selection_, self.select(self.checkpoint, "rf_cl_mi")[1])
        self.assertEqual(tuned.pipeline.steps[-1][1].n_estimators, 11)
        self.assertEqual(fallback.pipeline.steps[-1][1].n_estimators, 300)


@unittest.skipUnless(importlib.util.find_spec("rdkit"), "Raw feature integrity checks require RDKit")
class ModelStatusTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.data = self.root / "experiments.xlsx"
        self.data.write_bytes(b"synthetic-workbook-A")
        self.params = self.root / "best_params.pkl"
        self.features = self.root / "features.pkl"
        paths = patch.multiple(status, DATA_FILE=str(self.data), BEST_PARAMS=str(self.params),
                               FEATURES_CKPT=str(self.features))
        paths.start()
        self.addCleanup(paths.stop)
        self.code = patch("scientific_provenance.code_identity", return_value={"science.py": "version-A"})
        self.code_mock = self.code.start()
        self.addCleanup(self.code.stop)
        self.environment = patch("scientific_provenance.environment_identity", return_value={"runtime": "A"})
        self.environment_mock = self.environment.start()
        self.addCleanup(self.environment.stop)
        self.resources = patch("scientific_provenance.external_resource_identity", return_value={"descriptors": "A"})
        self.resources_mock = self.resources.start()
        self.addCleanup(self.resources.stop)
        self.schema = {"feature_names": ["chemistry", "temperature_k"],
                       "feature_groups": ["Chemistry", "Process"],
                       "discrete_mask": np.array([True, False]),
                       "process_columns": ["temperature_k"]}
        self.identity = input_identity(self.data)
        frame = pd.DataFrame({"experiment_id": ["a", "b", "c"], "pxrd_score": [0., 5., 8.]})
        self.bundle = {"schema": SCIENCE_VERSION, "bundle_version": 1, "provenance": self.identity,
                       "X_cv": np.array([[1., 300.], [0., 310.], [1., 320.]]),
                       "y_raw": np.array([0., 5., 8.]), "y_remapped": np.array([0, 1, 2]),
                       "df_merged": frame, "df_inventory": frame[["experiment_id"]].copy(),
                       "mask": np.ones(3, dtype=bool), "feature_schema": self.schema,
                       "feature_schema_sha256": digest_json(self.schema)}
        self.checkpoint = {"science_version": SCIENCE_VERSION, "provenance": self.identity,
                           "schema_sha256": digest_json(self.schema), "selection_run": "synthetic-run",
                           "best_rf_mi_params": {"n_estimators": 11}}
        joblib.dump(self.bundle, self.features)
        joblib.dump(self.checkpoint, self.params)

    def assert_unavailable(self, reason, name="rf_mi"):
        result = status.model_status(name)
        self.assertFalse(result.tuned)
        self.assertIsNone(result.tuned_at)
        self.assertEqual(result.reason, reason)
        self.assertIn("unavailable", result.label)
        return result

    def test_matching_bundle_and_selected_parameters_are_ready_without_any_writes(self):
        # A stale disposable companion must not override the authoritative bundle.
        companion = self.root / "feature_schema.pkl"
        joblib.dump({"schema": {"feature_names": ["obsolete"]}}, companion)
        before = {path.name: path.read_bytes() for path in self.root.iterdir()}
        result = status.model_status("rf_mi")
        self.assertTrue(result.tuned)
        self.assertIsNotNone(result.tuned_at)
        self.assertEqual(result.surrogate_name, "rf_mi")
        self.assertEqual(result.selection_run, "synthetic-run")
        self.assertIn("Predictive validation is reported separately", result.detail)
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.root.iterdir()})

    def test_same_science_version_is_not_sufficient(self):
        self.checkpoint["provenance"] = {"science_version": SCIENCE_VERSION}
        joblib.dump(self.checkpoint, self.params)
        self.assert_unavailable("data_code_or_environment_changed")

    def test_data_replacement_is_detected_even_with_equal_size_and_timestamp(self):
        original_stat = self.data.stat()
        self.data.write_bytes(b"synthetic-workbook-B")
        os.utime(self.data, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        self.assertEqual(self.data.stat().st_size, original_stat.st_size)
        self.assert_unavailable("stale_feature_bundle")
        self.bundle["provenance"] = input_identity(self.data)
        joblib.dump(self.bundle, self.features)
        self.assert_unavailable("data_code_or_environment_changed")

    def test_code_dependencies_and_descriptor_changes_invalidate_readiness(self):
        for mock, changed in ((self.code_mock, {"science.py": "version-B"}),
                              (self.environment_mock, {"runtime": "B"}),
                              (self.resources_mock, {"descriptors": "B"})):
            original = copy.deepcopy(mock.return_value)
            with self.subTest(changed=changed):
                mock.return_value = changed
                self.assert_unavailable("stale_feature_bundle")
                updated_bundle = copy.deepcopy(self.bundle)
                updated_bundle["provenance"] = input_identity(self.data)
                joblib.dump(updated_bundle, self.features)
                self.assert_unavailable("data_code_or_environment_changed")
                joblib.dump(self.bundle, self.features)
                mock.return_value = original

    def test_schema_change_and_corrupt_internal_rows_are_rejected(self):
        bundle = copy.deepcopy(self.bundle)
        bundle["feature_schema"]["feature_names"] = ["renamed_chemistry", "temperature_k"]
        bundle["feature_schema_sha256"] = digest_json(bundle["feature_schema"])
        joblib.dump(bundle, self.features)
        self.assert_unavailable("feature_schema_changed")
        bundle = copy.deepcopy(self.bundle)
        bundle["y_raw"][2] = 9.
        joblib.dump(bundle, self.features)
        self.assert_unavailable("invalid_feature_bundle")

    def test_selected_model_and_default_selection_use_same_parameter_gate(self):
        self.assert_unavailable("no_parameters_for_selected_model", "rf_cl_mi")
        self.assert_unavailable("unknown_surrogate", "unsupported")
        with patch.object(status, "BO_DEFAULT_SURROGATE", "rf_cl_mi"):
            result = status.model_status()
            self.assertFalse(result.tuned)
            self.assertEqual(result.reason, "no_parameters_for_selected_model")
            self.assertEqual(result.surrogate_name, "rf_cl_mi")

    def test_missing_or_unreadable_inputs_never_claim_tuning(self):
        self.params.unlink()
        self.assert_unavailable("no_tuning_checkpoint")
        self.params.write_bytes(b"invalid-joblib-content")
        self.assert_unavailable("unreadable_tuning_checkpoint")
        joblib.dump(["wrong type"], self.params)
        self.assert_unavailable("invalid_tuning_checkpoint")
        joblib.dump(self.checkpoint, self.params)
        self.features.unlink()
        self.assert_unavailable("missing_feature_bundle")
        self.features.write_bytes(b"invalid-joblib-content")
        self.assert_unavailable("unreadable_feature_bundle")
        joblib.dump(["wrong type"], self.features)
        self.assert_unavailable("invalid_feature_bundle")
        joblib.dump(self.bundle, self.features)
        self.data.unlink()
        self.assert_unavailable("current_inputs_unavailable")


@unittest.skipUnless(importlib.util.find_spec("streamlit") and importlib.util.find_spec("rdkit"),
                     "Home page execution requires Streamlit and RDKit")
class HomeStatusPageTests(unittest.TestCase):
    def test_home_and_landing_page_follow_selected_surrogate(self):
        from streamlit.testing.v1 import AppTest

        dataset = status.DatasetSummary(754, None, None, None, "synthetic.xlsx")
        for page in (ROOT / "app/pages/1_Home.py", ROOT / "app/streamlit_app.py"):
            with self.subTest(page=page.name):
                result = status.ModelStatus(False, None, "rf_mi", "no_parameters_for_selected_model")
                with patch.object(status, "dataset_summary", return_value=dataset), \
                     patch.object(status, "model_status", return_value=result) as readiness:
                    app = AppTest.from_file(str(page), default_timeout=10)
                    app.session_state["rec_surrogate"] = "rf_mi"
                    app.run()
                    self.assertFalse(app.exception)
                    readiness.assert_called_once_with("rf_mi")
                    self.assertTrue(any(result.label in item.value for item in app.markdown))
                    self.assertTrue(any(result.detail == item.value for item in app.caption))
                    self.assertFalse(any("Model tuned" in item.value for item in app.markdown))
                    # Widget cleanup on another page must not reset the badge
                    # to a different model on the next Home refresh.
                    del app.session_state["rec_surrogate"]
                    app.run()
                    self.assertFalse(app.exception)
                    self.assertEqual(readiness.call_args.args, ("rf_mi",))


if __name__ == "__main__":
    unittest.main()
