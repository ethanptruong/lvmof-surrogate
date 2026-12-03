"""Retune orchestration with synthetic outputs and real atomic checkpoint writes."""

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from scientific_provenance import SCIENCE_VERSION, digest_json, validated_parameter_checkpoint


class ScientificRetuneTests(unittest.TestCase):
    @contextlib.contextmanager
    def runtime(self):
        import main
        import publication_validation

        scores = np.array([0.0, 2.0, 4.0, 5.0, 7.0, 9.0])
        categories = np.array([0, 0, 1, 1, 2, 2])
        X = np.arange(12, dtype=float).reshape(6, 2)
        frame = pd.DataFrame({"experiment_id": [f"synthetic-{i}" for i in range(6)],
            "smiles_precursor": ["[Zn+2]"] * 6,
            "smiles_linker_1": ["CCO", "CCN", "CCC", "CCCO", "CCCN", "CCCC"],
            "smiles_linker_2": [None] * 6, "pxrd_score": scores})
        schema = {"feature_names": ["synthetic_chemistry", "proc_raw:temperature_k"],
                  "feature_groups": ["Synthetic Chemistry", "Process Variables (raw)"],
                  "discrete_mask": np.array([True, False]), "process_columns": ["temperature_k"]}
        provenance = {"data_sha256": "synthetic-data", "code_sha256": "synthetic-code",
                      "environment": {"runtime": "synthetic-fixture"}}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoints"
            checkpoint.mkdir()
            original_cwd = os.getcwd()
            os.chdir(root)
            try:
                with patch.object(main, "CHECKPOINT_DIR", str(checkpoint)), \
                     patch.object(main, "DATA_CKPT", str(checkpoint / "data.pkl")), \
                     patch.object(main, "PARAMS_CKPT", str(checkpoint / "best_params.pkl")), \
                     patch.object(main, "_load", return_value={"schema": schema, "provenance": provenance}), \
                     patch.object(main, "_featurize_fresh", return_value=(
                         X, scores, categories, frame, np.ones(len(frame), dtype=bool), ["temperature_k"])) as features, \
                     contextlib.redirect_stdout(io.StringIO()):
                    yield main, publication_validation, root, schema, provenance, features, scores, categories
            finally:
                os.chdir(original_cwd)

    def outputs(self):
        classification = {"status": "completed", "task": "ordinal",
            "model_metrics": {"rf_mi": {"qwk": {"mean": 0.25, "sd": 0.1}}},
            "representation_comparisons": [{"model_family": "rf", "metric": "qwk", "mean_difference": .1}],
            "baseline_metrics": {"training_prior": {"accuracy": {"mean": 0.5}}},
            # Deliberately different values expose accidental ordinal checkpoint reuse.
            "serving_parameters": {"best_rf_mi_params": {"n_estimators": 999}}}
        regression = {"status": "completed", "task": "raw_score",
            "model_metrics": {"rf_mi": {"mae": {"mean": 1.25, "sd": 0.2}}},
            "representation_comparisons": [{"model_family": "rf", "metric": "mae", "mean_difference": -.2}],
            "baseline_metrics": {"training_median": {"mae": {"mean": 2.0}}},
            "uncertainty_metrics": {"rf_mi": {"status": "incomplete", "coverage_guarantee": False,
                "raw_spread": {"status": "complete"}, "scaled_spread": {"status": "unavailable"}}},
            "serving_parameters": {"best_rf_mi_params": {"n_estimators": 11}},
            "serving_selection_scope": "full_data_raw_score_mae_tuning_not_independent_test_performance"}
        return classification, regression

    def test_separate_validation_tasks_and_only_raw_mae_parameters_reach_serving(self):
        classification, regression = self.outputs()
        with self.runtime() as (main, validation, root, schema, provenance, features, scores, categories):
            with patch.object(validation, "run_nested_validation", side_effect=[
                    copy.deepcopy(classification), copy.deepcopy(regression)]) as run:
                result = main.main(data_path="synthetic.xlsx", skip_tuning=False)
            features.assert_called_once_with("synthetic.xlsx")
            self.assertEqual(run.call_count, 2)
            first, second = run.call_args_list
            self.assertEqual(first.kwargs["task"], "ordinal")
            self.assertIs(first.kwargs["select_serving_parameters"], False)
            self.assertEqual(second.kwargs["task"], "raw_score")
            self.assertIs(second.kwargs["select_serving_parameters"], True)
            np.testing.assert_array_equal(first.args[1], scores)
            np.testing.assert_array_equal(second.args[1], scores)
            self.assertEqual(Path(first.args[4]).name, "classification")
            self.assertEqual(Path(second.args[4]).name, "regression")
            directory = Path(first.args[4]).parent
            self.assertEqual(directory, Path(second.args[4]).parent)
            self.assertEqual(result["model_metrics"], classification["model_metrics"])
            self.assertEqual(result["regression_metrics"], regression["model_metrics"])
            self.assertEqual(result["uncertainty_metrics"], regression["uncertainty_metrics"])
            self.assertEqual(result["representation_comparisons"], classification["representation_comparisons"])
            self.assertEqual(result["regression_representation_comparisons"], regression["representation_comparisons"])
            self.assertEqual(result["serving_parameters"], regression["serving_parameters"])

            summary = json.loads((directory / "app_validation_summary.json").read_text())
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["protocol_version"], validation.PROTOCOL_VERSION)
            self.assertEqual(summary["provenance"], provenance)
            self.assertEqual(summary["schema_sha256"], digest_json(schema))
            self.assertEqual(summary["model_metrics"], classification["model_metrics"])
            self.assertEqual(summary["regression_metrics"], regression["model_metrics"])
            self.assertEqual(summary["representation_comparisons"], classification["representation_comparisons"])
            self.assertEqual(summary["regression_representation_comparisons"], regression["representation_comparisons"])
            self.assertEqual(summary["uncertainty_metrics"], regression["uncertainty_metrics"])
            self.assertEqual(summary["baseline_metrics"], classification["baseline_metrics"])
            self.assertEqual(summary["regression_baseline_metrics"], regression["baseline_metrics"])

            params = joblib.load(main.PARAMS_CKPT)
            self.assertEqual(params["best_rf_mi_params"], {"n_estimators": 11})
            self.assertEqual(params["science_version"], SCIENCE_VERSION)
            self.assertEqual(params["provenance"], provenance)
            self.assertEqual(params["schema_sha256"], digest_json(schema))
            selected, status = validated_parameter_checkpoint(params, schema=schema, provenance=provenance)
            self.assertEqual(selected, params)
            self.assertEqual(status["selection_scope"], "full_data_raw_score_mae_tuning")
            source = json.loads((directory / "serving_source.json").read_text())
            self.assertIs(source["serving_parameters_saved"], True)
            self.assertEqual(source["validation_run"], params["selection_run"])
            data = joblib.load(main.DATA_CKPT)
            np.testing.assert_array_equal(data["y_raw"], scores)
            np.testing.assert_array_equal(data["y"], categories)

    def test_feature_only_refresh_performs_no_validation_or_parameter_replacement(self):
        with self.runtime() as (main, validation, root, schema, provenance, features, scores, categories):
            joblib.dump({"previous": "parameters"}, main.PARAMS_CKPT)
            before = Path(main.PARAMS_CKPT).read_bytes()
            with patch.object(validation, "run_nested_validation", side_effect=AssertionError("Unexpected validation")) as run:
                result = main.main(data_path="synthetic.xlsx", skip_tuning=True)
            run.assert_not_called()
            self.assertEqual(result["status"], "features_refreshed")
            self.assertEqual(result["validation_status"], "not_run")
            self.assertEqual(result["provenance"], provenance)
            self.assertEqual(Path(main.PARAMS_CKPT).read_bytes(), before)
            self.assertTrue(Path(main.DATA_CKPT).is_file())
            self.assertFalse(list(root.glob("docs/validation/*/app_validation_summary.json")))

    def test_failed_regression_retains_previous_parameters_and_has_no_completed_summary(self):
        classification, _ = self.outputs()
        with self.runtime() as (main, validation, root, schema, provenance, features, scores, categories):
            joblib.dump({"previous": "parameters"}, main.PARAMS_CKPT)
            before = Path(main.PARAMS_CKPT).read_bytes()
            with patch.object(validation, "run_nested_validation", side_effect=[
                    classification, RuntimeError("synthetic regression failure")]) as run:
                with self.assertRaisesRegex(RuntimeError, "synthetic regression failure"):
                    main.main(data_path="synthetic.xlsx", skip_tuning=False)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(Path(main.PARAMS_CKPT).read_bytes(), before)
            self.assertFalse(list(root.glob("docs/validation/*/app_validation_summary.json")))
            self.assertFalse(list(root.glob("docs/validation/*/serving_source.json")))


if __name__ == "__main__":
    unittest.main()
