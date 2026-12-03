"""Reviewed defaults must reach real entry points and reject stale tuning."""
from __future__ import annotations

import argparse
import ast
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline

import config
from app.services import bo_runner
from scientific_provenance import SCIENCE_VERSION, code_identity, digest_json


ROOT = Path(__file__).resolve().parents[1]


def declared_cli_parser():
    """Execute only the real CLI declarations, without dispatch or model fitting."""
    tree = ast.parse((ROOT / "main.py").read_text())
    block = next(node for node in tree.body if isinstance(node, ast.If)
                 and isinstance(node.test, ast.Compare)
                 and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__")
    declarations = []
    for node in block.body:
        if (isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "args" for target in node.targets)):
            break
        declarations.append(node)
    namespace = {**vars(config), "argparse": argparse}
    exec(compile(ast.Module(body=declarations, type_ignores=[]), str(ROOT / "main.py"), "exec"), namespace)
    return namespace["parser"]


class RecordingRegressor(RegressorMixin, BaseEstimator):
    def fit(self, X, y, sample_weight=None):
        self.observed_weight = sample_weight
        return self


class DefaultScorePolicyTests(unittest.TestCase):
    def test_cli_and_background_request_share_model_acquisition_and_batch_defaults(self):
        cli = declared_cli_parser().parse_args(["--bo"])
        request = bo_runner._default_args()
        for args in (cli, request):
            self.assertEqual(args.bo_surrogate, "rf_mi")
            self.assertEqual(args.bo_acquisition, "lfbo")
            self.assertEqual(args.bo_batch_size, 3)
            self.assertEqual(args.bo_diversity_lambda, 0.3)
            self.assertEqual(args.bo_reaction_hours, 72.0)
        self.assertEqual(bo_runner.RECOMMEND_DEFAULT_ACQUISITION, cli.bo_acquisition)
        self.assertEqual(config.BO_LFBO_GAMMA, .15)
        self.assertIs(config.BO_LFBO_ADAPTIVE_GAMMA, False)
        self.assertIn("reaction_hours", config.PROCESS_COLS)
        # Explicit model selections remain valid after the fresh default changes.
        alternative = declared_cli_parser().parse_args(["--bo-surrogate", "rf_cl_mi"])
        self.assertEqual(alternative.bo_surrogate, "rf_cl_mi")

    def test_ordinary_score_fit_omits_weights_and_explicit_research_opt_in_retains_alpha_half(self):
        import bo_core

        self.assertIs(config.BO_TAIL_WEIGHT_ENABLED, False)
        self.assertEqual(config.BO_TAIL_WEIGHT_ALPHA, .5)
        X = np.arange(6, dtype=float).reshape(-1, 1)
        y = np.array([0., 0., 0., 7., 8., 9.])
        estimator = RecordingRegressor()
        predictor = bo_core.RegressionSurrogate(
            Pipeline([("rf", estimator)]), calibration_mode="disabled")
        predictor.fit(X, y)
        self.assertIsNone(estimator.observed_weight)
        with patch.object(bo_core, "BO_TAIL_WEIGHT_ENABLED", True):
            predictor.fit(X, y)
            np.testing.assert_allclose(estimator.observed_weight,
                bo_core._compute_tail_weights(y, alpha=.5))
            self.assertGreater(estimator.observed_weight[-1], estimator.observed_weight[0])

    def test_changed_default_identity_rejects_old_cl_and_weighted_tuning(self):
        import main

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old_config = root / "config.py"
            old_config.write_text('BO_DEFAULT_SURROGATE="rf_cl_mi"\nBO_TAIL_WEIGHT_ENABLED=True\n')
            prior = {"code_sha256": digest_json(code_identity(root)), "data_sha256": "same-records"}
            old_config.write_text('BO_DEFAULT_SURROGATE="rf_mi"\nBO_TAIL_WEIGHT_ENABLED=False\n')
            current = {"code_sha256": digest_json(code_identity(root)), "data_sha256": "same-records"}
        self.assertNotEqual(prior, current)
        schema = {"feature_names": ["bit", "temperature"], "discrete_mask": [True, False]}
        checkpoint = {"science_version": SCIENCE_VERSION, "schema_sha256": digest_json(schema),
                      "provenance": prior, "best_rf_mi_params": {"n_estimators": 999},
                      "best_rf_cl_mi_params": {"n_estimators": 888}}
        with patch.object(main, "_load", return_value={"schema": schema, "provenance": current}):
            predictor = main._resolve_surrogate(config.BO_DEFAULT_SURROGATE, checkpoint)
        self.assertEqual(predictor.parameter_selection_["source"], "declared_defaults")
        self.assertEqual(predictor.parameter_selection_["reason"], "data_code_or_environment_changed")
        features = predictor.pipeline.steps[0][1]
        self.assertIs(features.with_cl, False)
        self.assertIs(features.select_mi, True)
        rf = predictor.pipeline.steps[-1][1]
        self.assertEqual((rf.n_estimators, rf.max_depth, rf.min_samples_split, rf.min_samples_leaf), (300, 10, 5, 3))
        self.assertEqual(rf.max_features, "sqrt")
        self.assertIs(rf.bootstrap, True)
        self.assertEqual(rf.random_state, 42)
        self.assertEqual((config.MI_K, config.MI_K_CONTINUOUS), (100, 1000))

if __name__ == "__main__":
    unittest.main()
