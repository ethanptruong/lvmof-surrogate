"""Inference regressions runnable without downloading the chemistry models.

Load the tested definitions from their source AST so the tests do not import
the unrelated RDKit/transformer/training stack. Real scikit-learn forests
exercise prediction equivalence; model-download and SHAP boundaries use
deterministic doubles.

Run: python -m unittest discover -s tests -p 'test_recommend_memory.py' -v
"""

import ast
import os
from pathlib import Path
import tempfile
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]


def load_definitions(filename, names, namespace):
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
    selected = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    if len(selected) != len(names):
        raise AssertionError(f"Missing definitions in {filename}: {names}")
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(module, str(ROOT / filename), "exec"), namespace)
    return namespace


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        namespace = load_definitions("bo_core.py", {"RegressionSurrogate"}, {
            "np": np,
            "RandomForestRegressor": RandomForestRegressor,
            "XGBRegressor": type("UnusedXGBRegressor", (), {}),
        })
        cls.surrogate_class = namespace["RegressionSurrogate"]

    def test_random_forest_matches_full_pool_including_sigma_and_row_order(self):
        rng = np.random.RandomState(17)
        X_train = rng.normal(size=(90, 7))
        y_train = 2 * X_train[:, 0] + X_train[:, 2] ** 2
        pipe = Pipeline([
            ("impute", SimpleImputer()),
            ("scale", StandardScaler()),
            ("rf", RandomForestRegressor(n_estimators=19, random_state=12)),
        ]).fit(X_train, y_train)
        X = rng.normal(size=(777, 7))
        X[::11, 3] = np.nan
        surrogate = self.surrogate_class(pipe)
        surrogate.sigma_scale_ = 1.73
        original_transform = surrogate._transform_features
        Xt = original_transform(X)
        full_predictions = np.array([tree.predict(Xt) for tree in pipe[-1].estimators_])
        expected_mu = full_predictions.mean(axis=0)
        expected_sigma = full_predictions.std(axis=0) * 1.73
        seen_rows = []

        def recording_transform(batch):
            seen_rows.append(len(batch))
            return original_transform(batch)

        surrogate._transform_features = recording_transform
        mu, sigma = surrogate.predict(X)

        np.testing.assert_array_equal(mu, expected_mu)
        np.testing.assert_array_equal(sigma, expected_sigma)
        self.assertEqual(seen_rows, [256, 256, 256, 9])
        self.assertEqual(surrogate.sigma_scale_, 1.73)

    def test_dataframe_and_bootstrap_predictions_preserve_calibration(self):
        X = pd.DataFrame(np.arange(601 * 4).reshape(601, 4) / 31.0)
        seen_rows = []
        surrogate = self.surrogate_class(None, model_type="xgb")
        surrogate._get_regressor = lambda: object()

        def transform(batch):
            self.assertIsInstance(batch, pd.DataFrame)
            seen_rows.append(len(batch))
            return batch.to_numpy() * 2.0

        surrogate._transform_features = transform
        surrogate.bootstrap_ensemble = types.SimpleNamespace(
            predict=lambda batch: (batch.mean(axis=1), batch.std(axis=1))
        )
        surrogate.sigma_scale_ = 2.25
        mu, sigma = surrogate.predict(X)
        expected = X.to_numpy() * 2.0
        np.testing.assert_array_equal(mu, expected.mean(axis=1))
        np.testing.assert_array_equal(sigma, expected.std(axis=1) * 2.25)
        self.assertEqual(seen_rows, [256, 256, 89])

    def test_empty_pool_does_not_transform(self):
        surrogate = self.surrogate_class(None)
        surrogate._get_regressor = lambda: object()
        surrogate._transform_features = Mock(side_effect=AssertionError("unexpected transform"))
        mu, sigma = surrogate.predict(np.empty((0, 4)))
        self.assertEqual(mu.shape, (0,))
        self.assertEqual(sigma.shape, (0,))

    def test_bootstrap_float32_dtype_is_preserved_for_acquisition_arithmetic(self):
        X = (np.arange(601 * 4).reshape(601, 4) / 31.0).astype(np.float32)
        surrogate = self.surrogate_class(None, model_type="xgb")
        surrogate._get_regressor = lambda: object()
        surrogate._transform_features = lambda batch: batch
        surrogate.bootstrap_ensemble = types.SimpleNamespace(
            predict=lambda batch: (batch.mean(axis=1), batch.std(axis=1)),
        )
        surrogate.sigma_scale_ = 1.73
        expected_mu, expected_sigma = surrogate.bootstrap_ensemble.predict(X)
        expected_sigma = expected_sigma * 1.73
        mu, sigma = surrogate.predict(X)
        self.assertEqual(mu.dtype, expected_mu.dtype)
        self.assertEqual(sigma.dtype, expected_sigma.dtype)
        np.testing.assert_array_equal(mu, expected_mu)
        np.testing.assert_array_equal(sigma, expected_sigma)


class ChemBertaLoadingTests(unittest.TestCase):
    def namespace(self, tokenizer_factory=None, model_factory=None):
        tokenizer = object()
        model = types.SimpleNamespace(eval=Mock())
        tok_factory = tokenizer_factory or Mock(return_value=tokenizer)
        mod_factory = model_factory or Mock(return_value=model)
        namespace = load_definitions("featurization.py", {"_get_chemberta", "chemberta_batch"}, {
            "np": np,
            "_cb_tok": None,
            "_cb_mod": None,
            "_cb_load_lock": threading.Lock(),
            "CHEMBERTA_MODEL": "same/model",
            "BERT_DIM": 384,
            "AutoTokenizer": types.SimpleNamespace(from_pretrained=tok_factory),
            "AutoModel": types.SimpleNamespace(from_pretrained=mod_factory),
        })
        return namespace, tok_factory, mod_factory, model

    def test_encoder_is_lazy_and_loaded_once_under_concurrent_calls(self):
        namespace, tokenizer_factory, model_factory, model = self.namespace()
        tokenizer_factory.assert_not_called()
        model_factory.assert_not_called()
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: namespace["_get_chemberta"](), range(12)))
        tokenizer_factory.assert_called_once_with("same/model")
        model_factory.assert_called_once_with("same/model")
        model.eval.assert_called_once_with()
        self.assertTrue(all(pair[0] is results[0][0] and pair[1] is model for pair in results))

    def test_empty_embedding_request_does_not_load_encoder(self):
        namespace, tokenizer_factory, model_factory, _ = self.namespace()
        result = namespace["chemberta_batch"]([])
        self.assertEqual(result.shape, (0, 384))
        tokenizer_factory.assert_not_called()
        model_factory.assert_not_called()

    def test_failed_download_does_not_publish_partial_state_and_is_retryable(self):
        model = types.SimpleNamespace(eval=Mock())
        model_factory = Mock(side_effect=[OSError("download failed"), model])
        namespace, _, _, _ = self.namespace(model_factory=model_factory)
        with self.assertRaisesRegex(OSError, "download failed"):
            namespace["_get_chemberta"]()
        self.assertIsNone(namespace["_cb_tok"])
        self.assertIsNone(namespace["_cb_mod"])
        self.assertIs(namespace["_get_chemberta"]()[1], model)
        self.assertEqual(model_factory.call_count, 2)


class ShapTests(unittest.TestCase):
    def test_explanations_transform_only_selected_rows_in_selected_order(self):
        rng = np.random.RandomState(44)
        X = rng.normal(size=(1200, 4))
        pipe = Pipeline([
            ("scale", StandardScaler()),
            ("rf", RandomForestRegressor(n_estimators=3, random_state=2)),
        ]).fit(X[:80], X[:80, 0])
        chosen = [1199, 7, 500]
        names = ["a", "b", "c", "d"]
        transform = Mock(side_effect=lambda rows: pipe[0].transform(rows))
        surrogate = types.SimpleNamespace(pipeline=pipe, _transform_features=transform)
        shap_values = Mock(side_effect=lambda rows: rows * 0.5)
        shap_module = types.SimpleNamespace(TreeExplainer=lambda _: types.SimpleNamespace(shap_values=shap_values))
        xgb_module = types.SimpleNamespace(XGBRegressor=type("UnusedXGBRegressor", (), {}))
        namespace = load_definitions("main.py", {"_shap_for_batch"}, {
            "np": np,
            "_trace_feature_names_through_pipeline": lambda *args: names,
            "_patch_xgb_base_score_for_shap": lambda _: None,
        })

        with patch.dict("sys.modules", {"shap": shap_module, "xgboost": xgb_module}):
            result = namespace["_shap_for_batch"](
                surrogate, X, chosen, names,
                pd.DataFrame({"temperature_k": np.arange(len(X))}), top_n=4,
            )

        transform.assert_called_once()
        np.testing.assert_array_equal(transform.call_args.args[0], X[chosen])
        expected = pipe[0].transform(X)[chosen] * 0.5
        for row, candidate, contributions in zip(result, chosen, expected):
            self.assertEqual(row["row_descriptor"]["temperature_k"], candidate)
            actual = {entry["name"]: entry["shap_value"] for entry in row["contributions"]}
            np.testing.assert_allclose([actual[name] for name in names], contributions)


class RecommendationOutputTests(unittest.TestCase):
    def test_constant_liar_receives_best_score_once(self):
        tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "_run_recommend")
        call = next(node for node in ast.walk(function)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "BatchSelector"
                    and node.func.attr == "constant_liar")

        def constant_liar(surrogate, X_train, y_train, X_candidates,
                          acquisition_fn, acquisition_name, batch_size,
                          f_best, **kwargs):
            return f_best, acquisition_name, batch_size, kwargs

        namespace = {
            "BatchSelector": types.SimpleNamespace(constant_liar=constant_liar),
            "surrogate": object(), "X_train_acq": np.zeros((2, 3)),
            "y_train_acq": np.array([2.0, 7.0]), "X_candidates": np.zeros((9, 3)),
            "args": types.SimpleNamespace(bo_acquisition="ei", bo_batch_size=3),
            "f_best_scoped": 7.0, "acq_kwargs": {"f_best": 7.0, "random_state": 42},
        }
        actual = eval(compile(ast.Expression(call), str(ROOT / "main.py"), "eval"), namespace)
        self.assertEqual(actual, (7.0, "ei", 3, {"random_state": 42}))

    def test_global_search_has_no_solvent_restriction_without_chemistry(self):
        """Exercise the no-SMILES branch without loading lab data/models."""
        tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "_run_recommend")
        start = next(
            i for i, node in enumerate(function.body)
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "has_chemistry_input"
                    for target in node.targets)
        )
        chemistry_branch = next(
            i for i, node in enumerate(function.body[start:], start)
            if isinstance(node, ast.If) and isinstance(node.test, ast.Name)
            and node.test.id == "has_chemistry_input"
        )
        solvent_filter = next(
            node for node in function.body
            if isinstance(node, ast.If) and isinstance(node.test, ast.BoolOp)
            and isinstance(node.test.values[0], ast.Name)
            and node.test.values[0].id == "allowed_solvent_set"
        )
        module = ast.Module(
            body=function.body[start:chemistry_branch + 1] + [solvent_filter],
            type_ignores=[],
        )
        namespace = {
            "args": types.SimpleNamespace(bo_linker=None, bo_precursor=None,
                                          bo_modulator=None, bo_solvent_filter="permissive"),
            "X_cv": np.zeros((2, 3)), "y_raw": np.array([1., 2.]), "f_best": 2.,
        }
        exec(compile(module, str(ROOT / "main.py"), "exec"), namespace)
        self.assertFalse(namespace["has_chemistry_input"])
        self.assertIsNone(namespace["allowed_solvent_set"])

    def test_run_returns_own_absolute_output_only_after_checkpoint_success(self):
        """Exercise the actual persistence tail without chemistry imports."""
        tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "_run_recommend")
        checkpoint_index = next(
            i for i, node in enumerate(function.body)
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and isinstance(node.value.func.value, ast.Name)
            and node.value.func.value.id == "checkpointer" and node.value.func.attr == "save"
        )
        tail = ast.FunctionDef(
            name="persistence_tail", args=ast.arguments(posonlyargs=[], args=[],
                kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=function.body[checkpoint_index:], decorator_list=[],
        )
        module = ast.fix_missing_locations(ast.Module(body=[tail], type_ignores=[]))
        checkpoint = Mock()
        meta = {"calibration": {"sigma_scale": 1.2}}
        namespace = {
            "os": os, "checkpointer": checkpoint, "state": {"iteration": 9},
            "args": types.SimpleNamespace(bo_linker="C", bo_precursor="[Au]",
                bo_modulator=None, bo_surrogate="rf_cl_mi", bo_batch_size=3),
            "out_path": "docs/bo_recommendations_iter8.csv", "meta": meta,
        }
        exec(compile(module, str(ROOT / "main.py"), "exec"), namespace)
        result = namespace["persistence_tail"]()
        checkpoint.save.assert_called_once_with("recommend_state", {"iteration": 9})
        self.assertEqual(result["csv_path"], os.path.abspath(namespace["out_path"]))
        self.assertIs(result["meta"], meta)

        checkpoint.save.side_effect = OSError("persistent volume full")
        with self.assertRaisesRegex(OSError, "persistent volume full"):
            namespace["persistence_tail"]()


class CheckpointTests(unittest.TestCase):
    def test_failed_write_keeps_previous_checkpoint_readable_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace = load_definitions("bo_core.py", {"BOCheckpointer"}, {
                "os": os, "tempfile": tempfile, "joblib": joblib,
                "BO_CHECKPOINT_DIR": directory,
            })
            checkpointer = namespace["BOCheckpointer"]()
            old_state = {"iteration": 7, "recommendations": [{"rank": 1}]}
            checkpointer.save("recommend_state", old_state)

            def fail_mid_write(state, fh):
                fh.write(b"incomplete pickle")
                fh.flush()
                self.assertEqual(checkpointer.load("recommend_state"), old_state)
                raise OSError("disk full")

            with patch.object(joblib, "dump", side_effect=fail_mid_write):
                with self.assertRaisesRegex(OSError, "disk full"):
                    checkpointer.save("recommend_state", {"iteration": 8})

            self.assertEqual(checkpointer.load("recommend_state"), old_state)
            self.assertEqual(sorted(path.name for path in Path(directory).iterdir()),
                             ["recommend_state.pkl"])

    def test_reader_switches_from_complete_old_state_to_complete_new_state(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace = load_definitions("bo_core.py", {"BOCheckpointer"}, {
                "os": os, "tempfile": tempfile, "joblib": joblib,
                "BO_CHECKPOINT_DIR": directory,
            })
            checkpointer = namespace["BOCheckpointer"]()
            old_state = {"iteration": 4, "features": np.arange(12).reshape(3, 4)}
            new_state = {"iteration": 5, "features": np.arange(20).reshape(5, 4)}
            checkpointer.save("recommend_state", old_state)
            replace = os.replace
            fsync = os.fsync

            def inspect_then_replace(source, destination):
                during_write = checkpointer.load("recommend_state")
                self.assertEqual(during_write["iteration"], 4)
                np.testing.assert_array_equal(during_write["features"], old_state["features"])
                # The replacement itself is already a complete, readable joblib file.
                staged = joblib.load(source)
                np.testing.assert_array_equal(staged["features"], new_state["features"])
                return replace(source, destination)

            with patch.object(os, "replace", side_effect=inspect_then_replace), \
                    patch.object(os, "fsync", wraps=fsync) as sync:
                checkpointer.save("recommend_state", new_state)
            sync.assert_called_once()
            final = checkpointer.load("recommend_state")
            self.assertEqual(final["iteration"], 5)
            np.testing.assert_array_equal(final["features"], new_state["features"])
            self.assertEqual(sorted(path.name for path in Path(directory).iterdir()),
                             ["recommend_state.pkl"])


if __name__ == "__main__":
    unittest.main()
