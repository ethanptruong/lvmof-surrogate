"""Synthetic allocation and exact-value checks for the recommendation entrypoint."""
import ast
import gc
from pathlib import Path
import tempfile
import types
import unittest
import weakref
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from test_recommend_memory import ROOT, load_definitions


def definitions():
    return load_definitions("main.py", {
        "_prepare_scored_raw_features",
        "_neighborhood_similarity_max",
    }, {"np": np})


class ScoredRawWorksetTests(unittest.TestCase):
    def test_all_scored_c_order_input_reuses_read_only_mapped_storage(self):
        prepare = definitions()["_prepare_scored_raw_features"]
        frame = pd.DataFrame({"pxrd_score": [0., 3., 5., 9.]})
        values = np.arange(4 * 17, dtype=float).reshape(4, 17)
        values[2, 4] = np.nan
        allocate = Mock(side_effect=AssertionError("Unnecessary raw-matrix allocation"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic-features.dat"
            stored = np.memmap(path, mode="w+", shape=values.shape, dtype=float)
            stored[:] = values
            stored.flush()
            del stored
            source = np.memmap(path, mode="r", shape=values.shape, dtype=float)
            before = path.read_bytes()
            with patch.dict("sys.modules", {"bo_core": types.SimpleNamespace(_bounded_empty=allocate)}):
                actual, scores, mask = prepare(frame, source)
            self.assertTrue(np.shares_memory(actual, source))
            self.assertFalse(actual.flags.writeable)
            self.assertTrue(actual.flags.c_contiguous)
            self.assertEqual(actual.dtype, np.dtype(float))
            np.testing.assert_array_equal(actual, values)
            np.testing.assert_array_equal(scores, [0, 3, 5, 9])
            np.testing.assert_array_equal(mask, np.ones(4, dtype=bool))
            self.assertEqual(path.read_bytes(), before)
            allocate.assert_not_called()

    def test_fortran_missing_score_and_strided_inputs_keep_exact_c_order_contract(self):
        prepare = definitions()["_prepare_scored_raw_features"]
        values = np.arange(4 * 17, dtype=float).reshape(4, 17)
        values[2, 4] = np.nan
        for source, labels in (
            (np.asfortranarray(values), [0., 3., 5., 9.]),
            (values, [0., np.nan, 5., 9.]),
            (values[:, ::2], [0., 3., 5., 9.]),
            (values.astype(np.float32), [0., 3., 5., 9.]),
        ):
            with self.subTest(order=source.strides, labels=labels, dtype=source.dtype):
                before = source.copy()
                allocate = Mock(side_effect=lambda shape, dtype: np.empty(shape, dtype=dtype))
                with patch.dict("sys.modules", {"bo_core": types.SimpleNamespace(_bounded_empty=allocate)}):
                    actual, scores, mask = prepare(pd.DataFrame({"pxrd_score": labels}), source, block_bytes=64)
                expected_mask = np.isfinite(labels)
                np.testing.assert_array_equal(actual, np.asarray(source, dtype=float)[expected_mask])
                np.testing.assert_array_equal(scores, np.asarray(labels)[expected_mask].astype(int))
                np.testing.assert_array_equal(mask, expected_mask)
                np.testing.assert_array_equal(source, before)
                self.assertTrue(actual.flags.c_contiguous)
                self.assertEqual(actual.dtype, np.dtype(float))
                if not source.flags.c_contiguous or not expected_mask.all():
                    allocate.assert_called_once()

    def test_bad_scores_and_row_alignment_still_fail_before_allocation(self):
        prepare = definitions()["_prepare_scored_raw_features"]
        allocate = Mock(side_effect=AssertionError("Allocated before validating scores"))
        cases = [([np.nan, np.nan], (2, 3)), ([0., 10.], (2, 3)),
                 ([0., 3.5], (2, 3)), ([0., 9.], (3, 3))]
        with patch.dict("sys.modules", {"bo_core": types.SimpleNamespace(_bounded_empty=allocate)}):
            for labels, shape in cases:
                with self.subTest(labels=labels, shape=shape), self.assertRaises(ValueError):
                    prepare(pd.DataFrame({"pxrd_score": labels}), np.zeros(shape))
        allocate.assert_not_called()

    def test_obsolete_assembly_array_is_released_before_cache_validation_and_write(self):
        from test_scientific_feature_cache import RawFeatureCacheTests
        from scientific_provenance import validated_feature_bundle

        harness = RawFeatureCacheTests()
        fixture = harness.fixture()
        frame = fixture["df_merged"]
        assembly_refs = []
        validations = []

        def assemble(*args, **kwargs):
            raw = np.asfortranarray([[1., 310.], [1., 320.], [0., np.nan]])
            assembly_refs.append(weakref.ref(raw))
            return raw, frame, fixture["feature_schema"]

        def validate(bundle, *, provenance):
            gc.collect()
            self.assertTrue(assembly_refs)
            self.assertIsNone(assembly_refs[-1]())
            validations.append(bundle["X_cv"].shape)
            return validated_feature_bundle(bundle, provenance=provenance)

        with tempfile.TemporaryDirectory() as directory:
            namespace = harness.namespace(directory)
            namespace.update(load_data=Mock(return_value=frame), add_solvent_cosmo_features=lambda data:data,
                build_inventory=lambda data:fixture["df_inventory"], merge_data=lambda data, inventory:data,
                fix_missingness=lambda data:data)
            with patch("feature_assembly.assemble_raw_features_bounded", side_effect=assemble), \
                 patch("smiles_cache.get_smiles_cache", return_value=types.SimpleNamespace(flush=Mock())), \
                 patch("scientific_provenance.validated_feature_bundle", side_effect=validate):
                actual = harness.call(namespace, fixture["provenance"])
            self.assertEqual(validations, [(2, 2), (2, 2)])
            np.testing.assert_array_equal(actual[0], fixture["X_cv"])
            np.testing.assert_array_equal(actual[1], fixture["y_raw"])
            np.testing.assert_array_equal(actual[4], fixture["mask"])
            harness.assert_companions(directory, fixture)


class TemplateCacheWorksetTests(unittest.TestCase):
    def test_serving_constructor_enforces_bytes_and_keeps_256_cache_entries(self):
        import bo_featurize

        tree = ast.parse((ROOT / "main.py").read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == "_run_recommend")
        constructor = next(node.value for node in function.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "recipe_featurizer" for target in node.targets))
        schema = {"feature_names": [f"feature_{i}" for i in range(7)],
                  "inventory_basis": "per_precursor_molecule", "ratio_basis": "precursor_molecule_per_linker"}
        scope = {"TargetRecipeFeaturizer": bo_featurize.TargetRecipeFeaturizer,
            "target": {"smiles_precursor": "[Au]Cl", "smiles_linker_1": "CC", "smiles_modulator": "P"},
            "training": pd.DataFrame(), "inventory": pd.DataFrame(), "schema": schema,
            "process_values": {}, "mixer": None}
        builder = eval(compile(ast.Expression(constructor), str(ROOT / "main.py"), "eval"), scope)
        self.assertEqual(builder.cache_rows, 256)
        self.assertEqual(builder.cache_bytes, 64 * 1024 * 1024)
        for index in range(257):
            builder._remember_template((float(index), 2.), np.zeros(7))
        self.assertEqual(len(builder._templates), 256)
        self.assertNotIn((0., 2.), builder._templates)
        self.assertLessEqual(builder.template_cache_bytes_, builder.cache_bytes)

    def test_cache_eviction_changes_build_count_only_not_raw_values_or_row_order(self):
        import bo_featurize
        from recipe_contract import canonicalize_recipes

        names = ["mod_equivalents", "synthetic_dose_descriptor", "proc_raw:temperature_k"]
        schema = {"feature_names": names, "inventory_basis": "per_precursor_molecule",
                  "ratio_basis": "precursor_molecule_per_linker"}
        recipes = canonicalize_recipes(pd.DataFrame({
            "temperature_k": [320., 330., 340., 350., 360., 370.],
            "reaction_hours": 72., "equivalents": [1., 2., 3., 1., 3., 2.],
            "linker_conc": 10., "metal_over_linker_ratio": 2.,
            "total_solvent_volume_ml": 2., "solvent_1": "DMF", "solvent_2": "", "phi_1": 1.,
        }), modulator_present=True, deduplicate=False)
        source = recipes.copy(deep=True)
        calls = []

        def assemble(*args, process_values, **kwargs):
            dose = process_values["equivalents"]
            calls.append(dose)
            return np.array([dose, dose * process_values["metal_over_linker_ratio"],
                             process_values["temperature_k"]]), ["synthetic descriptor receipt"]

        with patch.object(bo_featurize, "_assemble_target", side_effect=assemble):
            reference = bo_featurize.TargetRecipeFeaturizer("[Au]Cl", "CC", "P", pd.DataFrame(),
                pd.DataFrame(), schema=schema)
            bounded = bo_featurize.TargetRecipeFeaturizer("[Au]Cl", "CC", "P", pd.DataFrame(),
                pd.DataFrame(), schema=schema, cache_rows=256, cache_bytes=len(names) * 8)
            expected = reference(recipes)
            reference_calls = len(calls)
            actual = bounded(recipes)
            bounded_calls = len(calls) - reference_calls
            reversed_actual = bounded(recipes.iloc[::-1])
        self.assertEqual(reference_calls, 3)
        self.assertGreater(bounded_calls, reference_calls)
        self.assertLessEqual(bounded.template_cache_bytes_, len(names) * 8)
        self.assertEqual(bounded.cache_rows, 256)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(reversed_actual, expected[::-1])
        self.assertEqual(bounded.warnings_, reference.warnings_)
        pd.testing.assert_frame_equal(recipes, source)


class SimilarityReuseTests(unittest.TestCase):
    def test_finite_raw_maximum_is_reused_without_a_second_similarity_pass(self):
        maximum = definitions()["_neighborhood_similarity_max"]
        fallback = Mock(side_effect=AssertionError("Duplicate full-population similarity pass"))
        selector = types.SimpleNamespace(metadata_={"max_feature_similarity": -.25})
        with patch.dict("sys.modules", {"bo_featurize": types.SimpleNamespace(chemistry_similarity_to_training=fallback)}):
            self.assertEqual(maximum(selector, object(), object(), object()), -.25)
        fallback.assert_not_called()

    def test_legacy_missing_or_nonfinite_metadata_uses_the_original_full_population(self):
        maximum = definitions()["_neighborhood_similarity_max"]
        target, training, mask = object(), object(), object()
        for metadata in ({}, {"max_feature_similarity": None}, {"max_feature_similarity": np.nan},
                         {"max_feature_similarity": np.inf}, {"max_feature_similarity": "unavailable"}):
            with self.subTest(metadata=metadata):
                fallback = Mock(return_value=.41)
                selector = types.SimpleNamespace(metadata_=metadata)
                with patch.dict("sys.modules", {"bo_featurize": types.SimpleNamespace(chemistry_similarity_to_training=fallback)}):
                    self.assertEqual(maximum(selector, target, training, mask), .41)
                fallback.assert_called_once_with(target, training, chemistry_mask=mask)


if __name__ == "__main__":
    unittest.main()
