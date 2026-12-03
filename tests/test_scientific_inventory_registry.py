"""Frozen inventory columns retain structural zeros in subsets and candidates."""
import contextlib
import copy
import io
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from rdkit import rdBase

import feature_assembly as assembly
import featurization
from bo_featurize import featurize_target_chemistry
from data_processing import build_inventory, fix_missingness, merge_data
from scientific_contracts import precursor_graph


CARBONYL_PARENT = "[Rh](Cl)(C#O)C#O"
OTHER_PARENT = "Cl[Au]"


class MemoryCache:
    def __init__(self):
        self.values = {}

    def get(self, namespace, key):
        return self.values.get((namespace, key))

    def set(self, namespace, key, value):
        self.values[(namespace, key)] = value


class InventoryRegistryTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.logs = rdBase.BlockLogs()
        self.addCleanup(lambda: setattr(self, "logs", None))
        self.fragment = next(token for token in precursor_graph(CARBONYL_PARENT)["ligands"]
                             if not assembly.morgan_fp_numpy(token)[1])
        self.column = "Total_" + self.fragment
        self.frame = pd.DataFrame({"smiles_precursor": [CARBONYL_PARENT, OTHER_PARENT],
                                   "Total_Cl": [1., 1.], self.column: [2., 0.]})

    def test_validated_parent_registry_preserves_the_full_matrix_subset_row(self):
        metadata = {}
        full = assembly.build_inventory_aggregate(self.frame, ["Total_Cl", self.column], metadata=metadata)
        self.assertEqual(metadata["validated_unsupported_fragments"], [self.fragment])
        self.assertTrue(np.isnan(full[0, :-1]).all())
        self.assertEqual(full[0, -1], 3.)
        subset = self.frame.iloc[[1]].copy(deep=True)
        with self.assertRaisesRegex(ValueError, "not derived"):
            assembly.build_inventory_aggregate(subset, ["Total_Cl", self.column])
        registry = metadata["validated_unsupported_fragments"]
        rebuilt_metadata = {}
        rebuilt = assembly.build_inventory_aggregate(
            subset, ["Total_Cl", self.column], metadata=rebuilt_metadata,
            validated_absent_fragments=registry)
        np.testing.assert_array_equal(rebuilt[0], full[1])
        self.assertEqual(rebuilt_metadata["rows_with_unavailable_fragment_descriptors"], 0)
        self.assertEqual(rebuilt_metadata["validated_unsupported_fragments"], registry)
        np.testing.assert_array_equal(subset[self.column], [0.])

    def test_registry_never_licenses_positive_or_unknown_unrelated_fragments(self):
        for count in (1., np.nan):
            with self.subTest(count=count):
                unrelated = pd.DataFrame({"smiles_precursor": [OTHER_PARENT], self.column: [count]})
                with self.assertRaisesRegex(ValueError, "not derived"):
                    assembly.build_inventory_aggregate(
                        unrelated, [self.column], validated_absent_fragments=[self.fragment])
                related = unrelated.copy().assign(smiles_precursor=CARBONYL_PARENT)
                result = assembly.build_inventory_aggregate(
                    related, [self.column], validated_absent_fragments=[self.fragment])
                self.assertTrue(np.isnan(result[0, :-1]).all())
                if np.isnan(count):
                    self.assertTrue(np.isnan(result[0, -1]))
                else:
                    self.assertEqual(result[0, -1], count)

    def test_unregistered_invalid_zero_counts_and_malformed_registries_fail(self):
        invalid = pd.DataFrame({"smiles_precursor": [OTHER_PARENT], "Total_not_a_graph": [0.]})
        with self.assertRaises(ValueError):
            assembly.build_inventory_aggregate(
                invalid, ["Total_not_a_graph"], validated_absent_fragments=[self.fragment])
        subset = self.frame.iloc[[1]].copy()
        for registry in (None, self.fragment, {"token": self.fragment}, [None], [[]], [""]):
            with self.subTest(registry=repr(registry)):
                with self.assertRaises(ValueError):
                    assembly.build_inventory_aggregate(subset, [self.column], validated_absent_fragments=registry)

    def test_operative_schema_passes_registry_to_subset_and_target_assembly(self):
        source = pd.DataFrame({"experiment_id": ["synthetic-rh", "synthetic-au"],
                               "smiles_precursor": [CARBONYL_PARENT, OTHER_PARENT],
                               "smiles_linker_1": ["CCO"] * 2,
                               "smiles_linker_2": [None] * 2, "smiles_modulator": [None] * 2,
                               "equivalents": [0.] * 2, "metal_over_linker_ratio": [1.] * 2,
                               "reaction_hours": [24.] * 2, "temperature_k": [300.] * 2,
                               "mod_conc": [0.] * 2})

        def metal(symbol):
            return {name: float(index) for index, name in enumerate(assembly._METAL_DESC_NAMES)}

        self.stack.enter_context(patch("smiles_cache.get_smiles_cache", return_value=MemoryCache()))
        self.stack.enter_context(patch.object(assembly, "chemberta_batch", side_effect=lambda values:
            np.zeros((len(values), assembly.BERT_DIM))))
        self.stack.enter_context(patch.object(assembly, "build_soap_block", side_effect=lambda frame, column:
            (np.zeros((len(frame), 3)), np.zeros((len(frame), 3)), ["unused"] * 6)))
        self.stack.enter_context(patch.object(assembly, "get_tepid_value", return_value=(np.nan, 1.)))
        self.stack.enter_context(patch.object(assembly, "get_phosphine_sterics", return_value=(np.nan, np.nan)))
        self.stack.enter_context(patch.object(featurization, "get_phosphine_sterics", return_value=(np.nan, np.nan)))
        self.stack.enter_context(patch.object(featurization, "get_metal_descriptors", side_effect=metal))
        self.stack.enter_context(patch.object(assembly, "get_metal_descriptors", side_effect=metal))
        inventory = build_inventory(source)
        merged = fix_missingness(merge_data(source, inventory))
        full, schema = assembly.assemble_features(merged, inventory, return_metadata=True)
        self.assertEqual(schema["inventory_aggregate_metadata"]["validated_unsupported_fragments"], [self.fragment])
        subset, subset_schema = assembly.assemble_features(
            full[1].iloc[[1]], inventory.iloc[[1]], schema=schema, return_metadata=True)
        np.testing.assert_array_equal(subset[0], full[0][[1]])
        self.assertEqual(subset_schema["feature_names"], schema["feature_names"])
        # A fresh observed row need not carry every frozen inventory column.
        # Its returned schema must retain the registry for the next assembly.
        omitted, omitted_schema = assembly.assemble_features(
            full[1].iloc[[1]].drop(columns=self.column), inventory.iloc[[1]],
            schema=schema, return_metadata=True)
        np.testing.assert_array_equal(omitted[0], full[0][[1]])
        self.assertEqual(omitted_schema["inventory_aggregate_metadata"]["validated_unsupported_fragments"],
                         [self.fragment])
        chained, _ = assembly.assemble_features(
            omitted[1], inventory.iloc[[1]], schema=omitted_schema, return_metadata=True)
        np.testing.assert_array_equal(chained[0], full[0][[1]])
        without_registry = copy.deepcopy(schema)
        without_registry["inventory_aggregate_metadata"].pop("validated_unsupported_fragments")
        with self.assertRaisesRegex(ValueError, "not derived"):
            assembly.assemble_features(full[1].iloc[[1]], inventory.iloc[[1]], schema=without_registry)
        unbound_registry = copy.deepcopy(schema)
        unbound_registry["inventory_aggregate_metadata"]["validated_unsupported_fragments"].append("not_a_graph")
        with self.assertRaisesRegex(ValueError, "outside the frozen inventory"):
            assembly.assemble_features(full[1].iloc[[1]], inventory.iloc[[1]], schema=unbound_registry)
        target, _ = featurize_target_chemistry(
            OTHER_PARENT, "CCO", None, full[1], inventory, schema=schema,
            process_values={"equivalents": 0., "metal_over_linker_ratio": 1.,
                            "reaction_hours": 24., "temperature_k": 300.,
                            "reaction_hours_missing": 0., "temperature_k_missing": 0.})
        differences = ~np.isclose(target, full[0][1], rtol=0., atol=0., equal_nan=True)
        np.testing.assert_array_equal(target, full[0][1], err_msg=str(
            np.asarray(schema["feature_names"], dtype=object)[differences].tolist()))


if __name__ == "__main__":
    unittest.main()
