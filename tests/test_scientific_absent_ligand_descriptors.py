"""Structural absence must not inherit another ligand's descriptor failures."""
import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from rdkit import rdBase

import feature_assembly as assembly
from data_processing import build_inventory, merge_data
from scientific_contracts import parse_molecular_graph


GOOD = "P(C)(C)C"
BAD = "P(N)(N)N"
CARBONYL_PARENT = "[Rh](Cl)(C#O)C#O"


class MemoryCache:
    def __init__(self):
        self.values = {}

    def get(self, namespace, key):
        return self.values.get((namespace, key))

    def set(self, namespace, key, value):
        self.values[(namespace, key)] = value


class AbsentLigandDescriptorTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch("smiles_cache.get_smiles_cache", return_value=MemoryCache()))
        self.stack.enter_context(patch.object(assembly, "descriptor_cache_namespace", side_effect=lambda block: block))
        self.frame = pd.DataFrame({
            "smiles_modulator": ["CO"] * 5,
            "smiles_linker_1": ["CCO"] * 5,
            "smiles_precursor": ["Cl[Au]P(C)(C)C"] * 5,
            "Total_" + GOOD: [2., 2., 2., 0., np.nan],
            "Total_" + BAD: [0., 1., np.nan, 0., 0.],
        })
        self.columns = ["Total_" + GOOD, "Total_" + BAD]

    def rac(self, bad_flags=(1., .5), bad_vector=None):
        values = {
            "CO": (np.array([7., 8.]), 0., 0.),
            GOOD: (np.array([2., 3.]), 0., 0.),
            BAD: (np.array([np.nan, 5.]) if bad_vector is None else np.asarray(bad_vector), *bad_flags),
        }
        with patch.object(assembly, "get_mordred_racs_smiles_with_stats", side_effect=values.__getitem__):
            return assembly.build_mordred_rac_features(self.frame, self.columns, 2, None)

    def test_weighted_rac_absence_does_not_poison_other_ligands(self):
        original = self.frame.copy(deep=True)
        modulator, weighted, _ = self.rac()
        np.testing.assert_equal(modulator, np.tile([7., 8., 0., 0.], (5, 1)))
        np.testing.assert_equal(weighted[0], [4., 6., 0., 0.])
        np.testing.assert_equal(weighted[1], [np.nan, 11., 1., .5 / 3.])
        self.assertTrue(np.isnan(weighted[2]).all())
        np.testing.assert_equal(weighted[3], np.zeros(4))
        self.assertTrue(np.isnan(weighted[4]).all())
        pd.testing.assert_frame_equal(self.frame, original)

    def test_per_ligand_rac_preserves_presence_and_unknown_count_channels(self):
        _, _, per_ligand = self.rac()
        rows = per_ligand.reshape(5, 2, 5)
        np.testing.assert_equal(rows[0, 0], [2., 3., 0., 0., 2.])
        np.testing.assert_equal(rows[0, 1], np.zeros(5))
        np.testing.assert_equal(rows[1, 1], [np.nan, 5., 1., .5, 1.])
        np.testing.assert_equal(rows[2, 1], [np.nan, 5., 1., .5, np.nan])
        np.testing.assert_equal(rows[3], np.zeros((2, 5)))
        np.testing.assert_equal(rows[4, 0], [2., 3., 0., 0., np.nan])
        np.testing.assert_equal(rows[4, 1], np.zeros(5))

    def test_missing_descriptor_flags_are_also_zero_only_when_absent(self):
        _, weighted, per_ligand = self.rac(bad_flags=(np.nan, np.nan))
        np.testing.assert_equal(weighted[0], [4., 6., 0., 0.])
        self.assertTrue(np.isnan(weighted[1, [0, 2, 3]]).all())
        rows = per_ligand.reshape(5, 2, 5)
        np.testing.assert_equal(rows[0, 1], np.zeros(5))
        self.assertTrue(np.isnan(rows[1, 1, [0, 2, 3]]).all())

    def test_finite_rac_values_keep_the_existing_arithmetic(self):
        _, weighted, per_ligand = self.rac(bad_flags=(0., 0.), bad_vector=[4., 5.])
        np.testing.assert_equal(weighted[0], [4., 6., 0., 0.])
        np.testing.assert_equal(weighted[1], [8., 11., 0., 0.])
        np.testing.assert_equal(per_ligand.reshape(5, 2, 5)[1],
                                [[2., 3., 0., 0., 2.], [4., 5., 0., 0., 1.]])

    def test_tep_absence_present_failure_and_unknown_amount_remain_distinct(self):
        values = {"CO": (2000., 0.), "CCO": (2100., 0.),
                  GOOD: (2050., 0.), BAD: (np.nan, 1.)}
        original = self.frame.copy(deep=True)
        with patch.object(assembly, "get_tepid_value", side_effect=values.__getitem__):
            modulator, linker, per_ligand = assembly.build_tep_features(
                self.frame, "smiles_linker_1", "smiles_modulator", self.columns)
        np.testing.assert_equal(modulator, np.tile([2000., 0.], (5, 1)))
        np.testing.assert_equal(linker, np.tile([2100., 0.], (5, 1)))
        rows = per_ligand.reshape(5, 2, 3)
        np.testing.assert_equal(rows[0, 1], [0., 0., 0.])
        np.testing.assert_equal(rows[1, 1], [np.nan, 1., 1.])
        np.testing.assert_equal(rows[2, 1], [np.nan, 1., np.nan])
        np.testing.assert_equal(rows[3], np.zeros((2, 3)))
        np.testing.assert_equal(rows[4, 0], [2050., 0., np.nan])
        pd.testing.assert_frame_equal(self.frame, original)

    def test_sterics_absence_present_failure_and_unknown_amount_remain_distinct(self):
        values = {GOOD: (110., 30.), BAD: (np.nan, np.nan)}
        original = self.frame.copy(deep=True)
        with patch.object(assembly, "map_sterics_processed"), \
             patch.object(assembly, "process_for_sterics", side_effect=lambda smiles, **kwargs: smiles), \
             patch.object(assembly, "get_phosphine_sterics", side_effect=values.__getitem__):
            returned, per_ligand = assembly.build_steric_features(self.frame, self.columns)
        rows = per_ligand.reshape(5, 2, 4)
        np.testing.assert_equal(rows[0, 0], [110., 30., 0., 2.])
        np.testing.assert_equal(rows[0, 1], np.zeros(4))
        np.testing.assert_equal(rows[1, 1], [np.nan, np.nan, 1., 1.])
        np.testing.assert_equal(rows[2, 1], [np.nan, np.nan, 1., np.nan])
        np.testing.assert_equal(rows[3], np.zeros((2, 4)))
        np.testing.assert_equal(rows[4, 0], [110., 30., 0., np.nan])
        self.assertIs(returned, self.frame)
        pd.testing.assert_frame_equal(self.frame, original)

    def test_masked_product_does_not_evaluate_absent_nonfinite_descriptor(self):
        with np.errstate(invalid="raise"):
            result = assembly._multiply_present_descriptors(
                np.array([[0.], [2.], [np.nan]]), np.array([[np.inf, 3.]]))
        np.testing.assert_equal(result, [[0., 0.], [np.inf, 6.], [np.nan, np.nan]])


class ParentDerivedAggregateTests(unittest.TestCase):
    def setUp(self):
        self.logs = rdBase.BlockLogs()
        self.addCleanup(lambda: setattr(self, "logs", None))

    def test_real_inventory_retains_carbonyl_count_without_inventing_descriptors(self):
        source = pd.DataFrame({
            "experiment_id": ["synthetic-rh", "synthetic-au"],
            "smiles_precursor": [CARBONYL_PARENT, "Cl[Au]"],
            "smiles_modulator": [None, None],
            "metal_over_linker_ratio": [1., 1.], "equivalents": [0., 0.],
        })
        original = source.copy(deep=True)
        with contextlib.redirect_stdout(io.StringIO()):
            inventory = build_inventory(source)
        merged = merge_data(source, inventory)
        np.testing.assert_array_equal(merged["Total_C#O"], [2., 0.])
        metadata = {}
        columns = sorted(column for column in merged if column.startswith("Total_"))
        result = assembly.build_inventory_aggregate(merged, columns, metadata=metadata)
        self.assertEqual(result.shape, (2, 2059))
        self.assertTrue(np.isnan(result[0, :-1]).all())
        self.assertEqual(result[0, -1], 3.)
        reference = assembly.build_inventory_aggregate(merged.iloc[[1]], ["Total_Cl"])
        np.testing.assert_equal(result[1], reference[0])
        self.assertEqual(result[1, -1], 1.)
        self.assertEqual(metadata["unavailable_fragment_columns"], 1)
        self.assertEqual(metadata["rows_with_unavailable_fragment_descriptors"], 1)
        self.assertEqual(metadata["untraceable_fragment_policy"], "reject")
        pd.testing.assert_frame_equal(source, original)
        with self.assertRaises(ValueError):
            parse_molecular_graph("C#O")

    def test_verified_parent_fragment_unknown_amount_stays_missing_absence_zero(self):
        frame = pd.DataFrame({"smiles_precursor": [CARBONYL_PARENT] * 2,
                              "Total_C#O": [np.nan, 0.]})
        result = assembly.build_inventory_aggregate(frame, ["Total_C#O"])
        self.assertTrue(np.isnan(result[0]).all())
        np.testing.assert_equal(result[1], np.zeros(2059))

    def test_unavailable_fragment_is_verified_for_each_relevant_row(self):
        for count in (1., np.nan):
            with self.subTest(count=count):
                frame = pd.DataFrame({"smiles_precursor": [CARBONYL_PARENT, "Cl[Au]"],
                                      "Total_C#O": [2., count]})
                with self.assertRaisesRegex(ValueError, "not derived"):
                    assembly.build_inventory_aggregate(frame, ["Total_C#O"])

    def test_arbitrary_invalid_inventory_tokens_still_fail(self):
        for count in (0., 1., np.nan):
            with self.subTest(count=count):
                frame = pd.DataFrame({"smiles_precursor": [CARBONYL_PARENT],
                                      "Total_not_a_molecular_graph": [count]})
                with self.assertRaises(ValueError):
                    assembly.build_inventory_aggregate(frame, ["Total_not_a_molecular_graph"])


if __name__ == "__main__":
    unittest.main()
