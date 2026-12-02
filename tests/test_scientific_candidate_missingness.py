"""Candidate condition flags agree with the measured-data representation."""
import sys
import types
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import bo_featurize
from data_processing import fix_missingness
from recipe_contract import canonicalize_recipes


class CandidateMissingnessTests(unittest.TestCase):
    def setUp(self):
        self.training = pd.DataFrame([{
            "experiment_id": "recorded", "smiles_precursor": "[Au]Cl",
            "smiles_linker_1": "CC", "smiles_modulator": "P",
            "temperature_k": 330., "reaction_hours": 72.,
            "temperature_k_missing": 1., "reaction_hours_missing": 1.,
        }])

    def target(self, temperature, duration, **extra):
        values = {"equivalents": 2., "metal_over_linker_ratio": 2.,
                  "temperature_k": temperature, "reaction_hours": duration,
                  **extra}
        result, _, _ = bo_featurize._build_target_df_merged(
            "[Au]Cl", "CC", "P", self.training, pd.DataFrame(), process_values=values)
        return result

    def test_finite_target_values_override_stale_flags_and_match_observed_route(self):
        source = self.training.copy(deep=True)
        target = self.target(350., 96., temperature_k_missing=1., reaction_hours_missing=np.nan)
        observed = fix_missingness(pd.DataFrame([{
            "temperature_k": 350., "reaction_hours": 96.,
            "temperature_k_missing": 1., "reaction_hours_missing": np.nan,
        }]))
        columns = ["temperature_k", "reaction_hours", "temperature_k_missing", "reaction_hours_missing"]
        np.testing.assert_array_equal(target[columns].to_numpy(float), observed[columns].to_numpy(float))
        np.testing.assert_array_equal(target[columns].to_numpy(float), [[350., 96., 0., 0.]])
        pd.testing.assert_frame_equal(source, self.training)

    def test_missing_target_conditions_remain_unknown_and_override_false_flags(self):
        target = self.target(None, np.nan, temperature_k_missing=0., reaction_hours_missing=0.)
        self.assertTrue(np.isnan(target.temperature_k.iloc[0]))
        self.assertTrue(np.isnan(target.reaction_hours.iloc[0]))
        self.assertEqual(target.temperature_k_missing.iloc[0], 1.)
        self.assertEqual(target.reaction_hours_missing.iloc[0], 1.)
        other = self.target(298., None, temperature_k_missing=1., reaction_hours_missing=0.)
        self.assertEqual(other.temperature_k_missing.iloc[0], 0.)
        self.assertEqual(other.reaction_hours_missing.iloc[0], 1.)

    def test_cached_recipe_templates_refresh_conditions_and_flags_at_every_dose(self):
        process = ["temperature_k", "reaction_hours", "temperature_k_missing",
                   "reaction_hours_missing", "equivalents", "umol_modulator"]
        names = ["mod_equivalents"] + ["proc_raw:" + name for name in process]
        schema = {
            "feature_names": names, "feature_groups": ["Modulator Equiv."] + ["Process Variables (raw)"] * len(process),
            "discrete_mask": np.array([False, False, False, True, True, False, False]),
            "process_columns": process, "inventory_basis": "per_precursor_molecule",
            "ratio_basis": "precursor_molecule_per_linker",
        }
        calls = []
        def assemble(frame, inventory, *, schema, return_metadata):
            row = frame.iloc[0]
            calls.append(row.copy())
            matrix = np.array([[row.equivalents] + [row[name] for name in process]], float)
            return ((matrix,) + (None,) * 13, schema)
        module = types.ModuleType("feature_assembly")
        module.assemble_features = assemble
        recipes = canonicalize_recipes(pd.DataFrame({
            "temperature_k": [320., 330., 340., 350.],
            "reaction_hours": [24., 48., 72., 96.],
            "equivalents": [1., 1., 2., 2.],
            "linker_conc": [10.] * 4, "metal_over_linker_ratio": [2.] * 4,
            "total_solvent_volume_ml": [2.] * 4,
            "solvent_1": ["DMF"] * 4, "solvent_2": [""] * 4, "phi_1": [1.] * 4,
            "temperature_k_missing": [1., np.nan, 1., 1.],
            "reaction_hours_missing": [1., 1., np.nan, 1.],
        }), modulator_present=True, deduplicate=False)
        before = recipes.copy(deep=True)
        with mock.patch.dict(sys.modules, {"feature_assembly": module}):
            builder = bo_featurize.TargetRecipeFeaturizer(
                "[Au]Cl", "CC", "P", self.training, pd.DataFrame(), schema=schema,
                process_values={"temperature_k_missing": 1., "reaction_hours_missing": 1.})
            actual = builder(recipes)
            # Reversing warm-cache requests must retain their own conditions.
            repeated = builder(recipes.iloc[::-1])
        self.assertEqual(len(calls), 2)
        expected = fix_missingness(recipes)[process].to_numpy(float)
        np.testing.assert_array_equal(actual[:, 1:], expected)
        np.testing.assert_array_equal(actual[:, 3:5], np.zeros((4, 2)))
        np.testing.assert_array_equal(actual[:, 0], [1., 1., 2., 2.])
        np.testing.assert_array_equal(repeated, actual[::-1])
        self.assertTrue(all(row.temperature_k_missing == row.reaction_hours_missing == 0. for row in calls))
        pd.testing.assert_frame_equal(before, recipes)

    def test_invalid_recipe_conditions_still_fail_canonical_validation(self):
        process = ["temperature_k", "reaction_hours", "temperature_k_missing", "reaction_hours_missing"]
        schema = {"feature_names": ["proc_raw:" + name for name in process],
                  "process_columns": process, "inventory_basis": "per_precursor_molecule",
                  "ratio_basis": "precursor_molecule_per_linker"}
        builder = bo_featurize.TargetRecipeFeaturizer(
            "[Au]Cl", "CC", None, self.training, pd.DataFrame(), schema=schema)
        values = {"temperature_k": 330., "reaction_hours": 72., "equivalents": 0.,
                  "linker_conc": 10., "metal_over_linker_ratio": 2., "total_solvent_volume_ml": 2.,
                  "solvent_1": "DMF", "solvent_2": "", "phi_1": 1.}
        for column in ("temperature_k", "reaction_hours"):
            for value in (np.nan, np.inf):
                with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                    builder(pd.DataFrame([{**values, column: value}]))


if __name__ == "__main__":
    unittest.main()
