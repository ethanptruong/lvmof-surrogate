"""Exact molecular sterics reuse; synthetic molecules and failure fixtures only."""

from collections import OrderedDict
import contextlib
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from rdkit import rdBase

import featurization
import feature_assembly
import morfeus


SMALL_PHOSPHINE = "CP(C)C"
OTHER_PHOSPHINE = "CCP(CC)CC"


class StericsCacheTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.cache = OrderedDict()
        self.stack.enter_context(patch.object(featurization, "_PHOSPHINE_STERICS_CACHE", self.cache))
        self.stack.enter_context(patch.object(featurization, "_debug_errors", []))
        self.logs = rdBase.BlockLogs()
        self.addCleanup(lambda: setattr(self, "logs", None))

    def finite_morfeus(self, *, cone=123.25, fraction=0.3125):
        cone_mock = self.stack.enter_context(patch.object(
            morfeus, "ConeAngle", return_value=SimpleNamespace(cone_angle=cone)))
        volume_mock = self.stack.enter_context(patch.object(
            morfeus, "BuriedVolume", return_value=SimpleNamespace(fraction_buried_volume=fraction)))
        return cone_mock, volume_mock

    def assert_pair_bits(self, actual, expected):
        self.assertIsInstance(actual, tuple)
        self.assertTrue(all(type(value) is float for value in actual))
        np.testing.assert_array_equal(np.asarray(actual, dtype=np.float64).view(np.uint64),
                                      np.asarray(expected, dtype=np.float64).view(np.uint64))

    def test_real_small_phosphines_cached_and_fresh_geometry_match_exactly(self):
        # No chemistry or Morfeus replacement in this parity check. The frozen
        # seed/reference geometry is evaluated twice independently per molecule.
        for smiles in (SMALL_PHOSPHINE, OTHER_PHOSPHINE):
            with self.subTest(smiles=smiles):
                self.cache.clear()
                fresh = featurization.get_phosphine_sterics(smiles)
                self.assertTrue(np.isfinite(fresh).all())
                self.assertIn(smiles, self.cache)
                with patch.object(featurization.AllChem, "EmbedMolecule",
                                  side_effect=AssertionError("A cache hit must not regenerate geometry")):
                    cached = featurization.get_phosphine_sterics(smiles)
                self.assert_pair_bits(cached, fresh)
                self.cache.clear()
                repeated_fresh = featurization.get_phosphine_sterics(smiles)
                self.assert_pair_bits(repeated_fresh, fresh)

    def test_reference_geometry_arguments_are_unchanged_on_cache_miss(self):
        cone, buried = self.finite_morfeus()
        original_embed = featurization.AllChem.EmbedMolecule
        captured = []

        def embed(molecule, parameters):
            captured.append((parameters.useRandomCoords, parameters.randomSeed, parameters.maxIterations))
            return original_embed(molecule, parameters)

        with patch.object(featurization.AllChem, "EmbedMolecule", side_effect=embed), \
             patch.object(featurization.AllChem, "UFFOptimizeMolecule", return_value=0) as optimize:
            result = featurization.get_phosphine_sterics(SMALL_PHOSPHINE)
        self.assert_pair_bits(result, (123.25, 31.25))
        self.assertEqual(captured, [(True, 42, 2000)])
        self.assertEqual(optimize.call_args.kwargs, {"maxIters": 200})
        self.assertEqual(cone.call_args.kwargs, {"method": "internal"})
        self.assertEqual(buried.call_args.kwargs, {"radius": 3.5})
        elements, coordinates, center = cone.call_args.args
        self.assertEqual(elements[-1], "Pd")
        self.assertEqual(center, len(elements))
        phosphorus = elements.index("P")
        self.assertAlmostEqual(np.linalg.norm(coordinates[-1] - coordinates[phosphorus]), 2.28, places=14)
        np.testing.assert_array_equal(buried.call_args.args[1], coordinates)

    def test_role_mapping_reuses_exact_processed_identity_across_dose_rows(self):
        self.finite_morfeus()
        source = pd.DataFrame({
            "smiles_modulator": ["P(C)(C)C"], "smiles_linker_1": [SMALL_PHOSPHINE],
            "smiles_precursor": ["Cl[Au]P(C)(C)C"], "equivalents": [1.],
            "metal_over_linker_ratio": [1.], "temperature_k": [330.],
        })
        before = source.copy(deep=True)
        with patch.object(featurization.AllChem, "UFFOptimizeMolecule", return_value=0), \
             patch.object(featurization.AllChem, "EmbedMolecule", wraps=featurization.AllChem.EmbedMolecule) as embed, \
             contextlib.redirect_stdout(io.StringIO()):
            first, inventory_first = feature_assembly.build_steric_features(source.copy(), [])
            changed = source.assign(equivalents=20., metal_over_linker_ratio=2., temperature_k=390.)
            second, inventory_second = feature_assembly.build_steric_features(changed.copy(), [])
        self.assertEqual(embed.call_count, 1)
        columns = [prefix + suffix for prefix in ("modulator", "linker1", "precursor")
                   for suffix in ("_cone_angle", "_buried_vol")]
        np.testing.assert_array_equal(first[columns].to_numpy(float).view(np.uint64),
                                      second[columns].to_numpy(float).view(np.uint64))
        self.assertEqual(second.equivalents.iloc[0], 20.)
        self.assertEqual(second.metal_over_linker_ratio.iloc[0], 2.)
        self.assertEqual(second.temperature_k.iloc[0], 390.)
        self.assertEqual(inventory_first.shape, (1, 0))
        self.assertEqual(inventory_second.shape, (1, 0))
        pd.testing.assert_frame_equal(source, before)

    def test_lru_bound_and_exact_input_keys_preserve_returned_pairs(self):
        cone, _ = self.finite_morfeus()
        cone.side_effect = [SimpleNamespace(cone_angle=value) for value in (101., 102., 103., 104.)]
        a, b, c = SMALL_PHOSPHINE, "P(C)(C)C", OTHER_PHOSPHINE
        with patch.object(featurization, "_PHOSPHINE_STERICS_CACHE_LIMIT", 2), \
             patch.object(featurization.AllChem, "UFFOptimizeMolecule", return_value=0):
            values = [featurization.get_phosphine_sterics(smiles) for smiles in (a, b, a, c, b)]
        self.assertEqual([value[0] for value in values], [101., 102., 101., 103., 104.])
        self.assertEqual(list(self.cache), [c, b])
        self.assertEqual(len(self.cache), 2)
        self.assertEqual(cone.call_count, 4)

    def test_failed_embedding_is_not_cached_and_retry_succeeds(self):
        self.finite_morfeus()
        original_embed = featurization.AllChem.EmbedMolecule
        attempt = [0]

        def embed(molecule, parameters):
            attempt[0] += 1
            return -1 if attempt[0] == 1 else original_embed(molecule, parameters)

        with patch.object(featurization.AllChem, "EmbedMolecule", side_effect=embed), \
             patch.object(featurization.AllChem, "UFFOptimizeMolecule", return_value=0):
            self.assertTrue(np.isnan(featurization.get_phosphine_sterics(SMALL_PHOSPHINE)).all())
            self.assertNotIn(SMALL_PHOSPHINE, self.cache)
            good = featurization.get_phosphine_sterics(SMALL_PHOSPHINE)
            self.assert_pair_bits(featurization.get_phosphine_sterics(SMALL_PHOSPHINE), good)
        self.assertEqual(attempt[0], 2)

    def test_optimization_exception_and_nonconvergence_preserve_result_but_retry(self):
        cone, _ = self.finite_morfeus()
        with patch.object(featurization.AllChem, "UFFOptimizeMolecule",
                          side_effect=[RuntimeError("synthetic transient optimizer failure"), 1, 0]) as optimize:
            for _ in range(2):
                self.assert_pair_bits(featurization.get_phosphine_sterics(SMALL_PHOSPHINE), (123.25, 31.25))
                self.assertNotIn(SMALL_PHOSPHINE, self.cache)
            good = featurization.get_phosphine_sterics(SMALL_PHOSPHINE)
            self.assert_pair_bits(featurization.get_phosphine_sterics(SMALL_PHOSPHINE), good)
        self.assertEqual(optimize.call_count, 3)
        self.assertEqual(cone.call_count, 3)

    def test_morfeus_exception_and_nonfinite_results_retry_without_replacement(self):
        cone, buried = self.finite_morfeus()
        cone.side_effect = [RuntimeError("synthetic transient sterics failure"),
                            SimpleNamespace(cone_angle=np.nan), SimpleNamespace(cone_angle=np.inf),
                            SimpleNamespace(cone_angle=123.25)]
        with patch.object(featurization.AllChem, "UFFOptimizeMolecule", return_value=0):
            results = []
            for _ in range(3):
                results.append(featurization.get_phosphine_sterics(SMALL_PHOSPHINE))
                self.assertNotIn(SMALL_PHOSPHINE, self.cache)
            self.assertTrue(np.isnan(results[0]).all())
            self.assertTrue(np.isnan(results[1][0]))
            self.assertEqual(results[1][1], 31.25)
            self.assertTrue(np.isposinf(results[2][0]))
            self.assertEqual(results[2][1], 31.25)
            good = featurization.get_phosphine_sterics(SMALL_PHOSPHINE)
            self.assert_pair_bits(featurization.get_phosphine_sterics(SMALL_PHOSPHINE), good)
        self.assertEqual(cone.call_count, 4)
        self.assertEqual(buried.call_count, 3)

    def test_absence_nonphosphine_and_invalid_inputs_keep_existing_missingness(self):
        for value in (None, np.nan, "", "CC"):
            with self.subTest(value=value):
                self.assert_pair_bits(featurization.get_phosphine_sterics(value), (0., 0.))
        for value in ("P(", "CP(C)CP(C)C"):
            with self.subTest(value=value):
                self.assertTrue(np.isnan(featurization.get_phosphine_sterics(value)).all())
        self.assertEqual(len(self.cache), 0)


if __name__ == "__main__":
    unittest.main()
