"""Real descriptor APIs, stable conformers, and exact cached elemental values."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

import featurization as features
from config import SHAPE_3D_NAMES


class ElectronCountCacheTests(unittest.TestCase):
    def setUp(self):
        features.get_d_electron_count.cache_clear()

    def tearDown(self):
        features.get_d_electron_count.cache_clear()

    def test_real_element_results_match_uncached_calculation_exactly(self):
        pairs = [('Au', 1.), ('Pd', 2.), ('Rh', 1.)]
        direct = [features.get_d_electron_count.__wrapped__(*pair) for pair in pairs]
        cached = [features.get_d_electron_count(*pair) for pair in pairs]
        repeated = [features.get_d_electron_count(*pair) for pair in pairs]
        np.testing.assert_array_equal(direct, [10., 8., 8.])
        np.testing.assert_array_equal(cached, direct)
        np.testing.assert_array_equal(repeated, direct)
        self.assertEqual(features.get_d_electron_count.cache_info().misses, 3)
        self.assertEqual(features.get_d_electron_count.cache_info().hits, 3)

    def test_repeated_pair_avoids_repeated_database_queries(self):
        with patch.object(features.mendeleev, 'element', return_value=SimpleNamespace(group_id=11)) as lookup:
            for _ in range(10):
                self.assertEqual(features.get_d_electron_count('Au', 1.), 10.)
                self.assertEqual(features.get_d_electron_count('Au', 3.), 8.)
            self.assertEqual(lookup.call_count, 2)

    def test_unknown_values_stay_missing_without_a_database_lookup(self):
        with patch.object(features.mendeleev, 'element', side_effect=AssertionError('unexpected lookup')):
            for state in (np.nan, np.inf, -np.inf):
                with self.subTest(state=state):
                    self.assertTrue(np.isnan(features.get_d_electron_count('Au', state)))
        with patch.object(features.mendeleev, 'element', side_effect=ValueError('unknown element')):
            self.assertTrue(np.isnan(features.get_d_electron_count('unsupported', 1.)))
        with patch.object(features.mendeleev, 'element', return_value=SimpleNamespace(group_id=11)):
            self.assertTrue(np.isnan(features.get_d_electron_count('Au', 12.)))

    def test_cache_is_bounded(self):
        with patch.object(features.mendeleev, 'element', return_value=SimpleNamespace(group_id=11)):
            for state in range(90):
                features.get_d_electron_count('Au', float(state))
        info = features.get_d_electron_count.cache_info()
        self.assertEqual(info.maxsize, 64)
        self.assertEqual(info.currsize, 64)


class ShapeDescriptorTests(unittest.TestCase):
    def test_actual_values_follow_declared_metadata_order(self):
        self.assertEqual(SHAPE_3D_NAMES, [
            'NPR1', 'NPR2', 'PMI1', 'PMI2', 'PMI3', 'Asphericity',
            'Eccentricity', 'RadiusOfGyration', 'SpherocityIndex', 'conformer_failed'])
        captured = []
        real_optimize = features.AllChem.UFFOptimizeMolecule

        def optimize(molecule, **kwargs):
            result = real_optimize(molecule, **kwargs)
            captured.append(Chem.Mol(molecule))
            return result

        with patch.object(features.AllChem, 'UFFOptimizeMolecule', side_effect=optimize):
            actual = features.get_3d_shape('CCO')
        self.assertEqual(len(captured), 1)
        expected = np.asarray([getattr(rdMolDescriptors, 'Calc' + name)(captured[0])
                               for name in SHAPE_3D_NAMES[:-1]] + [0.])
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(np.isfinite(actual).all())
        self.assertGreater(actual[SHAPE_3D_NAMES.index('RadiusOfGyration')], 0.)
        self.assertGreater(actual[SHAPE_3D_NAMES.index('PMI3')], actual[SHAPE_3D_NAMES.index('PMI1')])

    def test_missing_identity_or_failed_embedding_does_not_invent_zeros(self):
        with Chem.rdBase.BlockLogs():
            for smiles in (None, np.nan, '', 'not_a_molecule', 'C#O'):
                with self.subTest(smiles=smiles):
                    result = features.get_3d_shape(smiles)
                    self.assertTrue(np.isnan(result[:-1]).all())
                    self.assertEqual(result[-1], -1.)
        with patch.object(features.AllChem, 'EmbedMolecule', return_value=-1):
            result = features.get_3d_shape('CCO')
            self.assertTrue(np.isnan(result[:-1]).all())
            self.assertEqual(result[-1], -1.)
            self.assertEqual(features.embed_organic_3d('CCO'), (None, None))

    def test_one_unavailable_descriptor_retains_other_measured_values(self):
        for failure in ('nonfinite', 'exception'):
            options = {'return_value': np.nan} if failure == 'nonfinite' else {'side_effect': ValueError('unsupported descriptor')}
            with self.subTest(failure=failure), patch.object(rdMolDescriptors, 'CalcPMI2', **options):
                result = features.get_3d_shape('CCO')
            self.assertTrue(np.isnan(result[3]))
            self.assertTrue(np.isfinite(np.delete(result[:-1], 3)).all())
            self.assertEqual(result[-1], -1.)

    def test_primary_conformers_are_repeatable(self):
        np.testing.assert_array_equal(features.get_3d_shape('CCO'), features.get_3d_shape('CCO'))
        coords_a, atoms_a = features.embed_organic_3d('CCO')
        coords_b, atoms_b = features.embed_organic_3d('CCO')
        np.testing.assert_array_equal(coords_a, coords_b)
        np.testing.assert_array_equal(atoms_a, atoms_b)

    def test_third_fallback_has_explicit_seed_and_repeatable_real_coordinates(self):
        real_embed = features.AllChem.EmbedMolecule
        for function in (features.get_3d_shape, features.embed_organic_3d):
            results = []
            with self.subTest(function=function.__name__):
                for _ in range(2):
                    attempts = []

                    def forced_fallback(molecule, parameters):
                        attempts.append((parameters.randomSeed, parameters.numThreads))
                        if len(attempts) < 3:
                            return -1
                        return real_embed(molecule, parameters)

                    with patch.object(features.AllChem, 'EmbedMolecule', side_effect=forced_fallback):
                        results.append(function('CCO'))
                    self.assertEqual(attempts, [(42, 1), (0, 1), (42, 1)])
                if function is features.get_3d_shape:
                    np.testing.assert_array_equal(results[0], results[1])
                    self.assertEqual(results[0][-1], 0.)
                else:
                    for left, right in zip(results[0], results[1]):
                        self.assertIsNotNone(left)
                        np.testing.assert_array_equal(left, right)


if __name__ == '__main__':
    unittest.main()
