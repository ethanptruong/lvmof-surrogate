"""Chemical-value checks for both elemental blocks, using the actual runtime."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from rdkit import Chem

import featurization as features


class ElementPropertiesTests(unittest.TestCase):
    def setUp(self):
        features._METAL_PROPS_CACHE.clear()

    def tearDown(self):
        features._METAL_PROPS_CACHE.clear()

    def test_real_metals_have_correct_atomic_numbers_stages_and_valence(self):
        table = Chem.GetPeriodicTable()
        fields = {
            'atomic_number': 'metal_atomic_number', 'period': 'metal_period',
            'group': 'metal_group', 'en_pauling': 'metal_en_pauling',
            'en_allen': 'metal_en_allen', 'atomic_radius': 'metal_atomic_radius_pm',
            'cov_radius': 'metal_covalent_radius_pm', 'vdw_radius': 'metal_vdw_radius_pm',
            'ie1': 'metal_ionization_energy1_eV', 'ie2': 'metal_ionization_energy2_eV',
            'electron_affinity': 'metal_electron_affinity_eV',
            'dipole_polarizability': 'metal_dipole_polarizability_bohr3',
            'valence_electrons': 'metal_nvalence',
        }
        for symbol in ('Au', 'Ag', 'Cu', 'Ni', 'Pd', 'Pt', 'Rh'):
            with self.subTest(symbol=symbol):
                actual = features._get_mendeleev_props(symbol)
                reference = features.get_metal_descriptors(symbol)
                self.assertEqual(actual['atomic_number'], table.GetAtomicNumber(symbol))
                for name, reference_name in fields.items():
                    np.testing.assert_equal(actual[name], reference[reference_name])
                self.assertGreater(actual['ie1'], 0.)
                self.assertGreater(actual['ie2'], actual['ie1'])
                self.assertEqual(actual['block_enc'], 2.)
                # These undocumented direct attributes had no verified meaning
                # in the old helper. Preserve their explicit unavailability.
                self.assertTrue(np.isnan(actual['d_electrons']))
                self.assertTrue(np.isnan(actual['f_electrons']))

    def test_actual_gold_precursor_receives_elemental_and_ionic_values(self):
        block = features.get_metal_center_block('[Au]Cl', 'gold(I)')
        self.assertEqual(block.shape, (32,))
        self.assertEqual(block[0], 79.)
        self.assertEqual(block[1], 6.)
        self.assertEqual(block[2], 11.)
        self.assertGreater(block[8], 9.)
        self.assertGreater(block[9], block[8])
        self.assertEqual(block[16], 1.)
        self.assertEqual(block[17], 10.)
        np.testing.assert_array_equal(block[25:28], [0., 0., 1.])
        np.testing.assert_array_equal(block[28:31], [0., 0., 1.])
        self.assertEqual(block[31], 0.)

    def test_one_missing_property_does_not_erase_known_properties(self):
        element = SimpleNamespace(atomic_number=79, period=6, group_id=11,
            en_pauling=None, ionenergies={1: 9.2, 3: 30.},
            nvalence=lambda: 11, block='d')
        with patch.object(features.mendeleev, 'element', return_value=element) as lookup:
            actual = features._get_mendeleev_props('fixture')
            repeated = features._get_mendeleev_props('fixture')
        self.assertEqual(lookup.call_count, 1)
        self.assertEqual(actual['atomic_number'], 79.)
        self.assertEqual(actual['ie1'], 9.2)
        self.assertEqual(actual['valence_electrons'], 11.)
        self.assertTrue(np.isnan(actual['en_pauling']))
        self.assertTrue(np.isnan(actual['ie2']))
        self.assertTrue(np.isnan(actual['atomic_radius']))
        for name in features._MENDELEEV_PROP_KEYS:
            np.testing.assert_equal(actual[name], repeated[name])

    def test_unknown_element_stays_missing_and_is_cached(self):
        with patch.object(features.mendeleev, 'element', side_effect=ValueError('unknown')) as lookup:
            actual = features._get_mendeleev_props('unknown')
            repeated = features._get_mendeleev_props('unknown')
        self.assertEqual(lookup.call_count, 1)
        self.assertEqual(list(actual), features._MENDELEEV_PROP_KEYS)
        self.assertTrue(np.isnan(list(actual.values())).all())
        self.assertTrue(np.isnan(list(repeated.values())).all())


if __name__ == '__main__':
    unittest.main()
