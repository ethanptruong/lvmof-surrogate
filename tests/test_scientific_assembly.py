import contextlib
import io
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from rdkit import Chem
from scientific_contracts import parse_molecular_graph
from data_processing import build_inventory, merge_data, fix_missingness
import feature_assembly as assembly
import featurization


class MemoryCache:
    def __init__(self): self.values = {}
    def get(self, namespace, key): return self.values.get((namespace, key))
    def set(self, namespace, key, value): self.values[(namespace, key)] = value


class ScientificAssemblyTests(unittest.TestCase):
    def test_coordination_valence_preserves_graph_and_reports_quality(self):
        smiles = 'N(C)(C)(C)[Au]'
        raw = Chem.MolFromSmiles(smiles, sanitize=False)
        mol, quality = parse_molecular_graph(smiles)
        self.assertEqual(quality['status'], 'coordination_valence')
        self.assertEqual(mol.GetNumBonds(), raw.GetNumBonds())
        self.assertEqual([a.GetFormalCharge() for a in mol.GetAtoms()], [a.GetFormalCharge() for a in raw.GetAtoms()])
        with self.assertRaises(ValueError):
            parse_molecular_graph('CN(C)(C)C')
        self.assertGreater(assembly.encode_graph_reaction(smiles + '>>').sum(), 1)

    def test_drfp_includes_both_linkers_and_agrees_with_supported_dependency(self):
        with patch('smiles_cache.get_smiles_cache', return_value=MemoryCache()):
            frame = pd.DataFrame({'smiles_precursor': ['[Au+].[Cl-]'] * 3,
                'smiles_linker_1': ['CCO', 'CCN', 'CCO'],
                'smiles_linker_2': ['CN', 'CN', 'CO'], 'smiles_modulator': [None] * 3})
            X, names = assembly.build_drfp_block(frame)
            self.assertFalse(np.array_equal(X[0], X[1]))
            self.assertFalse(np.array_equal(X[0], X[2]))
            rxn = featurization.make_rxn_smiles(frame.iloc[0])
            expected = assembly.DrfpEncoder.encode(rxn, radius=3, rings=True)[0]
            np.testing.assert_array_equal(X[0], expected)

    def test_graph_ligand_features_exclude_unsupported_scales(self):
        connected = featurization.get_coligand_block('Cl[Au]P(C)(C)C')
        self.assertEqual(connected[15], 1)
        self.assertEqual(connected[16], 1)
        self.assertTrue(np.isnan(connected[[0, 1, 2, 6, 7, 8, 18, 19, 20]]).all())
        complex_block = featurization.get_complex_level_block('[Au][Au].Cl')
        self.assertTrue(np.isnan(complex_block[[8, 9]]).all())
        self.assertEqual(complex_block[7], 1)
        self.assertEqual(featurization.parse_oxidation_state('gold(I)'), featurization._parse_oxidation_state('gold(I)', 'Au'))
        self.assertTrue(np.isnan(featurization._parse_oxidation_state('unknown', 'Au')))
        self.assertEqual(featurization.normalize_inventory_token('Cl'), 'Cl')

    def _assemble(self, frame, schema=None):
        inventory = build_inventory(frame)
        merged = fix_missingness(merge_data(frame, inventory))
        return assembly.assemble_features(merged, inventory, return_metadata=True, schema=schema)

    def test_same_pass_schema_frozen_inventory_and_new_ligand_aggregate(self):
        # The network-dependent pretrained weights are replaced only for this
        # assembly-contract test. Numeric chemistry/DRFP/inventory paths are real.
        def metal(symbol):
            return {name: float(i) for i, name in enumerate(assembly._METAL_DESC_NAMES)}
        def bert(smiles): return np.zeros((len(smiles), assembly.BERT_DIM))
        def soap(frame, col):
            return np.zeros((len(frame), 3)), np.zeros((len(frame), 3)), ['unused'] * 6
        frame = pd.DataFrame({'experiment_id': ['train-a', 'train-b'],
            'smiles_precursor': ['Cl[Au]P(C)(C)C'] * 2,
            'smiles_linker_1': ['CCO', 'CCN'], 'smiles_linker_2': [None] * 2,
            'smiles_modulator': ['CO'] * 2, 'equivalents': [2., 4.],
            'metal_over_linker_ratio': [2., 2.], 'reaction_hours': [1., np.nan],
            'temperature_k': [300., 320.], 'precursor_iupac_standardized': ['gold(I)'] * 2})
        cache = MemoryCache()
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch('smiles_cache.get_smiles_cache', return_value=cache))
            stack.enter_context(patch.object(assembly, 'chemberta_batch', side_effect=bert))
            stack.enter_context(patch.object(assembly, 'build_soap_block', side_effect=soap))
            stack.enter_context(patch.object(assembly, 'get_tepid_value', return_value=(np.nan, 1.)))
            stack.enter_context(patch.object(assembly, 'get_phosphine_sterics', return_value=(np.nan, np.nan)))
            stack.enter_context(patch.object(featurization, 'get_phosphine_sterics', return_value=(np.nan, np.nan)))
            stack.enter_context(patch.object(featurization, 'get_metal_descriptors', side_effect=metal))
            stack.enter_context(patch.object(assembly, 'get_metal_descriptors', side_effect=metal))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            first, schema = self._assemble(frame)
            names = schema['feature_names']
            self.assertEqual(len(names), first[0].shape[1])
            self.assertEqual(len(set(names)), len(names))
            self.assertEqual(len(schema['discrete_mask']), len(names))
            missing_col = names.index('proc_raw:reaction_hours')
            self.assertTrue(np.isnan(first[0][1, missing_col]))
            target = frame.iloc[[0]].copy()
            target['experiment_id'] = 'target'
            target['smiles_precursor'] = 'Br[Au]P(C)(C)C'
            second, target_schema = self._assemble(target, schema)
            self.assertEqual(target_schema['feature_names'], names)
            aggregate = [i for i, name in enumerate(names) if name.startswith('inventory_aggregate_')]
            self.assertFalse(np.array_equal(first[0][0, aggregate], second[0][0, aggregate], equal_nan=True))
            self.assertEqual(schema['ratio_basis'], 'precursor_molecule_per_linker')
            historical = frame.iloc[[0]].copy().assign(metal_over_linker_ratio=0., equivalents=4.)
            unknown, unknown_schema = self._assemble(historical, schema)
            self.assertEqual(unknown_schema['historical_unknown_inventory_count_rows'], 1)
            self.assertTrue(np.isnan(unknown[0][0, aggregate]).all())
            self.assertEqual(unknown_schema['historical_ratio_basis'], 'unverified_for_multinuclear_precursors')
            self.assertEqual(unknown[1]['metal_over_linker_ratio'].iloc[0], 0.)
            self.assertTrue(np.isnan(unknown[1]['Total_CO'].iloc[0]))

if __name__ == '__main__':
    unittest.main()
