import unittest
import numpy as np
import pandas as pd
from scientific_contracts import (validate_experiment_ids, validate_pxrd_scores,
    contrastive_labels, parse_oxidation_assignment, precursor_graph, canonical_chemistry_groups)
from data_processing import build_inventory, merge_data, fix_missingness


class ScientificContractsTests(unittest.TestCase):
    def test_scores_reject_corruption_instead_of_truncating(self):
        for value in (2.9, -1, 10, float('inf'), 'bad'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_pxrd_scores([value])
        np.testing.assert_equal(validate_pxrd_scores([0, 9, None]), [0, 9, np.nan])

    def test_score_validation_accepts_read_only_values_without_mutation(self):
        values = np.array([0., np.nan, 9.])
        values.flags.writeable = False
        result = validate_pxrd_scores(values)
        np.testing.assert_array_equal(result, values)
        self.assertFalse(np.shares_memory(result, values))
        self.assertFalse(values.flags.writeable)

    def test_duplicate_and_blank_identifiers_rejected(self):
        for ids in (['x', 'x'], ['x', ' x '], ['x', None], ['x', '']):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                validate_experiment_ids(pd.DataFrame({'experiment_id': ids}))

    def test_merge_is_one_to_one_and_preserves_order(self):
        df = pd.DataFrame({'experiment_id': ['b', 'a'], 'outcome': [2, 3]})
        inventory = pd.DataFrame({'experiment_id': ['a', 'b'], 'count': [4, 5]})
        self.assertEqual(merge_data(df, inventory)['count'].tolist(), [5, 4])
        with self.assertRaises(ValueError):
            merge_data(df, pd.concat([inventory, inventory]))

    def test_cl_target_semantics_are_explicit(self):
        np.testing.assert_array_equal(contrastive_labels([0, 2, 3, 5, 6, 9], 'raw_score'), [0, 0, 1, 1, 2, 2])
        np.testing.assert_array_equal(contrastive_labels([0, 1, 2], 'ordinal_classes'), [0, 1, 2])
        np.testing.assert_array_equal(contrastive_labels([0, .5, 1], 'rank'), [0, 1, 2])
        with self.assertRaises(ValueError):
            contrastive_labels([0, 3], 'ordinal_classes')

    def test_oxidation_unknown_stays_missing_and_conflicts_raise(self):
        self.assertEqual(parse_oxidation_assignment('palladium(0)'), 0)
        self.assertEqual(parse_oxidation_assignment('gold(I)'), 1)
        self.assertTrue(np.isnan(parse_oxidation_assignment('gold complex')))
        self.assertEqual(parse_oxidation_assignment(None, 3), 3)
        with self.assertRaises(ValueError):
            parse_oxidation_assignment('gold(I)', 3)

    def test_connected_and_disconnected_ligands_survive_graph_parsing(self):
        connected = precursor_graph('Cl[Au]P(C)(C)C')
        disconnected = precursor_graph('[Au+].[Cl-].P(C)(C)C')
        self.assertEqual(connected['metal_count'], 1)
        self.assertEqual(sum(connected['ligands'].values()), 2)
        self.assertEqual(sum(disconnected['ligands'].values()), 2)
        self.assertEqual(disconnected['coordination_counts'], (0,))
        self.assertEqual(disconnected['formal_charge'], 0)

    def test_groups_are_canonical_include_both_linkers_and_ignore_outcome(self):
        frame = pd.DataFrame({'smiles_precursor': ['[Au+].[Cl-]'] * 3,
                              'smiles_linker_1': ['CCO', 'OCC', 'CCO'],
                              'smiles_linker_2': ['CN', 'NC', 'CO'],
                              'pxrd_score': [1, 9, 2]})
        groups, keys = canonical_chemistry_groups(frame)
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])
        reordered = frame.copy()
        reordered[['smiles_linker_1', 'smiles_linker_2']] = frame[['smiles_linker_2', 'smiles_linker_1']].to_numpy()
        np.testing.assert_array_equal(groups, canonical_chemistry_groups(reordered)[0])

    def test_inventory_uses_declared_molecule_ratio_without_metal_multiplier(self):
        frame = pd.DataFrame({'experiment_id': ['one', 'two'],
            'smiles_precursor': ['Cl[Au]P(C)(C)C', '[Au][Au].Cl'],
            'smiles_modulator': ['CO', 'CO'], 'equivalents': [4., 4.],
            'metal_over_linker_ratio': [2., 2.]})
        inventory = build_inventory(frame)
        np.testing.assert_array_equal(inventory['Total_CO'], [2, 2])
        historical = frame.assign(metal_over_linker_ratio=0, equivalents=4.)
        unknown = build_inventory(historical)
        self.assertTrue(unknown['Total_CO'].isna().all())
        self.assertEqual(len(unknown), len(frame))
        self.assertTrue(historical['metal_over_linker_ratio'].eq(0).all())
        self.assertTrue(unknown['Total_Cl'].gt(0).all())
        with self.assertRaises(ValueError):
            build_inventory(historical, strict_amounts=True)

    def test_solvent_order_preserves_ternary_measured_composition(self):
        from data_processing import canonicalize_solvent_components
        frame = pd.DataFrame({'solvent_1': ['THF'], 'solvent_2': ['DMSO'], 'solvent_3': ['DMF'],
                              'solvent_1_fraction': [.25], 'solvent_2_fraction': [.125], 'solvent_3_fraction': [.625],
                              'solvent_1_volume_ml': [.5], 'solvent_2_volume_ml': [.25], 'solvent_3_volume_ml': [1.25],
                              'total_solvent_volume_ml': [2.]})
        result = canonicalize_solvent_components(frame)
        self.assertEqual(result[['solvent_1','solvent_2','solvent_3']].iloc[0].tolist(), ['DMF','DMSO','THF'])
        self.assertEqual(result[['solvent_1_fraction','solvent_2_fraction','solvent_3_fraction']].iloc[0].tolist(), [.625,.125,.25])
        self.assertEqual(result[['solvent_1_volume_ml','solvent_2_volume_ml','solvent_3_volume_ml']].iloc[0].tolist(), [1.25,.25,.5])
        self.assertEqual(frame.loc[0,'solvent_1'], 'THF')
        pd.testing.assert_frame_equal(result, canonicalize_solvent_components(result))

    def test_solvent_duplicates_merge_and_conflicts_are_not_repaired(self):
        from data_processing import canonicalize_solvent_components
        frame = pd.DataFrame({'solvent_1': ['THF'], 'solvent_2': ['THF'], 'solvent_1_fraction': [.3], 'solvent_2_fraction': [.7]})
        result = canonicalize_solvent_components(frame)
        self.assertEqual(result.loc[0,'solvent_1_fraction'],1.)
        self.assertIsNone(result.loc[0,'solvent_2'])
        with self.assertRaises(ValueError):
            canonicalize_solvent_components(frame.assign(solvent_1_name='DMF'))
        with self.assertRaises(ValueError):
            canonicalize_solvent_components(frame.assign(solvent_2_fraction=.5))

    def test_cosmo_recomputes_stale_columns_without_changing_records(self):
        import contextlib
        import io
        from unittest.mock import patch
        from data_processing import add_solvent_cosmo_features
        from cosmo_features import COSMO_COLS
        frame = pd.DataFrame({'solvent_1': ['THF', 'UNLISTED'],
                              'solvent_2': ['DMF', None],
                              'solvent_1_fraction': [.25, 1.],
                              'solvent_2_fraction': [.75, 0.]})
        for column in COSMO_COLS: frame[column] = 999.
        original = frame.copy(deep=True)
        index = ({'THF': 1, 'DMF': 2}, {}, {'THF': 1., 'DMF': 1.}, {'THF': 2., 'DMF': 4.})
        def profile(index, folder):
            return pd.DataFrame({'sigma': np.linspace(-.025, .025, 51),
                                 'area': np.full(51, float(index))})
        with patch('cosmo_features.load_cosmo_index', return_value=index), \
             patch('cosmo_features.load_sigma_profile', side_effect=profile), \
             contextlib.redirect_stdout(io.StringIO()):
            result = add_solvent_cosmo_features(frame)
            self.assertAlmostEqual(result.loc[0, 'Mix_M0_Area'], 51 * 1.75)
            self.assertTrue(result.loc[1, COSMO_COLS].isna().all())
            changed = frame.copy()
            changed.loc[0, ['solvent_1_fraction', 'solvent_2_fraction']] = [.5, .5]
            updated = add_solvent_cosmo_features(changed)
            self.assertAlmostEqual(updated.loc[0, 'Mix_M0_Area'], 51 * 1.5)
        pd.testing.assert_frame_equal(frame, original)

    def test_missing_values_do_not_use_full_data_medians(self):
        frame = pd.DataFrame({'reaction_hours': [1., 99., np.nan],
                              'temperature_k': [250., 400., np.nan]})
        result = fix_missingness(frame)
        self.assertTrue(np.isnan(result.loc[2, 'reaction_hours']))
        self.assertEqual(result.loc[2, 'reaction_hours_missing'], 1.)
        pd.testing.assert_frame_equal(frame, pd.DataFrame({'reaction_hours': [1., 99., np.nan],
                              'temperature_k': [250., 400., np.nan]}))

if __name__ == '__main__':
    unittest.main()
