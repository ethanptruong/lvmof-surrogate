"""Scientific invariants on synthetic data, using the real installed core."""
from __future__ import annotations

import io
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bo_core
import bo_featurize
from chemistry_contract import chemistry_cosine_similarities, chemistry_feature_mask
from lfbo_reference import published_lfbo_design
from legacy_lfbo_comparator import score_legacy_lfbo
from recipe_contract import canonicalize_recipes, physical_recipe_keys
from uncertainty_calibration import summarize_spread_calibration


def recipes(**overrides):
    values = dict(solvent_1="DMF", solvent_2="", phi_1=1., temperature_k=350.,
                  reaction_hours=72., equivalents=0., linker_conc=10.,
                  metal_over_linker_ratio=2., total_solvent_volume_ml=2.)
    values.update(overrides)
    return pd.DataFrame(values if any(isinstance(x, (list, np.ndarray)) for x in values.values()) else [values])


def author_minimization_routine(X, y, gamma):
    """Independent author EI branch; source/license recorded in licenses/lfbo-MIT.txt."""
    tau = np.quantile(y, q=gamma)
    z = np.less(y, tau)
    x1, z1 = X[z], z[z]
    x0, z0 = X, np.zeros_like(z)
    w1 = (tau-y)[z]
    w1 = w1 / np.mean(w1)
    w0 = 1-z0
    x = np.concatenate([x1, x0], axis=0)
    z = np.concatenate([z1, z0], axis=0)
    s1, s0 = x1.shape[0], x0.shape[0]
    w = np.concatenate([w1*(s1+s0)/s1, w0*(s1+s0)/s0], axis=0)
    w = w / np.mean(w)
    return x, z, w


class PublishedAcquisitionTests(unittest.TestCase):
    def test_exact_author_sign_reversal_and_all_normalizations(self):
        rng = np.random.RandomState(712)
        for y in (np.array([0., 1., 2., 7., 9.]), np.array([0., 0., 0., 2., 3., 9.]), rng.normal(size=71)):
            for gamma in (.15, .4, .73):
                with self.subTest(rows=len(y), gamma=gamma):
                    X = rng.normal(size=(len(y), 3))
                    indices, labels, weights, metadata = published_lfbo_design(y, gamma)
                    if not metadata['positive_rows']:
                        continue
                    expected_X, expected_labels, expected_weights = author_minimization_routine(X, -y, gamma)
                    np.testing.assert_array_equal(X[indices], expected_X)
                    np.testing.assert_array_equal(labels, expected_labels)
                    np.testing.assert_array_equal(weights, expected_weights)
                    np.testing.assert_allclose(weights[labels == 1].sum(), weights[labels == 0].sum(), rtol=1e-14)
                    self.assertAlmostEqual(float(weights.mean()), 1.)
                    np.testing.assert_array_equal(indices[-len(y):], np.arange(len(y)))

    def test_zero_utility_has_no_implicit_fallback(self):
        X = np.arange(8.).reshape(-1, 1)
        acquisition = bo_core.LFBOAcquisition()
        scores = acquisition.score(X, np.full(8, 9.), X[:3])
        np.testing.assert_array_equal(scores, np.zeros(3))
        self.assertEqual(acquisition.effective_method_, 'lfbo')
        self.assertEqual(acquisition.metadata_['status'], 'degenerate')
        self.assertIsNone(acquisition.fallback_reason_)
        self.assertFalse(hasattr(acquisition.clf, 'classes_'))

    def test_threshold_ties_are_negative_references_only(self):
        y = np.array([0., 1., 1., 1., 8.])
        indices, labels, _, metadata = published_lfbo_design(y, .4)
        self.assertEqual(metadata['threshold'], 1.)
        np.testing.assert_array_equal(indices[labels == 1], [4])
        np.testing.assert_array_equal(indices[labels == 0], np.arange(5))

    def test_documented_ranking_counterexample_is_corrected(self):
        X = np.repeat([[0.], [1.], [2.]], [100, 100, 1000], axis=0)
        y = np.r_[np.full(90, 2.), np.zeros(10), np.full(20, 9.), np.zeros(80), np.ones(1000)]
        query = np.array([[0.], [1.], [2.]])
        published = bo_core.LFBOAcquisition(representation='raw').score(X, y, query)
        legacy, metadata = score_legacy_lfbo(X, y, query)
        self.assertGreater(published[1], published[0])
        self.assertEqual(published[2], 0.)
        self.assertGreater(legacy[0], legacy[1])
        self.assertEqual(legacy[2], 1.)
        self.assertEqual(metadata['status'], 'retrospective_comparator_only')

    def test_selected_representation_and_dispatch_metadata_are_used(self):
        class Representation:
            def __init__(self): self.rows = 0
            def _transform_features(self, X):
                self.rows += len(X)
                return np.asarray(X)[:, :1]
        X = np.column_stack([np.arange(10.), np.arange(10.) ** 2])
        y = np.arange(10.)
        surrogate = Representation()
        metadata = {}
        scores = bo_core._compute_acquisition('lfbo', surrogate, X, y, X[:3], gamma=.4, metadata=metadata)
        self.assertEqual(scores.shape, (3,))
        self.assertEqual(surrogate.rows, 13)
        self.assertEqual(metadata['classifier_columns'], 1)
        self.assertEqual(metadata['representation'], 'fitted_surrogate_feature_pipeline')
        self.assertIn('song2022', metadata['formula_version'])

    def test_ssl_serving_is_explicitly_disabled_but_comparator_is_identified(self):
        with self.assertRaisesRegex(ValueError, 'disabled'):
            bo_core.LFBOSSLAcquisition().score()
        X = np.arange(15.).reshape(-1, 1)
        y = np.r_[np.zeros(12), np.full(3, 9.)]
        pool = np.arange(180.).reshape(-1, 1)
        values, metadata = score_legacy_lfbo(X, y, pool, ssl=True, predictions=(np.zeros(180), np.ones(180)))
        self.assertEqual(values.shape, (180,))
        self.assertAlmostEqual(metadata['pseudo_to_observed_mass'], 1.8)
        self.assertEqual(metadata['pseudo_mass_policy'], 'historical_uncapped_pool_mass')


class RecipeTests(unittest.TestCase):
    def test_rounding_amounts_and_absent_modulator_precede_scoring(self):
        data = canonicalize_recipes(recipes(temperature_k=323.49, equivalents=50., linker_conc=10.004), modulator_present=False)
        row = data.iloc[0]
        self.assertEqual(row.temperature_k, 323.)
        self.assertEqual(row.equivalents, 0.)
        self.assertEqual(row.linker_conc, 10.)
        self.assertEqual(row.umol_linker, 20.)
        self.assertEqual(row.umol_metal_precursor, 40.)
        self.assertEqual(row.umol_modulator, 0.)

    def test_physical_mixtures_and_csv_roundtrip_share_identity(self):
        data = pd.concat([recipes(solvent_1='DMF'), recipes(solvent_1='DCM', solvent_2='DMF', phi_1=0.)], ignore_index=True)
        canonical = canonicalize_recipes(data, modulator_present=False)
        self.assertEqual(len(canonical), 1)
        canonical['smiles_modulator'] = ''
        keys = physical_recipe_keys(canonical)
        recovered = pd.read_csv(io.StringIO(canonical.to_csv(index=False)))
        np.testing.assert_array_equal(keys, physical_recipe_keys(recovered))
        a = canonicalize_recipes(recipes(solvent_1='DMF', solvent_2='DCM', phi_1=.3), modulator_present=False)
        b = canonicalize_recipes(recipes(solvent_1='DCM', solvent_2='DMF', phi_1=.7), modulator_present=False)
        np.testing.assert_array_equal(a.recipe_id, b.recipe_id)

    def test_batch_never_duplicates_physical_recipe_and_ties_are_seeded(self):
        data = pd.concat([recipes(), recipes(solvent_1='DCM', solvent_2='DMF', phi_1=0.),
                          recipes(solvent_1='DCM', solvent_2='DMF', phi_1=.5)], ignore_index=True)
        args = (None, None, None, np.zeros((3, 1)), data, 'lfbo', 2)
        first, _ = bo_core.BatchSelector.diverse_greedy(*args, acq_vals=np.zeros(3), random_state=87)
        second, _ = bo_core.BatchSelector.diverse_greedy(*args, acq_vals=np.zeros(3), random_state=87)
        self.assertEqual(first, second)
        self.assertNotEqual(set(first), {0, 1})
        with self.assertRaisesRegex(ValueError, 'distinct'):
            bo_core.BatchSelector.diverse_greedy(*args[:-1], 3, acq_vals=np.ones(3))

    def test_feasibility_constraints_do_not_claim_chemical_certification(self):
        name = 'N,N-DIMETHYLFORMAMIDE'
        data = pd.concat([recipes(solvent_1=name), recipes(solvent_1='DICHLOROMETHANE', solvent_2=name, phi_1=0.)], ignore_index=True)
        neutral = bo_core.FeasibilityScorer()
        np.testing.assert_array_equal(neutral.score(data), [1., 1.])
        self.assertFalse(neutral.metadata_['chemical_feasibility_validated'])
        legacy = bo_core.FeasibilityScorer(legacy_boiling_prior=True)
        np.testing.assert_array_equal(legacy.score(data), [1., 1.])
        bounded = bo_core.FeasibilityScorer(approved_process_bounds={'temperature_k': (298., 340.)})
        np.testing.assert_array_equal(bounded.score(data), [0., 0.])

    def test_invalid_arithmetic_and_missing_schema_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'positive'):
            canonicalize_recipes(recipes(metal_over_linker_ratio=0.), modulator_present=False)
        with self.assertRaisesRegex(ValueError, 'Positional'):
            bo_core.CandidateFeaturizer([1., 0.], ['chem_0', 'proc:temperature_k'], np.zeros((2, 2)), ['temperature_k'])
        with self.assertRaisesRegex(ValueError, 'bounds'):
            bo_core.CandidateFeaturizer([1., 0.], ['linker_fp_0', 'proc:temperature_k'], np.zeros((2, 2)), ['temperature_k'])


class TargetAndSimilarityTests(unittest.TestCase):
    def test_blank_modulator_and_target_identity_never_inherit_training_values(self):
        old = pd.DataFrame([{'experiment_id': 'toy', 'smiles_precursor': '[Au]', 'smiles_linker_1': 'C',
                             'smiles_linker_2': 'N', 'smiles_modulator_raw': 'P',
                             'precursor_iupac_standardized': 'synthetic gold(I)', 'Total_P': 80., 'equivalents': 80.}])
        frame, inventory, _ = bo_featurize._build_target_df_merged('[Pd]', 'CC', None, old, pd.DataFrame(),
            process_values={'equivalents': 0., 'metal_over_linker_ratio': 2.})
        self.assertIsNone(frame.iloc[0]['smiles_modulator_raw'])
        self.assertIsNone(frame.iloc[0]['smiles_linker_2'])
        self.assertIsNone(frame.iloc[0]['precursor_iupac_standardized'])
        self.assertEqual(frame.iloc[0]['metal_atom'], 'Pd')
        self.assertEqual(frame.iloc[0]['Total_P'], 0.)

    def test_recipe_builder_recomputes_inventory_and_reuses_only_fixed_chemistry(self):
        names = ['mod_equivalents', 'inv_num_0', 'proc_raw:equivalents', 'proc_raw:temperature_k',
                 'proc_raw:reaction_hours', 'proc_raw:umol_modulator']
        schema = {'feature_names': names, 'feature_groups': ['Modulator Equiv.', 'Inventory Numeric'] + ['Process Variables (raw)']*4,
                  'discrete_mask': [False]*6, 'process_columns': ['equivalents','temperature_k','reaction_hours','umol_modulator'],
                  'inventory_basis': 'per_precursor_molecule', 'ratio_basis': 'precursor_molecule_per_linker'}
        old = pd.DataFrame([{'experiment_id':'toy', 'Total_P':80., 'smiles_precursor_raw':'[Au]',
                            'smiles_modulator_raw':'C', 'precursor_iupac_standardized':'synthetic gold(I)'}])
        calls = []
        def assemble(frame, inventory, *, schema, return_metadata):
            row = frame.iloc[0]
            calls.append(row.copy())
            raw = np.array([[row.equivalents, row.get('Total_P',0.), row.equivalents,
                             row.temperature_k, row.reaction_hours, row.umol_modulator]], dtype=float)
            return ((raw,) + (None,)*13, schema)
        module = types.ModuleType('feature_assembly')
        module.assemble_features = assemble
        data = canonicalize_recipes(recipes(equivalents=[0.,50.,50.], temperature_k=[330.,350.,360.]), modulator_present=True, deduplicate=False)
        with mock.patch.dict(sys.modules, {'feature_assembly':module}):
            builder = bo_featurize.TargetRecipeFeaturizer('[Pd]', 'CC', 'P', old, pd.DataFrame(), schema=schema)
            featurizer = bo_core.CandidateFeaturizer(np.zeros(6), names, np.zeros((2,6)), schema['process_columns'],
                                                   schema=schema, recipe_featurizer=builder)
            raw = featurizer.featurize(data)
        self.assertEqual(len(calls), 2)
        np.testing.assert_array_equal(raw[:,0], [0.,50.,50.])
        np.testing.assert_array_equal(raw[:,1], [0.,25.,25.])
        np.testing.assert_array_equal(raw[:,3], [330.,350.,360.])
        np.testing.assert_array_equal(raw[:,4], [72.,72.,72.])
        np.testing.assert_array_equal(raw[:,5], [0.,1000.,1000.])
        self.assertTrue(all(row['precursor_iupac_standardized'] is None for row in calls))
        bad = data.copy()
        bad.loc[0,'umol_linker'] = 999.
        with self.assertRaisesRegex(ValueError, 'arithmetic'):
            builder(bad)

    def test_similarity_keeps_zero_bits_and_excludes_process_values(self):
        target = np.r_[1., np.zeros(999), 350.]
        train = np.r_[np.ones(1000), 999.].reshape(1,-1)
        schema = {'feature_names':[f'linker_fp_{i}' for i in range(1000)]+['proc_raw:temperature_k'],
                  'feature_groups':['Linker Morgan FP']*1000+['Process Variables (raw)']}
        mask = chemistry_feature_mask(schema)
        result = bo_featurize.chemistry_similarity_to_training(target, train, chemistry_mask=mask)
        self.assertAlmostEqual(result, 1/np.sqrt(1000))
        reverse = chemistry_cosine_similarities(train[0], target.reshape(1,-1), mask)[0]
        self.assertAlmostEqual(result, reverse)
        with self.assertRaisesRegex(ValueError, 'explicit'):
            bo_featurize.chemistry_similarity_to_training(target, train)

    def test_neighborhood_uses_target_vector_not_reference_self_similarity(self):
        frame = pd.DataFrame({'smiles_linker_1':['CC','CCC'], 'smiles_precursor':['[Pd]','[Pd]'],
                              'pxrd_score':[1.,8.], 'temperature_k':[320.,350.]})
        selector = bo_core.NeighborhoodTemplateSelector(frame, np.array([[1.,0.],[1.,0.]]),
            ['Linker Morgan FP']*2, X_names=['linker_fp_0','linker_fp_1'], fp_blend=0., min_similarity=.05)
        center, spread, neighbors, _ = selector.select('CC','[Pd]',{'temperature_k':(300.,400.)},
                                                       target_features=np.array([0.,1.]))
        self.assertIsNone(neighbors)
        self.assertIsNone(center)


class UncertaintyTests(unittest.TestCase):
    def test_residual_bias_is_not_removed_from_scaling(self):
        y = np.tile([4.,6.], 10)
        result = summarize_spread_calibration(y,np.zeros(20),np.ones(20),split_kind='synthetic')
        self.assertEqual(result['status'],'estimated')
        self.assertAlmostEqual(result['scale'], np.sqrt(26.))
        self.assertEqual(result['mean_residual'],5.)
        self.assertFalse(result['coverage_guarantee'])

    def test_zero_spread_errors_and_failed_folds_are_unavailable(self):
        result = summarize_spread_calibration(np.r_[np.ones(95),np.zeros(5)],np.zeros(100),
                                             np.r_[np.zeros(95),np.ones(5)],split_kind='synthetic')
        self.assertEqual(result['status'],'unavailable')
        self.assertEqual(result['zero_spread_errors'],95)
        self.assertEqual(result['raw_coverage_1_spread'],.05)
        failed = summarize_spread_calibration([],[],[],split_kind='group',failed_folds=3)
        self.assertEqual(failed['reason'],'calibration_fold_failure')
        self.assertIsNone(failed['scale'])

    def test_real_group_calibration_has_no_overlap_and_refit_resets_status(self):
        rng = np.random.RandomState(35)
        X = rng.normal(size=(40,3))
        y = np.arange(40) % 10
        groups = np.repeat(np.arange(8),5)
        pipe = Pipeline([('impute',SimpleImputer()),('rf',RandomForestRegressor(n_estimators=12,max_depth=3,random_state=42))])
        surrogate = bo_core.RegressionSurrogate(pipe,calibration_folds=4)
        surrogate.fit(X,y,groups=groups)
        self.assertEqual(len(surrogate.calibration_['folds']),4)
        self.assertTrue(all(fold['overlapping_groups']==0 for fold in surrogate.calibration_['folds']))
        surrogate.sigma_scale_ = 999.
        surrogate.fit(X,y)
        self.assertIsNone(surrogate.sigma_scale_)
        self.assertEqual(surrogate.calibration_['reason'],'group_labels_required')
        with mock.patch.object(bo_core,'clone',side_effect=RuntimeError('synthetic failure')):
            surrogate.fit(X,y,groups=groups)
        self.assertEqual(surrogate.calibration_['reason'],'calibration_fold_failure')
        self.assertEqual(surrogate.calibration_['failed_folds'],4)

    def test_rank_mapping_is_fold_consistent_for_ties(self):
        raw = np.array([0.,0.,3.,3.,9.])
        rank = bo_core.RankingRegressionSurrogate._rank_targets(raw)
        mapped = bo_core.RankingRegressionSurrogate._training_cdf(raw,raw)
        np.testing.assert_array_equal(rank,mapped)

    def test_fantasy_fit_does_not_mutate_original_model_or_calibration(self):
        X = np.arange(20.).reshape(-1,1)
        y = np.arange(20) % 10
        pipe = Pipeline([('rf',RandomForestRegressor(n_estimators=8,max_depth=3,random_state=42))])
        surrogate = bo_core.RegressionSurrogate(pipe)
        surrogate.fit(X,y,calibrate=False)
        pool = np.array([[3.5],[6.5],[9.5]])
        before = surrogate.predict(pool)
        status = dict(surrogate.calibration_)
        trace=[]
        chosen = bo_core.BatchSelector.kriging_believer(surrogate,X,y,pool,None,'ei',2,batch_metadata=trace,random_state=19)
        self.assertEqual(len(set(chosen)),2)
        np.testing.assert_array_equal(before[0],surrogate.predict(pool)[0])
        np.testing.assert_array_equal(before[1],surrogate.predict(pool)[1])
        self.assertEqual(surrogate.calibration_,status)
        self.assertEqual(len(trace),2)
        self.assertTrue(all(record['fantasy_calibration_disabled'] for record in trace))

    def test_replay_loop_records_each_effective_method_and_consumes_only_new_rows(self):
        X = np.arange(18.).reshape(-1,1)
        y = np.arange(18) % 10
        pipe = Pipeline([('impute',SimpleImputer()),('rf',RandomForestRegressor(n_estimators=8,max_depth=3,random_state=42))])
        surrogate = bo_core.RegressionSurrogate(pipe)
        loop = bo_core.BOLoop(surrogate,acquisition_name='lfbo',n_iterations=3,epsilon_greedy=0.,random_state=73)
        history = loop._run_loop(X,y,np.arange(10),np.arange(10,18),quiet=True)
        self.assertEqual(len(history['selected_indices']),3)
        self.assertEqual(len(set(history['selected_indices'])),3)
        self.assertTrue(set(history['selected_indices']).issubset(set(range(10,18))))
        self.assertEqual(len(history['acquisition_metadata']),3)
        self.assertTrue(all(record['effective_method']=='lfbo' for record in history['acquisition_metadata']))
        self.assertEqual(surrogate.calibration_['reason'],'calibration_disabled')


if __name__ == '__main__':
    unittest.main()
