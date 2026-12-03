"""Synthetic checks for untuned references and enforceable study declarations."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import publication_validation as validation


class PublicationValidationGuardTests(unittest.TestCase):
    def protocol(self):
        return {
            'protocol_version': validation.PROTOCOL_VERSION,
            'prespecified_utc': '2026-12-01T06:57:26Z',
            'source_data_sha256': '0' * 64,
            'curation_status': 'Synthetic test input only.',
            'contrastive_learning': copy.deepcopy(validation.CONTRASTIVE_POLICY),
            'nested_validation': {
                'seed': 42, 'outer_splits': 3, 'inner_splits': 3,
                'families': ['rf', 'xgb'], 'representations': ['mi', 'cl_mi', 'cl_only'],
                'settings_per_family': len(validation._settings('rf')),
                'selection_metric_classification': 'quadratic_weighted_kappa_on_three_categories',
                'selection_metric_regression': 'negative_raw_score_mean_absolute_error',
                'grouping': 'canonical_precursor_and_unordered_two_linker_multiset',
                'include_process_only_rf_baseline': True,
                'baseline_definition': 'balanced_multiclass_RF; no_SMOTE',
                'untuned_baselines': dict(validation.UNTUNED_BASELINES),
                'held_out_spread_diagnostics': copy.deepcopy(validation.SPREAD_VALIDATION),
                'representation_comparison': copy.deepcopy(validation.NESTED_REPRESENTATION_COMPARISON),
                'held_out_claim_scope': 'previously_withheld_precursor_linker_combinations',
                'duration_availability': 'unverified_for_historical_records; separate_duration_exclusion_sensitivity_required_for_strict_prospective_claims',
            },
            'pool_replay': {
                'seeds': [42, 153], 'initial_size': 6, 'selections': 2,
                'representations': ['mi', 'cl_mi'],
                'methods': ['published_lfbo', 'ei', 'thompson_tree', 'random', 'legacy_lfbo', 'legacy_lfbo_ssl'],
                'gamma': .15,
                'published_source_commit': '7d3364dd0eeab5ac2cfcfcb17c02473d89146195',
                'acquisition_classifier': dict(validation.ACQUISITION_CLASSIFIER_SETTINGS),
                'auxiliary_regressor': dict(validation.AUXILIARY_REGRESSOR_SETTINGS),
                'representation': 'fit_ordinal_three_category_transform_on_initial_observations_only_then_freeze',
                'hit_threshold': 7,
                'empty_utility_policy': 'equal_priority_with_seeded_random_ties',
                'ties': 'seeded_uniform_among_exact_maxima',
                'primary_comparison_family': 'published_LFBO_vs_random_for_MI_and_CL_MI_Holm_adjusted',
                'other_contrasts': 'exploratory_separate_Holm_family',
                'paired_inference': dict(validation.SIGNFLIP_INFERENCE),
                'representation_comparison': copy.deepcopy(validation.REPLAY_REPRESENTATION_COMPARISON),
                'nonsignificance': 'does_not_establish_equivalence',
                'candidate_unit': 'historical_record;identical_recipes_retained;physical_independence_requires_run_provenance',
            },
            'adaptive_target_information': {'status': 'not_reproduced', 'reason': 'Not implemented.'},
            'laboratory_scope': 'No laboratory inference from synthetic tests.',
        }

    def test_training_prior_and_median_known_answers_and_lowest_class_tie(self):
        pred, probabilities, fitted = validation._untuned_predictions([0, 1, 4, 8], 2, 'ordinal')
        np.testing.assert_array_equal(pred, [0, 0])
        np.testing.assert_array_equal(probabilities, [[.5, .25, .25]] * 2)
        np.testing.assert_array_equal(fitted['training_category_counts'], [2, 1, 1])
        tied, probabilities, _ = validation._untuned_predictions([0, 4, 8], 1, 'ordinal')
        np.testing.assert_array_equal(tied, [0])
        np.testing.assert_allclose(probabilities, [[1 / 3] * 3])
        pred, probabilities, fitted = validation._untuned_predictions([0, 1, 4, 8], 2, 'raw_score')
        np.testing.assert_array_equal(pred, [2.5, 2.5])
        self.assertIsNone(probabilities)
        self.assertEqual(fitted['training_median'], 2.5)

    def test_held_out_outcome_changes_never_change_baseline_predictions(self):
        original = np.array([0, 1, 4, 8, 8, 9], dtype=float)
        changed = original.copy(); changed[4:] = 0
        outer = [(np.arange(4), np.arange(4, 6))]
        for task, name, prediction_key in (
            ('ordinal', 'training_prior', 'predicted_category'),
            ('raw_score', 'training_median', 'predicted_raw'),
        ):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                a, b = root / 'a', root / 'b'; a.mkdir(); b.mkdir()
                _, first = validation._evaluate_untuned_baseline(original, outer, task, a, {'case': 'a'}, 42)
                _, second = validation._evaluate_untuned_baseline(changed, outer, task, b, {'case': 'b'}, 42)
                first_predictions = json.loads((a / f'private_{name}_{task}_fold_0_predictions.json').read_text())
                second_predictions = json.loads((b / f'private_{name}_{task}_fold_0_predictions.json').read_text())
                self.assertEqual(first_predictions[prediction_key], second_predictions[prediction_key])
                self.assertNotEqual(first_predictions['actual_raw'], second_predictions['actual_raw'])
                if task == 'ordinal':
                    self.assertEqual(first_predictions['class_probabilities'], second_predictions['class_probabilities'])
                    self.assertEqual(first['metrics']['accuracy']['mean'], 0.)
                    self.assertEqual(second['metrics']['accuracy']['mean'], 1.)
                else:
                    self.assertEqual(first['metrics']['mae']['mean'], 6.)
                    self.assertEqual(second['metrics']['mae']['mean'], 2.5)

    def test_baselines_use_same_outer_splits_and_never_supply_serving_settings(self):
        groups = np.repeat(np.arange(6), 3)
        y = np.tile([0, 4, 8], 6)
        X = np.arange(36, dtype=float).reshape(18, 2)
        X[::3, 0] = np.nan
        schema = {'feature_names': ['a', 'b'], 'discrete_mask': np.array([False, False])}
        for task, name in (('ordinal', 'training_prior'), ('raw_score', 'training_median')):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as directory, \
                 patch.object(validation, '_make_pipeline', side_effect=AssertionError('Untuned baseline must not fit a pipeline')):
                result = validation.run_nested_validation(X, y, groups, schema, directory,
                    families=(), representations=(), include_process_baseline=False,
                    outer_splits=3, inner_splits=2, task=task)
                self.assertEqual(result['model_metrics'], {})
                self.assertEqual(result['serving_parameters'], {})
                self.assertEqual(set(result['baseline_metrics']), {name})
                splits = json.loads((Path(directory) / 'private_split_indices.json').read_text())['outer']
                for fold, split in enumerate(splits):
                    pred_file = Path(directory) / f'private_{name}_{task}_fold_{fold}_predictions.json'
                    prediction = json.loads(pred_file.read_text())
                    self.assertEqual(prediction['row_indices'], split['test'])
                    self.assertFalse(set(groups[split['train']]) & set(groups[split['test']]))
                    expected, probability, _ = validation._untuned_predictions(y[split['train']], len(split['test']), task)
                    key = 'predicted_category' if task == 'ordinal' else 'predicted_raw'
                    np.testing.assert_array_equal(prediction[key], expected)
                    if probability is not None:
                        np.testing.assert_array_equal(prediction['class_probabilities'], probability)
                self.assertTrue(all('selected_setting' not in fold for fold in result['baseline_fold_results'][name]))

    def test_unsupported_protocol_changes_fail_before_any_input_or_feature_access(self):
        mutations = [
            ('pool_replay', 'acquisition_classifier', {'n_estimators': 101, 'max_depth': 5}),
            ('pool_replay', 'auxiliary_regressor', {'n_estimators': 1}),
            ('pool_replay', 'hit_threshold', 6),
            ('pool_replay', 'representation', 'raw'),
            ('pool_replay', 'empty_utility_policy', 'ei'),
            ('pool_replay', 'ties', 'first_maximum'),
            ('pool_replay', 'published_source_commit', 'not-the-pinned-commit'),
            ('pool_replay', 'paired_inference', {'null': 'zero_mean_only'}),
            ('nested_validation', 'settings_per_family', 99),
            ('nested_validation', 'held_out_spread_diagnostics', {**validation.SPREAD_VALIDATION, 'calibration_max_folds': 2}),
            ('nested_validation', 'grouping', 'record_id'),
            ('nested_validation', 'undeclared_smote', True),
            ('adaptive_target_information', 'status', 'completed'),
        ]
        for section, key, value in mutations:
            with self.subTest(section=section, key=key), tempfile.TemporaryDirectory() as directory:
                protocol = self.protocol(); protocol[section][key] = value
                path = Path(directory) / 'protocol.json'; path.write_text(json.dumps(protocol))
                output = Path(directory) / 'not_created'
                with patch.object(validation, 'file_digest', side_effect=AssertionError('No input read before protocol rejection')), \
                     patch.object(validation, 'prepare_validation_inputs', side_effect=AssertionError('No featurization before protocol rejection')):
                    with self.assertRaises(ValueError):
                        validation.main(['--data-file', 'unused.xlsx', '--output-dir', str(output), '--protocol', str(path), '--mode', 'classification'])
                self.assertFalse(output.exists())

    def test_cli_honors_false_process_baseline_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); data = root / 'synthetic.xlsx'; data.write_bytes(b'synthetic bytes')
            protocol = self.protocol()
            protocol['source_data_sha256'] = validation.file_digest(data)
            protocol['nested_validation']['include_process_only_rf_baseline'] = False
            path = root / 'protocol.json'; path.write_text(json.dumps(protocol))
            def prepared(_data, output):
                validation.atomic_json(Path(output) / 'input_manifest.json', {'synthetic': True})
                return {'X': np.zeros((3, 1)), 'y': np.array([0, 4, 8]), 'groups': np.arange(3),
                        'schema': {'feature_names': ['x'], 'discrete_mask': np.array([False])}}
            with patch.object(validation, 'prepare_validation_inputs', side_effect=prepared), \
                 patch.object(validation, 'run_nested_validation', return_value={'status': 'completed'}) as run:
                self.assertEqual(validation.main(['--data-file', str(data), '--output-dir', str(root / 'out'), '--protocol', str(path), '--mode', 'classification']), 0)
            self.assertIs(run.call_args.kwargs['include_process_baseline'], False)
            self.assertIs(run.call_args.kwargs['select_serving_parameters'], False)

    def test_signflip_contract_does_not_equate_zero_mean_with_exchangeability(self):
        # A zero-mean distribution with P(+1)=0.9 and P(-9)=0.1 is asymmetric.
        # The all-positive event alone exceeds 5%, yet its sign-flip P is small.
        # This known-answer example demonstrates why the recorded null matters.
        self.assertAlmostEqual(.9 * 1 + .1 * -9, 0.)
        self.assertGreater(.9 ** 10, .05)
        self.assertEqual(validation.exact_paired_signflip(np.ones(10)), 2 / 1024)
        contract = validation.SIGNFLIP_INFERENCE
        self.assertIn('zero_mean_alone_is_insufficient', contract['not_implied'])
        self.assertIn('independent_sign_changes', contract['null'])
        self.assertIn('conditional_on_the_frozen_record_pool', contract['scope'])
        self.assertEqual(self.protocol()['pool_replay']['paired_inference'], contract)

    def test_replay_outputs_expose_the_conditional_inference_contract(self):
        class Representation:
            def __getitem__(self, key): return self
            def fit(self, values, labels): return self
            def transform(self, values): return values
        X = np.arange(18, dtype=float).reshape(9, 2)
        y = np.tile([0, 4, 8], 3)
        schema = {'feature_names': ['a', 'b'], 'discrete_mask': np.array([False, False])}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(validation, '_make_pipeline', return_value=Representation()), \
             patch.object(validation, '_acquire', side_effect=lambda method, observed, y, pool, **kw: (np.zeros(len(pool)), {'status': 'synthetic_tie'})):
            result = validation.run_pool_replay(X, y, np.arange(9), schema, directory,
                seeds=(42,), initial_size=3, selections=1, representations=('mi',), methods=('published_lfbo', 'random'))
        self.assertEqual(result['inference_contract'], validation.SIGNFLIP_INFERENCE)
        self.assertEqual(result['comparisons'][0]['inference_contract'], validation.SIGNFLIP_INFERENCE)


if __name__ == '__main__':
    unittest.main()
