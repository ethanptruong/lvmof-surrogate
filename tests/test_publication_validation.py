import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import publication_validation as validation


class PublicationValidationTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(19)
        groups = np.repeat(np.arange(18), 3)
        y = np.tile([0, 4, 8], 18)
        X = np.column_stack([rng.normal(size=(54, 4)), y + rng.normal(size=54)])
        X[::7, 0] = np.nan
        schema = {'feature_names': ['proc_raw:a', 'proc_raw:b', 'x2', 'x3', 'x4'],
                  'discrete_mask': np.zeros(5, bool)}
        return X, y, groups, schema

    def test_metrics_keep_category_threshold_separate_from_hit_threshold(self):
        np.testing.assert_array_equal(validation.score_categories([0, 2, 3, 5, 6, 7, 9]), [0, 0, 1, 1, 2, 2, 2])
        probability = np.tile([.1, .2, .7], (3, 1))
        metrics = validation.classification_metrics([2, 2, 2], [2, 2, 2], probability)
        self.assertIsNone(metrics['category_2_auc'])
        self.assertEqual(metrics['category_2_auc_status'], 'undefined_single_class')
        self.assertEqual(metrics['accuracy'], 1)

    def test_exact_randomization_and_holm(self):
        self.assertEqual(validation.exact_paired_signflip([1, 1, 1]), .25)
        self.assertEqual(validation.exact_paired_signflip([0, 0, 0]), 1.)
        self.assertEqual(validation.exact_paired_signflip([-1, -1, -1]), .25)
        np.testing.assert_allclose(validation.holm_adjust([.01, .04, .03]), [.03, .06, .06])
        self.assertEqual(validation.paired_bootstrap_interval([2, 2, 2], draws=20), [2., 2.])

    def test_failed_binary_write_preserves_complete_prior_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'representation.npy'
            original = np.arange(6).reshape(3, 2)
            validation._atomic_binary(path, lambda stream: np.save(stream, original))
            def interrupted(stream):
                stream.write(b'incomplete')
                raise OSError('synthetic interrupted write')
            with self.assertRaises(OSError):
                validation._atomic_binary(path, interrupted)
            np.testing.assert_array_equal(np.load(path, allow_pickle=False), original)
            self.assertFalse(list(Path(directory).glob('*.tmp')))

    def test_prepared_input_recovers_manifest_after_interruption(self):
        X, y, groups, schema = self.fixture()
        frame = pd.DataFrame({'experiment_id':[f'synthetic-{i}' for i in range(len(y))], 'pxrd_score':y})
        inventory = frame[['experiment_id']].copy()
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / 'fixture.xlsx'; data.write_bytes(b'constant test input')
            output = Path(directory) / 'run'
            with patch('data_processing.load_data', return_value=frame), \
                 patch('data_processing.add_solvent_cosmo_features', side_effect=lambda x:x), \
                 patch('data_processing.build_inventory', return_value=inventory), \
                 patch('data_processing.merge_data', side_effect=lambda x,_:x), \
                 patch('data_processing.fix_missingness', side_effect=lambda x:x), \
                 patch('feature_assembly.assemble_features', return_value=((X, frame), schema)), \
                 patch('scientific_contracts.canonical_chemistry_groups', return_value=(groups, tuple(range(18)))):
                first = validation.prepare_validation_inputs(data, output)
            (output / 'input_manifest.json').unlink()
            (output / 'private_feature_schema.json').write_text('{"feature_names":["stale"]}')
            with patch('data_processing.load_data', side_effect=AssertionError('unexpected repeat featurization')):
                second = validation.prepare_validation_inputs(data, output)
            self.assertTrue((output / 'input_manifest.json').is_file())
            self.assertEqual(first['identity'], second['identity'])
            self.assertEqual(validation.digest_json(json.loads((output / 'private_feature_schema.json').read_text())),
                             validation.digest_json(first['schema']))

    def test_nested_split_isolation_real_fit_and_immutable_provenance(self):
        X, y, groups, schema = self.fixture()
        small_grid = ({'n_estimators': 8, 'max_depth': 3, 'min_samples_leaf': 2,
                       'min_samples_split': 4, 'max_features': 'sqrt'},)
        with tempfile.TemporaryDirectory() as temporary, patch('config.PUBLICATION_RF_SETTINGS', small_grid):
            result = validation.run_nested_validation(X, y, groups, schema, temporary,
                families=('rf',), representations=('mi',), include_process_baseline=True,
                outer_splits=3, inner_splits=2)
            self.assertEqual(result['status'], 'completed')
            splits = json.loads((Path(temporary) / 'private_split_indices.json').read_text())
            seen = []
            for fold in splits['outer']:
                train, test = np.array(fold['train']), np.array(fold['test'])
                self.assertFalse(set(groups[train]) & set(groups[test]))
                seen.extend(test.tolist())
                for inner in fold['inner']:
                    a, b = np.array(inner['train']), np.array(inner['validation'])
                    self.assertFalse(set(groups[a]) & set(groups[b]))
                    self.assertTrue(set(a) | set(b) <= set(train))
            self.assertEqual(sorted(seen), list(range(len(X))))
            self.assertEqual(result['model_metrics']['rf_mi']['qwk']['estimable_folds'], 3)
            with patch.object(validation, '_make_pipeline', side_effect=AssertionError('unexpected repeated fitting')):
                second = validation.run_nested_validation(X, y, groups, schema, temporary,
                    families=('rf',), representations=('mi',), include_process_baseline=True,
                    outer_splits=3, inner_splits=2)
            self.assertEqual(result, second)
            changed = y.copy(); changed[0] = 1
            with self.assertRaisesRegex(ValueError, 'different inputs or code'):
                validation.run_nested_validation(X, changed, groups, schema, temporary,
                    families=('rf',), representations=('mi',), include_process_baseline=True,
                    outer_splits=3, inner_splits=2)

    def test_finite_pool_never_reselects_or_uses_hidden_outcomes(self):
        X, y, groups, schema = self.fixture()
        fit_indices = []
        acquire_counts = []
        class FixedRepresentation:
            def __getitem__(self, key): return self
            def fit(self, values, labels):
                fit_indices.append((values.copy(), labels.copy()))
                return self
            def transform(self, values): return np.nan_to_num(values)
        def acquired(method, observed, outcomes, pool, **kwargs):
            acquire_counts.append((len(observed), len(outcomes), len(pool)))
            return np.zeros(len(pool)), {'status':'degenerate_equal_priority'}
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(validation, '_make_pipeline', return_value=FixedRepresentation()), \
             patch.object(validation, '_acquire', side_effect=acquired):
            result = validation.run_pool_replay(X, y, groups, schema, temporary,
                seeds=(42,), initial_size=12, selections=4, representations=('mi',),
                methods=('published_lfbo', 'random'))
            initial = np.random.default_rng(42).choice(len(y), 12, replace=False)
            np.testing.assert_allclose(fit_indices[0][0], X[initial], equal_nan=True)
            np.testing.assert_array_equal(fit_indices[0][1], validation.score_categories(y[initial]))
            self.assertEqual(len(fit_indices), 1)
            rows = [json.loads(p.read_text()) for p in Path(temporary).glob('private_replay_*.json')]
            for row in rows:
                selected = row['selected_indices']
                self.assertEqual(len(set(selected)), 4)
                self.assertFalse(set(selected) & set(initial))
                self.assertEqual(row['hits'], int((y[selected] >= 7).sum()))
            self.assertEqual(acquire_counts[:4], [(12, 12, 42), (13, 13, 41), (14, 14, 40), (15, 15, 39)])
            self.assertEqual(result['summaries']['mi']['published_lfbo']['degenerate_equal_priority_steps'], 4)


if __name__ == '__main__':
    unittest.main()
