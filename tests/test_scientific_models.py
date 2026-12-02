import pickle
import unittest
import numpy as np
from sklearn.base import clone, is_classifier
from scientific_preprocessing import FoldPreprocessor
from models import (AdaptiveSelectKBest, TripletTrainer, build_publication_pipeline,
                    make_rf_regressor_pipe)


class ScientificModelTests(unittest.TestCase):
    def setUp(self):
        self.X = np.column_stack([np.arange(30), np.tile([0, 1], 15),
                                  np.arange(30) + 250., np.tile([np.nan, 1., 2.], 10)])
        self.schema = {'feature_names': ['chem', 'fp', 'proc_raw:temperature_k', 'unknown'],
                       'discrete_mask': np.array([False, True, False, False])}
        self.y = np.tile([0, 1, 2], 10)

    def test_fold_statistics_ignore_validation_values(self):
        train = np.array([[0., 0., 1., np.nan], [0., 1., 2., 5.], [0., 0., 3., 7.]])
        processor = clone(FoldPreprocessor(np.array([True, True, False, False]))).fit(train)
        np.testing.assert_array_equal(processor.discrete_mask_, [True, False, False, True])
        self.assertEqual(processor.statistics_[3], 6)
        result = processor.transform([[0., 1., 1000., np.nan]])
        self.assertTrue(np.isfinite(result).all())
        self.assertEqual(processor.statistics_[3], 6)
        self.assertGreater(result[0, 1], 100)
        self.assertEqual(result[0, -1], 1)
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(processor)).transform(train), processor.transform(train))

    def test_masks_fail_closed_instead_of_truncating(self):
        for mask in (None, np.array([True]), np.array([1, 0, 0, 0])):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                FoldPreprocessor(mask).fit(self.X)
        selector = AdaptiveSelectKBest(base_discrete_mask=np.array([True, False]))
        with self.assertRaises(ValueError):
            selector._disc_mask(1)

    def test_rank_selection_and_raw_score_regression_fit(self):
        y = np.linspace(0, 1, len(self.X))
        p = make_rf_regressor_pipe({'n_estimators': 4, 'max_depth': 3},
            discrete_mask=self.schema['discrete_mask'], target_mode='rank')
        fitted = clone(p).fit(self.X, y)
        self.assertTrue(np.isfinite(fitted.predict(self.X)).all())
        pickle.loads(pickle.dumps(fitted)).predict(self.X)
        raw = make_rf_regressor_pipe({'n_estimators': 4, 'max_depth': 3}, with_cl=True,
            discrete_mask=self.schema['discrete_mask'], target_mode='raw_score')
        raw.fit(self.X, self.y * 4)
        self.assertGreater(raw.named_steps['features'].cl_.n_training_updates_, 0)

    def test_small_batches_train_and_invalid_triplets_fail_explicitly(self):
        X = np.arange(60, dtype=float).reshape(12, 5)
        trainer = TripletTrainer(epochs=1, batch_size=128, target_mode='raw_score')
        trainer.fit(X, np.tile([0, 4, 8], 4))
        self.assertGreater(trainer.n_training_updates_, 0)
        with self.assertRaises(ValueError):
            trainer.fit(X, np.zeros(12))

    def test_publication_pipelines_clone_pickle_and_return_named_finite_features(self):
        for family in ('rf', 'xgb'):
            for representation in ('mi', 'cl_mi', 'cl_only', 'process_only'):
                with self.subTest(family=family, representation=representation):
                    p = build_publication_pipeline(family, representation, 'ordinal', 0, self.schema)
                    self.assertTrue(is_classifier(p))
                    p = clone(p).fit(self.X, self.y)
                    values = p[:-1].transform(self.X[:3])
                    self.assertTrue(np.isfinite(values).all())
                    names = p[:-1].get_feature_names_out(self.schema['feature_names'])
                    self.assertEqual(values.shape[1], len(names))
                    np.testing.assert_allclose(p.predict_proba(self.X).sum(axis=1), 1)
                    np.testing.assert_array_equal(pickle.loads(pickle.dumps(p)).predict(self.X), p.predict(self.X))

    def test_fitted_statistics_independent_of_later_holdout_transform(self):
        p = build_publication_pipeline('rf', 'mi', 'ordinal', 0, self.schema).fit(self.X, self.y)
        stage = p.named_steps['features']
        before = pickle.dumps(stage)
        p.predict(self.X * 10000)
        self.assertEqual(before, pickle.dumps(stage))

if __name__ == '__main__':
    unittest.main()
