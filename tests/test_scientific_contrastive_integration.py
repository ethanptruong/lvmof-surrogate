"""Real contrastive-training integration on synthetic inputs, not efficacy evidence."""
import copy
import json
import pickle
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from sklearn.base import clone

import models
import publication_validation as validation
from scientific_contracts import contrastive_labels


def synthetic_inputs(rows=90):
    rng = np.random.default_rng(519)
    scores = np.resize(np.array([0., 2., 3., 5., 6., 9.]), rows)
    missing = rng.normal(size=rows)
    missing[::7] = np.nan
    X = np.column_stack([
        np.arange(rows), np.arange(rows) % 2, np.arange(rows) % 3,
        rng.normal(size=rows), scores + rng.normal(size=rows),
        np.ones(rows), missing, np.full(rows, np.nan),
        300. + rng.uniform(0., 80., rows),
    ])
    schema = {
        "feature_names": ["row_marker", "binary", "count", "noise", "signal",
                          "constant", "missing", "unobserved", "proc_raw:temperature_k"],
        "discrete_mask": np.array([False, True, True, False, False, False, False, False, False]),
    }
    return X, scores, np.arange(rows) // 6, schema


class ContrastiveIntegrationTests(unittest.TestCase):
    def test_singleton_merge_preserves_every_sampler_draw_and_order(self):
        for balanced in (False, True):
            for rows in (3, 127, 128, 129, 130, 255, 256, 257, 258, 513):
                with self.subTest(balanced=balanced, rows=rows):
                    X = np.column_stack([np.arange(rows), np.arange(rows) + .5])
                    labels = np.resize([0, 1, 2], rows)
                    trainer = models.TripletTrainer(batch_size=128, balanced_batches=balanced)
                    raw = list(trainer._make_loader(X, labels))
                    batches = list(trainer._training_batches(trainer._make_loader(X, labels)))
                    np.testing.assert_array_equal(torch.cat([v[0] for v in raw]),
                                                  torch.cat([v[0] for v in batches]))
                    np.testing.assert_array_equal(torch.cat([v[1] for v in raw]),
                                                  torch.cat([v[1] for v in batches]))
                    self.assertEqual(sum(len(v[0]) for v in batches), rows)
                    self.assertTrue(all(len(v[0]) >= 2 for v in batches))
                    expected = [len(v[0]) for v in raw]
                    if len(expected) > 1 and expected[-1] == 1:
                        expected[-2] += 1
                        expected.pop()
                    self.assertEqual([len(v[0]) for v in batches], expected)

    def test_real_training_succeeds_on_batchnorm_boundary_sizes(self):
        rng = np.random.default_rng(7)
        for rows in (127, 128, 129, 130, 255, 256, 257, 258):
            with self.subTest(rows=rows):
                trainer = models.TripletTrainer(target_mode="raw_score", epochs=2,
                    batch_size=128, device="cpu", embedding_dim=64)
                trainer.fit(rng.normal(size=(rows, 5)), np.resize([0., 4., 8.], rows))
                self.assertGreater(trainer.n_training_updates_, 0)
                self.assertTrue(np.isfinite(trainer.loss_history_).all())
                self.assertEqual(trainer.batch_policy_,
                                 "merge_final_singleton_into_previous_batch_without_resampling")
                self.assertEqual(trainer.transform(np.zeros((2, 5))).shape, (2, 69))

    def test_real_publication_pipelines_train_named_mi_cl_mi_and_cl_only_features(self):
        X, scores, _, schema = synthetic_inputs()
        for task in ("ordinal", "raw_score"):
            target = contrastive_labels(scores, "raw_score") if task == "ordinal" else scores
            for family in ("rf", "xgb"):
                for representation in ("mi", "cl_mi", "cl_only"):
                    with self.subTest(task=task, family=family, representation=representation):
                        pipe = clone(models.build_publication_pipeline(
                            family, representation, task, 0, schema, random_state=19)).fit(X, target)
                        stage = pipe.named_steps["features"]
                        values = pipe[:-1].transform(X[:9])
                        names = pipe[:-1].get_feature_names_out(schema["feature_names"])
                        self.assertEqual(values.shape[1], len(names))
                        self.assertTrue(np.isfinite(values).all())
                        self.assertEqual(stage.preprocessor_.transform(X).shape[1], 8)
                        expected = {"mi": 8, "cl_mi": 72, "cl_only": 64}[representation]
                        self.assertEqual(values.shape[1], expected)
                        if representation == "mi":
                            self.assertIsNone(stage.cl_)
                        else:
                            trainer = stage.cl_
                            self.assertEqual(trainer.embedding_dim, 64)
                            self.assertEqual(trainer.hidden_dim, 128)
                            self.assertEqual(trainer.epochs, 8)
                            self.assertEqual(trainer.batch_size, 128)
                            self.assertEqual(trainer.negative_class, 1)
                            self.assertGreater(trainer.n_training_updates_, 0)
                            self.assertTrue(np.isfinite(trainer.loss_history_).all())
                            embedding = trainer._embed(stage.preprocessor_.transform(X[:9]))
                            np.testing.assert_allclose(np.linalg.norm(embedding, axis=1), 1., atol=2e-6)
                            self.assertEqual(np.count_nonzero([str(v).startswith("contrastive_") for v in names]), 64)
                        np.testing.assert_allclose(pickle.loads(pickle.dumps(pipe)).predict(X[:9]),
                                                   pipe.predict(X[:9]))

    def test_raw_score_categories_train_the_same_encoder_as_explicit_categories(self):
        rng = np.random.default_rng(21)
        X = rng.normal(size=(90, 7))
        raw = np.resize(np.arange(10, dtype=float), len(X))
        categories = np.repeat([0, 1, 2], [3, 3, 4])[raw.astype(int)]
        captured = []
        original = models.TripletTrainer._triplet_loss

        def traced(trainer, encoded, labels):
            captured.extend(labels.detach().cpu().numpy().tolist())
            return original(trainer, encoded, labels)

        with patch.object(models.TripletTrainer, "_triplet_loss", traced):
            a = models.TripletTrainer(epochs=2, device="cpu", target_mode="raw_score").fit(X, raw)
        b = models.TripletTrainer(epochs=2, device="cpu", target_mode="ordinal_classes").fit(X, categories)
        self.assertEqual(set(captured), {0, 1, 2})
        for name, value in a.encoder_.state_dict().items():
            torch.testing.assert_close(value, b.encoder_.state_dict()[name], rtol=0., atol=0.)
        np.testing.assert_array_equal(a.transform(X), b.transform(X))

    def test_triplet_objective_uses_category_two_anchors_and_category_one_negatives(self):
        trainer = models.TripletTrainer(negative_class=1, device="cpu")
        embedding = torch.eye(4, requires_grad=True)
        labels = torch.tensor([0, 1, 2, 2])
        captured = []
        original = torch.nn.TripletMarginLoss.forward

        def traced(loss, anchors, positives, negatives):
            captured.append((anchors.detach().clone(), positives.detach().clone(), negatives.detach().clone()))
            return original(loss, anchors, positives, negatives)

        with patch.object(torch.nn.TripletMarginLoss, "forward", traced):
            loss = trainer._triplet_loss(embedding, labels)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertEqual(len(captured), 1)
        anchors, positives, negatives = captured[0]
        self.assertEqual(set(anchors.argmax(dim=1).tolist()), {2, 3})
        self.assertEqual(set(positives.argmax(dim=1).tolist()), {2, 3})
        self.assertTrue(torch.all(anchors.argmax(dim=1) != positives.argmax(dim=1)))
        self.assertEqual(negatives.argmax(dim=1).tolist(), [1, 1])
        self.assertIsNone(trainer._triplet_loss(embedding[:3], torch.tensor([0, 1, 2])))
        self.assertIsNone(trainer._triplet_loss(embedding[:3], torch.tensor([0, 2, 2])))

    def test_frozen_cl_transform_does_not_learn_from_holdout_features_or_labels(self):
        X, scores, _, schema = synthetic_inputs()
        pipe = models.build_publication_pipeline("rf", "cl_mi", "raw_score", 0, schema).fit(X[:60], scores[:60])
        stage = pipe.named_steps["features"]
        before = pickle.dumps(stage)
        holdout = X[60:].copy()
        holdout[:, 0] += 100000.
        holdout[:, 3] -= 100000.
        holdout[:, 6] = np.nan
        pipe.predict(holdout)
        self.assertEqual(pickle.dumps(stage), before)
        self.assertFalse(stage.cl_.encoder_.training)
        self.assertEqual(stage.preprocessor_.statistics_[0], np.median(X[:60, 0]))

    def test_private_fold_diagnostics_count_zero_or_some_selected_cl_columns_without_refitting(self):
        X, scores, _, schema = synthetic_inputs()
        pipe = models.build_publication_pipeline("rf", "cl_mi", "raw_score", 0, schema).fit(X, scores)
        stage = pipe.named_steps["features"]
        for retained in (0, 5, 64):
            with self.subTest(retained=retained):
                # Exercise diagnostics on already fitted feature selections.
                # This local test fixture does not alter the algorithm's MI budget.
                selection = np.zeros(72, bool)
                selection[:8] = True
                selection[8:8 + retained] = True
                stage.selector_._selected_mask = selection
                before = pickle.dumps(stage)
                with patch.object(models.TripletTrainer, "fit", side_effect=AssertionError("Diagnostics must not fit")):
                    diagnostic = validation._fitted_representation_diagnostics(pipe, X, scores)
                self.assertEqual(pickle.dumps(stage), before)
                self.assertEqual(diagnostic["input_width"], 9)
                self.assertEqual(diagnostic["preprocessed_width"], 8)
                self.assertEqual(diagnostic["output_width"], 8 + retained)
                self.assertEqual(diagnostic["retained_cl_columns"], retained)
                self.assertGreater(diagnostic["optimizer_updates"], 0)
                self.assertEqual(diagnostic["training_category_counts"], {"0": 30, "1": 30, "2": 30})
                self.assertNotIn("feature_names", diagnostic)

    def test_real_nested_cl_fits_only_prespecified_inner_and_outer_training_rows(self):
        X, scores, groups, schema = synthetic_inputs(108)
        labels = validation.score_categories(scores)
        outer = validation._split_indices(labels, groups, 3, 42)
        allowed = {tuple(sorted(train.tolist())) for train, _ in outer}
        for i, (train, _) in enumerate(outer):
            inner = validation._split_indices(labels[train], groups[train], 2, 1042 + i)
            allowed.update(tuple(sorted(train[a].tolist())) for a, _ in inner)
        fits = []
        original = models.ScientificFeatureTransformer.fit

        def traced(stage, rows, target):
            ids = np.asarray(rows)[:, 0].astype(int)
            self.assertIn(tuple(sorted(ids.tolist())), allowed)
            np.testing.assert_array_equal(target, labels[ids])
            result = original(stage, rows, target)
            fits.append({"ids": tuple(sorted(ids.tolist())), "cl": stage.with_cl,
                         "mi": stage.select_mi, "updates": stage.cl_.n_training_updates_ if stage.cl_ else 0})
            return result

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(validation, "_settings", return_value=[{"n_estimators": 4, "max_depth": 3}]), \
             patch.object(models.ScientificFeatureTransformer, "fit", traced):
            result = validation.run_nested_validation(X, scores, groups, schema, directory,
                families=("rf",), representations=("mi", "cl_mi", "cl_only"), task="ordinal",
                outer_splits=3, inner_splits=2, include_process_baseline=False,
                select_serving_parameters=False)
            self.assertEqual(set(result["model_metrics"]), {"rf_mi", "rf_cl_mi", "rf_cl_only"})
            self.assertEqual(result["serving_parameters"], {})
            for representation in ("mi", "cl_mi", "cl_only"):
                tested = []
                for fold, (_, expected) in enumerate(outer):
                    saved = json.loads((Path(directory) / f"private_rf_{representation}_ordinal_fold_{fold}_predictions.json").read_text())
                    np.testing.assert_array_equal(saved["row_indices"], expected)
                    tested.extend(saved["row_indices"])
                    diagnostic = result["fold_results"][f"rf_{representation}"][fold]["representation_diagnostics"]
                    self.assertEqual(diagnostic["training_rows"], len(X) - len(expected))
                    self.assertEqual(sum(diagnostic["training_category_counts"].values()), diagnostic["training_rows"])
                    self.assertEqual(diagnostic["retained_cl_columns"], 0 if representation == "mi" else 64)
                self.assertEqual(sorted(tested), list(range(len(X))))
        self.assertTrue(any(row["cl"] and row["mi"] for row in fits))
        self.assertTrue(any(row["cl"] and not row["mi"] for row in fits))
        self.assertTrue(all(row["updates"] > 0 for row in fits if row["cl"]))

    def test_real_cl_replay_representation_fits_initial_rows_only_and_reuses_frozen_cache(self):
        X, scores, groups, schema = synthetic_inputs()
        seeds = (42, 153)
        allowed = {tuple(sorted(np.random.default_rng(seed).choice(len(X), 36, replace=False).tolist())) for seed in seeds}
        fits = []
        original = models.ScientificFeatureTransformer.fit

        def traced(stage, rows, target):
            ids = np.asarray(rows)[:, 0].astype(int)
            self.assertIn(tuple(sorted(ids.tolist())), allowed)
            np.testing.assert_array_equal(target, validation.score_categories(scores[ids]))
            result = original(stage, rows, target)
            fits.append(stage.with_cl)
            return result

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(models.ScientificFeatureTransformer, "fit", traced):
            first = validation.run_pool_replay(X, scores, groups, schema, directory,
                seeds=seeds, initial_size=36, selections=3, representations=("mi", "cl_mi"),
                methods=("published_lfbo", "random"))
            fit_count = len(fits)
            second = validation.run_pool_replay(X, scores, groups, schema, directory,
                seeds=seeds, initial_size=36, selections=3, representations=("mi", "cl_mi"),
                methods=("published_lfbo", "random"))
            self.assertEqual(first, second)
            self.assertEqual(len(fits), fit_count)
            self.assertEqual(sum(fits), len(seeds))
            for seed in seeds:
                raw = np.load(Path(directory) / f"private_representation_mi_{seed}.npy")
                augmented = np.load(Path(directory) / f"private_representation_cl_mi_{seed}.npy")
                self.assertEqual(augmented.shape, (len(X), raw.shape[1] + 64))
                for representation in ("mi", "cl_mi"):
                    row = json.loads((Path(directory) / f"private_replay_{representation}_published_lfbo_{seed}.json").read_text())
                    self.assertEqual(len(set(row["selected_indices"])), 3)

    def test_invalid_targets_or_impossible_triplets_fail_without_silent_embedding(self):
        X = np.random.default_rng(91).normal(size=(12, 5))
        invalid = (np.zeros(12), np.resize([0., 8.], 12),
                   np.r_[np.ones(11) * 4., 8.], np.resize([0., 4.5, 8.], 12),
                   np.resize([0., 4., 10.], 12), np.resize([0., 4., np.nan], 12))
        for target in invalid:
            with self.subTest(target=target.tolist()), self.assertRaises(ValueError):
                models.TripletTrainer(epochs=1, target_mode="raw_score", device="cpu").fit(X, target)
        trainer = models.TripletTrainer(epochs=1, target_mode="raw_score", device="cpu")
        self.assertEqual(list(trainer._training_batches([])), [])
        with self.assertRaises(ValueError):
            trainer.fit(np.empty((0, 5)), np.empty(0))
        with self.assertRaises(ValueError):
            models.TripletTrainer(batch_size=1, target_mode="raw_score").fit(X, np.resize([0., 4., 8.], 12))
        with patch.object(models.TripletTrainer, "_triplet_loss", return_value=None), self.assertRaisesRegex(ValueError, "no valid triplets"):
            trainer.fit(X, np.resize([0., 4., 8.], 12))


if __name__ == "__main__":
    unittest.main()
