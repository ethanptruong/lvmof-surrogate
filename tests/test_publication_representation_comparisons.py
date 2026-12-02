"""Synthetic known answers for prospective, matched representation contrasts."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import publication_validation as validation
from tests import test_publication_validation_guards as guard_fixtures


class RepresentationComparisonTests(unittest.TestCase):
    def replay_rows(self, differences):
        rows = []
        for seed, difference in enumerate(differences):
            for representation, value in (("mi", 1.), ("cl_mi", None if difference is None else 1. + difference)):
                rows.append({"seed": seed, "representation": representation,
                    "method": "published_lfbo", "initial_pool_sha256": validation.digest_json([seed]),
                    "hidden_hit_count": 4, "hidden_pool_size": 10, "enrichment": value})
        return rows

    def replay(self, differences):
        return validation._replay_representation_comparisons(
            self.replay_rows(differences), tuple(range(len(differences))),
            ("mi", "cl_mi"), ("published_lfbo", "random"))[0]

    def test_replay_known_signflip_direction_and_separate_multiplicity_family(self):
        positive = self.replay([1.] * 10)
        negative = self.replay([-1.] * 10)
        for row in (positive, negative):
            self.assertEqual(row["pairs"], 10)
            self.assertEqual(row["exact_two_sided_signflip_p"], 2 / 1024)
            self.assertEqual(row["holm_adjusted_p"], row["exact_two_sided_signflip_p"])
            self.assertEqual(row["family"], "representation_effect_under_published_lfbo")
            self.assertEqual(row["family_comparisons"], 1)
            self.assertEqual(row["interpretation"], "nonsignificance_does_not_establish_equivalence")
            self.assertIn("conditional_on_the_frozen_record_pool", row["inference_contract"]["scope"])
            self.assertIn("zero_mean_alone_is_insufficient", row["inference_contract"]["not_implied"])
            self.assertIn("exchangeable", row["inference_contract"]["assumption"])
        self.assertEqual(positive["mean_enrichment_difference"], 1.)
        self.assertEqual(negative["mean_enrichment_difference"], -1.)
        self.assertEqual(positive["direction"], "positive_favors_cl_mi")
        self.assertEqual(positive["descriptive_paired_bootstrap_95_interval"], [1., 1.])
        self.assertEqual(self.replay([0.] * 10)["exact_two_sided_signflip_p"], 1.)

    def test_replay_unavailable_pairs_remain_in_total_count(self):
        row = self.replay([1., None, 0.])
        self.assertEqual(row["status"], "incomplete")
        self.assertEqual(row["pairs"], 2)
        self.assertEqual(row["total_seeds"], 3)
        self.assertEqual(row["mean_enrichment_difference"], .5)
        missing = self.replay([None] * 3)
        self.assertEqual(missing["status"], "unavailable")
        self.assertIsNone(missing["exact_two_sided_signflip_p"])
        self.assertIsNone(missing["holm_adjusted_p"])

    def test_replay_pairing_rejects_different_initial_pools_duplicate_or_missing_seeds(self):
        original = self.replay_rows([1., 1., 1.])
        cases = [original[:-1], original + [copy.deepcopy(original[0])]]
        changed_pool = copy.deepcopy(original); changed_pool[1]["initial_pool_sha256"] = "0" * 64
        cases.append(changed_pool)
        hidden = copy.deepcopy(original); hidden[1]["hidden_hit_count"] += 1
        cases.append(hidden)
        for rows in cases:
            with self.subTest(rows=len(rows)), self.assertRaises(ValueError):
                validation._replay_representation_comparisons(rows, (0, 1, 2),
                    ("mi", "cl_mi"), ("published_lfbo",))

    def test_nested_matched_differences_have_explicit_direction_and_no_fold_independence_claim(self):
        folds = {}
        for family in ("rf", "xgb"):
            for rep in ("mi", "cl_mi"):
                folds[f"{family}_{rep}"] = [{
                    "outer_fold": i, "train_rows": 20, "test_rows": 10,
                    "metrics": {"qwk": .2 + i * .1 + (.1 if rep == "cl_mi" else 0),
                                "mae": 2. - i * .1 - (.3 if rep == "cl_mi" else 0)},
                } for i in (2, 0, 1)]
        for task, expected, direction in (("ordinal", .1, "positive_favors_cl_mi"),
                                          ("raw_score", -.3, "negative_favors_cl_mi")):
            rows = validation._nested_representation_comparisons(folds, task, 3)
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertAlmostEqual(row["mean_difference"], expected)
                self.assertAlmostEqual(row["sd_difference"], 0.)
                self.assertEqual(row["direction"], direction)
                self.assertEqual(row["paired_folds"], 3)
                self.assertEqual(row["total_folds"], 3)
                self.assertIn("overlapping_training_folds_not_independent", row["inference_scope"])
                self.assertFalse(any("p_value" == key or key.endswith("_p") for key in row))
        folds["rf_cl_mi"][0]["metrics"]["qwk"] = None
        partial = validation._nested_representation_comparisons(folds, "ordinal", 3)[0]
        self.assertEqual(partial["paired_folds"], 2)
        self.assertEqual(partial["total_folds"], 3)
        self.assertEqual(partial["status"], "incomplete")
        folds["rf_cl_mi"][0]["test_rows"] += 1
        with self.assertRaises(ValueError):
            validation._nested_representation_comparisons(folds, "ordinal", 3)

    def test_real_replay_preserves_existing_primary_comparisons_and_adds_only_one_representation_contrast(self):
        class Representation:
            def __getitem__(self, key): return self
            def fit(self, X, y): return self
            def transform(self, X): return X
        X = np.arange(36, dtype=float).reshape(18, 2)
        scores = np.resize([0., 4., 8.], 18)
        schema = {"feature_names": ["a", "b"], "discrete_mask": np.zeros(2, bool)}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(validation, "_make_pipeline", return_value=Representation()), \
             patch.object(validation, "_acquire", side_effect=lambda method, observed, y, pool, **kw:
                          (np.zeros(len(pool)), {"status": "synthetic_equal_priority"})):
            result = validation.run_pool_replay(X, scores, np.arange(18), schema, directory,
                seeds=(42, 153, 264), initial_size=6, selections=3,
                representations=("mi", "cl_mi"), methods=("published_lfbo", "random"))
            primary = [row for row in result["comparisons"] if row["family"] == "primary"]
            self.assertEqual(len(primary), 2)
            self.assertEqual({row["representation"] for row in primary}, {"mi", "cl_mi"})
            expected = validation.holm_adjust([row["exact_two_sided_signflip_p"] for row in primary])
            np.testing.assert_array_equal([row["holm_adjusted_p"] for row in primary], expected)
            direct = result["representation_comparisons"]
            self.assertEqual(len(direct), 1)
            self.assertEqual(direct[0]["mean_enrichment_difference"], 0.)
            self.assertEqual(direct[0]["exact_two_sided_signflip_p"], 1.)
            cached = Path(directory) / "private_replay_cl_mi_published_lfbo_42.json"
            row = json.loads(cached.read_text()); row["initial_pool_sha256"] = "0" * 64
            cached.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "initial pool"):
                validation.run_pool_replay(X, scores, np.arange(18), schema, directory,
                    seeds=(42, 153, 264), initial_size=6, selections=3,
                    representations=("mi", "cl_mi"), methods=("published_lfbo", "random"))

    def test_v4_protocol_rejects_undeclared_contrast_or_training_policy_before_input_access(self):
        original = guard_fixtures.PublicationValidationGuardTests().protocol()
        self.assertEqual(original["protocol_version"], "compass-publication-corrections-v4")
        validation.validate_protocol(original)
        mutations = [
            ("contrastive_learning", "singleton_batch_policy", "drop_last"),
            ("contrastive_learning", "negative_category", 0),
            ("contrastive_learning", "epochs", 80),
            ("nested_validation", "representation_comparison", {**validation.NESTED_REPRESENTATION_COMPARISON, "inference_scope": "independent_t_test"}),
            ("nested_validation", "representations", ["cl_mi", "cl_only"]),
            ("pool_replay", "representations", ["mi", "cl_mi", "cl_only"]),
            ("pool_replay", "representation_comparison", {**validation.REPLAY_REPRESENTATION_COMPARISON, "method": "legacy_lfbo"}),
            ("pool_replay", "representation_comparison", {**validation.REPLAY_REPRESENTATION_COMPARISON, "multiplicity_family": "primary"}),
            ("pool_replay", "representation_comparison", {**validation.REPLAY_REPRESENTATION_COMPARISON, "paired_inference": {"null": "zero_mean_only"}}),
        ]
        for section, key, value in mutations:
            changed = copy.deepcopy(original); changed[section][key] = value
            with self.subTest(section=section, key=key), tempfile.TemporaryDirectory() as directory:
                p = Path(directory) / "protocol.json"; p.write_text(json.dumps(changed))
                with patch.object(validation, "file_digest", side_effect=AssertionError("No data read before protocol rejection")), \
                     patch.object(validation, "prepare_validation_inputs", side_effect=AssertionError("No model fit before protocol rejection")):
                    with self.assertRaises(ValueError):
                        validation.main(["--data-file", "not-read.xlsx", "--output-dir", str(Path(directory) / "out"),
                                         "--protocol", str(p), "--mode", "classification"])


if __name__ == "__main__":
    unittest.main()
