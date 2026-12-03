"""Residual audit invariants on public synthetic molecular structures."""
from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from bo_core import NeighborhoodTemplateSelector, RegressionSurrogate
from recipe_contract import canonicalize_recipes


def recipe(**changes):
    values = dict(solvent_1="DMF", solvent_2="", phi_1=1., temperature_k=350.,
                  reaction_hours=72., equivalents=0., linker_conc=10.,
                  metal_over_linker_ratio=2., total_solvent_volume_ml=2.)
    values.update(changes)
    return pd.DataFrame([values])


class SimilarityComponentTests(unittest.TestCase):
    def selector(self, *, modulators=("", "O", "")):
        frame = pd.DataFrame({
            "smiles_linker_1": ["CC", "CCCC", "N"],
            "smiles_precursor": ["[Pt]", "[Pd]", "[Au]"],
            "smiles_modulator": list(modulators),
            "pxrd_score": [1., 8., 4.], "temperature_k": [320., 350., 370.],
        })
        return NeighborhoodTemplateSelector(
            frame, np.array([[1., 0.], [0., 1.], [1., 1.]]),
            ["Linker Morgan FP"] * 2, X_names=["linker_fp_0", "linker_fp_1"],
            top_k=3, min_similarity=0., fp_blend=.3,
        )

    def select(self, selector, modulator):
        return selector.select("CC", "[Pd]", {"temperature_k": (300., 400.)},
                               modulator, target_features=np.array([1., 0.]))

    def test_independent_maxima_are_distinct_from_the_shared_neighbor(self):
        selector = self.selector()
        targets = [selector._to_fp(value) for value in ("CC", "[Pd]", "O")]
        original_fp = selector._fp_similarity(*targets)
        original_combined = .3 * original_fp + .7 * np.clip(
            selector._feat_similarity(np.array([1., 0.])), 0., 1.)
        _, _, neighbors, reference = self.select(selector, "O")
        metadata = selector.metadata_["fingerprint"]
        self.assertEqual(reference, int(np.argmax(original_fp)))
        self.assertEqual(reference, 1)
        self.assertEqual(metadata["components"]["linker"]["maximum_similarity"], 1.)
        self.assertEqual(metadata["components"]["precursor"]["maximum_similarity"], 1.)
        self.assertLess(metadata["nearest_joint_match"]["components"]["linker"], 1.)
        self.assertEqual(metadata["nearest_joint_match"]["components"]["precursor"], 1.)
        self.assertEqual(metadata["maxima_scope"], "independent_rows_per_component")
        self.assertEqual(metadata["radius"], 2)
        self.assertEqual(metadata["n_bits"], 2048)
        self.assertEqual(metadata["weights"], {"linker": .35, "precursor": .55, "modulator": .1})
        np.testing.assert_array_equal(neighbors.sort_index()["fp_sim"], original_fp)
        np.testing.assert_array_equal(neighbors.sort_index()["combined_sim"], original_combined)
        self.assertEqual(list(neighbors.index), list(np.argsort(-original_combined)))
        json.dumps(metadata, allow_nan=False)

    def test_feature_maximum_uses_all_raw_cosines_before_neighbor_filtering(self):
        from unittest.mock import patch
        selector = self.selector()
        selector.top_k = 1
        raw_cosines = np.array([-.8, -.2, -.6])
        with patch.object(selector, "_feat_similarity", return_value=raw_cosines) as similarity:
            self.select(selector, "O")
        similarity.assert_called_once()
        self.assertEqual(selector.metadata_["max_feature_similarity"], -.2)
        self.assertEqual(selector.metadata_["similarity_reference"], "requested_target")

    def test_absent_target_is_unavailable_and_preserves_original_joint_weights(self):
        selector = self.selector()
        original = selector._fp_similarity(selector._to_fp("CC"), selector._to_fp("[Pd]"))
        _, _, neighbors, _ = self.select(selector, None)
        metadata = selector.metadata_["fingerprint"]
        self.assertEqual(metadata["components"]["modulator"], {
            "status": "target_absent", "maximum_similarity": None, "available_training_rows": 0})
        self.assertIsNone(metadata["nearest_joint_match"]["components"]["modulator"])
        self.assertTrue(neighbors["modulator_fp_sim"].isna().all())
        self.assertEqual(metadata["weights"]["modulator"], 0.)
        self.assertEqual(metadata["weights"]["linker"], .35 / (.35 + .55))
        np.testing.assert_array_equal(neighbors.sort_index()["fp_sim"], original)
        json.dumps(metadata, allow_nan=False)

    def test_missing_training_component_is_unavailable_instead_of_dissimilar(self):
        selector = self.selector(modulators=("", "", ""))
        _, _, neighbors, _ = self.select(selector, "O")
        metadata = selector.metadata_["fingerprint"]
        self.assertEqual(metadata["components"]["modulator"], {
            "status": "training_unavailable", "maximum_similarity": None, "available_training_rows": 0})
        self.assertIsNone(metadata["nearest_joint_match"]["components"]["modulator"])
        self.assertTrue(neighbors["modulator_fp_sim"].isna().all())
        self.assertEqual(metadata["missing_training_component_policy"], "zero_contribution_to_joint_score")
        json.dumps(metadata, allow_nan=False)


class ResidualRecipeAndCalibrationTests(unittest.TestCase):
    def test_positive_or_unknown_ternary_candidate_is_rejected(self):
        for fields in ({"solvent_3_fraction": .2}, {"solvent_3_volume_ml": .4}, {}):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "third-solvent"):
                canonicalize_recipes(recipe(solvent_3="ETOH", **fields), modulator_present=False)
        # A contradictory zero fraction does not hide a positive third volume.
        with self.assertRaisesRegex(ValueError, "third-solvent"):
            canonicalize_recipes(recipe(solvent_3="ETOH", solvent_3_fraction=0.,
                                         solvent_3_volume_ml=.4), modulator_present=False)

    def test_inactive_third_slot_is_cleared_without_changing_physical_identity(self):
        inactive = canonicalize_recipes(recipe(solvent_3="ETOH", solvent_3_fraction=0.,
                                               solvent_3_volume_ml=0.), modulator_present=False)
        baseline = canonicalize_recipes(recipe(), modulator_present=False)
        self.assertEqual(inactive.loc[0, "solvent_3"], "")
        self.assertEqual(inactive.loc[0, "solvent_3_volume_ml"], 0.)
        self.assertEqual(inactive.loc[0, "solvent_3_fraction"], 0.)
        self.assertEqual(inactive.loc[0, "recipe_id"], baseline.loc[0, "recipe_id"])

    def test_row_calibration_accepts_list_and_array_groups_identically(self):
        rng = np.random.RandomState(35)
        X = rng.normal(size=(40, 3))
        y = np.arange(40) % 10
        groups = np.repeat(np.arange(8), 5)
        def fitted(group_labels):
            pipe = Pipeline([("rf", RandomForestRegressor(n_estimators=12, max_depth=3, random_state=42))])
            return RegressionSurrogate(pipe, calibration_mode="row", calibration_folds=4).fit(
                X, y, groups=group_labels)
        array_model, list_model = fitted(groups), fitted(groups.tolist())
        self.assertEqual(list_model.calibration_, array_model.calibration_)
        self.assertEqual(list_model.calibration_["failed_folds"], 0)
        self.assertEqual(len(list_model.calibration_["folds"]), 4)
        self.assertEqual(list_model.calibration_["fold_error_types"], [])
        self.assertTrue(any(fold["overlapping_groups"] > 0 for fold in list_model.calibration_["folds"]))
        np.testing.assert_array_equal(list_model.predict(X)[0], array_model.predict(X)[0])
        np.testing.assert_array_equal(list_model.predict(X)[1], array_model.predict(X)[1])


if __name__ == "__main__":
    unittest.main()
