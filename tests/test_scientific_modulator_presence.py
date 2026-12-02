"""Zero free-modulator dose must agree between observed and candidate paths."""
import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import feature_assembly as assembly
import featurization
from bo_featurize import _build_target_df_merged
from data_processing import build_inventory, merge_data, fix_missingness
from modulator_presence import (MODULATOR_PRESENCE_POLICY, effective_modulator_view,
                                resolve_modulator_presence)
from scientific_contracts import SCIENTIFIC_SCHEMA_VERSION, canonical_molecular_identity
from scientific_provenance import SCIENCE_VERSION, code_identity


class MemoryCache:
    def __init__(self): self.values = {}
    def get(self, namespace, key): return self.values.get((namespace, key))
    def set(self, namespace, key, value): self.values[(namespace, key)] = value


class FreeModulatorPresenceTests(unittest.TestCase):
    def test_known_zero_positive_and_unknown_dose_are_distinct(self):
        for field in ("equivalents", "umol_modulator", "modulator_umol", "mod_conc"):
            with self.subTest(field=field):
                self.assertEqual(resolve_modulator_presence({"smiles_modulator": "CO", field: 0.}),
                                 (None, "absent_explicit_zero"))
                self.assertEqual(resolve_modulator_presence({"smiles_modulator": "CO", field: 2.}),
                                 ("CO", "present_explicit_positive"))
        self.assertEqual(resolve_modulator_presence({"smiles_modulator": "CO", "equivalents": np.nan}),
                         ("CO", "identity_known_amount_unknown"))
        self.assertEqual(resolve_modulator_presence({"smiles_modulator": None}),
                         (None, "identity_and_amount_unknown"))

    def test_invalid_and_conflicting_doses_fail_before_any_fit(self):
        for values in ({"equivalents": -1}, {"equivalents": np.inf}, {"equivalents": "bad"},
                       {"equivalents": 0, "umol_modulator": 1},
                       {"equivalents": 2, "mod_conc": 0},
                       {"umol_modulator": 1, "modulator_umol": 0}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                resolve_modulator_presence({"smiles_modulator": "CO", **values})
        for identity in (None, "", "none", np.nan):
            with self.subTest(identity=identity), self.assertRaisesRegex(ValueError, "requires.*identity"):
                resolve_modulator_presence({"smiles_modulator": identity, "equivalents": 1})

    def test_raw_identity_preserved_but_never_resurrected_at_zero(self):
        frame = pd.DataFrame({"smiles_modulator": ["CO", "CO", "CO"],
                              "smiles_modulator_raw": ["CO"] * 3,
                              "smiles_modulator_canon": ["CO"] * 3,
                              "smiles_modulator_feat": ["CO"] * 3,
                              "equivalents": [0., 2., np.nan], "pxrd_score": [9, 0, 4]})
        original = frame.copy(deep=True)
        effective = effective_modulator_view(frame)
        self.assertIsNone(effective.loc[0, "smiles_modulator"])
        self.assertEqual(effective.loc[0, "smiles_modulator_raw"], "CO")
        self.assertEqual(effective.loc[0, "smiles_modulator_recorded"], "CO")
        for column in ("smiles_modulator_canon", "smiles_modulator_feat"):
            self.assertIsNone(effective.loc[0, column])
        pd.testing.assert_frame_equal(effective_modulator_view(effective), effective)
        _, fingerprints, dose, _, _ = assembly.build_fingerprint_features(effective)
        self.assertFalse(fingerprints[0].any())
        self.assertTrue(fingerprints[1].any())
        np.testing.assert_array_equal(fingerprints[1], fingerprints[2])
        np.testing.assert_equal(dose.ravel(), [0., 2., np.nan])
        pd.testing.assert_frame_equal(frame, original)

    def test_raw_alias_still_available_for_known_identity_with_unknown_dose(self):
        frame = pd.DataFrame({"smiles_modulator": [None], "smiles_modulator_raw": ["CO"],
                              "equivalents": [np.nan]})
        _, fingerprints, _, _, _ = assembly.build_fingerprint_features(frame)
        self.assertTrue(fingerprints[0].any())
        self.assertEqual(frame.loc[0, "free_modulator_presence"], "identity_known_amount_unknown")

    def test_zero_free_dose_retains_precursor_bound_same_ligand(self):
        ligand = "P(C)(C)C"
        canonical = canonical_molecular_identity(ligand)[0]
        frame = pd.DataFrame({"experiment_id": ["zero", "positive", "unknown"],
                              "smiles_precursor": ["[Cl-][Au+]<-P(C)(C)C"] * 3,
                              "smiles_modulator": [ligand] * 3,
                              "equivalents": [0., 4., np.nan],
                              "metal_over_linker_ratio": [0., 2., 2.]})
        original = frame.copy(deep=True)
        inventory = build_inventory(frame)
        np.testing.assert_equal(inventory["Total_" + canonical].to_numpy(), [1., 3., np.nan])
        np.testing.assert_equal(inventory["Total_[Cl-]"].to_numpy(), [1., 1., 1.])
        pd.testing.assert_frame_equal(frame, original)
        with self.assertRaisesRegex(ValueError, "positive precursor/linker ratio"):
            build_inventory(frame.iloc[[0]], strict_amounts=True)

    def test_drfp_and_standalone_reaction_do_not_include_zero_free_identity(self):
        frame = pd.DataFrame({"smiles_precursor": ["Cl[Au]P(C)(C)C"] * 3,
                              "smiles_linker_1": ["CCO"] * 3,
                              "smiles_modulator": ["CO", None, "CO"],
                              "smiles_modulator_canon": ["CO", None, "CO"],
                              "equivalents": [0., 0., 2.]})
        with patch("smiles_cache.get_smiles_cache", return_value=MemoryCache()):
            with contextlib.redirect_stdout(io.StringIO()):
                matrix, _ = assembly.build_drfp_block(frame)
        np.testing.assert_array_equal(matrix[0], matrix[1])
        self.assertFalse(np.array_equal(matrix[0], matrix[2]))
        self.assertEqual(featurization.make_rxn_smiles(frame.iloc[0]),
                         featurization.make_rxn_smiles(frame.iloc[1]))
        self.assertIn("Cl[Au]P(C)(C)C", featurization.make_rxn_smiles(frame.iloc[0]))

    def test_reaction_formatter_retains_canonical_preference_except_at_zero(self):
        row = {"smiles_linker_1": "C", "smiles_modulator": "unparseable nominal label",
               "smiles_modulator_canon": "CO", "equivalents": 2.}
        self.assertEqual(featurization.make_rxn_smiles(row), "C.CO>>")
        self.assertEqual(featurization.make_rxn_smiles({**row, "equivalents": np.nan}), "C.CO>>")
        self.assertEqual(featurization.make_rxn_smiles({**row, "equivalents": 0.}), "C>>")

    def test_candidate_zero_uses_same_policy_and_preserves_request(self):
        empty = pd.DataFrame(columns=["experiment_id", "smiles_modulator", "smiles_modulator_raw"])
        frame, inventory, _ = _build_target_df_merged("[Cl-][Au+]<-P(C)(C)C", "CCO", "CO", empty,
            pd.DataFrame(), process_values={"equivalents": 0., "metal_over_linker_ratio": 2.})
        self.assertIsNone(frame.loc[0, "smiles_modulator"])
        self.assertEqual(frame.loc[0, "smiles_modulator_recorded"], "CO")
        self.assertEqual(frame.loc[0, "free_modulator_presence"], "absent_explicit_zero")
        self.assertNotIn("Total_CO", inventory)
        self.assertEqual(inventory.loc[0, "Total_CP(C)C"], 1.)
        with self.assertRaisesRegex(ValueError, "Conflicting free-modulator"):
            _build_target_df_merged("[Au]", "CCO", "CO", empty, pd.DataFrame(),
                process_values={"equivalents": 0., "umol_modulator": 1., "metal_over_linker_ratio": 2.})

    def test_source_and_schema_identities_invalidate_old_artifacts(self):
        self.assertEqual(SCIENTIFIC_SCHEMA_VERSION, "compass-science-v2")
        self.assertEqual(SCIENCE_VERSION, "compass-science-v2")
        self.assertIn("modulator_presence.py", code_identity())
        with self.assertRaisesRegex(ValueError, "Unsupported raw feature schema"):
            assembly.assemble_features(pd.DataFrame({"experiment_id": ["x"]}),
                pd.DataFrame({"experiment_id": ["x"]}), schema={"schema_version": "compass-science-v1"})


class FullAssemblyPresenceTests(unittest.TestCase):
    def test_all_operative_blocks_subset_and_candidate_routes_agree(self):
        # Molecular descriptors, fingerprints, inventories and DRFP remain real.
        # Frozen network/large SOAP dependencies use deterministic stand-ins only
        # for this routing test; the historical integration uses real assets.
        frame = pd.DataFrame({"experiment_id": ["nominal-zero", "blank-zero", "positive", "unknown"],
            "smiles_precursor": ["Cl[Au]P(C)(C)C"] * 4,
            "smiles_linker_1": ["CCO"] * 4, "smiles_linker_2": [None] * 4,
            "smiles_modulator": ["CO", None, "CO", "CO"],
            "smiles_modulator_raw": ["CO", None, "CO", "CO"],
            "equivalents": [0., 0., 2., np.nan], "metal_over_linker_ratio": [2.] * 4,
            "temperature_k": [300.] * 4, "reaction_hours": [24.] * 4,
            "precursor_iupac_standardized": [None] * 4})
        original = frame.copy(deep=True)
        def metal(symbol):
            return {name: float(i) for i, name in enumerate(assembly._METAL_DESC_NAMES)}
        def bert(smiles):
            return np.array([np.ones(assembly.BERT_DIM) if isinstance(s, str) and s else
                             np.full(assembly.BERT_DIM, np.nan) for s in smiles])
        def assemble(source, schema=None):
            inv = build_inventory(source)
            merged = fix_missingness(merge_data(source, inv))
            return assembly.assemble_features(merged, inv, return_metadata=True, schema=schema)
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch("smiles_cache.get_smiles_cache", return_value=MemoryCache()))
            stack.enter_context(patch.object(assembly, "chemberta_batch", side_effect=bert))
            stack.enter_context(patch.object(assembly, "build_soap_block", side_effect=lambda data, col:
                (np.zeros((len(data), 3)), np.zeros((len(data), 3)), ["unused"] * 6)))
            stack.enter_context(patch.object(assembly, "get_tepid_value", side_effect=lambda smi:
                (2000., 0.) if smi else (np.nan, 1.)))
            stack.enter_context(patch.object(assembly, "get_phosphine_sterics", return_value=(np.nan, np.nan)))
            stack.enter_context(patch.object(featurization, "get_phosphine_sterics", return_value=(np.nan, np.nan)))
            stack.enter_context(patch.object(featurization, "get_metal_descriptors", side_effect=metal))
            stack.enter_context(patch.object(assembly, "get_metal_descriptors", side_effect=metal))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            full, schema = assemble(frame)
            np.testing.assert_array_equal(full[0][0], full[0][1])
            self.assertEqual(schema["free_modulator_presence_policy"], MODULATOR_PRESENCE_POLICY)
            self.assertEqual(schema["free_modulator_presence_counts"],
                             {"absent_explicit_zero": 2, "present_explicit_positive": 1,
                              "identity_known_amount_unknown": 1})
            self.assertFalse(np.array_equal(full[0][0], full[0][2], equal_nan=True))
            subset, _ = assemble(frame.iloc[[0]], schema)
            np.testing.assert_array_equal(subset[0][0], full[0][0])
            altered = frame.copy(deep=True)
            altered.loc[0, "smiles_modulator"] = "CN"
            altered.loc[0, "smiles_modulator_raw"] = "CN"
            altered["pxrd_score"] = [9, 0, 4, 7]
            alternate, _ = assemble(altered, schema)
            np.testing.assert_array_equal(alternate[0], full[0])
            target, inv, _ = _build_target_df_merged("Cl[Au]P(C)(C)C", "CCO", "CO", full[1],
                pd.DataFrame(), process_values={"equivalents": 0., "metal_over_linker_ratio": 2.,
                                               "temperature_k": 300., "reaction_hours": 24.})
            # Candidate zero amounts are explicitly known; match those three
            # input fields on the observed route before requiring exact equality.
            observed = frame.iloc[[0]].copy()
            for column in ("mod_conc", "umol_modulator", "modulator_umol"):
                observed[column] = 0.
            direct, _ = assemble(observed, schema)
            candidate, _ = assembly.assemble_features(target, inv, return_metadata=True, schema=schema)
            np.testing.assert_array_equal(candidate[0], direct[0])
        pd.testing.assert_frame_equal(frame, original)


if __name__ == "__main__":
    unittest.main()
