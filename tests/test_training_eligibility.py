"""Synthetic tests for the fixed recorded-graph training eligibility policy."""
import copy
import unittest

import numpy as np
import pandas as pd

from scientific_contracts import parse_molecular_graph
from training_eligibility import training_eligibility_view


# Small synthetic encodings exercise the policy without experimental records.
UNSUPPORTED_BF4 = "F[B](F)(F)F[Rh](Cl)(N(C)(C)C)"
VALID_PRECURSOR = "[Rh]Cl"
UNRELATED_BAD_VALENCE = "FC(F)(F)(F)F"


class TrainingEligibilityTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({
            "experiment_id": ["synthetic-a", "synthetic-b", "synthetic-c"],
            "smiles_precursor": [VALID_PRECURSOR, UNSUPPORTED_BF4, VALID_PRECURSOR],
            "smiles_linker_1": ["CCO", "CCO", "CCO"],
            "smiles_linker_2": [None, None, None],
            "smiles_modulator": ["CCN", "CCN", "CCN"],
            "equivalents": [1., 1., 1.],
            "pxrd_score": [0., 8., 9.],
            "total_solvent_volume_ml": [2., 2., np.nan],
            "solvent_1": ["SYNTHETIC_A", "SYNTHETIC_A", None],
        }, index=[8, 3, 17])

    def test_narrow_exclusion_preserves_raw_columns_values_order_and_index(self):
        frame = self.frame()
        original = frame.copy(deep=True)
        eligible, receipt = training_eligibility_view(frame)
        pd.testing.assert_frame_equal(frame, original)
        pd.testing.assert_frame_equal(eligible, original.iloc[[0, 2]])
        self.assertEqual(receipt["source_records"], 3)
        self.assertEqual(receipt["eligible_records"], 2)
        self.assertEqual(receipt["excluded_records"], 1)
        self.assertEqual(receipt["source_row_indices"], [0, 2])
        self.assertEqual(receipt["eligible_experiment_ids"], ["synthetic-a", "synthetic-c"])
        self.assertEqual(receipt["exclusions"][0]["source_row_index"], 1)
        self.assertEqual(receipt["exclusions"][0]["experiment_id"], "synthetic-b")
        self.assertFalse(receipt["selection_used_outcomes"])
        self.assertTrue(receipt["raw_records_preserved"])
        self.assertFalse(receipt["charges_or_bonds_inferred"])
        eligible.iloc[0, eligible.columns.get_loc("pxrd_score")] = 5.
        pd.testing.assert_frame_equal(frame, original)

    def test_selection_and_ledger_do_not_depend_on_any_outcome(self):
        frame = self.frame()
        _, before = training_eligibility_view(frame)
        frame["pxrd_score"] = [np.nan, 0., 2.]
        frame["pxrd_manual"] = ["revised", "revised", "revised"]
        _, after = training_eligibility_view(frame)
        self.assertEqual(before, after)
        del frame["pxrd_score"]
        _, without_outcomes = training_eligibility_view(frame)
        self.assertEqual(before, without_outcomes)

    def test_current_valid_boron_charge_is_preserved_and_retained(self):
        frame = self.frame()
        frame.loc[3, "smiles_precursor"] = "[B-](F)(F)(F)F.[Rh]"
        original = frame.copy(deep=True)
        eligible, receipt = training_eligibility_view(frame)
        pd.testing.assert_frame_equal(eligible, original)
        self.assertEqual(receipt["excluded_records"], 0)

    def test_unrelated_invalid_graph_is_not_quarantined(self):
        for molecule in (UNRELATED_BAD_VALENCE, "broken-smiles", "F[B](F)(F)F",
                         "F[B](F)(F)F[Rh]." + UNRELATED_BAD_VALENCE,
                         "F[B](F)(F)F[Rh].F[B](F)(F)F[Rh]"):
            with self.subTest(molecule=molecule):
                frame = self.frame()
                frame.loc[3, "smiles_precursor"] = molecule
                with self.assertRaisesRegex(ValueError, "outside the supported eligibility policy"):
                    training_eligibility_view(frame)

    def test_known_precursor_defect_does_not_hide_another_invalid_role(self):
        for column in ("smiles_linker_1", "smiles_linker_2", "smiles_modulator"):
            with self.subTest(column=column):
                frame = self.frame()
                frame.loc[3, column] = UNRELATED_BAD_VALENCE
                with self.assertRaisesRegex(ValueError, "outside the supported eligibility policy"):
                    training_eligibility_view(frame)

    def test_unknown_solvent_and_process_values_do_not_exclude_records(self):
        frame = self.frame()
        for column in ("reaction_hours", "temperature_k", "solvent_1_fraction", "Mix_M0_Area"):
            frame[column] = np.nan
        eligible, receipt = training_eligibility_view(frame)
        self.assertIn("synthetic-c", eligible.experiment_id.tolist())
        self.assertTrue(pd.isna(eligible.loc[17, "total_solvent_volume_ml"]))
        self.assertIsNone(eligible.loc[17, "solvent_1"])
        self.assertEqual(receipt["excluded_records"], 1)

    def test_zero_dose_modulator_uses_existing_absence_policy(self):
        frame = self.frame()
        frame.loc[8, "smiles_modulator"] = "broken-recorded-unused-modulator"
        frame.loc[8, "equivalents"] = 0.
        eligible, _ = training_eligibility_view(frame)
        self.assertEqual(eligible.loc[8, "smiles_modulator"], "broken-recorded-unused-modulator")
        frame.loc[8, "umol_modulator"] = 1.
        with self.assertRaisesRegex(ValueError, "Conflicting free-modulator doses"):
            training_eligibility_view(frame)

    def test_input_identity_changes_ledger_but_outcomes_do_not(self):
        frame = self.frame()
        _, before = training_eligibility_view(frame)
        frame.loc[3, "smiles_linker_1"] = "CCCO"
        _, after = training_eligibility_view(frame)
        self.assertNotEqual(before["source_input_sha256"], after["source_input_sha256"])
        self.assertNotEqual(before["exclusions"][0]["record_input_sha256"],
                            after["exclusions"][0]["record_input_sha256"])
        self.assertEqual(before["eligible_input_sha256"], after["eligible_input_sha256"])

    def test_eligibility_does_not_repair_parser_or_returns_repaired_molecule(self):
        frame = self.frame()
        original = copy.deepcopy(frame)
        training_eligibility_view(frame)
        pd.testing.assert_frame_equal(frame, original)
        with self.assertRaisesRegex(ValueError, "Invalid valence"):
            parse_molecular_graph(UNSUPPORTED_BF4)

    def test_all_excluded_or_duplicate_identifiers_fail(self):
        frame = self.frame()
        frame["smiles_precursor"] = UNSUPPORTED_BF4
        with self.assertRaisesRegex(ValueError, "No training records"):
            training_eligibility_view(frame)
        frame = self.frame()
        frame.loc[3, "experiment_id"] = "synthetic-a"
        with self.assertRaisesRegex(ValueError, "Duplicate experiment"):
            training_eligibility_view(frame)


if __name__ == "__main__":
    unittest.main()
