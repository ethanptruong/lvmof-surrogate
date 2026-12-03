"""Distinct synthesis runs retain their outcomes and share chemistry holdouts."""

import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from data_processing import canonical_chemistry_groups, load_data
from dimensionality import prepare_labels
from publication_validation import _split_indices, score_categories
from recipe_contract import physical_recipe_keys


class ScientificReplicateTests(unittest.TestCase):
    def row(self, identifier, score, linker="CCO"):
        return {"experiment_id": identifier, "smiles_precursor": "[Zn+2]",
                "smiles_linker_1": linker, "smiles_linker_2": None, "smiles_modulator": "",
                "solvent_1": "WATER", "solvent_1_fraction": 1.0, "solvent_1_volume_ml": 2.0,
                "solvent_2": "", "solvent_2_fraction": 0.0, "solvent_2_volume_ml": 0.0,
                "solvent_3": "", "solvent_3_fraction": 0.0, "solvent_3_volume_ml": 0.0,
                "total_solvent_volume_ml": 2.0, "temperature_k": 323.0, "reaction_hours": 72.0,
                "equivalents": 0.0, "metal_over_linker_ratio": 1.0,
                "linker_conc": 5.0, "pxrd_score": score}

    @contextlib.contextmanager
    def workbook(self):
        from app.services import data_writer

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "synthetic-experiments.xlsx"
            pd.DataFrame([self.row("synthesis-1", 8)]).to_excel(path, index=False)
            with patch.object(data_writer, "DATA_FILE", str(path)), \
                 patch.object(data_writer, "LOCK_PATH", str(path) + ".lock"), \
                 patch.object(data_writer, "BACKUP_DIR", str(root / "backups")), \
                 patch.dict(os.environ, {"COMPASS_JOB_DIR": str(root / "jobs")}), \
                 patch("cosmo_features.load_cosmo_index", return_value=({}, {}, {}, {})), \
                 contextlib.redirect_stdout(io.StringIO()):
                # Only external descriptor resources are unavailable in this
                # fixture. Real validation, locks, enrichment, backups and XLSX
                # atomic writes all run against the temporary workbook.
                yield path, data_writer

    def test_distinct_id_identical_recipe_keeps_both_outcomes_through_writer_and_loader(self):
        with self.workbook() as (path, writer):
            result = writer.append_row(self.row("synthesis-2", 2))
            self.assertEqual(result.n_rows_after, 2)
            self.assertTrue(Path(result.backup_path).is_file())
            loaded = load_data(str(path))
            self.assertEqual(loaded["experiment_id"].tolist(), ["synthesis-1", "synthesis-2"])
            self.assertEqual(loaded["pxrd_score"].tolist(), [8, 2])
            keys = physical_recipe_keys(loaded)
            self.assertEqual(keys[0], keys[1])
            X = np.array([[1.0, 323.0], [1.0, 323.0]])
            retained_X, scores, mask = prepare_labels(loaded, X)
            np.testing.assert_array_equal(retained_X, X)
            np.testing.assert_array_equal(scores, [8, 2])
            np.testing.assert_array_equal(mask, [True, True])

    def test_replicates_share_each_grouped_holdout_independently_of_their_scores(self):
        rows = []
        for group, linker in enumerate(("CCO", "CCN", "CCC", "CCCO", "CCCN", "CCCC")):
            rows.extend([self.row(f"synthesis-{group}-a", 9, linker),
                         self.row(f"synthesis-{group}-b", 0, linker)])
        frame = pd.DataFrame(rows)
        groups, keys = canonical_chemistry_groups(frame)
        changed = frame.assign(pxrd_score=9 - frame["pxrd_score"])
        other_groups, other_keys = canonical_chemistry_groups(changed)
        np.testing.assert_array_equal(groups, other_groups)
        self.assertEqual(keys, other_keys)
        self.assertEqual(len(set(groups)), 6)
        for first in range(0, len(frame), 2):
            self.assertEqual(groups[first], groups[first + 1])
        splits = _split_indices(score_categories(frame["pxrd_score"]), groups, 3, 42)
        held_out = []
        for train, test in splits:
            self.assertFalse(set(groups[train]) & set(groups[test]))
            held_out.extend(test.tolist())
            for first in range(0, len(frame), 2):
                self.assertEqual(first in test, first + 1 in test)
                self.assertEqual(first in train, first + 1 in train)
        self.assertEqual(sorted(held_out), list(range(len(frame))))

    def test_duplicate_identifier_is_rejected_without_replacing_the_previous_outcome(self):
        with self.workbook() as (path, writer):
            before = path.read_bytes()
            with self.assertRaisesRegex(writer.WriteError, "unique"):
                writer.append_row(self.row("synthesis-1", 9))
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(load_data(str(path))["pxrd_score"].tolist(), [8])
            invalid = path.with_name("duplicate-identifiers.xlsx")
            pd.DataFrame([self.row("same-id", 8), self.row("same-id", 2)]).to_excel(invalid, index=False)
            with self.assertRaisesRegex(ValueError, "Duplicate experiment identifiers"):
                load_data(str(invalid))


if __name__ == "__main__":
    unittest.main()
