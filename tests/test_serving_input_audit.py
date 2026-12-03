"""Synthetic checks for a read-only serving audit and its private boundary."""
from __future__ import annotations

import ast
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import audit_serving_inputs as audit


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = audit.extract_contract_source(ROOT / "data_processing.py")
NAMESPACE = {"pd": pd, "np": np}
exec(compile(CONTRACT, "<synthetic-contract>", "exec"), NAMESPACE)
canonicalize = NAMESPACE["canonicalize_solvent_components"]


def row(**changes):
    values = {"experiment_id": "SYNTHETIC-ONLY", "pxrd_score": 4,
              "solvent_1": "A", "solvent_2": "B", "solvent_3": None,
              "solvent_1_fraction": 0.25, "solvent_2_fraction": 0.75, "solvent_3_fraction": 0.0,
              "solvent_1_volume_ml": 0.5, "solvent_2_volume_ml": 1.5, "solvent_3_volume_ml": 0.0,
              "total_solvent_volume_ml": 2.0}
    return {**values, **changes}


def workbook(frame):
    buffer = io.BytesIO()
    frame.to_excel(buffer, index=False)
    return buffer.getvalue()


def request(run_id="100-1"):
    return {"run_id": run_id, "reference_run": audit.REFERENCE_RUN, "reference_attempt": audit.REFERENCE_ATTEMPT,
            "contract_source": CONTRACT, "predicate_source": inspect.getsource(audit.solvent_predicates),
            "contract_errors": audit.CONTRACT_ERRORS}


class PredicateTests(unittest.TestCase):
    def test_exact_contract_extracted_without_source_change(self):
        path = ROOT / "data_processing.py"
        before = path.read_bytes()
        node = next(n for n in ast.parse(before).body if isinstance(n, ast.FunctionDef) and n.name == "canonicalize_solvent_components")
        self.assertEqual(ast.dump(node, include_attributes=False), ast.dump(ast.parse(CONTRACT).body[0], include_attributes=False))
        self.assertEqual(path.read_bytes(), before)

    def test_contract_and_supplementary_failure_codes(self):
        cases = [
            (row(solvent_1_volume_ml="bad"), "quantity_not_numeric"),
            (row(solvent_1_volume_ml=-1.0), "quantity_invalid"),
            (row(solvent_1_volume_ml=float("inf")), "quantity_invalid"),
            (row(solvent_1_name="CONFLICT"), "identity_alias_conflict"),
            (row(solvent_1_fraction=1.1), "fraction_exceeds_one"),
            (row(solvent_1=None), "positive_quantity_without_identity"),
            (row(solvent_1_fraction=0.0), "zero_quantity_conflict"),
            (row(solvent_1_fraction=0.3), "fraction_sum_mismatch"),
            (row(solvent_1_volume_ml=0.6), "volume_sum_mismatch"),
            (row(solvent_1_volume_ml=0.6, solvent_2_volume_ml=1.4), "component_fraction_volume_mismatch"),
        ]
        for record, code in cases:
            with self.subTest(code=code):
                with self.assertRaises(ValueError) as captured:
                    canonicalize(pd.DataFrame([record]))
                self.assertEqual(audit.CONTRACT_ERRORS[str(captured.exception)], code)
                self.assertIn(code, audit.solvent_predicates(record, []) ["violations"])

    def test_duplicate_metadata_conflict_and_missing_propagation(self):
        value = row(solvent_2="A", solvent_1_density=1.0, solvent_2_density=2.0)
        with self.assertRaisesRegex(ValueError, "Duplicate solvent metadata"):
            canonicalize(pd.DataFrame([value]))
        self.assertIn("duplicate_metadata_conflict", audit.solvent_predicates(value, ["density"])["violations"])
        value = row(solvent_2="A", solvent_2_fraction=None, solvent_2_volume_ml=None)
        result = audit.solvent_predicates(value, [])
        self.assertFalse(result["fraction_sum_evaluable"])
        self.assertFalse(result["volume_sum_evaluable"])
        self.assertEqual(result["violations"], [])
        canonicalize(pd.DataFrame([value]))

    def test_zero_components_and_absence_rules(self):
        value = row(solvent_1_fraction=1.0, solvent_1_volume_ml=2.0,
                    solvent_2="IGNORED-ZERO", solvent_2_fraction=0.0, solvent_2_volume_ml=None)
        result = audit.solvent_predicates(value, [])
        self.assertEqual(result["retained_component_count"], 1)
        self.assertEqual(result["violations"], [])
        canonicalize(pd.DataFrame([value]))

    def test_all_independent_numeric_failures_are_retained(self):
        value = row(solvent_1_fraction=0.4, solvent_1_volume_ml=0.7)
        result = audit.solvent_predicates(value, [])
        self.assertTrue({"fraction_sum_mismatch", "volume_sum_mismatch", "component_fraction_volume_mismatch"} <= set(result["violations"]))

    def test_missing_is_not_a_numeric_pass_or_normalization(self):
        value = row(solvent_1_fraction=None, solvent_1_volume_ml=None, total_solvent_volume_ml=None)
        before = dict(value)
        result = audit.solvent_predicates(value, [])
        self.assertFalse(result["fraction_sum_evaluable"])
        self.assertFalse(result["volume_sum_evaluable"])
        self.assertEqual(value, before)
        canonicalize(pd.DataFrame([value]))

    def test_bad_quantity_does_not_hide_an_independent_sum_check(self):
        volume_check = audit.solvent_predicates(row(solvent_1_fraction="bad", solvent_1_volume_ml=0.7), [])
        self.assertFalse(volume_check["fraction_sum_evaluable"])
        self.assertTrue(volume_check["volume_sum_evaluable"])
        self.assertIn("volume_sum_mismatch", volume_check["violations"])
        fraction_check = audit.solvent_predicates(row(total_solvent_volume_ml="bad", solvent_1_fraction=0.4), [])
        self.assertTrue(fraction_check["fraction_sum_evaluable"])
        self.assertFalse(fraction_check["volume_sum_evaluable"])
        self.assertIn("fraction_sum_mismatch", fraction_check["violations"])

    def test_tolerances_match_numpy_reference_operand(self):
        for shift in (0.0, 0.5e-6, 2e-6, -0.5e-6, -2e-6):
            value = row(solvent_1_volume_ml=0.5 + shift, solvent_2_volume_ml=1.5 - shift)
            result = audit.solvent_predicates(value, [])
            expected = not (np.isclose(0.5, value["solvent_1_volume_ml"], rtol=1e-6, atol=1e-9)
                            and np.isclose(1.5, value["solvent_2_volume_ml"], rtol=1e-6, atol=1e-9))
            self.assertEqual("component_fraction_volume_mismatch" in result["violations"], expected)

    def test_canonicalization_changes_only_its_returned_copy(self):
        frame = pd.DataFrame([row(solvent_1="Z", solvent_2="A")])
        original = frame.copy(deep=True)
        transformed = canonicalize(frame)
        self.assertEqual(transformed.loc[0, "solvent_1"], "A")
        pd.testing.assert_frame_equal(frame, original)


class PrivateWorkbookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = pd.DataFrame([row(experiment_id=f"SYNTHETIC-{index:04}") for index in range(775)])
        cls.base_bytes = workbook(cls.frame)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="synthetic-serving-audit-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.active = self.root / "data/Experiments_with_Calculated_Properties_no_linker.xlsx"
        self.freeze = self.root / f"publication-validation/science-{audit.REFERENCE_RUN}-{audit.REFERENCE_ATTEMPT}/frozen-input.xlsx"
        for path in (self.active, self.freeze):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.base_bytes)
        self.inventory = self.freeze.with_name("inventory.json")
        self.inventory.write_text(json.dumps({"status": "inventory_complete", "rows": 775,
                                             "workbook_sha256": hashlib.sha256(self.base_bytes).hexdigest()}))

    def execute(self, payload=None):
        with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
            value = audit.remote_audit(payload or request(), str(self.root), require_mount=False)
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(stderr.getvalue(), "")
        return audit.sanitize_public(value)

    def receipt(self, run_id="100-1"):
        return json.loads((self.root / "input-audits" / run_id / "receipt.json").read_text())

    def test_every_row_read_sources_preserved_and_receipt_private(self):
        before = {path: (path.read_bytes(), path.stat().st_mtime_ns, stat.S_IMODE(path.stat().st_mode))
                  for path in (self.active, self.freeze, self.inventory)}
        result = self.execute()
        self.assertEqual(result["status"], "audit_complete")
        self.assertTrue(result["active_matches_freeze"])
        self.assertTrue(result["source_files_unchanged"])
        self.assertTrue(result["private_receipt_verified"])
        self.assertEqual(result["active"]["contract_passed_rows"], 775)
        self.assertEqual(result["frozen"]["contract_passed_rows"], 775)
        for path, values in before.items():
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns, stat.S_IMODE(path.stat().st_mode)), values)
        receipt = self.receipt()
        self.assertEqual(len(receipt["records"]["active"]), 775)
        self.assertEqual(len(receipt["records"]["frozen"]), 775)
        self.assertFalse(receipt["records_dropped"])
        self.assertFalse(receipt["records_normalized"])
        self.assertFalse(receipt["raw_outcomes_modified"])
        for path in (self.root / "input-audits", self.root / "input-audits/100-1"):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE((self.root / "input-audits/100-1/receipt.json").stat().st_mode), 0o600)

    def test_multiple_failure_rows_and_private_record_differences(self):
        frame = self.frame.copy()
        frame.loc[0, ["solvent_1_fraction", "solvent_1_volume_ml"]] = [0.4, 0.7]
        frame.loc[1, "solvent_1_volume_ml"] = 0.6
        frame.loc[2, "pxrd_score"] = 7
        self.active.write_bytes(workbook(frame))
        before = self.active.read_bytes()
        result = self.execute()
        self.assertEqual(result["status"], "audit_complete")
        self.assertFalse(result["active_matches_freeze"])
        self.assertEqual(result["active"]["contract_failed_rows"], 2)
        self.assertEqual(result["active"]["first_failure_counts"]["fraction_sum_mismatch"], 1)
        self.assertEqual(result["active"]["first_failure_counts"]["volume_sum_mismatch"], 1)
        self.assertEqual(result["active"]["supplementary_failure_counts"]["volume_sum_mismatch"], 2)
        self.assertEqual(result["comparison_counts"]["changed_rows"], 3)
        self.assertEqual(result["comparison_counts"]["solvent_changed_rows"], 2)
        self.assertEqual(result["comparison_counts"]["score_changed_rows"], 1)
        self.assertEqual(self.active.read_bytes(), before)
        private = json.dumps(self.receipt())
        public = json.dumps(result)
        self.assertIn("SYNTHETIC-0000", private)
        self.assertNotIn("SYNTHETIC", public)
        self.assertNotIn(hashlib.sha256(before).hexdigest(), public)
        self.assertNotIn("recorded_values", public)
        self.assertNotIn("/data/", public)

    def test_row_matching_does_not_assume_unchanged_order(self):
        self.active.write_bytes(workbook(self.frame.iloc[::-1]))
        result = self.execute()
        self.assertFalse(result["row_order_matches_freeze"])
        self.assertEqual(result["comparison_counts"]["matched_rows"], 775)
        self.assertEqual(result["comparison_counts"]["changed_rows"], 0)

    def test_duplicate_and_missing_ids_are_not_silently_matched(self):
        frame = self.frame.copy()
        frame.loc[1, "experiment_id"] = frame.loc[0, "experiment_id"]
        frame.loc[2, "experiment_id"] = None
        self.active.write_bytes(workbook(frame))
        result = self.execute()
        self.assertEqual(result["comparison_counts"]["active_ambiguous_id_rows"], 2)
        self.assertEqual(result["comparison_counts"]["active_missing_id_rows"], 1)
        self.assertEqual(result["comparison_counts"]["matched_rows"], 772)
        self.assertEqual(result["active"]["rows"], 775)
        self.assertEqual(len(self.receipt()["records"]["active"]), 775)

    def test_bad_reference_hash_fails_before_receipt_or_workbook_write(self):
        self.inventory.write_text(json.dumps({"status": "inventory_complete", "rows": 775, "workbook_sha256": "0" * 64}))
        before = self.active.read_bytes()
        result = self.execute()
        self.assertEqual(result, {"status": "audit_failed", "error_code": "reference_invalid"})
        self.assertFalse((self.root / "input-audits").exists())
        self.assertEqual(self.active.read_bytes(), before)

    def test_symlink_input_rejected(self):
        target = self.active.with_name("synthetic-target.xlsx")
        self.active.rename(target)
        self.active.symlink_to(target)
        result = self.execute()
        self.assertEqual(result["status"], "audit_failed")
        self.assertEqual(target.read_bytes(), self.base_bytes)
        self.assertFalse((self.root / "input-audits").exists())

    def test_existing_receipt_directory_is_not_overwritten(self):
        destination = self.root / "input-audits/100-1"
        destination.mkdir(parents=True, mode=0o700)
        destination.parent.chmod(0o700)
        marker = destination / "receipt.json"
        marker.write_bytes(b"existing-private-receipt")
        result = self.execute()
        self.assertEqual(result, {"status": "audit_failed", "error_code": "receipt_exists"})
        self.assertEqual(marker.read_bytes(), b"existing-private-receipt")

    def test_source_changes_during_audit_are_reported(self):
        original_read = pd.read_excel
        calls = 0

        def changed_source(*args, **kwargs):
            nonlocal calls
            result = original_read(*args, **kwargs)
            calls += 1
            if calls == 2:
                self.active.write_bytes(self.base_bytes + b"external-change")
            return result

        with patch("pandas.read_excel", side_effect=changed_source):
            result = self.execute()
        self.assertEqual(result["status"], "source_changed")
        self.assertFalse(result["source_files_unchanged"])
        self.assertTrue(result["private_receipt_verified"])

    def test_unknown_exception_text_stays_out_of_public_output(self):
        payload = request()
        payload["contract_source"] = "def canonicalize_solvent_components(df):\n    raise ValueError('SYNTHETIC-PRIVATE-TEXT')\n"
        result = self.execute(payload)
        self.assertEqual(result["status"], "audit_failed")
        self.assertEqual(result["active"]["first_failure_counts"]["unexpected_contract_exception"], 775)
        self.assertNotIn("SYNTHETIC-PRIVATE-TEXT", json.dumps(result))


class PublicBoundaryTests(unittest.TestCase):
    def test_sanitizer_rejects_strings_and_omits_extra_values(self):
        result = audit.sanitize_public({"status": "audit_failed", "error_code": "PRIVATE", "ids": ["PRIVATE"], "hash": "a" * 64})
        self.assertEqual(result, {"status": "audit_failed", "error_code": "audit_failed"})
        with self.assertRaises(ValueError):
            audit.sanitize_public({"status": "audit_failed", "source_files_unchanged": "PRIVATE"})
        with self.assertRaises(ValueError):
            audit.sanitize_public({"status": "audit_complete"})

    def test_api_operations_are_get_only_and_do_not_use_production_job_controls(self):
        machine = {"id": "synthetic-id", "state": "started", "config": {"mounts": [{"path": "/data", "volume": "synthetic-volume"}], "metadata": {}}}
        with patch.object(audit, "api", side_effect=[[machine], {"encrypted": True, "attached_machine_id": "synthetic-id"}]) as api_call, patch.object(audit, "ssh", return_value={"status": "audit_failed", "error_code": "reference_invalid"}) as ssh_call, patch.dict(os.environ, {"GITHUB_RUN_ID": "100", "GITHUB_RUN_ATTEMPT": "1"}):
            value = audit.run()
        self.assertEqual(value["error_code"], "reference_invalid")
        self.assertEqual([call.args[0] for call in api_call.call_args_list], ["GET", "GET"])
        self.assertIs(ssh_call.call_args.args[1], audit.remote_audit)
        self.assertEqual(ssh_call.call_args.kwargs, {"timeout": 180})
        payload = ssh_call.call_args.args[2]
        self.assertEqual(payload["contract_source"], CONTRACT)
        self.assertNotIn("secret", json.dumps(payload).lower())

    def test_main_never_prints_raw_exceptions(self):
        with patch.object(audit, "run", side_effect=RuntimeError("SYNTHETIC-PRIVATE-CREDENTIAL")), redirect_stdout(io.StringIO()) as output:
            code = audit.main(["--run"])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(output.getvalue()), {"status": "audit_failed", "error_code": "audit_failed"})

    def test_workflow_tests_before_secrets_and_has_no_promotion_steps(self):
        text = (ROOT / ".github/workflows/audit-serving-inputs.yml").read_text()
        self.assertLess(text.index("unittest discover"), text.index("secrets.FLY_API_TOKEN"))
        self.assertNotIn("upload-artifact", text)
        self.assertNotIn("deploy_compass.py --run", text)
        self.assertNotIn("sftp put", text)
        self.assertNotIn("flyctl deploy", text)


if __name__ == "__main__":
    unittest.main()
