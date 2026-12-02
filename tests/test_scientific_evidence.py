import copy
import unittest

from app.services.evidence import evaluation_identity_matches


class EvidenceProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.current = {
            "data_sha256": "data", "code_sha256": "code",
            "environment": {"numpy": "2.0.2"},
            "external_resources": {"tep_model": {"sha256": "weights"}},
        }
        self.evidence = {"provenance": copy.deepcopy(self.current), "schema_sha256": "schema"}

    def test_same_source_does_not_hide_different_descriptor_weights_or_packages(self):
        self.assertTrue(all(evaluation_identity_matches(self.evidence, self.current, "schema").values()))
        for field, replacement, label in (
            ("external_resources", {"tep_model": {"sha256": "other-weights"}}, "Descriptor resources"),
            ("environment", {"numpy": "different"}, "Package environment"),
        ):
            with self.subTest(field=field):
                altered = {**self.current, field: replacement}
                checks = evaluation_identity_matches(self.evidence, altered, "schema")
                self.assertTrue(checks["Dataset content"])
                self.assertTrue(checks["Scientific code"])
                self.assertFalse(checks[label])

    def test_missing_evidence_is_never_reported_as_matching(self):
        self.assertFalse(any(evaluation_identity_matches({}, {}, None).values()))
        self.assertFalse(any(evaluation_identity_matches({}, self.current, "schema").values()))
        partial = {"provenance": {"data_sha256": "data", "code_sha256": "code"},
                   "schema_sha256": "schema"}
        checks = evaluation_identity_matches(partial, self.current, "schema")
        self.assertTrue(checks["Feature schema"])
        self.assertFalse(checks["Package environment"])
        self.assertFalse(checks["Descriptor resources"])


if __name__ == "__main__":
    unittest.main()
