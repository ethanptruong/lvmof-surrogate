"""Keep acquisition progress markers faithful to the executed model path."""

from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import Mock

import numpy as np

from test_bounded_candidate_memory import repaired_namespace


class AcquisitionPhaseTests(unittest.TestCase):
    def setUp(self):
        self.observed = np.ones((20, 7))
        self.candidates = np.ones((29, 7))
        self.targets = np.arange(20) % 10

    def test_successful_fit_and_prediction_report_ordered_phases(self):
        acquisition = repaired_namespace()["LFBOAcquisition"](
            gamma=.15, adaptive_gamma=False, representation="raw")
        output = io.StringIO()
        with redirect_stdout(output):
            scores = acquisition.score(self.observed, self.targets, self.candidates)
        text = output.getvalue()
        self.assertEqual(scores.shape, (len(self.candidates),))
        self.assertIn("mode=lfbo observed_rows=20 positive_rows=2", text)
        self.assertIn("fallback_ei=0", text)
        self.assertLess(text.index("phase=acquisition_classifier_fit"),
                        text.index("phase=acquisition_classifier_predict"))



    def test_zero_utility_never_claims_classifier_fit_or_prediction(self):
        namespace = repaired_namespace()
        namespace["_bounded_empty"] = Mock(side_effect=AssertionError("Unexpected allocation"))
        acquisition = namespace["LFBOAcquisition"](gamma=.15)
        acquisition.clf.fit = Mock(side_effect=AssertionError("Unexpected fit"))
        output = io.StringIO()
        with redirect_stdout(output):
            actual = acquisition.score(self.observed, np.full(20, 9.), self.candidates)
        np.testing.assert_array_equal(actual, np.zeros(len(self.candidates)))
        namespace["_bounded_empty"].assert_not_called()
        acquisition.clf.fit.assert_not_called()
        self.assertIn("mode=lfbo observed_rows=20 positive_rows=0", output.getvalue())
        self.assertIn("fallback_ei=0", output.getvalue())
        self.assertNotIn("phase=acquisition_classifier", output.getvalue())

    def test_failed_fit_never_claims_prediction_started(self):
        acquisition = repaired_namespace()["LFBOAcquisition"](gamma=.15, representation="raw")
        acquisition.clf.fit = Mock(side_effect=RuntimeError("synthetic fit failure"))
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaisesRegex(RuntimeError, "synthetic fit failure"):
            acquisition.score(self.observed, self.targets, self.candidates)
        self.assertIn("phase=acquisition_classifier_fit", output.getvalue())
        self.assertNotIn("phase=acquisition_classifier_predict", output.getvalue())

    def test_disabled_ssl_never_claims_model_progress(self):
        acquisition = repaired_namespace()["LFBOSSLAcquisition"]()
        output = io.StringIO()
        with redirect_stdout(output), self.assertRaisesRegex(ValueError, "disabled"):
            acquisition.score(self.observed, self.targets, self.candidates)
        self.assertEqual(acquisition.metadata_["status"], "disabled")
        self.assertNotIn("phase=", output.getvalue())



if __name__ == "__main__":
    unittest.main()
