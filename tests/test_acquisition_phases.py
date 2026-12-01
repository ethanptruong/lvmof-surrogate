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
        self.predictions = (np.linspace(0, 9, 29), np.ones(29))

    def test_successful_fit_and_prediction_report_ordered_phases(self):
        for name, mode in (("LFBOAcquisition", "lfbo"),
                           ("LFBOSSLAcquisition", "lfbo_ssl")):
            with self.subTest(mode=mode):
                namespace = repaired_namespace()
                acquisition = namespace[name](gamma=0.15)
                acquisition.clf.set_params(n_jobs=1)
                output = io.StringIO()
                with redirect_stdout(output):
                    scores = acquisition.score(
                        self.observed, self.targets, self.candidates,
                        surrogate=object(), predictions=self.predictions,
                    )
                text = output.getvalue()
                self.assertEqual(scores.shape, (len(self.candidates),))
                self.assertIn(f"mode={mode} observed_rows=20 positive_rows=4", text)
                self.assertIn("fallback_ei=0", text)
                self.assertLess(text.index("phase=acquisition_classifier_fit"),
                                text.index("phase=acquisition_classifier_predict"))
                if mode == "lfbo_ssl":
                    self.assertLess(text.index("phase=acquisition_matrix_prepare"),
                                    text.index("phase=acquisition_classifier_fit"))
                else:
                    self.assertNotIn("phase=acquisition_matrix_prepare", text)

    def test_degenerate_fallback_never_claims_classifier_fit_or_prediction(self):
        for name, mode in (("LFBOAcquisition", "lfbo"),
                           ("LFBOSSLAcquisition", "lfbo_ssl")):
            with self.subTest(mode=mode):
                namespace = repaired_namespace()
                namespace["_bounded_empty"] = Mock(side_effect=AssertionError("Unexpected allocation"))
                acquisition = namespace[name](gamma=0.15)
                acquisition.clf.fit = Mock(side_effect=AssertionError("Unexpected fit"))
                targets = np.array([0.0] * 18 + [7.0, 9.0])
                output = io.StringIO()
                with redirect_stdout(output):
                    actual = acquisition.score(
                        self.observed, targets, self.candidates,
                        surrogate=object(), predictions=self.predictions,
                    )
                expected = namespace["EIAcquisition"]().score(*self.predictions, targets.max())
                np.testing.assert_array_equal(actual, expected)
                namespace["_bounded_empty"].assert_not_called()
                acquisition.clf.fit.assert_not_called()
                self.assertIn(f"mode={mode} observed_rows=20 positive_rows=20", output.getvalue())
                self.assertIn("fallback_ei=1", output.getvalue())
                self.assertNotIn("phase=acquisition_classifier", output.getvalue())

    def test_failed_fit_never_claims_prediction_started(self):
        for name in ("LFBOAcquisition", "LFBOSSLAcquisition"):
            with self.subTest(name=name):
                acquisition = repaired_namespace()[name](gamma=0.15)
                acquisition.clf.fit = Mock(side_effect=RuntimeError("synthetic fit failure"))
                output = io.StringIO()
                with redirect_stdout(output), self.assertRaisesRegex(RuntimeError, "synthetic fit failure"):
                    acquisition.score(
                        self.observed, self.targets, self.candidates,
                        surrogate=object(), predictions=self.predictions,
                    )
                self.assertIn("phase=acquisition_classifier_fit", output.getvalue())
                self.assertNotIn("phase=acquisition_classifier_predict", output.getvalue())


if __name__ == "__main__":
    unittest.main()
