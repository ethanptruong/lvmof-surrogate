"""Exercise the real recommendation page without running the lab model."""

from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app.services import bo_runner


PAGE = Path(__file__).resolve().parents[1] / "app/pages/2_Recommend.py"


class RecommendPageTests(unittest.TestCase):
    def setUp(self):
        self.refresh = patch.object(bo_runner, "refresh_status", side_effect=lambda s: s)
        self.refresh.start()
        self.addCleanup(self.refresh.stop)

    def page(self):
        return AppTest.from_file(str(PAGE), default_timeout=10)

    def test_active_job_renders_without_blocking_or_restarting(self):
        status = bo_runner.RunStatus(
            job_id="a" * 32, kind="recommend", running=True,
            phase="Scoring candidates...", started_at=time.time() - 180,
        )
        with patch.object(bo_runner, "load_job", return_value=status), \
             patch.object(bo_runner, "start_recommend") as start:
            app = self.page()
            app.query_params["job"] = status.job_id
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(app.button[0].disabled)
            self.assertEqual(app.status[0].label, "Scoring candidates...")
            self.assertIsNone(app.session_state["rec_csv"])
            app.run()  # Reconnect/rerun must never submit another calculation.
            self.assertFalse(app.exception)
            start.assert_not_called()

    def test_completed_job_recovers_its_own_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "bo_recommendations_iter9.csv"
            csv_path.write_text("batch_rank,temperature_k,pxrd_predicted,uncertainty\n1,300,6.5,1.2\n")
            status = bo_runner.RunStatus(
                job_id="b" * 32, kind="recommend", running=False, phase="Done",
                result={"csv_path": str(csv_path), "meta": {}},
            )
            with patch.object(bo_runner, "load_job", return_value=status):
                app = self.page()
                app.query_params["job"] = status.job_id
                app.run()
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state["rec_csv"], str(csv_path))
                self.assertEqual(app.status[0].label, "Recommendations ready")
                self.assertTrue(any(h.value == "Recommendations" for h in app.subheader))

    def test_interrupted_job_shows_failure_without_results(self):
        status = bo_runner.RunStatus(
            job_id="c" * 32, kind="recommend", running=False,
            phase="Failed", error="Compute worker interrupted.",
        )
        with patch.object(bo_runner, "load_job", return_value=status):
            app = self.page()
            app.query_params["job"] = status.job_id
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.status[0].label, "Recommendation failed")
            self.assertIsNone(app.session_state["rec_csv"])
            self.assertTrue(any(e.value == status.error for e in app.error))

    def test_invalid_job_reference_does_not_start_work(self):
        with patch.object(bo_runner, "load_job", return_value=None), \
             patch.object(bo_runner, "start_recommend") as start:
            app = self.page()
            app.query_params["job"] = "invalid"
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(app.error)
            start.assert_not_called()

    def test_start_button_submits_once_and_persists_job_reference(self):
        status = bo_runner.RunStatus(
            job_id="d" * 32, kind="recommend", running=True,
            phase="Loading data...",
        )
        with patch.object(bo_runner, "start_recommend", return_value=status) as start:
            app = self.page().run()
            acquisition = next(item for item in app.selectbox
                               if item.label == "Acquisition function")
            self.assertEqual(acquisition.value, "lfbo")
            self.assertIn("lfbo_ssl", acquisition.options)
            app.text_input(key="rec_linker").set_value("C")
            app.text_input(key="rec_precursor").set_value("[Au]")
            app.run()
            self.assertFalse(app.button[0].disabled)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            start.assert_called_once()
            self.assertEqual(start.call_args.kwargs["linker_smiles"], "C")
            self.assertEqual(start.call_args.kwargs["precursor_smiles"], "[Au]")
            self.assertEqual(start.call_args.kwargs["acquisition"], "lfbo")
            self.assertEqual(app.query_params["job"], [status.job_id])
            self.assertTrue(app.button[0].disabled)
            app.run()
            start.assert_called_once()


if __name__ == "__main__":
    unittest.main()
