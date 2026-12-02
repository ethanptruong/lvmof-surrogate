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
        self.recovery = patch.object(bo_runner, "resume_pending_cancellations")
        self.recovery.start()
        self.addCleanup(self.recovery.stop)
        self.request = patch.object(bo_runner, "get_recommend_request", return_value=None)
        self.request.start()
        self.addCleanup(self.request.stop)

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


    def test_similarity_panel_separates_component_maxima_and_missing_roles(self):
        status = bo_runner.RunStatus(
            job_id="9" * 32, kind="recommend", running=False, phase="Done",
            result={"meta": {"similarity": {"fingerprint": {
                "radius": 2, "n_bits": 2048,
                "components": {
                    "linker": {"maximum_similarity": 1.},
                    "precursor": {"maximum_similarity": 1.},
                    "modulator": {"maximum_similarity": None},
                },
                "nearest_joint_match": {"components": {"linker": .25, "precursor": 1., "modulator": None}},
            }}}},
        )
        with patch.object(bo_runner, "load_job", return_value=status):
            app = self.page()
            app.query_params["job"] = status.job_id
            app.run()
            self.assertFalse(app.exception)
            table = next(item.value for item in app.dataframe if "Component" in item.value.columns)
            self.assertEqual(table.loc[0, "Independent maximum Tanimoto"], "1.000")
            self.assertEqual(table.loc[0, "At highest weighted fingerprint match"], "0.250")
            self.assertEqual(table.loc[2, "Independent maximum Tanimoto"], "Unavailable")
            self.assertEqual(table.loc[2, "At highest weighted fingerprint match"], "Unavailable")
            self.assertTrue(any("different training rows" in item.value for item in app.caption))
            self.assertTrue(any("radius 2, 2048 bits" in item.value for item in app.caption))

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
            self.assertNotIn("lfbo_ssl", acquisition.options)
            self.assertEqual(app.selectbox(key="rec_surrogate").value, "rf_mi")
            self.assertEqual(app.slider(key="rec_batch_size").value, 3)
            self.assertEqual(app.number_input(key="rec_duration").value, 72.0)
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
            self.assertEqual(start.call_args.kwargs["surrogate"], "rf_mi")
            self.assertEqual(start.call_args.kwargs["batch_size"], 3)
            # Streamlit AppTest versions return either the sole value or its
            # one-element list. Both must identify exactly this job.
            self.assertIn(app.query_params["job"], (status.job_id, [status.job_id]))
            self.assertTrue(app.button[0].disabled)
            app.run()
            start.assert_called_once()

    def test_stop_button_targets_current_job_then_disables_until_terminal(self):
        current = bo_runner.RunStatus(job_id="e" * 32, kind="recommend", running=True)
        pending = bo_runner.RunStatus(job_id=current.job_id, kind="recommend", running=True,
                                      cancel_requested=True, phase="Stopping calculation...")
        with patch.object(bo_runner, "load_job", return_value=current), \
             patch.object(bo_runner, "cancel_job", return_value=pending) as stop, \
             patch.object(bo_runner, "start_recommend") as start:
            app = self.page()
            app.query_params["job"] = current.job_id
            app.run()
            app.button(key=f"stop_{current.job_id}").click().run()
            self.assertFalse(app.exception)
            stop.assert_called_once_with(current.job_id)
            self.assertTrue(app.button(key=f"stop_{current.job_id}").disabled)
            self.assertEqual(app.status[0].label, "Stopping calculation...")
            pending.running = False
            pending.cancelled = True
            pending.phase = "Cancelled"
            pending.finished_at = time.time()
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.status[0].label, "Calculation cancelled")
            self.assertFalse(any(button.label == "Stop calculation" for button in app.button))
            self.assertIsNone(app.session_state["rec_csv"])
            start.assert_not_called()

    def test_recovery_restores_saved_inputs_and_keeps_subsequent_form_edits(self):
        current = bo_runner.RunStatus(job_id="f" * 32, kind="recommend", running=False,
                                      cancelled=True, phase="Cancelled")
        arguments = {"bo_linker": "CC", "bo_precursor": "[Au]", "bo_modulator": "P",
                     "bo_batch_size": 7, "bo_surrogate": "rf_mi", "bo_acquisition": "lfbo_ssl",
                     "bo_feasibility": True, "bo_observed_pairs": False, "bo_include_mlr": True}
        with patch.object(bo_runner, "load_job", return_value=current), \
             patch.object(bo_runner, "get_recommend_request", return_value=arguments), \
             patch.object(bo_runner, "start_recommend") as start:
            app = self.page()
            app.query_params["job"] = current.job_id
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.text_input(key="rec_linker").value, "CC")
            self.assertEqual(app.text_input(key="rec_precursor").value, "[Au]")
            self.assertEqual(app.text_input(key="rec_modulator").value, "P")
            self.assertEqual(app.slider(key="rec_batch_size").value, 7)
            self.assertEqual(app.selectbox(key="rec_surrogate").value, "rf_mi")
            self.assertEqual(app.selectbox(key="rec_acquisition").value, "lfbo_ssl")
            self.assertFalse(any(item.key == "rec_feasibility" for item in app.checkbox))
            self.assertFalse(app.checkbox(key="rec_observed_pairs").value)
            self.assertTrue(app.checkbox(key="rec_include_mlr").value)
            self.assertTrue(app.button[0].disabled)  # Historical SSL must not start a new request.
            app.selectbox(key="rec_acquisition").set_value("lfbo").run()
            self.assertEqual(app.selectbox(key="rec_acquisition").value, "lfbo")
            start.assert_not_called()

    def test_original_url_follows_valid_replacement_and_restores_lfbo(self):
        original = bo_runner.RunStatus(job_id="1" * 32, kind="recommend", running=False,
                                       cancelled=True, restarted_as="2" * 32)
        replacement = bo_runner.RunStatus(job_id="2" * 32, kind="recommend", running=True)
        statuses = {original.job_id: original, replacement.job_id: replacement}
        arguments = {"bo_linker": "C", "bo_precursor": "[Au]", "bo_batch_size": 4,
                     "bo_surrogate": "rf_mi", "bo_acquisition": "lfbo"}
        with patch.object(bo_runner, "load_job", side_effect=statuses.get), \
             patch.object(bo_runner, "get_recommend_request", return_value=arguments), \
             patch.object(bo_runner, "start_recommend") as start:
            app = self.page()
            app.query_params["job"] = original.job_id
            app.run()
            self.assertFalse(app.exception)
            self.assertIn(app.query_params["job"], (replacement.job_id, [replacement.job_id]))
            self.assertEqual(app.session_state["rec_status"].job_id, replacement.job_id)
            self.assertEqual(app.selectbox(key="rec_acquisition").value, "lfbo")
            self.assertEqual(app.slider(key="rec_batch_size").value, 4)
            self.assertTrue(app.button[0].disabled)
            start.assert_not_called()

    def test_invalid_or_cyclic_replacement_never_reruns_or_redirects(self):
        original = bo_runner.RunStatus(job_id="3" * 32, kind="recommend", running=False,
                                       cancelled=True, restarted_as="4" * 32)
        for replacement in (
            bo_runner.RunStatus(job_id="4" * 32, kind="retune"),
            bo_runner.RunStatus(job_id="4" * 32, kind="recommend", running=False,
                                cancelled=True, restarted_as=original.job_id),
        ):
            statuses = {original.job_id: original, replacement.job_id: replacement}
            with self.subTest(kind=replacement.kind), \
                 patch.object(bo_runner, "load_job", side_effect=statuses.get), \
                 patch.object(bo_runner, "get_recommend_request", return_value={}), \
                 patch.object(bo_runner, "start_recommend") as start:
                app = self.page()
                app.query_params["job"] = original.job_id
                app.run()
                self.assertFalse(app.exception)
                self.assertIn(app.query_params["job"], (original.job_id, [original.job_id]))
                self.assertEqual(app.status[0].label, "Calculation cancelled")
                start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
