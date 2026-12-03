"""Exercise the checked-in workflow gate before any Fly credential is exposed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = (ROOT / ".github/workflows/deploy-compass.yml").read_text()
START = "      - name: Select reviewed deployment path\n"
END = "      - name: Verify idle runtime and real browser pause on deployed Streamlit version\n"
BLOCK = WORKFLOW.split(START, 1)[1].split(END, 1)[0]
SCRIPT = textwrap.dedent(BLOCK.split("          python3 - <<'PY'\n", 1)[1].rsplit("          PY", 1)[0])


class DeploymentRoutingTests(unittest.TestCase):
    def run_selection(self, contents=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            if contents is not None:
                (root / "scripts").mkdir()
                (root / "scripts/compass-host-transition.json").write_text(contents)
            output = root / "outputs"
            env = {"PATH": os.environ["PATH"], "GITHUB_OUTPUT": str(output)}
            result = subprocess.run([sys.executable, "-I", "-c", SCRIPT], cwd=root, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
            return result.returncode, output.read_text() if output.exists() else ""

    def test_missing_or_explicitly_disabled_transition_selects_ordinary_deploy(self):
        for contents in (None, json.dumps({"enabled": False})):
            with self.subTest(contents=contents):
                self.assertEqual(self.run_selection(contents), (0, "in_place=true\n"))

    def test_enabled_transition_skips_ordinary_deploy(self):
        self.assertEqual(self.run_selection(json.dumps({"enabled": True})), (0, "in_place=false\n"))

    def test_invalid_or_ambiguous_transition_never_enables_ordinary_deploy(self):
        for contents in ("{", "[]", "{}", '{"enabled": "false"}', '{"enabled": 0}', '{"enabled": null}'):
            with self.subTest(contents=contents):
                status, output = self.run_selection(contents)
                self.assertNotEqual(status, 0)
                self.assertEqual(output, "")

    def test_expensive_browser_gate_and_fly_steps_all_require_ordinary_route(self):
        for title in ("Verify idle runtime and real browser pause on deployed Streamlit version",
                      "Install flyctl", "Build, validate isolated recommendation, and deploy enabled repair",
                      "Recover interrupted update and remove temporary resources"):
            block = WORKFLOW.split("      - name: " + title + "\n", 1)[1].split("      - name:", 1)[0]
            condition = next(line.strip() for line in block.splitlines() if line.strip().startswith("if:"))
            self.assertIn("steps.deployment_route.outputs.in_place == 'true'", condition)
            if title.startswith("Recover"):
                self.assertIn("always()", condition)
        self.assertLess(WORKFLOW.index(START), WORKFLOW.index("FLY_API_TOKEN:"))
        self.assertLess(WORKFLOW.index(START), WORKFLOW.index(END))


if __name__ == "__main__":
    unittest.main()
