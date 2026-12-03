"""Public-to-public repair tests using synthetic private image variants."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

from scripts import apply_compass_repair as repair


SCRIPT = Path(repair.__file__).resolve()


class PublicRepairTransformTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="public-repair-test-")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.live = self.base / "image"
        self.before = self.base / "public-before"
        self.after = self.base / "public-after"
        for directory in (self.live, self.before, self.after):
            directory.mkdir()

    def write(self, root, name, text):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
        return path

    def fixture(self, name, before, after, live=None):
        if before is not None:
            self.write(self.before, name, before)
        self.write(self.after, name, after)
        if live is not None or before is not None:
            self.write(self.live, name, before if live is None else live)

    def plan(self, *names):
        return {"schema_version": 2, "changed_paths": list(names)}

    def snapshot(self):
        entries = {}
        for path in sorted(self.live.rglob("*")):
            info = path.lstat()
            value = (info.st_mode, info.st_ino, info.st_mtime_ns)
            if path.is_symlink():
                value += (os.readlink(path),)
            elif path.is_file():
                value += (path.read_bytes(),)
            entries[str(path.relative_to(self.live))] = value
        return entries

    def assert_preflight_rejects(self, plan, errors=ValueError):
        before = self.snapshot()
        with self.assertRaises(errors):
            repair.apply_public_repair(self.live, self.before, self.after, plan)
        self.assertEqual(self.snapshot(), before)

    def earlier_valid_changes(self):
        self.fixture("a_first.py", "def first():\n    return 1\n", "def first():\n    return 2\n")
        self.fixture("new/package/worker.py", None, "def run():\n    return True\n")
        return ["a_first.py", "new/package/worker.py"]

    def test_deployment_files_require_exact_baseline_and_preserve_mode(self):
        shell_before = "#!/bin/sh\nexec streamlit run app.py\n"
        shell_after = "#!/bin/sh\nexec python -m app.services.idle_supervisor\n"
        self.fixture("docker-entrypoint.sh", shell_before, shell_after)
        self.fixture("fly.toml", '[env]\nPORT = "8501"\n',
                     '[env]\nPORT = "8501"\nCOMPASS_IDLE_TIMEOUT_SECONDS = "600"\n')
        (self.live / "docker-entrypoint.sh").chmod(0o750)
        result = repair.apply_public_repair(self.live, self.before, self.after,
                                           self.plan("docker-entrypoint.sh", "fly.toml"))
        self.assertEqual(result["changed_files"], 2)
        self.assertEqual((self.live / "docker-entrypoint.sh").read_text(), shell_after)
        self.assertEqual(stat.S_IMODE((self.live / "docker-entrypoint.sh").stat().st_mode), 0o750)

    def test_deployment_comment_punctuation_preserves_live_unchanged_comments(self):
        for name, before, after, live in (
            ("docker-entrypoint.sh", "#!/bin/sh\n# Public - description\n# 'safe'\nexec old\n",
             "#!/bin/sh\n# Public - description\n# 'safe'\nexec new\n",
             "#!/bin/sh\n# Public — description\n# ‘safe’\nexec old\n"),
            ("fly.toml", '# Wait 1-2 minutes\n# Old policy\nvalue = "old"\n',
             '# Wait 1-2 minutes\n# New policy\nvalue = "new"\n',
             '# Wait 1–2 minutes\n# Old policy\nvalue = "old"\n'),
        ):
            with self.subTest(name=name):
                self.fixture(name, before, after, live)
                repair.apply_public_repair(self.live, self.before, self.after, self.plan(name))
                expected = live.replace('exec old', 'exec new').replace('# Old policy', '# New policy').replace('value = "old"', 'value = "new"')
                self.assertEqual((self.live / name).read_text(), expected)

    def test_deployment_punctuation_exception_never_accepts_code_or_new_content(self):
        before = '#!/bin/sh\n# Public - comment\nprintf "old-value"\n'
        after = before.replace('"old-value"', '"new-value"')
        for live in (before.replace('old-value', 'old–value'),
                     before.replace('# Public - comment', '# Private — comment'),
                     before.replace('# Public - comment', '# Public … comment'),
                     before.replace('#!/bin/sh', '#!/bin/bash'),
                     before.replace('\n', '\r\n'), before + '# additional\n'):
            with self.subTest(live=live):
                self.fixture("docker-entrypoint.sh", before, after, live)
                self.assert_preflight_rejects(self.plan("docker-entrypoint.sh"))
        self.fixture("fly.toml", '# Public - comment\nvalue = "old-value"\n',
                     '# Public - comment\nvalue = "new-value"\n',
                     '# Public — comment\nvalue = "old–value"\n')
        self.assert_preflight_rejects(self.plan("fly.toml"))

    def test_comment_punctuation_exception_rejects_heredoc_and_multiline_contexts(self):
        for name, before in (
            ("docker-entrypoint.sh", '#!/bin/sh\ncat <<EOF\n# Public - comment\nEOF\n'),
            ("docker-entrypoint.sh", '#!/bin/sh\nprintf "line\n# Public - comment\n"\n'),
            ("fly.toml", 'value = """line\n# Public - comment\n"""\n'),
        ):
            with self.subTest(name=name, before=before):
                self.fixture(name, before, before, before.replace('Public -', 'Public —'))
                self.assert_preflight_rejects(self.plan(name))

    def test_failure_report_excludes_private_exception_details(self):
        self.assertEqual(repair.failure_report(ValueError("changed_private_deployment_file")),
                         {"status": "repair_failed", "code": "changed_private_deployment_file"})
        for error in (ValueError("PRIVATE SOURCE"), ValueError({"PRIVATE": "source"}),
                      RuntimeError("PRIVATE SOURCE"), FileNotFoundError("PRIVATE PATH")):
            self.assertNotIn("PRIVATE", json.dumps(repair.failure_report(error)))

    def test_private_deployment_edits_fail_before_any_source_writes(self):
        earlier = self.earlier_valid_changes()
        for name, before, after, live in (
            ("docker-entrypoint.sh", "#!/bin/sh\nexec old\n", "#!/bin/sh\nexec new\n",
             "#!/bin/sh\nexec private\n"),
            ("fly.toml", 'app = "public"\n', 'app = "updated"\n', 'app = "private"\n'),
        ):
            with self.subTest(name=name):
                self.fixture(name, before, after, live)
                self.assert_preflight_rejects(self.plan(*earlier, name))

    def test_invalid_shell_and_toml_fail_before_any_source_writes(self):
        earlier = self.earlier_valid_changes()
        for name, before, after in (
            ("docker-entrypoint.sh", "#!/bin/sh\nexec old\n", "#!/bin/sh\nif then\n"),
            ("fly.toml", 'app = "public"\n', '[env\n'),
        ):
            with self.subTest(name=name):
                self.fixture(name, before, after)
                self.assert_preflight_rejects(self.plan(*earlier, name))

    def test_deployment_overlay_rejects_new_or_unallowlisted_files(self):
        for name in ("docker-entrypoint.sh", "fly.toml", "Dockerfile", "requirements.txt", "app/fly.toml"):
            with self.subTest(name=name):
                self.fixture(name, None, "new file\n")
                self.assert_preflight_rejects(self.plan(name))

    def test_preserves_private_units_class_siblings_bytes_and_modes(self):
        before = '''import os

SETTING = 1

def score(values):
    """Public score description."""
    return sum(values)

def report():
    return "public report"

class Predictor:
    def predict(self, values):
        return sum(values)

    def sibling(self):
        return 1
'''
        after = before.replace("import os\n", "import os\nimport math\n")
        after = after.replace("return sum(values)", "return _sum(values)")
        after += '\n\ndef _sum(values):\n    return math.fsum(values)\n'
        private_report = '''def report():
    # Synthetic private content must remain byte-for-byte.
    return "private π report"
'''
        private_sibling = '''    def sibling(self):
        # Private method outside the repair scope.
        return 97
'''
        live = before.replace("import os\n", "import os\nimport decimal\n")
        live = live.replace("SETTING = 1", "SETTING = 97  # private setting")
        live = live.replace('def report():\n    return "public report"\n', private_report)
        live = live.replace('    def sibling(self):\n        return 1\n', private_sibling)
        live += '\n\ndef private_only():\n    return "private extension"\n'
        # The private code's CRLF endings must survive outside changed units.
        live = live.replace("\n", "\r\n")
        self.fixture("model.py", before, after, live)
        (self.live / "model.py").chmod(0o750)
        self.fixture("config.py", "LIMIT = 3\n", "LIMIT = 3\n", "LIMIT = 43  # private\n")
        self.fixture("new/package/worker.py", None, "def run():\n    return True\n")
        unchanged = self.snapshot()["config.py"]
        result = repair.apply_public_repair(
            self.live, self.before, self.after,
            self.plan("model.py", "new/package/worker.py"),
        )
        self.assertEqual(result["changed_files"], 2)
        payload = (self.live / "model.py").read_bytes()
        self.assertIn(private_report.replace("\n", "\r\n").encode(), payload)
        self.assertIn(private_sibling.replace("\n", "\r\n").encode(), payload)
        self.assertIn(b"SETTING = 97  # private setting\r\n", payload)
        self.assertIn(b"import decimal\r\n", payload)
        self.assertIn(b'def private_only():\r\n    return "private extension"\r\n', payload)
        namespace = {}
        exec(compile(payload, "model.py", "exec"), namespace)
        self.assertEqual(namespace["score"]([1, 2, 3]), 6)
        self.assertEqual(namespace["Predictor"]().predict([1, 2, 3]), 6)
        self.assertEqual(namespace["Predictor"]().sibling(), 97)
        self.assertEqual(namespace["private_only"](), "private extension")
        self.assertEqual(payload.count(b"def _sum("), 1)
        self.assertIn(b"import math", payload)
        self.assertEqual(stat.S_IMODE((self.live / "model.py").stat().st_mode), 0o750)
        self.assertEqual(self.snapshot()["config.py"], unchanged)
        self.assertEqual((self.live / "new/package/worker.py").read_bytes(), b"def run():\n    return True\n")

    def test_accepts_documentation_punctuation_and_diagnostic_print_differences(self):
        before = '''def score(values):
    """Public documentation."""
    total = 0
    for value in values:
        if value < 0:
            raise ValueError("input - value uses 'quotes'")
        total += value
    return total
'''
        after = before.replace("return total", "return float(total)")
        live = before.replace('"""Public documentation."""', '"""Private documentation differs."""')
        live = live.replace('"input - value uses \'quotes\'"', '"input — value uses ‘quotes’"')
        live = live.replace("    total = 0", '    print("diagnostic start", len(values))\n    total = 0')
        live = live.replace("        total += value", '        print("diagnostic value", value)\n        total += value')
        live = live.replace("def score(values):", "# private comment\ndef score(values):")
        result = repair.reconcile_source(live, before, after, "example.py")
        namespace = {}
        exec(compile(result, "example.py", "exec"), namespace)
        self.assertIsInstance(namespace["score"]([1, 2]), float)
        self.assertEqual(namespace["score"]([1, 2]), 3.0)
        self.assertNotIn("diagnostic start", result)

    def test_changed_target_calculation_signature_and_control_flow_fail_before_writes(self):
        earlier = self.earlier_valid_changes()
        before = "def score(values):\n    return sum(values)\n"
        after = "def score(values):\n    return float(sum(values))\n"
        variants = (
            "def score(values):\n    return sum(values) * 2\n",
            "def score(values, scale=2):\n    return sum(values)\n",
            "def score(values):\n    if values:\n        return sum(values)\n    return -1\n",
        )
        for live in variants:
            with self.subTest(variant=live):
                self.fixture("z_target.py", before, after, live)
                self.assert_preflight_rejects(self.plan(*earlier, "z_target.py"))

    def test_changed_target_class_method_fails_without_replacing_siblings(self):
        earlier = self.earlier_valid_changes()
        before = "class Model:\n    def score(self, x):\n        return x + 1\n\n    def sibling(self):\n        return 1\n"
        after = before.replace("return x + 1", "return float(x + 1)")
        live = before.replace("return x + 1", "return x + 97").replace("return 1", "return 33")
        self.fixture("z_target.py", before, after, live)
        self.assert_preflight_rejects(self.plan(*earlier, "z_target.py"))

    def test_print_argument_mutations_are_not_ignored_as_diagnostics(self):
        earlier = self.earlier_valid_changes()
        before = "def score(values):\n    return sum(values)\n"
        after = "def score(values):\n    return float(sum(values))\n"
        for argument in ("values.pop()", "values.append(7)", "(values := [])", "recompute(values)"):
            with self.subTest(argument=argument):
                live = f"def score(values):\n    print({argument})\n    return sum(values)\n"
                self.fixture("z_target.py", before, after, live)
                self.assert_preflight_rejects(self.plan(*earlier, "z_target.py"))

    def test_reviewed_class_header_change_requires_complete_baseline_match(self):
        before = "class Model(Base, Mixin):\n    def score(self, x):\n        return x + 1\n"
        after = before.replace("Model(Base, Mixin)", "Model(Mixin, Base)")
        live = before.replace("    def score", "    # A documentation-only difference.\n    def score")
        result = repair.reconcile_source(live, before, after, "model.py")
        self.assertIn("class Model(Mixin, Base):", result)
        self.assertIn("return x + 1", result)

        earlier = self.earlier_valid_changes()
        variants = (
            before.replace("return x + 1", "return x + 97"),
            before + "\n    def private_method(self):\n        return 97\n",
            before.replace("Model(Base, Mixin)", "Model(PrivateBase, Mixin)"),
            "@private_decorator\n" + before,
        )
        for variant in variants:
            with self.subTest(variant=variant):
                self.fixture("z_target.py", before, after, variant)
                self.assert_preflight_rejects(self.plan(*earlier, "z_target.py"))

    def test_crlf_reviewed_methods_remain_methods_after_roundtrip(self):
        before = "class Model:\n    def first(self):\n        return 1\n\n    def fit(self, x):\n        total = x + 1\n\n        return total\n"
        after = before.replace("total = x + 1", "total = x + 2")
        after += "\n    def predict(self, x):\n        result = x * 3\n\n        return result\n"
        after = after.replace("\n", "\r\n")
        for live in (before, before.replace("\n", "\r\n")):
            with self.subTest(crlf_live="\r\n" in live):
                public_result = repair.reconcile_source(live, before, after, "model.py")
                result = repair.reconcile_source(before, live, public_result, "model.py")
                namespace = {}
                exec(compile(result, "model.py", "exec"), namespace)
                model = namespace["Model"]()
                self.assertEqual(model.first(), 1)
                self.assertEqual(model.fit(2), 4)
                self.assertEqual(model.predict(2), 6)

    def test_syntax_failure_and_new_file_collision_fail_before_writes(self):
        earlier = self.earlier_valid_changes()
        before = "def score():\n    return 1\n"
        self.fixture("z_target.py", before, "def invalid(:\n")
        self.assert_preflight_rejects(self.plan(*earlier, "z_target.py"), (ValueError, SyntaxError))
        self.fixture("collision.py", None, "PUBLIC = 1\n", "PRIVATE = 97\n")
        self.assert_preflight_rejects(self.plan(*earlier, "collision.py"))

    def test_new_definition_does_not_overwrite_private_name_collision(self):
        earlier = self.earlier_valid_changes()
        before = "def score():\n    return 1\n"
        after = before + "\ndef new_helper():\n    return 2\n"
        live = before + "\ndef new_helper():\n    return 97\n"
        self.fixture("z_target.py", before, after, live)
        self.assert_preflight_rejects(self.plan(*earlier, "z_target.py"))

    def test_unsafe_and_duplicate_paths_fail_before_writes(self):
        earlier = self.earlier_valid_changes()
        self.assert_preflight_rejects(self.plan(*earlier, earlier[0]))
        for name in ("../escape.py", "/tmp/escape.py", "nested/../escape.py", "./escape.py", "nested//escape.py"):
            with self.subTest(name=name):
                self.assert_preflight_rejects(self.plan(*earlier, name))

    @unittest.skipUnless(hasattr(os, "symlink"), "requires symlinks")
    def test_live_source_parent_and_dangling_symlinks_fail_before_writes(self):
        earlier = self.earlier_valid_changes()
        outside = self.base / "outside"
        outside.mkdir()
        secret = outside / "source.py"
        secret.write_text("SYNTHETIC_PRIVATE = 97\n")
        (self.live / "linked.py").symlink_to(secret)
        (self.live / "parent").symlink_to(outside, target_is_directory=True)
        (self.live / "dangling.py").symlink_to(outside / "absent.py")
        for name in ("linked.py", "parent/new.py", "dangling.py"):
            with self.subTest(name=name):
                self.write(self.after, name, "PUBLIC = 1\n")
                self.assert_preflight_rejects(self.plan(*earlier, name))
        self.assertEqual(secret.read_text(), "SYNTHETIC_PRIVATE = 97\n")
        self.assertEqual([path.name for path in outside.iterdir()], ["source.py"])

    @unittest.skipUnless(hasattr(os, "symlink"), "requires symlinks")
    def test_public_template_symlinks_fail_before_writes(self):
        earlier = self.earlier_valid_changes()
        source = "def score():\n    return 1\n"
        target = "def score():\n    return 2\n"
        outside = self.base / "outside.py"
        for directory, contents in ((self.before, source), (self.after, target)):
            with self.subTest(template=directory.name):
                self.fixture("z_target.py", source, target)
                outside.write_text(contents)
                path = directory / "z_target.py"
                path.unlink()
                path.symlink_to(outside)
                self.assert_preflight_rejects(self.plan(*earlier, "z_target.py"))
                path.unlink()
                path.write_text(contents)

    def test_cli_failure_hides_private_source_and_paths(self):
        earlier = self.earlier_valid_changes()
        sentinel = "SYNTHETIC_PRIVATE_SENTINEL"
        self.fixture(
            "z_target.py", "def score():\n    return 1\n",
            "def score():\n    return 2\n",
            f"def score():\n    return '{sentinel}'\n",
        )
        plan_path = self.base / "plan.json"
        plan_path.write_text(json.dumps(self.plan(*earlier, "z_target.py")))
        before = self.snapshot()
        child = subprocess.run(
            [sys.executable, str(SCRIPT), str(self.live), str(self.before), str(self.after), str(plan_path)],
            capture_output=True, text=True, check=False, timeout=10,
        )
        self.assertNotEqual(child.returncode, 0)
        self.assertTrue(child.stdout.startswith(repair.BUILD_MARKER))
        self.assertEqual(json.loads(child.stdout[len(repair.BUILD_MARKER):]),
                         {"status": "repair_failed", "code": "changed_private_scope"})
        self.assertEqual(child.stderr, "")
        self.assertNotIn(sentinel, child.stdout + child.stderr)
        self.assertNotIn(str(self.live), child.stdout + child.stderr)
        self.assertEqual(self.snapshot(), before)


if __name__ == "__main__":
    unittest.main()
