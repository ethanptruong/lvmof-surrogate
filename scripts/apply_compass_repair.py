"""Reconcile public repairs with a private image without publishing private inputs.

Only public baseline and repaired source are distributed. Source matching,
positions, private hashes, and merged output exist only inside the build.
Changed scientific definitions must match the public baseline semantically.
Unrelated private definitions and configuration remain in place.
"""
from __future__ import annotations

import ast
import copy
import difflib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import textwrap
import tomllib


PUNCTUATION = str.maketrans({"\u2013": "-", "\u2014": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
PURE_PRINT_CALLS = {"len", "str", "int", "float", "round", "sum", "min", "max", "sorted", "repr", "format", "type", "isinstance"}
PURE_PRINT_METHODS = {"to_string", "head", "tail", "item", "tolist", "round", "upper", "lower", "join", "strip", "keys", "values", "items", "get", "mean", "min", "max", "sum", "std", "median", "isfinite", "isnan", "percentile", "nanmean", "nanmedian"}
DEPLOYMENT_FILES = {"docker-entrypoint.sh", "fly.toml"}
BUILD_MARKER = "COMPASS_REPAIR_BUILD_V1 "
FAILURE_CODES = {
    "ambiguous_or_missing_public_scope", "changed_private_scope", "ambiguous_public_change",
    "changed_class_contract", "new_public_scope_collision", "overlapping_public_changes",
    "unsafe_source_path", "source_symlink_rejected", "unsupported_plan", "invalid_changed_paths",
    "changed_private_deployment_file", "unsupported_deployment_comment_context",
    "invalid_entrypoint_syntax", "new_public_file_collision",
}


def diagnostic_print(node):
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call) or not isinstance(node.value.func, ast.Name) or node.value.func.id != "print":
        return False
    for argument in list(node.value.args) + [item.value for item in node.value.keywords]:
        for child in ast.walk(argument):
            if isinstance(child, (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await, ast.Starred)):
                return False
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Name) and child.func.id in PURE_PRINT_CALLS:
                    continue
                if isinstance(child.func, ast.Attribute) and child.func.attr in PURE_PRINT_METHODS:
                    continue
                return False
    return True


class Canonical(ast.NodeTransformer):
    def __init__(self, diagnostics=True):
        self.diagnostics = diagnostics

    def generic_visit(self, node):
        node = super().generic_visit(node)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                node.body = node.body[1:]
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            node.value = node.value.translate(PUNCTUATION)
        return node

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "st" and node.func.attr in {"caption", "markdown", "warning", "error", "info", "success"}:
            for argument in node.args:
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                    argument.value = argument.value.replace('"', "'")
        return node

    def visit_Expr(self, node):
        if self.diagnostics and diagnostic_print(node):
            return None
        return self.generic_visit(node)


def canonical(node, diagnostics=True):
    transformed = Canonical(diagnostics).visit(copy.deepcopy(node))
    return "<diagnostic-print>" if transformed is None else ast.dump(transformed, include_attributes=False)


def body_without_doc(body):
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        return body[1:]
    return body


def key(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return type(node).__name__ + ":" + node.name
    if isinstance(node, ast.Assign):
        return "Assign:" + ":".join(ast.dump(target) for target in node.targets)
    if isinstance(node, ast.AnnAssign):
        return "AnnAssign:" + ast.dump(node.target)
    if isinstance(node, ast.If):
        return "If:" + canonical(node.test, False)
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        return "Call:" + canonical(node.value.func, False)
    return type(node).__name__ + ":" + canonical(node, False)


def node_start(node):
    decorators = getattr(node, "decorator_list", [])
    return min([node.lineno] + [decorator.lineno for decorator in decorators])


def reconcile_source(live: str, baseline: str, repaired: str, filename: str = "module.py") -> str:
    actual_tree, base_tree, new_tree = (ast.parse(source, filename=filename) for source in (live, baseline, repaired))
    if ast.dump(base_tree, include_attributes=False) == ast.dump(new_tree, include_attributes=False):
        return live
    # The pages and adapters have no private scientific extensions. A complete
    # semantic preflight keeps their numerous repeated UI calls unambiguous.
    if filename.startswith("app/") and canonical(actual_tree) == canonical(base_tree):
        result = repaired
        if "\r\n" in live and live.count("\n") == live.count("\r\n"):
            result = result.replace("\r\n", "\n").replace("\n", "\r\n")
        compile(result, filename, "exec")
        return result
    lines = live.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    public_lines = repaired.splitlines(keepends=True)
    newline = "\r\n" if "\r\n" in live and live.count("\n") == live.count("\r\n") else "\n"
    edits = []

    def public_text(node, indent):
        value = "".join(public_lines[node_start(node)-1:node.end_lineno])
        # Normalize before dedenting: otherwise a blank CRLF line contributes
        # a zero-indented carriage return and retains the original indentation.
        # Adding the target indent would silently nest a class method.
        value = textwrap.dedent(value.replace("\r\n", "\n"))
        value = textwrap.indent(value, " " * indent)
        return value.replace("\n", newline)

    def lookup(body, wanted, reference=None):
        matches = [node for node in body if key(node) == wanted]
        if len(matches) > 1 and reference is not None:
            matches = [node for node in matches if canonical(node, False) == canonical(reference, False)]
        if len(matches) != 1:
            raise ValueError("ambiguous_or_missing_public_scope")
        return matches[0]

    def reconcile_body(actual, old, new, indent):
        old, new, actual = map(body_without_doc, (old, new, actual))
        old_keys = [key(node) for node in old]
        new_keys = [key(node) for node in new]
        for base_node in old:
            ident = key(base_node)
            matches = [node for node in new if key(node) == ident]
            if len(matches) > 1:
                matches = [node for node in matches if canonical(node, False) == canonical(base_node, False)]
            if not matches:
                target = lookup(actual, ident, base_node)
                if canonical(target) != canonical(base_node):
                    raise ValueError("changed_private_scope")
                edits.append((offsets[node_start(target)-1], offsets[target.end_lineno], ""))
                continue
            if len(matches) != 1:
                raise ValueError("ambiguous_public_change")
            updated = matches[0]
            if ast.dump(base_node, include_attributes=False) == ast.dump(updated, include_attributes=False):
                continue
            target = lookup(actual, ident, base_node)
            if isinstance(base_node, ast.ClassDef) and isinstance(updated, ast.ClassDef) and isinstance(target, ast.ClassDef):
                headers = []
                for node in (base_node, updated, target):
                    header = copy.deepcopy(node); header.body = []
                    headers.append(canonical(header))
                if len(set(headers)) != 1:
                    # A reviewed base-class or decorator correction replaces
                    # the class only when the entire deployed definition
                    # matches the public baseline. Private methods, members,
                    # and header changes must still stop the repair.
                    if headers[0] != headers[1] and canonical(target) == canonical(base_node):
                        edits.append((offsets[node_start(target)-1], offsets[target.end_lineno], public_text(updated, target.col_offset)))
                        continue
                    raise ValueError("changed_class_contract")
                child_indent = next((item.col_offset for item in target.body if not isinstance(item, ast.Expr)), target.col_offset + 4)
                reconcile_body(target.body, base_node.body, updated.body, child_indent)
            else:
                if canonical(target) != canonical(base_node):
                    raise ValueError("changed_private_scope")
                edits.append((offsets[node_start(target)-1], offsets[target.end_lineno], public_text(updated, target.col_offset)))
        for index, updated in enumerate(new):
            ident = key(updated)
            if ident in old_keys:
                continue
            if any(key(node) == ident for node in actual):
                raise ValueError("new_public_scope_collision")
            following = next((node for node in new[index+1:] if key(node) in old_keys), None)
            if following is not None:
                original_anchor = lookup(old, key(following), following)
                anchor = lookup(actual, key(following), original_anchor)
                position = offsets[node_start(anchor)-1]
            elif actual:
                position = offsets[max(node.end_lineno for node in actual)]
            else:
                position = len(live)
            edits.append((position, position, newline + public_text(updated, indent).rstrip("\r\n") + newline + newline))

    reconcile_body(actual_tree.body, base_tree.body, new_tree.body, 0)
    edits.sort(key=lambda edit: (edit[0], edit[1] != edit[0]))
    previous, parts = 0, []
    for start, end, replacement in edits:
        if start < previous:
            raise ValueError("overlapping_public_changes")
        parts.extend((live[previous:start], replacement))
        previous = end
    parts.append(live[previous:])
    result = "".join(parts)
    compile(result, filename, "exec")
    return result


def safe_path(root: Path, name: str):
    if (root.is_symlink() or not isinstance(name, str)
            or (name not in DEPLOYMENT_FILES and not re.fullmatch(r"(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.py", name))
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError("unsafe_source_path")
    current = root
    for part in name.split("/"):
        current = current / part
        if current.is_symlink():
            raise ValueError("source_symlink_rejected")
    return current


def reconcile_deployment_source(live: str, baseline: str, repaired: str, name: str) -> str:
    """Preserve live comments while changing only reviewed deployment hunks.

    Public sanitization replaced typographic punctuation in full-line comments.
    Admit precisely that difference. Executable/configuration lines, shebangs,
    comment text, line counts, and line endings still require an exact match.
    """
    actual_lines, baseline_lines, updated_lines = (value.splitlines(keepends=True)
                                                  for value in (live, baseline, repaired))
    if name not in DEPLOYMENT_FILES or len(actual_lines) != len(baseline_lines):
        raise ValueError("changed_private_deployment_file")
    for actual, before in zip(actual_lines, baseline_lines):
        if actual == before:
            continue
        comment = before.lstrip(" \t")
        if (not comment.startswith("#") or comment.startswith("#!")
                or actual.translate(PUNCTUATION) != before):
            raise ValueError("changed_private_deployment_file")
    if live != baseline:
        # Do not treat text inside a heredoc or multiline string as comments.
        # Single-line code is already byte-identical; this lexical check is
        # an additional boundary on the narrow comment-punctuation exception.
        executable = "".join(line for line in baseline_lines if not line.lstrip(" \t").startswith("#"))
        if "<<" in executable or "'''" in executable or '\"\"\"' in executable:
            raise ValueError("unsupported_deployment_comment_context")
        if name == "docker-entrypoint.sh":
            if shlex.split(live, comments=True) != shlex.split(baseline, comments=True):
                raise ValueError("unsupported_deployment_comment_context")
        elif tomllib.loads(live) != tomllib.loads(baseline):
            raise ValueError("unsupported_deployment_comment_context")
    result = []
    for action, before_start, before_end, after_start, after_end in difflib.SequenceMatcher(
            a=baseline_lines, b=updated_lines, autojunk=False).get_opcodes():
        result.extend(actual_lines[before_start:before_end] if action == "equal"
                      else updated_lines[after_start:after_end])
    return "".join(result)


def apply_public_repair(root: Path, baseline_root: Path, repaired_root: Path, plan: dict):
    if plan.get("schema_version") != 2:
        raise ValueError("unsupported_plan")
    paths = plan.get("changed_paths")
    if not isinstance(paths, list) or not paths or len(paths) != len(set(paths)):
        raise ValueError("invalid_changed_paths")
    prepared = []
    for name in paths:
        actual = safe_path(root, name)
        baseline = safe_path(baseline_root, name)
        repaired = safe_path(repaired_root, name)
        public_after = repaired.read_bytes().decode("utf-8")
        if name in DEPLOYMENT_FILES:
            if not baseline.is_file() or not actual.is_file():
                raise ValueError("changed_private_deployment_file")
            result = reconcile_deployment_source(actual.read_bytes().decode("utf-8"),
                baseline.read_bytes().decode("utf-8"), public_after, name)
            mode = actual.stat().st_mode & 0o777
            if name == "fly.toml":
                tomllib.loads(result)
            else:
                checked = subprocess.run(["sh", "-n"], input=result.encode("utf-8"),
                                         capture_output=True, timeout=10, check=False)
                if checked.returncode:
                    raise ValueError("invalid_entrypoint_syntax")
        elif baseline.exists():
            before_bytes = actual.read_bytes()
            result = reconcile_source(before_bytes.decode("utf-8"), baseline.read_bytes().decode("utf-8"), public_after, name)
            mode = actual.stat().st_mode & 0o777
        else:
            if actual.exists():
                raise ValueError("new_public_file_collision")
            result, mode = public_after, 0o644
        if name not in DEPLOYMENT_FILES:
            compile(result, name, "exec")
        prepared.append((actual, result.encode("utf-8"), mode))
    for path, payload, mode in prepared:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".compass-public-repair-", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload); handle.flush(); os.fsync(handle.fileno()); os.fchmod(handle.fileno(), mode)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary): os.unlink(temporary)
    return {"changed_files": len(prepared)}


def failure_report(exc):
    """Return only fixed diagnostic codes, never exception/source text."""
    if isinstance(exc, ValueError) and exc.args and isinstance(exc.args[0], str) and exc.args[0] in FAILURE_CODES:
        code = exc.args[0]
    elif isinstance(exc, tomllib.TOMLDecodeError):
        code = "invalid_toml_syntax"
    elif isinstance(exc, SyntaxError):
        code = "invalid_python_syntax"
    elif isinstance(exc, FileNotFoundError):
        code = "source_file_missing"
    elif isinstance(exc, UnicodeError):
        code = "invalid_source_encoding"
    elif isinstance(exc, subprocess.TimeoutExpired):
        code = "entrypoint_syntax_check_timeout"
    else:
        code = "repair_exception"
    return {"status": "repair_failed", "code": code}


if __name__ == "__main__":
    try:
        if len(sys.argv) != 5:
            raise ValueError("usage")
        result = apply_public_repair(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), json.loads(Path(sys.argv[4]).read_text()))
        print(json.dumps({"status": "repair_verified", **result}, sort_keys=True))
    except Exception as exc:
        print(BUILD_MARKER + json.dumps(failure_report(exc), sort_keys=True), flush=True)
        raise SystemExit(1)
