#!/usr/bin/env python3
"""Fail the build if placeholder code sneaks into the repo.

Mishkat's quality bar says: every feature listed is a feature that runs. This
script is how that is enforced mechanically, in pre-commit and in CI. It rejects

* ``TODO`` / ``FIXME`` / ``XXX`` / ``HACK`` markers,
* function or class bodies that are nothing but ``pass`` / ``...`` / a docstring,
  unless the function is an ``@abstractmethod`` or the class is an exception,
* commented-out code left behind in Python sources.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY_ROOTS = (ROOT / "src", ROOT / "scripts")
TS_ROOTS = (ROOT / "web" / "src",)

MARKER_RE = re.compile(r"\b(TODO|FIXME|XXX|HACK)\b")
# A comment that is really commented-out code: starts with a keyword or an
# assignment/call shape rather than prose.
COMMENTED_CODE_RE = re.compile(
    r"^\s*#\s*(?:"
    r"(?:from|import|return|if|for|while|def|class|elif|else:|try:|except|with|raise|assert|print)\b"
    r"|[A-Za-z_][A-Za-z0-9_.\[\]]*\s*=\s*[^=]"
    r"|[A-Za-z_][A-Za-z0-9_.]*\([^)]*\)\s*$"
    r")"
)


def _is_docstring(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def _is_placeholder_stmt(node: ast.stmt) -> bool:
    if isinstance(node, ast.Pass):
        return True
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and node.value.value is Ellipsis
    )


def _has_abstract_decorator(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for decorator in node.decorator_list:
        name = ""
        if isinstance(decorator, ast.Name):
            name = decorator.id
        elif isinstance(decorator, ast.Attribute):
            name = decorator.attr
        if name in {"abstractmethod", "abstractproperty", "overload"}:
            return True
    return False


def _is_exception_class(node: ast.ClassDef) -> bool:
    for base in node.bases:
        name = (
            base.id
            if isinstance(base, ast.Name)
            else base.attr
            if isinstance(base, ast.Attribute)
            else ""
        )
        if name.endswith(("Error", "Exception", "Warning")):
            return True
    return False


def _is_protocol_class(node: ast.ClassDef) -> bool:
    for base in node.bases:
        name = (
            base.id
            if isinstance(base, ast.Name)
            else base.attr
            if isinstance(base, ast.Attribute)
            else ""
        )
        if name == "Protocol":
            return True
    return False


def check_python_file(path: Path) -> list[str]:
    problems: list[str] = []
    text = path.read_text(encoding="utf-8")
    rel = path.relative_to(ROOT)

    for lineno, line in enumerate(text.splitlines(), start=1):
        if MARKER_RE.search(line) and "check_no_stubs" not in str(rel):
            problems.append(f"{rel}:{lineno}: placeholder marker — {line.strip()}")
        if COMMENTED_CODE_RE.match(line):
            problems.append(f"{rel}:{lineno}: commented-out code — {line.strip()}")

    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:  # a syntax error is itself a failure
        problems.append(f"{rel}:{exc.lineno}: syntax error — {exc.msg}")
        return problems

    protocol_bodies: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and _is_protocol_class(node):
            for child in ast.walk(node):
                if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                    protocol_bodies.add(id(child))

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            if _has_abstract_decorator(node) or id(node) in protocol_bodies:
                continue
            body = [stmt for stmt in node.body if not _is_docstring(stmt)]
            if not body or all(_is_placeholder_stmt(stmt) for stmt in body):
                problems.append(f"{rel}:{node.lineno}: stub function body — def {node.name}(...)")
        elif isinstance(node, ast.ClassDef) and not _is_exception_class(node):
            body = [stmt for stmt in node.body if not _is_docstring(stmt)]
            if body and all(_is_placeholder_stmt(stmt) for stmt in body):
                problems.append(f"{rel}:{node.lineno}: stub class body — class {node.name}")

    return problems


def check_ts_file(path: Path) -> list[str]:
    problems: list[str] = []
    rel = path.relative_to(ROOT)
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if MARKER_RE.search(line):
            problems.append(f"{rel}:{lineno}: placeholder marker — {line.strip()}")
    return problems


def main() -> int:
    problems: list[str] = []

    for root in PY_ROOTS:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            problems.extend(check_python_file(path))

    for root in TS_ROOTS:
        if not root.exists():
            continue
        for pattern in ("*.ts", "*.tsx"):
            for path in sorted(root.rglob(pattern)):
                problems.extend(check_ts_file(path))

    if problems:
        print(f"✗ {len(problems)} placeholder problem(s) found:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1

    print("✓ no stubs, TODOs, or commented-out code")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
