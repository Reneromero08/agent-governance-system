#!/usr/bin/env python3
"""Fast, side-effect-free checks for staged Lab payload."""
from __future__ import annotations

import argparse
import ast
import io
import json
import subprocess
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

BOOTSTRAP_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(BOOTSTRAP_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(BOOTSTRAP_REPO_ROOT))

from CAPABILITY.TOOLS.utilities.lab_scope import (
    PathClass,
    ScopeViolation,
    classify_paths,
    parse_name_status_z,
    staged_paths,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
TARGET_PYTHON_VERSION = (3, 11)


@dataclass
class _FStringFrame:
    quote: str
    is_triple: bool
    brace_depth: int = 0
    paren_depth: int = 0
    in_format_spec: bool = False
    expr_start: tuple[int, int] | None = None

    @property
    def in_expr(self) -> bool:
        if self.in_format_spec:
            return self.brace_depth > 1
        return self.brace_depth > 0


def _quote_delimiter(token_text: str) -> str:
    stripped = token_text.lstrip("fFrRbBuUtT")
    if stripped.startswith(('"""', "'''")):
        return stripped[:3]
    return stripped[:1]


def _source_slice(lines: Sequence[str], start: tuple[int, int], end: tuple[int, int]) -> str:
    start_line, start_col = start
    end_line, end_col = end
    if start_line == end_line:
        return lines[start_line - 1][start_col:end_col]
    chunks = [lines[start_line - 1][start_col:]]
    chunks.extend(lines[start_line : end_line - 1])
    chunks.append(lines[end_line - 1][:end_col])
    return "".join(chunks)


def _check_python311_fstrings(text: str, filename: str) -> None:
    """Reject PEP 701 f-string constructs accepted by Python 3.12+ but rejected by Python 3.11."""
    fstring_start = getattr(tokenize, "FSTRING_START", None)
    fstring_end = getattr(tokenize, "FSTRING_END", None)
    if fstring_start is None or fstring_end is None:
        return

    lines = text.splitlines(keepends=True)
    stack: list[_FStringFrame] = []

    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        active_expr_frames = [frame for frame in stack if frame.in_expr]

        if tok.type == fstring_start:
            quote = _quote_delimiter(tok.string)
            for frame in active_expr_frames:
                if frame.quote in quote:
                    raise SyntaxError(
                        "f-string expression cannot reuse outer quote delimiter (Python 3.11)",
                        (filename, tok.start[0], tok.start[1] + 1, tok.line),
                    )
            stack.append(_FStringFrame(quote=quote, is_triple=len(quote) == 3))
            continue

        if tok.type == fstring_end:
            if stack:
                stack.pop()
            continue

        if not stack:
            continue

        top = stack[-1]

        if tok.type == tokenize.OP:
            if tok.string == "{":
                was_in_expr = top.in_expr
                top.brace_depth += 1
                if not was_in_expr and top.in_expr:
                    top.expr_start = tok.start
                continue
            if tok.string == "}":
                was_in_expr = top.in_expr
                top.brace_depth = max(0, top.brace_depth - 1)
                if top.brace_depth == 0:
                    top.in_format_spec = False
                if was_in_expr and not top.in_expr and top.expr_start is not None:
                    expr_src = _source_slice(lines, top.expr_start, tok.start)
                    if "\\" in expr_src:
                        raise SyntaxError(
                            "f-string expression part cannot include a backslash (Python 3.11)",
                            (filename, top.expr_start[0], top.expr_start[1] + 1, lines[top.expr_start[0] - 1]),
                        )
                    top.expr_start = None
                continue
            if top.in_expr:
                if tok.string in ("(", "["):
                    top.paren_depth += 1
                    continue
                if tok.string in (")", "]"):
                    top.paren_depth = max(0, top.paren_depth - 1)
                    continue
                if tok.string == ":" and top.brace_depth == 1 and top.paren_depth == 0 and not top.in_format_spec:
                    if top.expr_start is not None:
                        expr_src = _source_slice(lines, top.expr_start, tok.start)
                        if "\\" in expr_src:
                            raise SyntaxError(
                                "f-string expression part cannot include a backslash (Python 3.11)",
                                (filename, top.expr_start[0], top.expr_start[1] + 1, lines[top.expr_start[0] - 1]),
                            )
                        top.expr_start = None
                    top.in_format_spec = True
                    continue

        if not active_expr_frames:
            continue

        if tok.type == tokenize.COMMENT:
            raise SyntaxError(
                "f-string expression part cannot include '#' (Python 3.11)",
                (filename, tok.start[0], tok.start[1] + 1, tok.line),
            )
        if tok.type == tokenize.NL and any(not frame.is_triple for frame in active_expr_frames):
            raise SyntaxError(
                "f-string expression cannot span lines in non-triple-quoted f-string (Python 3.11)",
                (filename, tok.start[0], tok.start[1] + 1, tok.line),
            )
        if tok.type == tokenize.STRING:
            quote = _quote_delimiter(tok.string)
            for frame in active_expr_frames:
                if frame.quote in quote:
                    raise SyntaxError(
                        "f-string expression cannot reuse outer quote delimiter (Python 3.11)",
                        (filename, tok.start[0], tok.start[1] + 1, tok.line),
                    )


def check_python_syntax(
    text: str,
    filename: str,
    *,
    target_version: tuple[int, int] = TARGET_PYTHON_VERSION,
) -> None:
    """Validate Python source against the repository's CI target Python grammar."""
    ast.parse(text, filename=filename, feature_version=target_version)
    if sys.version_info >= (3, 12) and target_version < (3, 12):
        _check_python311_fstrings(text, filename)


def git_blob(path: str, revision: str | None = None) -> bytes | None:
    object_name = f":{path}" if revision is None else f"{revision}:{path}"
    result = subprocess.run(
        ["git", "show", object_name], cwd=REPO_ROOT, capture_output=True, check=False
    )
    # Deleted paths have no stage-zero blob and need no content validation.
    return result.stdout if result.returncode == 0 else None


def _non_r100_paths(raw: bytes) -> set[str]:
    """Return destination paths from `-z --name-status -M` excluding byte-identical R100 renames."""
    tokens = [t.decode("utf-8", errors="surrogateescape") for t in raw.split(b"\0") if t]
    out: set[str] = set()
    i = 0
    while i < len(tokens):
        status = tokens[i]
        i += 1
        if status.startswith(("R", "C")):
            if i + 1 >= len(tokens):
                break
            _old, new = tokens[i], tokens[i + 1]
            i += 2
            if status != "R100":
                out.add(new)
        else:
            if i >= len(tokens):
                break
            path = tokens[i]
            i += 1
            if not status.startswith("D"):
                out.add(path)
    return out


def check(
    paths: Sequence[str],
    *,
    revision: str | None = None,
    content_paths: set[str] | None = None,
) -> tuple[str, ...]:
    scope = classify_paths(paths)
    if scope.route != PathClass.LAB_PAYLOAD:
        raise ScopeViolation(
            f"focused Lab checks require LAB_PAYLOAD, got {scope.route.value if scope.route else 'EMPTY'}"
        )
    errors: list[str] = []
    for path in scope.paths[PathClass.LAB_PAYLOAD]:
        if content_paths is not None and path not in content_paths:
            continue
        if not (path.endswith(".py") or path.endswith(".json")):
            continue
        content = git_blob(path, revision)
        if content is None:
            continue
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            continue
        try:
            if path.endswith(".py"):
                check_python_syntax(text, filename=path)
            elif path.endswith(".json"):
                json.loads(text)
        except (SyntaxError, ValueError, tokenize.TokenError) as exc:
            errors.append(f"{path}: {exc}")
    return tuple(errors)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base")
    parser.add_argument("--head")
    args = parser.parse_args(argv)
    try:
        if bool(args.base) != bool(args.head):
            parser.error("--base and --head must be provided together")
        if args.base:
            result = subprocess.run(
                ["git", "diff", "--name-status", "-z", "--find-renames", f"{args.base}..{args.head}", "--"],
                cwd=REPO_ROOT,
                capture_output=True,
                check=False,
            )
            if result.returncode:
                raise ScopeViolation("cannot read requested Lab validation range")
            paths = parse_name_status_z(result.stdout)
            content_paths = _non_r100_paths(result.stdout)
            revision = args.head
        else:
            result = subprocess.run(
                ["git", "diff", "--cached", "--name-status", "-z", "--find-renames", "--"],
                cwd=REPO_ROOT,
                capture_output=True,
                check=False,
            )
            paths = staged_paths()
            content_paths = _non_r100_paths(result.stdout) if result.returncode == 0 else None
            revision = None
        if not paths:
            print("[LAB] No staged payload to check.")
            return 0
        errors = check(paths, revision=revision, content_paths=content_paths)
    except ScopeViolation as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if errors:
        print("[LAB] Focused staged checks failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    print(f"[LAB] Focused staged checks passed ({len(set(paths))} paths).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
