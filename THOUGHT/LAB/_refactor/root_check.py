"""Catch new upward searches that accept an empty Lab .git mount."""
import ast
from collections import Counter
import os
import sys

from .repo_graph import LAB, git


def marker(expr):
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        last = expr.right
    elif isinstance(expr, ast.Call) and expr.args and isinstance(expr.func, ast.Attribute) \
            and expr.func.attr in ("join", "joinpath"):
        last = expr.args[-1]
    else:
        return False
    return isinstance(last, ast.Constant) and last.value == ".git"


def checks(source):
    if b".git" not in source:
        return []
    tree = ast.parse(source)
    findings = {}
    for loop in ast.walk(tree):
        if not isinstance(loop, (ast.For, ast.While, ast.GeneratorExp, ast.ListComp,
                                 ast.SetComp, ast.DictComp)):
            continue
        aliases = {n.targets[0].id for n in ast.walk(loop) if isinstance(n, ast.Assign)
                   and isinstance(n.targets[0], ast.Name) and marker(n.value)}
        for node in ast.walk(loop):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr not in ("exists", "is_dir", "isdir"):
                continue
            path = node.args[0] if node.args else node.func.value
            if marker(path) or (isinstance(path, ast.Name) and path.id in aliases):
                findings[node] = (node.lineno, ast.unparse(node))
    return sorted(findings.values())


def regressions():
    # Use blob IDs from the candidate index, including the old side of renames.
    raw = git("diff", "--cached", "--raw", "--no-abbrev", "-z", "-M",
              "--diff-filter=ACMRT", "--", str(LAB))
    rows = iter(raw.split(b"\0")[:-1])
    for row in rows:
        _, mode, old, new, status = row.split()
        path = next(rows)
        if status[:1] in (b"C", b"R"):
            path = next(rows)
        if not path.endswith(b".py") or mode not in (b"100644", b"100755") or old == new:
            continue
        try:
            current = checks(git("cat-file", "blob", new.decode()))
            previous = Counter()
            if current and status[:1] in (b"M", b"R"):
                previous.update(code for _, code in checks(git("cat-file", "blob", old.decode())))
        except (SyntaxError, ValueError) as error:
            yield f"{os.fsdecode(path)}: could not inspect root checks ({error})"
            continue
        for line, code in current:
            if previous[code]:
                previous[code] -= 1
            else:
                yield (f"{os.fsdecode(path)}:{line}: {code} accepts empty .git mounts. "
                       "Use _lib.env_paths.repo_root() for the AGS checkout.")


if __name__ == "__main__":
    if sys.argv[1:] != ["--staged"]:
        raise SystemExit("Usage: python -m _refactor.root_check --staged")
    errors = list(regressions())
    if errors:
        raise SystemExit("\n".join(errors))
