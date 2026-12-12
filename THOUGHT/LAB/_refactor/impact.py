"""Show short paths from Lab consumers back to a changed file, on demand.

From THOUGHT/LAB:
  python3 -B _refactor/impact.py _lib/formula.py
  python3 -B _refactor/impact.py CAT_CAS/_lib/paths.py --calls resolve_path --db /path/to/agslab.db

The default follows static imports in current Python files, including untracked
work. Dynamic paths and custom loaders can escape detection. The optional
Codebase Memory mode checks the indexed source hashes along each call path.
Neither mode establishes that an unreferenced file is safe to remove.
"""
import argparse
import ast
from collections import deque
from contextlib import closing
import hashlib
import os
from pathlib import Path
import sqlite3
import subprocess
import warnings as diagnostic


LAB = Path(__file__).resolve().parents[1]


def imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, 0, node.lineno
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                yield node.module, node.level, node.lineno
            for alias in node.names:
                name = f"{node.module}.{alias.name}" if node.module else alias.name
                yield name, node.level, node.lineno
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            name = getattr(func, "id", None) or getattr(func, "attr", None)
            arg = node.args[0]
            if name not in ("import_module", "__import__") or not isinstance(arg, ast.Constant):
                continue
            if isinstance(arg.value, str):
                module = arg.value.lstrip(".")
                level = len(arg.value) - len(module)
                if not level or (len(node.args) > 1 and getattr(node.args[1], "id", None) == "__package__"):
                    yield module, level, node.lineno


def resolve(source, name, level, files):
    parts = name.split(".")
    if not all(p and p.replace("_", "").isalnum() for p in parts):
        return None
    roots = source.parents
    if level:
        roots = roots[level - 1:level]
    for root in roots:
        base = root.joinpath(*parts)
        for candidate in (base / "__init__.py", base.with_suffix(".py")):
            if candidate in files:
                return candidate
    return None


def live_imports(target, depth, warnings):
    data = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.py"],
        cwd=LAB,
    )
    files = {Path(os.fsdecode(s)) for s in data.split(b"\0") if s}
    if target not in files:
        raise ValueError("Choose a non-ignored Python file or provide --calls and --db")
    # Parse only files containing a possible import name at this distance.
    paths = {target: ()}
    frontier = {target}
    for _ in range(depth):
        if not frontier:
            break
        terms = {p.parent.name if p.name == "__init__.py" else p.stem for p in frontier}
        cmd = ["git", "grep", "--threads=4", "-l", "-z", "-w", "-F", "--untracked"]
        for term in sorted(terms):
            cmd.extend(["-e", term])
        result = subprocess.run([*cmd, "--", "*.py"], cwd=LAB, stdout=subprocess.PIPE)
        if result.returncode not in (0, 1):
            result.check_returncode()
        hits = {Path(os.fsdecode(s)) for s in result.stdout.split(b"\0") if s}
        following = set()
        for src in sorted(hits - paths.keys()):
            real = (LAB / src).resolve()
            if real != LAB / src or src not in files:
                continue
            try:
                with diagnostic.catch_warnings():
                    diagnostic.simplefilter("ignore", SyntaxWarning)
                    tree = ast.parse(real.read_bytes(), filename=str(src))
            except (OSError, SyntaxError, ValueError):
                warnings.add(f"unreadable: {src}")
                continue
            for name, level, line in imports(tree):
                dest = resolve(src, name, level, files)
                if dest in frontier:
                    paths[src] = ((src, line),) + paths[dest]
                    following.add(src)
                    yield paths[src]
                    break
        frontier = following


def indexed_calls(db, target, symbol, depth, warnings):
    project = db.execute("SELECT name FROM projects WHERE root_path=?", (str(LAB),)).fetchall()
    if len(project) != 1:
        raise ValueError("Expected one index for this Lab root")
    project = project[0][0]
    checked = {}

    def current(path):
        if path not in checked:
            row = db.execute("SELECT sha256 FROM file_hashes WHERE project=? AND rel_path=?",
                             (project, str(path))).fetchone()
            file = LAB / path
            checked[path] = bool(row and not path.is_absolute() and file.resolve() == file
                                 and file.is_file() and hashlib.sha256(file.read_bytes()).hexdigest() == row[0])
        return checked[path]

    if not current(target):
        raise ValueError("Source changed or not indexed. Refresh Codebase Memory before tracing.")
    ids = db.execute("SELECT id FROM nodes WHERE project=? AND file_path=? AND name=?",
                     (project, str(target), symbol)).fetchall()
    if len(ids) != 1:
        raise ValueError("Expected one indexed symbol in the specified file")
    start = ids[0][0]
    queue = deque([(start, ())])
    seen = {start}
    while queue:
        node, chain = queue.popleft()
        if len(chain) >= depth:
            continue
        for caller, filename, line, candidates in db.execute("""
            SELECT n.id, n.file_path, coalesce(json_extract(e.properties,'$.line'), n.start_line),
                   json_extract(e.properties,'$.candidates')
            FROM edges e JOIN nodes n ON n.id=e.source_id
            WHERE e.project=? AND e.target_id=? AND e.type='CALLS'
            ORDER BY n.file_path, n.start_line""", (project, node)):
            if caller in seen:
                continue
            path = Path(filename)
            if not current(path):
                warnings.add(f"stale: {path}")
                continue
            seen.add(caller)
            if candidates and candidates > 1:
                line = f"{line}?"
                warnings.add("ambiguous symbol matches marked ?")
            trace = ((path, line),) + chain
            queue.append((caller, trace))
            if path != target:
                yield trace


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path, help="Lab-relative path")
    parser.add_argument("--depth", type=int, choices=range(1, 7), default=2)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--calls", metavar="SYMBOL")
    parser.add_argument("--db", type=Path, help="Local Codebase Memory SQLite index")
    args = parser.parse_args()
    if bool(args.calls) != bool(args.db) or args.limit < 1:
        parser.error("Use --calls and --db together, and a positive limit")
    target = args.file
    if target.is_absolute() or (LAB / target).resolve() != LAB / target or not (LAB / target).is_file():
        parser.error("Expected a regular Lab-relative file")
    warnings = set()
    try:
        if args.db:
            with closing(sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                db.execute("PRAGMA query_only=ON")
                db.execute("PRAGMA temp_store=MEMORY")
                traces = list(indexed_calls(db, target, args.calls, args.depth, warnings))
        else:
            traces = list(live_imports(target, args.depth, warnings))
    except (OSError, ValueError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    traces.sort(key=lambda t: (not t[0][0].name.startswith("test_"), len(t), t[0][0]))
    label = f"{target}:{args.calls}" if args.db else str(target)
    print(f"{label} | {'indexed calls' if args.db else 'live imports'} | depth {args.depth} | {len(traces)} paths")
    shown = traces[:args.limit]
    base = Path(os.path.commonpath([p.parent for t in shown for p, _ in t])) if shown else Path()
    if base.parts and sum(map(len, shown)) > 1:
        print(f"Relative to {base}/")
    else:
        base = Path()
    for trace in shown:
        print(" -> ".join(f"{p.relative_to(base)}:{line}" for p, line in trace))
    if len(traces) > args.limit:
        print(f"{len(traces) - args.limit} more")
    if warnings:
        print(f"{len(warnings)} warnings | " + " | ".join(sorted(warnings)[:2]))


if __name__ == "__main__":
    main()
