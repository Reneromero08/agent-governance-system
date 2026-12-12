"""Show short paths from Lab consumers back to a changed file, on demand.

From THOUGHT/LAB:
  python3 -B _refactor/impact.py _lib/formula.py
  python3 -B _refactor/impact.py CAT_CAS/_lib/paths.py --calls resolve_path --db /path/to/agslab.db

The default follows imports and statically resolvable file loaders in current
Python files, including untracked work. Computed paths can escape detection. The optional
Codebase Memory mode checks the indexed source hashes along each call path.
Neither mode establishes that an unreferenced file is safe to remove.
"""
import argparse
import ast
from collections import Counter, deque
from contextlib import closing
import hashlib
import os
from pathlib import Path
import sqlite3
import subprocess
import warnings as diagnostic


LAB = Path(__file__).resolve().parents[1]
PREFIX = Path("THOUGHT/LAB")


def path_value(expr, names, depth=0):
    """Read a small subset of pathlib expressions without running project code."""
    if depth > 12:
        return None

    def value(arg):
        return path_value(arg, names, depth + 1)

    if isinstance(expr, ast.Constant) and isinstance(expr.value, str) and expr.value:
        return Path(expr.value)
    if isinstance(expr, ast.Name):
        return names.get(expr.id)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        left, right = value(expr.left), value(expr.right)
        if left and right:
            return left / right
    if isinstance(expr, ast.Attribute) and expr.attr == "parent":
        parent = value(expr.value)
        if parent and parent.parts:
            return parent.parent
    if (isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Attribute)
            and expr.value.attr == "parents" and isinstance(expr.slice, ast.Constant)):
        base, index = value(expr.value.value), expr.slice.value
        if base and type(index) is int and 0 <= index < len(base.parents):
            return base.parents[index]
    if isinstance(expr, ast.Call) and not expr.keywords:
        func = expr.func
        if isinstance(func, ast.Attribute) and func.attr in ("resolve", "absolute") and not expr.args:
            return value(func.value)
        if isinstance(func, ast.Attribute) and func.attr == "with_name" and len(expr.args) == 1:
            base, leaf = value(func.value), expr.args[0]
            if (base and base.name and isinstance(leaf, ast.Constant) and isinstance(leaf.value, str)
                    and leaf.value and Path(leaf.value).name == leaf.value and leaf.value != ".."):
                return base.with_name(leaf.value)
        name = ast.unparse(func) if isinstance(func, (ast.Name, ast.Attribute)) else ""
        if name in ("os.path.dirname", "os.path.abspath", "os.path.realpath") and len(expr.args) == 1:
            path = value(expr.args[0])
            return path.parent if path and name == "os.path.dirname" else path
        if name in ("Path", "pathlib.Path", "str", "os.path.join") and expr.args:
            parts = [value(arg) for arg in expr.args]
            if all(parts):
                return Path(*parts)
        if name == "next" and len(expr.args) == 1 and isinstance(expr.args[0], ast.GeneratorExp):
            gen = expr.args[0]
            if len(gen.generators) == 1:
                loop = gen.generators[0]
                if (isinstance(loop.target, ast.Name) and len(loop.ifs) == 1
                        and isinstance(loop.iter, ast.Attribute) and loop.iter.attr == "parents"):
                    var, test = loop.target.id, loop.ifs[0]
                    base = value(loop.iter.value)
                    if (base and ast.unparse(gen.elt) == var and isinstance(test, ast.Compare)
                            and ast.unparse(test.left) == var + ".name" and len(test.ops) == 1
                            and isinstance(test.ops[0], ast.Eq) and isinstance(test.comparators[0], ast.Constant)):
                        return next((p for p in base.parents if p.name == test.comparators[0].value), None)
    return None


def _local_paths(function, globals_, line):
    """Only resolve unconditional, single-assignment paths preceding the loader."""
    bindings = Counter()
    for node in ast.walk(function):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bindings[node.id] += 1
        elif isinstance(node, ast.arg):
            bindings[node.arg] += 1
        elif isinstance(node, ast.alias):
            bindings[node.asname or node.name.split(".")[0]] += 1
    names = {k: v for k, v in globals_.items() if k not in bindings}
    for stmt in function.body:
        if stmt.lineno >= line:
            break
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if bindings[name] == 1:
                names[name] = path_value(stmt.value, names)
    return names


def file_loads(tree, source):
    """Yield possible repo-relative targets. Unknown expressions stay unresolved."""
    names = {"__file__": source}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            value = path_value(stmt.value, names)
            names[name] = value if name not in names else None
    functions = [s for s in tree.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        if name not in ("spec_from_file_location", "SourceFileLoader", "run_path"):
            continue
        if isinstance(node.func, ast.Name) and any(f.name == name for f in functions):
            # Local experiment functions such as run_path(exact, student, ...) are not runpy.
            continue
        position = 0 if name == "run_path" else 1
        arg = node.args[position] if len(node.args) > position else next(
            (kw.value for kw in node.keywords if kw.arg in ("location", "path_name", "path")), None)
        scope = next((f for f in functions if f.lineno < node.lineno <= f.end_lineno), None)
        p = path_value(arg, _local_paths(scope, names, node.lineno) if scope else names)
        if p and not p.is_absolute():
            p = Path(os.path.normpath(p))
            if ".." not in p.parts and p.suffix == ".py":
                yield p, node.lineno
                continue
        yield None, node.lineno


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
            if src not in paths:
                for dest, line in file_loads(tree, PREFIX / src):
                    if dest and dest.is_relative_to(PREFIX) and dest.relative_to(PREFIX) in frontier:
                        paths[src] = ((src, line),) + paths[dest.relative_to(PREFIX)]
                        following.add(src)
                        yield paths[src]
                        break
        frontier = following


def indexed_calls(db, target, symbol, depth, warnings):
    project = db.execute("SELECT name, root_path FROM projects WHERE root_path IN (?, ?)",
                         (str(LAB), str(LAB.parents[1]))).fetchall()
    if len(project) != 1:
        raise ValueError("Expected one index for this Lab root")
    project, root = project[0]
    root = Path(root)
    target = LAB.relative_to(root) / target
    checked = {}

    def current(path):
        if path not in checked:
            row = db.execute("SELECT sha256 FROM file_hashes WHERE project=? AND rel_path=?",
                             (project, str(path))).fetchone()
            file = root / path
            checked[path] = bool(row and path != Path("AGENTS.md") and not path.is_absolute() and file.resolve() == file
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
