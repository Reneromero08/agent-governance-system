"""On-demand graph audits over indexed, committed Python. Never import a driver."""
import ast
import copy
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import warnings

LAB = Path(__file__).resolve().parents[1]
PREFIX = "THOUGHT/LAB/"
AUDITS = {"theorems": None, "history": None, "behavior": None, "decisions": None, "blind": None,
          "adoption": None, "consumers": None, "intervals": None,
          "profiles": "def (_catalytic_tape_init|_tape_sha|_parse_kv_line|_audit_binary|font|txt|rect_?|axis|line|dot)[(]",
          "adapters": ("certify_lean_source|NumericalTestSpec|TMPDIR|1664525|TARGET_PREFLIGHT_CHECKS|"
                       "def make_hook[(]q_adapter|_DECL_THEOREM_RE|"
                       "def (_catalytic_tape_init|_tape_sha|_parse_kv_line|_audit_binary)[(]|"
                       "def (font|txt|rect_?|axis|line|dot)[(]|"
                       "def (record|save|seal)[(]name,|def record[(]mode,|getrusage|linalg[.]qr[(]|"
                       "relation_marginal_equality_proof|sha256.*read_bytes|[.]read[(]1024|1048576|from _lib.paths import"),
          "preflight": None, "tapes": None,
          "state": r"state_dict|register_buffer|named_parameters|named_buffers",
          "drift": None, "seals": None, "outputs": "write_text", "writers": "write_text", "proofs": "lean_certifier|lean_replay|LEAN_BIN|#print axioms|\\.elan",
          "lineage": None, "origins": None, "results": None, "evidence": None, "measurements": None, "guests": None, "locks": "verify_repair_preserves_lock",
          "packages": r"sys[.]path|import .*sys|from sys",
          "imports": r"sys[.]path|import .*sys|from sys|from _lib|import _lib|/home/|/run/media/|[A-Za-z]:[\\/]|Target[(]",
          "numerics": r"def .*([qQ]16|[fF]2|bitsliced|popc64|weights_bytes|median_iqr)",
          "helpers": "def[[:space:]]"}


def _sources(head, indexed, pattern, issues, scope):
    """Read exact Git objects, even if agents change the checkout during the scan."""
    if not re.fullmatch("[0-9a-f]{40}", head):
        raise ValueError("Expected the indexed Git revision")
    if scope:
        scope = PurePosixPath(scope.removeprefix(PREFIX))
        if scope.is_absolute() or ".." in scope.parts:
            raise ValueError("Use a Lab-relative path")
    search = subprocess.run(["git", "grep", "--threads=2", "-lz", "-E", pattern, head, "--",
                             ":(literal)" + str(scope) if scope else "*.py"],
                            cwd=LAB, capture_output=True)
    if search.returncode not in (0, 1):
        raise ValueError("Cannot inspect the graph revision")
    from _tools.indexed_inputs import stream
    wanted = []
    if search.stdout and not search.stdout.endswith(b"\0"):
        raise ValueError("Truncated Git grep output")
    for raw in search.stdout.split(b"\0")[:-1]:
        rev, sep, name = raw.partition(b":")
        if not sep or rev != head.encode():
            raise ValueError("Unexpected Git grep revision")
        path = name.decode()
        if path.endswith(".py") and path in indexed and (not scope or PurePosixPath(path).is_relative_to(scope)):
            wanted.append(path)
    for path, data in stream(head, wanted, issues, indexed):
        if pattern == "write_text" and b"json.dumps" not in data:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(data, filename=path)
        except (SyntaxError, ValueError):
            issues.append(path)
            continue
        yield path, tree


def _bindings(body):
    values = {}
    for stmt in body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            name = stmt.targets[0]
        elif isinstance(stmt, ast.AnnAssign):
            name = stmt.target
        else:
            continue
        if isinstance(name, ast.Name):
            values[name.id] = None if name.id in values else stmt.value
    return values


def _path(node, path, names, depth=0):
    """Only literal Path(__file__) expressions. No evaluation or filesystem probes."""
    if depth > 12:
        raise ValueError
    def resolve(child):
        return _path(child, path, names, depth + 1)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return PurePosixPath(path) if node.id == "__file__" else resolve(names.get(node.id))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return resolve(node.left) / resolve(node.right)
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        return resolve(node.value).parent
    if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute)
            and node.value.attr == "parents" and isinstance(node.slice, ast.Constant)):
        return resolve(node.value.value).parents[node.slice.value]
    if isinstance(node, ast.Call) and not node.keywords:
        fn = node.func
        if ast.unparse(fn) in ("Path", "pathlib.Path") and len(node.args) == 1:
            return resolve(node.args[0])
        if isinstance(fn, ast.Attribute):
            base = resolve(fn.value)
            if isinstance(base, PurePosixPath):
                if fn.attr in ("absolute", "resolve") and not node.args:
                    return base
                if fn.attr in ("with_name", "with_suffix", "joinpath"):
                    return getattr(base, fn.attr)(*[resolve(arg) for arg in node.args])
    raise ValueError


def writers(path, tree, indexed):
    """Report possible writes, never infer that a write happened or is safe."""
    module = _bindings(tree.body)
    for fn in [tree, *(x for x in ast.walk(tree) if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)))]:
        names = module | _bindings(fn.body)
        stack = list(fn.body)
        while stack:
            node = stack.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            stack.extend(ast.iter_child_nodes(node))
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "write_text"
                    and any(isinstance(x, ast.Call) and ast.unparse(x.func) == "json.dumps"
                            for x in ast.walk(node))):
                continue
            try:
                target = _path(node.func.value, path, names)
            except (AttributeError, IndexError, TypeError, ValueError):
                continue
            if isinstance(target, PurePosixPath) and target.suffix == ".json" and str(target) in indexed:
                yield dict(path=path, line=node.lineno, target=str(target), kind="possible JSON write")


def proofs(path, tree, indexed):
    """Separate embedded machine paths, assertion sites and report parsing."""
    nodes = list(ast.walk(tree))
    assertions = sum(isinstance(n, ast.Assert) for n in nodes)
    for n in nodes:
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            if ".elan/" in n.value and "/bin/lean" in n.value:
                kind = "local Lean path"
            elif n.value == "depends on axioms:":
                kind = "local report parsing"
            else:
                continue
            yield dict(path=path, line=n.lineno, target="_lib/verification", kind=kind,
                       assertions=assertions)


def locks(path, tree, indexed):
    """Recognize the three calls even when imported through an earlier experiment."""
    calls = {ast.unparse(n.func): n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call)}
    if {"extract_locked_skeleton", "verify_repair_preserves_lock", "certify_lean_source"} <= calls.keys():
        via = next((n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                    and any(a.name == "certify_lean_source" for a in n.names)), None)
        from _tools.proof_guards import covered

        guarded = covered(path, indexed)
        assertion = any(isinstance(n, ast.Assert) and any(
            isinstance(c, ast.Call) and ast.unparse(c.func) == "verify_repair_preserves_lock"
            for c in ast.walk(n.test)) for n in ast.walk(tree))
        yield dict(path=path, line=calls["certify_lean_source"],
                   target="_tools/proof_guards.py" if guarded else "_lib/verification/locked.py",
                   via=via, assertion=assertion, kind="guarded replay" if guarded else "statement lock")


def imports(path, tree, indexed):
    """Find launch assumptions and the actual reviewed alternatives, without importing targets."""
    from _lib.runtime.imports import path_edits

    for line in path_edits(tree):
        yield dict(path=path, line=line, target="_lib/runtime/imports.py", kind="sys.path edit")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and not node.level and node.module:
            names = [node.module]
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        else:
            names = []
        for name in names:
            if name.startswith("_lib."):
                stem = name.replace(".", "/")
                choices = [p for p in (stem + ".py", stem + "/__init__.py") if p in indexed]
                if len(choices) == 1:
                    yield dict(path=path, line=node.lineno, target=choices[0], kind="shared import")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if re.match(r"^(/home/[^/]+/|/run/media/[^/]+/|[A-Za-z]:[\\/])", node.value):
                yield dict(path=path, line=node.lineno, target="_lib/env_paths.py", kind="local path")
    if path == "_tools/lab.py":
        values = _bindings(tree.body)
        entries = values.get("TARGETS")
        if isinstance(entries, ast.Dict):
            for key, call in zip(entries.keys, entries.values):
                if (not isinstance(key, ast.Constant) or not isinstance(call, ast.Call)
                        or ast.unparse(call.func) != "Target" or not call.args):
                    continue
                module = call.args[0]
                if isinstance(module, ast.Name):
                    module = values.get(module.id)
                if isinstance(module, ast.Constant) and isinstance(module.value, str):
                    target = module.value.replace(".", "/") + ".py"
                    if target in indexed:
                        yield dict(path=path, line=call.lineno, target=target, kind="launcher " + key.value)


def packages(path, tree, indexed):
    """Name possible imports after a path edit. Never assume the historical cwd."""
    from _lib.runtime.imports import path_edits

    edits = path_edits(tree)
    if not edits:
        return
    names = _bindings(tree.body)
    nodes = list(ast.walk(tree))
    for line in edits:
        roots = set()
        for node in nodes:
            if not (isinstance(node, ast.Call) and node.lineno == line and node.args
                    and isinstance(node.func, ast.Attribute) and node.func.attr in {"append", "insert"}
                    and ast.unparse(node.func.value) == "sys.path"):
                continue
            expr = node.args[-1]
            if isinstance(expr, ast.Call) and ast.unparse(expr.func) == "str" and len(expr.args) == 1:
                expr = expr.args[0]
            try:
                value = _path(expr, path, names)
            except (IndexError, TypeError, ValueError, AttributeError):
                if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
                        and expr.func.attr in ("absolute", "resolve") and not expr.args):
                    try:
                        value = _path(expr.func.value, path, names)
                    except (IndexError, TypeError, ValueError, AttributeError):
                        continue
                else:
                    continue
            if not isinstance(value, (str, PurePosixPath)) or PurePosixPath(value).is_absolute():
                continue
            cwd = isinstance(value, str)
            base = PurePosixPath(path).parent if cwd else PurePosixPath()
            for part in PurePosixPath(value).parts:
                if part == ".." and not base.parts:
                    break
                base = base.parent if part == ".." else base / part
            else:
                roots.add((base, cwd))
        found = False
        for base, cwd in sorted(roots):
            for node in nodes:
                if not isinstance(node, (ast.Import, ast.ImportFrom)) or node.lineno < line:
                    continue
                if isinstance(node, ast.ImportFrom) and (node.level or not node.module):
                    continue
                modules = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
                for name in modules:
                    stem = base.joinpath(*name.split("."))
                    options = [str(p) for p in (stem.with_suffix(".py"), stem / "__init__.py") if str(p) in indexed]
                    for target in options:
                        found = True
                        label = "assumes driver cwd" if cwd else "file-relative"
                        if len(options) > 1:
                            label = "ambiguous " + label
                        yield dict(path=path, line=line, target=target, name=name, at=node.lineno,
                                   kind=label + " candidate", module=".".join(stem.parts))
        if not found:
            yield dict(path=path, line=line, target="_lib/runtime/packages.py", kind="unresolved path edit")


def functions(path, tree, indexed, *, numeric):
    """Keep signatures, decorators and operations intact. Normalize only the declared name."""
    if numeric and path in {"_lib/numerics/__init__.py", "_lib/modular_rank.py", "_tools/numeric_replay.py"}:
        return
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if numeric:
            name = fn.name.lower()
            target = "_lib/numerics"
            if "q16" in name and "sample" in name and "complex" not in name:
                kind = "sample_q16"
            elif "det" in name and "bitsliced" in name:
                kind = "det_bitsliced"
            elif "f2" in name and ("rank" in name or "det" in name):
                kind = "check GF(2) layout"
                target = "_lib/modular_rank.py" if "rank" in name else target
            elif name == "popc64":
                kind, target = "static Triton comparison", "_tools/numeric_replay.py"
            elif name == "weights_bytes_and_sha256":
                kind = "weights_bytes_and_sha256"
            elif "median_iqr" in name:
                kind = "timing_summary_ms"
            else:
                continue
        elif not any(isinstance(x, (ast.Call, ast.BinOp, ast.Compare, ast.AugAssign, ast.Subscript))
                     for x in ast.walk(fn)):
            continue
        anonymous = copy.copy(fn)
        anonymous.name = "_"
        syntax = ast.dump(anonymous, include_attributes=False).encode()
        digest = sha256(syntax)
        # Guest counters with identical bodies can implement different checks.
        # Keep the reviewed module-level instruction and symbol patterns in their key.
        if b"BANNED_INSN_RE" in syntax or b"SHM_SYM_RE" in syntax:
            for stmt in tree.body:
                if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and
                        t.id in ("BANNED_INSN_RE", "SHM_SYM_RE") for t in stmt.targets):
                    digest.update(ast.dump(stmt, include_attributes=False).encode())
        signature = digest.hexdigest()
        if not numeric:
            target, kind = signature, "same syntax"
        yield dict(path=path, line=fn.lineno, name=fn.name, sha256=indexed[path], signature=signature,
                   lines=fn.end_lineno - fn.lineno + 1, target=target, kind=kind)


def repeated(sources, files):
    """Only report helpers found across distinct sources, regardless of length or spelling."""
    groups = {}
    for path, tree in sources:
        for row in functions(path, tree, files, numeric=False):
            groups.setdefault(row["signature"], []).append(row)
    return [r for group in groups.values() if len({site["path"] for site in group}) > 1 for r in group]


def evidence(files, scope):
    """Only return citations whose pinned catalog and proof bytes agree with the graph."""
    from _tools import witness_replay as registry

    rows, _ = registry.links()
    if files.get(str(registry.REL / registry.MANIFEST)) != registry.HISTORY[-1][1]:
        raise ValueError("Indexed catalog differs from the reviewed version")
    for row in rows:
        if files.get(row["target"]) != row["sha256"]:
            raise ValueError("Unindexed proof: " + row["target"])
    if scope:
        root = PurePosixPath(scope.removeprefix(PREFIX))
        rows = [row for row in rows if any(PurePosixPath(row[k]).is_relative_to(root)
                                           for k in ("path", "target", "cartridge"))]
    return rows


def _scoped_links(rows, scope):
    if not scope:
        return list(rows)
    root = PurePosixPath(scope.removeprefix(PREFIX))
    if root.is_absolute() or ".." in root.parts:
        raise ValueError("Use a Lab-relative path")
    return [r for r in rows if any(PurePosixPath(r[k]).is_relative_to(root)
                                   for k in ("path", "target"))]


def output_risks(db, sources, files, scope):
    """Include other lanes in writer and citation counts even for a scoped view."""
    rows = [row for p, tree in sources for row in writers(p, tree, files)]
    drivers = {}
    for row in rows:
        drivers.setdefault(row["target"], set()).add(row["path"])
    citations = dict(db.execute(
        "SELECT dst, count(DISTINCT src) FROM edges WHERE basis='sha256' GROUP BY dst"))
    for row in rows:
        if scope and not any(PurePosixPath(row[key]).is_relative_to(scope.removeprefix(PREFIX))
                             for key in ("path", "target")):
            continue
        total = len(drivers[row["target"]])
        count = citations.get(PREFIX + row["target"], 0)
        yield dict(row, drivers=total, citations=count,
                   kind=f"{total} possible drivers, {count} SHA sources, verify only")


def model_state(path, tree, files):
    """First call per operation in each file. These are review leads only."""
    target = "_lib/numerics/model_state.py"
    if path == target:
        return
    calls = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        name = node.func.attr
        if name in {"state_dict", "load_state_dict", "register_buffer", "named_parameters", "named_buffers"}:
            calls[name] = min(node.lineno, calls.get(name, node.lineno))
    for name, line in sorted(calls.items(), key=lambda row: row[1]):
        row = dict(path=path, target=target, line=line, name=name, kind="state comparison candidate")
        if name in {"load_state_dict", "state_dict"} and "_lib/numerics/behavior.py" in files:
            row["reuse"] = "_lib/numerics/behavior.py for output checks"
        yield row


def adoption(db, files):
    """Count distinct tracked callers only. A suggestion is never evidence of use."""
    sql = """SELECT src,dst,min(line) FROM edges
             WHERE kind='imports' AND src GLOB ? AND dst GLOB ? GROUP BY src,dst"""
    for src, dst, line in db.execute(sql, (PREFIX + "*.py", PREFIX + "_lib/*.py")):
        path, target = src[len(PREFIX):], dst[len(PREFIX):]
        if path not in files or target not in files or path == target:
            continue
        p = PurePosixPath(path)
        if "tests" in p.parts or p.stem.startswith("test_") or p.stem.endswith("_test"):
            role = "tests"
        elif path.startswith("_tools/templates/"):
            role = "templates"
        elif path.startswith("_"):
            role = "infrastructure"
        elif {"archive", "_archive", "dormant_gold"} & set(p.parts):
            role = "historical"
        else:
            role = "lanes"
        yield dict(path=path, target=target, line=line or 0, kind=role, name=p.name)


def audit(db, mode, scope=None):
    head = dict(db.execute("SELECT * FROM meta"))["head"]
    files = {p[len(PREFIX):]: sha for p, sha in db.execute(
        "SELECT path,sha FROM files WHERE tracked=1 AND instr(path,?)=1", (PREFIX,))}
    issues = []
    if mode == "adoption":
        rows = _scoped_links(adoption(db, files), scope)
    elif mode == "consumers":
        from _tools.external_consumers import links
        rows = _scoped_links(links(files, issues), scope)
    elif mode in ("seals", "drift"):
        from _tools.lab_drift import drift, seals
        if mode == "seals":
            drafts = {p[len(PREFIX):]: sha for p, sha in db.execute(
                "SELECT path,sha FROM files WHERE tracked=0 AND instr(path,?)=1", (PREFIX,))}
            rows = list(seals(db, files, scope, drafts=drafts))
        else:
            rows = list(drift(db, head, files, issues, scope))
    elif mode == "outputs":
        sources = _sources(head, files, AUDITS[mode], issues, None)
        rows = list(output_risks(db, sources, files, scope))
    elif mode == "origins":
        from _tools.compass_origins import origins
        rows = _scoped_links(origins(db, head, files, issues), scope)
    elif mode == "lineage":
        from _tools.compass_inventory import lineage
        rows = _scoped_links(lineage(db, files, issues), scope)
    elif mode == "blind":
        from _tools.blind_replay import links
        rows = _scoped_links(links(head, files), scope)
    elif mode == "decisions":
        from _tools.decision_links import links
        rows = links(head, files, scope)
    elif mode == "behavior":
        from _tools.behavior_replay import links
        rows = _scoped_links(links(head, files), scope)
    elif mode == "intervals":
        from _tools.interval_replay import links
        rows = _scoped_links(links(head, files), scope)
    elif mode == "history":
        from _tools.replay_links import review
        rows = _scoped_links(review(db, head, files, issues), scope)
    elif mode == "theorems":
        from _tools.theorem_links import links
        rows = links(head, files, scope)
    elif mode == "guests":
        from _tools.guest_replay import links
        rows = _scoped_links(links(files), scope)
    elif mode == "tapes":
        from _tools.compass_tapes import links
        rows = _scoped_links(links(files), scope)
    elif mode == "preflight":
        from _tools.d07_replay import links
        rows = _scoped_links(links(files), scope)
    elif mode == "results":
        from _tools.result_replay import links
        rows = _scoped_links(links(files), scope)
    elif mode == "measurements":
        from _tools.measurement_replay import links
        rows = _scoped_links(links(files), scope)
    elif mode == "evidence":
        rows = evidence(files, scope)
    else:
        sources = _sources(head, files, AUDITS[mode], issues, scope)
        if mode in ("adapters", "profiles"):
            from _tools.adapter_links import links, signatures
            from _tools.compass_profiles import merged
            routes = merged(head, files, signatures(head, files) if mode == "adapters" else {})
            rows = list(links(sources, files, routes))
        elif mode == "helpers":
            rows = repeated(sources, files)
        elif mode == "numerics":
            rows = [r for p, t in sources for r in functions(p, t, files, numeric=True)]
        else:
            scan = {"state": model_state, "writers": writers, "proofs": proofs, "imports": imports,
                    "packages": packages, "locks": locks}[mode]
            rows = [row for p, t in sources for row in scan(p, t, files)]
    frequency = Counter(row["target"] for row in rows)
    rows.sort(key=lambda r: (-frequency[r["target"]], r["target"], r["path"], r["line"]))
    if mode == "outputs":
        rows.sort(key=lambda r: (-r["drivers"], -r["citations"]))
    if mode == "lineage":
        rows.sort(key=lambda r: (-r["consumers"], r["path"], r["target"]))
    return dict(head=head, audit=mode, sources=len({x["path"] for x in rows}), targets=len(frequency),
                skipped=issues, inventory=rows)


def show(db, args):
    report = audit(db, args.term, args.against)
    if args.json:
        yield json.dumps(report, ensure_ascii=False)
        return
    if args.term == "adoption":
        targets = defaultdict(Counter)
        for row in report["inventory"]:
            targets[row["target"]][row["kind"]] += 1
        yield f"Direct shared imports at {report['head'][:9]} | {len(targets)} modules with callers | static only"
        for path, counts in sorted(targets.items(), key=lambda item: (-item[1]["lanes"], item[0]))[:args.limit]:
            yield path + " | " + " ".join(f"{k}={counts[k]}" for k in
                                         ("lanes", "templates", "tests", "infrastructure", "historical"))
        return
    if args.term == "blind":
        from _tools.blind_replay import display
        yield from display(report)
        return
    if args.term == "decisions":
        from _tools.decision_links import display
        yield from display(report, args.limit)
        return
    if args.term == "behavior":
        rows = report["inventory"]
        if not rows:
            yield "No registered behavioral comparison for this path"
            return
        yield f"Compass 279102 at {report['head'][:9]} | saved visible responses only | no model execution"
        for name, effects in rows[0]["effects"].items():
            summary = ", ".join(f"{k} {' '.join(v)}" for k, v in effects.items() if v)
            yield f"Background {name} | {summary}"
        return
    if args.term == "history":
        rows = report["inventory"]
        pins = {r["path"]: r["verified_pins"] for r in rows if r["verified_pins"]}
        changes = [r for r in rows if r["role"] != "manifest"]
        yield (f"Replay differences at {report['head'][:9]} | {len(changes)} current | "
               f"{sum(pins.values())} original Git pins verified in {len(pins)} affected manifests | "
               f"{len(report['skipped'])} unverified manifests")
        yield " | ".join(f"{kind} {n}" for kind, n in Counter(r["kind"] for r in rows).most_common()) or "No differences"
        for r in sorted(rows, key=lambda r: (not r["error"], r["role"] != "recorded",
                                             not r["kind"].startswith("absent")))[:args.limit]:
            yield f"{r['name']} -> {r['target']} ({r['kind']}) {r['error']}"
        return
    if args.term == "theorems":
        rows = report["inventory"]
        named = sum(r["named"] for r in rows)
        yield (f"Theorem lookup at {report['head'][:9]} | {named} named, {len(rows)-named} supporting "
               f"| {report['sources']} pinned sources | saved statements only")
        for r in sorted(rows, key=lambda x: not x["named"])[:args.limit]:
            yield f"{r['name']} ({r['kind']}) {r['binders']} : {r['proposition']}"
            yield f"  {r['path']}:{r['line']} -> {r['target']} | {r['checker']}"
        return
    if args.term == "evidence":
        rows = report["inventory"]
        yield (f"evidence at {report['head'][:9]} | {len({r['witness'] for r in rows})} witnesses | "
               f"{len(rows)} pinned citations | run _tools.witness_replay --lean for live checks")
        for r in rows[:args.limit]:
            yield f"{r['witness']} -> {r['target']}:{r['line']} {r['theorem']} ({r['kind']})"
        return
    if args.term == "origins":
        from _tools.compass_origins import display
        yield from display(report, args.limit)
        return
    if args.term == "lineage":
        rows = report["inventory"]
        matched = {r["path"] for r in rows if r["target"]}
        yield (f"Compass ancestry candidates at {report['head'][:9]} | "
               f"{len(matched)}/{report['sources']} used cartridges with unique content matches | "
               f"{len(report['skipped'])} skipped | no input pins inferred")
        by_source = defaultdict(list)
        for r in rows:
            by_source[r["path"]].append(r)
        for path, links in list(by_source.items())[:args.limit]:
            r = links[0]
            summary = f"{len(links)} matching files" if r["target"] else r["kind"]
            yield f"{path} ({r['consumers']} consumers) | {summary} | --json for fields"
        return
    yield (f"{args.term} at {report['head'][:9]} | {report['sources']} sources | "
           f"{report['targets']} targets | {len(report['skipped'])} changed or unreadable | static candidates")
    for row in report["inventory"][:args.limit]:
        name = " " + row["name"] if "name" in row else ""
        if row.get("reuse"):
            name += " use " + row["reuse"]
        target = row["target"][:12] if args.term == "helpers" else row["target"]
        yield f"{row['path']}:{row['line']}{name} -> {target} ({row['kind']})"
