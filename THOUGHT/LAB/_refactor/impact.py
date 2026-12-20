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
import stat
import subprocess
import warnings as diagnostic


LAB = Path(__file__).resolve().parents[1]
PREFIX = Path("THOUGHT/LAB")
HOLO_SHIM = PREFIX / "EIGEN_HOLO/holo/weights/lib/holo_receipt.py"
RECEIPT = Path("_lib/receipt.py")
HOLO_SHIM_SHA = "b917399dc378b4099b98bc1dd4b512325de4743ddc164bb9216cca0202f86170"


def path_value(expr, names, depth=0):
    """Read a small subset of pathlib expressions without running project code."""
    if depth > 12:
        return None

    def value(arg):
        return path_value(arg, names, depth + 1)

    if isinstance(expr, ast.Constant) and isinstance(expr.value, str) and expr.value:
        return Path(expr.value)
    if isinstance(expr, ast.Name):
        bound = names.get(expr.id)
        return bound if isinstance(bound, Path) else None
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
        module = names.get(expr.value.id)
        if isinstance(module, dict):
            return module.get(expr.attr)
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
        if not expr.args and names.get("env_paths") == "lab-env":
            if name == "env_paths.repo_root":
                return Path()
            if name == "env_paths.lab_root":
                return PREFIX
        if not expr.args and isinstance(func, ast.Name):
            return names.get(name + "()")
        if name in ("os.path.dirname", "os.path.abspath", "os.path.realpath") and len(expr.args) == 1:
            path = value(expr.args[0])
            return path.parent if path and name == "os.path.dirname" else path
        if (name in ("Path", "pathlib.Path", "str", "os.path.join") or names.get("pathlib:" + name)) and expr.args:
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


def _local_bindings(function):
    bindings = Counter()
    for node in ast.walk(function):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bindings[node.id] += 1
        elif isinstance(node, ast.arg):
            bindings[node.arg] += 1
        elif isinstance(node, ast.alias):
            bindings[node.asname or node.name.split(".")[0]] += 1
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not function:
            bindings[node.name] += 1
    return bindings


def _local_paths(function, globals_, line, supplied=None):
    """Only resolve unconditional, single-assignment paths preceding the loader."""
    bindings = _local_bindings(function)
    names = {k: v for k, v in globals_.items()
             if k.removeprefix("pathlib:").removesuffix("()") not in bindings}
    for key, value in (supplied or {}).items():
        if bindings[key] == 1:
            names[key] = value
    for stmt in function.body:
        if stmt.lineno >= line:
            break
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if bindings[name] == 1:
                names[name] = path_value(stmt.value, names)
    return names


def _guarded_path(function, names):
    """First choice of a finder such as FormalGen's receipt shim lookup."""
    if (not isinstance(function, ast.FunctionDef) or function.decorator_list
            or len(function.body) < 2 or any(ast.iter_child_nodes(function.args))):
        return None
    bind, guard = function.body[:2]
    if (not isinstance(bind, ast.Assign) or len(bind.targets) != 1
            or not isinstance(bind.targets[0], ast.Name) or not isinstance(guard, ast.If)
            or len(guard.body) != 1 or not isinstance(guard.body[0], ast.Return)):
        return None
    key = bind.targets[0].id
    if (ast.unparse(guard.test) == key + ".is_file()"
            and getattr(guard.body[0].value, "id", None) == key):
        return path_value(bind.value, names)
    return None


def reviewed_receipt(data):
    """Resolve the reviewed HOLO parent search only in the standard Lab layout."""
    if (data is None or hashlib.sha256(data).hexdigest() != HOLO_SHIM_SHA
            or os.environ.get("LAB_ROOT") not in (None, "", str(LAB))):
        return None
    # _find_receipt_py walks up from the shim. A nearer copy, a redirected
    # directory or a missing shared file must reopen the computed-loader gap.
    for parent in HOLO_SHIM.relative_to(PREFIX).parents:
        file = LAB / parent / RECEIPT
        if file.resolve() != file:
            return None
        if file.is_file():
            return PREFIX / RECEIPT if file == LAB / RECEIPT else None
    return None


def _module_paths(tree, source, modules=None, before=None):
    """Evaluate unambiguous module constants in statement order, without executing imports."""
    bound = Counter()
    todo = list(tree.body)
    while todo:
        node = todo.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound[node.name] += 1
            continue
        if isinstance(node, ast.alias):
            bound[node.asname or node.name.split(".")[0]] += 1
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound[node.id] += 1
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound[node.name] += 1
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            bound[node.name] += 1
        todo.extend(ast.iter_child_nodes(node))
    if bound["*"] or bound["__file__"]:
        return {}
    names = {"__file__": source}
    for stmt in tree.body:
        if before is not None and stmt.lineno >= before:
            break
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "pathlib" and not stmt.level:
            for alias in stmt.names:
                if alias.name == "Path" and alias.asname and bound[alias.asname] == 1:
                    names["pathlib:" + alias.asname] = True
        if modules and isinstance(stmt, (ast.ImportFrom, ast.Import)):
            for alias in stmt.names:
                key = alias.asname or alias.name.split(".")[0]
                if key in modules and modules[key][0] == stmt.lineno and bound[key] == 1:
                    names[key] = modules[key][1]
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if bound[name] == 1:
                names[name] = path_value(stmt.value, names)
    return names


def _wrapper_paths(tree, source, modules, functions, wrapper, node, arg, visible):
    """Follow one direct call into a module-level loader. Never invoke the wrapper."""
    if wrapper.decorator_list or not wrapper.args.args or wrapper.args.vararg or wrapper.args.kwarg:
        return
    params = [a.arg for a in (*wrapper.args.posonlyargs, *wrapper.args.args)]
    calls = []
    uses = set()
    for item in ast.walk(tree):
        if ((isinstance(item, ast.Name) and item.id == wrapper.name and not isinstance(item.ctx, ast.Load))
                or (isinstance(item, ast.arg) and item.arg == wrapper.name)
                or (isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and item is not wrapper and item.name == wrapper.name)
                or (isinstance(item, ast.alias) and (item.asname or item.name.split(".")[0]) in (wrapper.name, "*"))):
            return
        if isinstance(item, ast.Name) and item.id == wrapper.name:
            uses.add(item)
        if (isinstance(item, ast.Call) and isinstance(item.func, ast.Name)
                and item.func.id == wrapper.name and item.lineno > wrapper.end_lineno):
            calls.append(item)
    if uses.difference(call.func for call in calls):
        yield None, node.lineno
    for call in calls:
        if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
            yield None, node.lineno
            continue
        caller = next((f for f in functions if f.lineno < call.lineno <= f.end_lineno), None)
        context = _module_paths(tree, source, modules, before=call.lineno)
        if caller:
            context = _local_paths(caller, context, call.lineno)
        values = {key: path_value(expr, context) for key, expr in zip(params, call.args)}
        values.update((k.arg, path_value(k.value, context)) for k in call.keywords if k.arg in params)
        yield path_value(arg, _local_paths(wrapper, visible, node.lineno, values)), call.lineno


def _literal_scripts(scope, node, arg, names):
    """Recognize finite lists of Python stems in loops and pytest parameter tables."""
    expr = arg.args[0] if (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name)
                           and arg.func.id == "str" and len(arg.args) == 1) else arg
    if not (isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div)
            and isinstance(expr.right, ast.BinOp) and isinstance(expr.right.op, ast.Add)
            and isinstance(expr.right.left, ast.Name) and isinstance(expr.right.right, ast.Constant)
            and expr.right.right.value == ".py"):
        return
    base = path_value(expr.left, names)
    key = expr.right.left.id
    if not base or _local_bindings(scope)[key] != 1:
        return
    tables = []
    for loop in scope.body:
        if not isinstance(loop, ast.For) or not loop.lineno < node.lineno <= loop.end_lineno:
            continue
        targets = loop.target.elts if isinstance(loop.target, (ast.Tuple, ast.List)) else [loop.target]
        for i, target in enumerate(targets):
            if isinstance(target, ast.Name) and target.id == key:
                tables.append((loop.iter, i if loop.target != target else None))
    for deco in scope.decorator_list:
        if (isinstance(deco, ast.Call) and ast.unparse(deco.func) == "pytest.mark.parametrize"
                and len(deco.args) == 2 and isinstance(deco.args[0], ast.Constant)
                and deco.args[0].value == key and not deco.keywords):
            tables.append((deco.args[1], None))
    if len(tables) != 1:
        return
    table, column = tables[0]
    if not isinstance(table, (ast.List, ast.Tuple)):
        return
    for row in table.elts:
        if column is not None:
            if not isinstance(row, (ast.List, ast.Tuple)) or column >= len(row.elts):
                yield None, node.lineno
                continue
            row = row.elts[column]
        if isinstance(row, ast.Constant) and isinstance(row.value, str) and row.value.isidentifier():
            yield base / (row.value + ".py"), node.lineno
        else:
            yield None, node.lineno


def file_loads(tree, source, modules=None, *, data=None):
    """Yield possible repo-relative targets. Unknown expressions stay unresolved."""
    functions = [s for s in tree.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        if name not in ("spec_from_file_location", "SourceFileLoader", "run_path"):
            continue
        if name == "run_path" and len(node.args) > 3:
            continue  # runpy.run_path accepts at most three positional arguments.
        if isinstance(node.func, ast.Name) and any(f.name == name for f in functions):
            # Local experiment functions such as run_path(exact, student, ...) are not runpy.
            continue
        position = 0 if name == "run_path" else 1
        arg = node.args[position] if len(node.args) > position else next(
            (kw.value for kw in node.keywords if kw.arg in ("location", "path_name", "path")), None)
        scope = next((f for f in functions if f.lineno < node.lineno <= f.end_lineno), None)
        visible = _module_paths(tree, source, modules, before=node.lineno)
        for function in functions:
            if function.lineno < node.lineno and (candidate := _guarded_path(function, visible)):
                visible[function.name + "()"] = candidate
        local = _local_paths(scope, visible, node.lineno) if scope else visible
        p = path_value(arg, local)
        choices = [(p, node.lineno)]
        if p is None and source == HOLO_SHIM and name == "spec_from_file_location":
            yield reviewed_receipt(data), node.lineno
            continue
        if p is None and scope and arg:
            choices = (list(_literal_scripts(scope, node, arg, local))
                       or list(_wrapper_paths(tree, source, modules, functions, scope, node, arg, visible))
                       or choices)
        unresolved = False
        for candidate, line in choices:
            if candidate and not candidate.is_absolute():
                target = Path(os.path.normpath(candidate))
                if ".." not in target.parts and target.suffix == ".py":
                    yield target, line
                    continue
            unresolved = True
        if unresolved:
            yield None, node.lineno


def python_launches(tree):
    """Follow the script slot of sys.executable, including a single local command wrapper."""
    functions = [f for f in tree.body if isinstance(f, ast.FunctionDef)]
    bindings = _local_bindings(tree)
    if bindings["subprocess"] != 1 or bindings["sys"] != 1:
        return
    imports = {item.name for stmt in tree.body if isinstance(stmt, ast.Import)
               for item in stmt.names if not item.asname}
    if not {"subprocess", "sys"} <= imports:
        return
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess"
                and node.func.attr in ("run", "Popen", "call", "check_call", "check_output")
                and node.args and not any(k.arg in ("shell", "executable", None) for k in node.keywords)):
            continue
        command = node.args[0]
        if isinstance(command, (ast.List, ast.Tuple)):
            yield command, node.lineno
            continue
        if not isinstance(command, ast.Name):
            continue
        for fn in functions:
            params = [arg.arg for arg in fn.args.args]
            if (bindings[fn.name] != 1 or fn.decorator_list or fn.args.posonlyargs or command.id not in params
                    or not fn.lineno < node.lineno <= fn.end_lineno
                    or _local_bindings(fn)[command.id] != 1):
                continue
            slot = params.index(command.id)
            for call in ast.walk(tree):
                if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                        and call.func.id == fn.name and call.lineno > fn.end_lineno
                        and len(call.args) > slot and isinstance(call.args[slot], (ast.List, ast.Tuple))):
                    yield call.args[slot], call.lineno


def invoked_scripts(tree, source, modules):
    for command, line in python_launches(tree):
        if len(command.elts) < 2 or ast.unparse(command.elts[0]) != "sys.executable":
            continue
        script = command.elts[1]
        # A bare relative script is cwd-dependent. Require a path expression.
        if isinstance(script, ast.Constant):
            continue
        names = _module_paths(tree, source, modules, before=line)
        scope = next((f for f in tree.body if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                      and f.lineno < line <= f.end_lineno), None)
        target = path_value(script, _local_paths(scope, names, line) if scope else names)
        if target and target.suffix == ".py" and not target.is_absolute() and ".." not in target.parts:
            yield target, line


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


def _find_module(roots, name, files):
    parts = name.split(".")
    if not all(p and p.replace("_", "").isalnum() for p in parts):
        return None
    for root in roots:
        base = root.joinpath(*parts)
        for candidate in (base / "__init__.py", base.with_suffix(".py")):
            if candidate in files:
                return candidate
    return None


def resolve(source, name, level, files):
    roots = source.parents
    if level:
        roots = roots[level - 1:level]
    return _find_module(roots, name, files)


def _script_steps(tree):
    """Keep module-level import events and simple path bindings in source order."""
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            yield "bind", stmt.targets[0].id, stmt.value
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                yield "import", alias.name, stmt
        elif isinstance(stmt, ast.ImportFrom) and not stmt.level and stmt.module:
            yield "import", stmt.module, stmt
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if not isinstance(call.func, ast.Attribute) or call.keywords:
                continue
            method = ast.unparse(call.func)
            if method == "sys.path.append" and len(call.args) == 1:
                yield "insert", None, call.args[0]
            elif method == "sys.path.insert" and len(call.args) == 2:
                index = getattr(call.args[0], "value", None)
                if type(index) is int and index >= 0:
                    yield "insert", index, call.args[1]


class ScriptImports:
    """Infer script search order without importing or executing project code."""

    def __init__(self, files, root, *, read=None):
        self.files = files
        self.root = root
        self.read = read
        self.steps = {}
        self.constants = {}
        self.names = {p.parent.name if p.name == "__init__.py" else p.stem for p in files}
        self.siblings = {}
        for p in files:
            self.siblings.setdefault(p.parent, set()).add(p)

    def _steps(self, src):
        if src not in self.steps:
            path = self.root / src
            self.steps[src] = ()
            try:
                if self.read is not None:
                    data = self.read(src)
                elif path.resolve() == path and path.stat().st_size <= 4 * 1024 * 1024:
                    data = path.read_bytes()
                else:
                    return ()
                if len(data) <= 4 * 1024 * 1024:
                    with diagnostic.catch_warnings():
                        diagnostic.simplefilter("ignore", SyntaxWarning)
                        tree = ast.parse(data, filename=str(src))
                    self._remember(src, tree)
            except (OSError, SyntaxError, ValueError):
                pass
        return self.steps[src]

    def _remember(self, src, tree):
        self.steps[src] = tuple(_script_steps(tree))
        self.constants.pop(src, None)
        if any(op == "bind" for op, _, _ in self.steps[src]):
            self.constants[src] = {key: value.relative_to(self.root)
                                   for key, value in _module_paths(tree, self.root / src).items()
                                   if key != "__file__" and isinstance(value, Path)
                                   and value.is_relative_to(self.root) and ".." not in value.parts}

    def _simulate(self, entry, watch, modules=None, prefix=Path()):
        # Each entry starts a fresh interpreter. Imported modules can export
        # path constants and change search order for all later imports.
        roots, loaded, exports, found = [entry.parent], {}, {}, {}

        def visit(src, entry_line=None):
            names = exports[src] = {"__file__": self.root / src}
            for op, key, node in self._steps(src):
                if op == "bind":
                    names[key] = path_value(node, names)
                elif op == "insert":
                    path = path_value(node, names)
                    if path and path.is_relative_to(self.root) and ".." not in path.parts:
                        roots.insert(len(roots) if key is None else key, path.relative_to(self.root))
                elif key in self.names:
                    line = entry_line or node.lineno
                    if key not in loaded:
                        loaded[key] = (_find_module(roots, key, self.files), line)
                    dest, _ = loaded[key]
                    if dest is None:
                        continue
                    if src == watch:
                        found[node.lineno, key] = dest
                    if dest not in exports and len(exports) < 64:
                        visit(dest, line)
                    if isinstance(node, ast.Import) and "." not in key:
                        # Only expose actual paths exported by the resolved
                        # module. Never infer a directory from a name like HERE.
                        alias = next(a.asname or key for a in node.names if a.name == key)
                        paths = {k: p for k, p in exports.get(dest, {}).items()
                                 if isinstance(p, Path) and p.is_relative_to(self.root) and ".." not in p.parts}
                        names[alias] = paths
                        if src == watch and modules is not None:
                            relative = {k: prefix / p.relative_to(self.root) for k, p in paths.items()}
                            modules[alias] = (node.lineno, relative)
                    elif isinstance(node, ast.ImportFrom):
                        for alias in node.names:
                            local = alias.asname or alias.name
                            names[local] = exports.get(dest, {}).get(alias.name)
                            if src == watch and modules is not None:
                                path = self.constants.get(dest, {}).get(alias.name)
                                if path is not None:
                                    modules[local] = (node.lineno, prefix / path)

        visit(entry)
        return found, loaded

    def _caller_paths(self, source):
        # Some helpers only run after a sibling imports them. Require an
        # actual search path from a caller and agreement across such callers.
        choices = {}
        for entry in self.siblings[source.parent] - {source}:
            if any(op == "import" and name == source.stem for op, name, _ in self._steps(entry)):
                found, _ = self._simulate(entry, source)
                for key, dest in found.items():
                    choices.setdefault(key, set()).add(dest)
        return {key: next(iter(paths)) for key, paths in choices.items() if len(paths) == 1}

    def targets(self, source, tree, *, modules=None, prefix=Path()):
        self._remember(source, tree)
        direct, loaded = self._simulate(source, source, modules, prefix)
        callers = None
        for name, level, line in imports(tree):
            dest = direct.get((line, name)) if not level else None
            # A deferred import can reuse a module already loaded by a helper.
            if not level and name in loaded and loaded[name][1] < line:
                dest = loaded[name][0]
            if dest is None:
                dest = resolve(source, name, level, self.files)
            if not dest and not level and name in self.names:
                if callers is None:
                    callers = self._caller_paths(source)
                dest = callers.get((line, name))
            if dest:
                yield dest, line, "explicit" if level else "inferred"


def live_imports(target, depth, warnings):
    data = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.py"],
        cwd=LAB,
    )
    files = {Path(os.fsdecode(s)) for s in data.split(b"\0") if s}
    if target not in files:
        raise ValueError("Choose a non-ignored Python file or provide --calls and --db")
    # Parse only files containing a possible import name at this distance.
    resolver = ScriptImports(files, LAB)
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
                    data = real.read_bytes()
                    tree = ast.parse(data, filename=str(src))
            except (OSError, SyntaxError, ValueError):
                warnings.add(f"unreadable: {src}")
                continue
            modules = {}
            for dest, line, _ in resolver.targets(src, tree, modules=modules, prefix=PREFIX):
                if dest in frontier:
                    paths[src] = ((src, line),) + paths[dest]
                    following.add(src)
                    yield paths[src]
                    break
            if src not in paths:
                for dest, line in file_loads(tree, PREFIX / src, modules, data=data):
                    if dest and dest.is_relative_to(PREFIX) and dest.relative_to(PREFIX) in frontier:
                        paths[src] = ((src, line),) + paths[dest.relative_to(PREFIX)]
                        following.add(src)
                        yield paths[src]
                        break
        frontier = following


def external_bases(tree, local_names):
    """Identify inheritance from imported libraries, never by the class name alone.

    Keep unknown bindings for review by the indexer. Resolve only direct imports,
    simple aliases and pytest's optional dependency idiom, in declaration order.
    """
    external = set()

    def origin(expr, bindings):
        if isinstance(expr, ast.Name):
            return bindings.get(expr.id)
        if isinstance(expr, ast.Attribute):
            prefix = origin(expr.value, bindings)
            if prefix:
                return prefix + "." + expr.attr
        if (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
                and expr.func.attr == "importorskip" and origin(expr.func.value, bindings) == "pytest"
                and expr.args and isinstance(expr.args[0], ast.Constant)
                and isinstance(expr.args[0].value, str)):
            return expr.args[0].value
        return None

    def scan(body, bindings):
        for node in body:
            if isinstance(node, ast.Import):
                for item in node.names:
                    root = item.name.split(".")[0]
                    bindings[item.asname or root] = item.name if item.asname else root
            elif isinstance(node, ast.ImportFrom):
                for item in node.names:
                    bindings[item.asname or item.name] = (
                        None if node.level else f"{node.module}.{item.name}")
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        bindings[target.id] = origin(node.value, bindings)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                child = bindings.copy()
                args = node.args
                for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
                    if arg:
                        child.pop(arg.arg, None)
                scan(node.body, child)
                bindings[node.name] = None
            elif isinstance(node, ast.ClassDef):
                foreign, other = set(), set()
                for base in node.bases:
                    expr = base.value if isinstance(base, ast.Subscript) else base
                    name = origin(expr, bindings)
                    if name:
                        group = other if name.split(".")[0] in local_names else foreign
                        group.add(name.split(".")[-1])
                    elif isinstance(expr, (ast.Name, ast.Attribute)):
                        other.add(expr.id if isinstance(expr, ast.Name) else expr.attr)
                external.update((node.lineno, node.name, base) for base in foreign - other)
                scan(node.body, bindings.copy())
                bindings[node.name] = None
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.If, ast.With, ast.AsyncWith, ast.Try)):
                # Imports inside a branch need not bind names in later statements.
                child = bindings.copy()
                if isinstance(node, (ast.For, ast.AsyncFor)):
                    for name in ast.walk(node.target):
                        if isinstance(name, ast.Name):
                            child.pop(name.id, None)
                scan(node.body, child)
                for handler in getattr(node, "handlers", ()):
                    scan(handler.body, bindings.copy())
                scan(getattr(node, "orelse", ()), bindings.copy())
                scan(getattr(node, "finalbody", ()), bindings.copy())

    scan(tree.body, {})
    return external


BUILTIN_CALLS = frozenset({"open", "next", "hash", "print"})
CALL_REVIEW = LAB / "_refactor/reviewed_calls.tsv"
CALL_REVIEW_SHA = "b08ba13bd4253cdbeb97a5286fdac0d8fcb3b4c6c91d222398da4f47916880e6"


def reviewed_calls():
    """Exclude only reviewed symbol collisions, scoped to both paths and both digests."""
    try:
        if CALL_REVIEW.resolve() != CALL_REVIEW or CALL_REVIEW.stat().st_size > 262144:
            return set()
        data = CALL_REVIEW.read_bytes()
    except (OSError, RuntimeError):
        return set()
    if hashlib.sha256(data).hexdigest() != CALL_REVIEW_SHA:
        return set()
    rows = (line.split("\t") for line in data.decode().splitlines()[1:])
    return {(src, dst, symbol, x, y) for decision, symbol, src, dst, x, y, note in rows
            if decision == "exclude"}


def bare_builtins(tree):
    """Only exclude names whose uses are unshadowed calls throughout this file."""
    candidates = set()
    bound = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "exec":
                return set()
            if node.func.id in BUILTIN_CALLS:
                candidates.add(node.func.id)
        elif isinstance(node, ast.alias):
            if node.name == "*":
                return set()
            bound.add(node.asname or node.name.split(".")[0])
        elif isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            bound.add(node.id)
        elif isinstance(node, ast.Attribute):
            bound.add(node.attr)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
        elif isinstance(node, ast.MatchMapping):
            bound.add(node.rest)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
                               ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            bound.add(node.name)
    return candidates - bound


def real_directory(parent, checked):
    """Check every ancestor once per scan, without following directory links."""
    missing = []
    path = parent
    while path not in checked:
        if path == path.parent or path.name == "..":
            return False
        missing.append(path)
        path = path.parent
    valid = checked[path]
    for path in reversed(missing):
        valid = valid and stat.S_ISDIR(path.lstat().st_mode)
        checked[path] = valid
    return checked[parent]


class InputScan:
    """Cache directory checks for one pass. Never cache leaf metadata."""

    def __init__(self, root):
        if root.resolve(strict=True) != root:
            raise ValueError("Linked input root")
        self.root = root
        self.checked = {root: True}

    def regular_stat(self, relative):
        if relative.is_absolute() or ".." in relative.parts or relative == Path("AGENTS.md"):
            raise ValueError("Unexpected graph input")
        path = self.root / relative
        if not real_directory(path.parent, self.checked):
            raise ValueError("Linked input directory")
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Unexpected input type")
        return info

    def verify(self):
        if self.root.resolve(strict=True) != self.root:
            raise ValueError("Input root changed")
        for path in self.checked:
            if not stat.S_ISDIR(path.lstat().st_mode):
                raise ValueError("Input directory changed")


def builtin_collision(root, path, sha, symbol, cache, scan=None):
    """Inspect only hash-matched Python callers with uncertain matches."""
    if symbol not in BUILTIN_CALLS or path.suffix != ".py":
        return False
    if path not in cache:
        cache[path] = set()
        file = root / path
        try:
            if (scan or InputScan(root)).regular_stat(path).st_size > 4 * 1024 * 1024:
                return False
            data = file.read_bytes()
            if hashlib.sha256(data).hexdigest() == sha:
                with diagnostic.catch_warnings():
                    diagnostic.simplefilter("ignore", SyntaxWarning)
                    cache[path] = bare_builtins(ast.parse(data, filename=str(path)))
        except (SyntaxError, ValueError, OSError, RecursionError):
            return False
    return symbol in cache[path]


def uncertain_call(candidates, strategy):
    """A single matching name in the index cannot establish the caller's binding."""
    return (strategy in ("suffix_match", "unique_name")
            or (isinstance(candidates, int) and candidates > 1))


def indexed_calls(db, target, symbol, depth, warnings):
    project = db.execute("SELECT name, root_path FROM projects WHERE root_path IN (?, ?)",
                         (str(LAB), str(LAB.parents[1]))).fetchall()
    if len(project) != 1:
        raise ValueError("Expected one index for this Lab root")
    project, root = project[0]
    root = Path(root)
    target = LAB.relative_to(root) / target
    checked, builtins = {}, {}
    reviewed = reviewed_calls()
    prefix = PREFIX if root == LAB else Path()

    def current(path):
        if path not in checked:
            row = db.execute("SELECT sha256 FROM file_hashes WHERE project=? AND rel_path=?",
                             (project, str(path))).fetchone()
            file = root / path
            checked[path] = row[0] if (row and path != Path("AGENTS.md") and not path.is_absolute()
                                      and file.resolve() == file and file.is_file()
                                      and hashlib.sha256(file.read_bytes()).hexdigest() == row[0]) else None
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
        for caller, filename, line, candidates, strategy, callee, dest in db.execute("""
            SELECT n.id, n.file_path, coalesce(json_extract(e.properties,'$.line'), n.start_line),
                   json_extract(e.properties,'$.candidates'), json_extract(e.properties,'$.strategy'), t.name, t.file_path
            FROM edges e JOIN nodes n ON n.id=e.source_id JOIN nodes t ON t.id=e.target_id
            WHERE e.project=? AND e.target_id=? AND e.type='CALLS'
            ORDER BY n.file_path, n.start_line""", (project, node)):
            if caller in seen:
                continue
            path = Path(filename)
            if not current(path):
                warnings.add(f"stale: {path}")
                continue
            if uncertain_call(candidates, strategy):
                if (str(prefix / path), str(prefix / dest), callee, checked[path], checked.get(Path(dest))) in reviewed:
                    continue
                if builtin_collision(root, path, checked[path], callee, builtins):
                    continue
                line = f"{line}?"
                warnings.add("ambiguous symbol matches marked ?")
            seen.add(caller)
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
    if __package__:
        from . import repo_graph
    else:
        import repo_graph
    for hint in repo_graph.impact_hints([PREFIX / target]):
        print(hint)


if __name__ == "__main__":
    main()
