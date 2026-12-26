"""Plan Lab module launches and check local imports without executing a driver."""
import ast
from importlib.machinery import PathFinder
from importlib.util import resolve_name
import keyword
from pathlib import Path
import sys

from _refactor.local_paths import local_path


def path_edits(tree):
    """Lines with direct mutations, including sys aliases and slice assignments."""
    names, paths = {"sys"}, set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names.update(a.asname or "sys" for a in n.names if a.name == "sys")
        elif isinstance(n, ast.ImportFrom) and n.module == "sys" and not n.level:
            paths.update(a.asname or "path" for a in n.names if a.name == "path")

    def is_path(expr):
        return ((isinstance(expr, ast.Name) and expr.id in paths)
                or (isinstance(expr, ast.Attribute) and expr.attr == "path"
                    and isinstance(expr.value, ast.Name) and expr.value.id in names))

    edits = set()
    for n in ast.walk(tree):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and is_path(n.func.value)
                and n.func.attr in {"append", "extend", "insert", "remove", "reverse", "clear",
                                    "pop", "sort", "__setitem__", "__delitem__"}):
            edits.add(n.lineno)
        elif isinstance(getattr(n, "ctx", None), (ast.Store, ast.Del)):
            if is_path(n) or (isinstance(n, ast.Subscript) and is_path(n.value)):
                edits.add(n.lineno)
    return sorted(edits)


def origin(root, module, *, search=None):
    """Resolve each component without importing package initializers or following links."""
    root = Path(root)
    locations = [str(root), *(sys.path if search is None else search)]
    expected = root
    for part in module.split("."):
        if not part.isidentifier() or keyword.iskeyword(part):
            raise ValueError(f"Not a module name: {module}")
        expected /= part
        spec = PathFinder.find_spec(part, locations)
        if spec is None or expected.resolve() != expected:
            raise ValueError(f"Missing or redirected local module: {module}")
        if spec.submodule_search_locations is not None:
            locations = list(spec.submodule_search_locations)
            if set(map(Path, locations)) != {expected}:
                raise ValueError(f"Shadowed package: {module}")
            target = expected / "__init__.py" if spec.origin else expected
        else:
            locations = []
            target = expected.with_suffix(".py")
        if target.resolve() != target or (spec.origin and Path(spec.origin) != target):
            raise ValueError(f"Shadowed or redirected module: {module}")
    return target


def plan(root, relative, *, search=None):
    """Validate one entry point and its direct static Lab imports. Return the command and origins."""
    path = local_path(root, relative)
    if path.suffix != ".py" or path.name == "__init__.py":
        raise ValueError("Expected a Python module, not a package")
    rel = path.relative_to(root).with_suffix("")
    module = ".".join(rel.parts)
    if origin(root, module, search=search) != path:
        raise ValueError(f"Module collision: {module}")
    direct = _dependencies(root, path, module, search)
    return [sys.executable, "-E", "-s", "-B", "-m", module], direct


def _dependencies(root, path, module, search, *, package_branches=None):
    relative = path.relative_to(root)
    tree = ast.parse(path.read_bytes(), filename=str(relative))
    if package_branches:
        package_branches(tree, module.rpartition(".")[0])
    edits = path_edits(tree)
    if edits:
        raise ValueError(f"sys.path mutation at {relative}:{edits[0]}")
    imports = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names = [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.level:
            try:
                name = resolve_name("." * n.level + (n.module or ""), module.rpartition(".")[0])
            except ImportError as exc:
                raise ValueError(f"Invalid relative import at {relative}:{n.lineno}") from exc
            names = [name] if n.module else [name + "." + a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            names = [n.module]
        else:
            continue
        for name in names:
            first = name.partition(".")[0]
            if path.parent != root and ((path.parent / (first + ".py")).is_file()
                                        or (path.parent / first / "__init__.py").is_file()):
                raise ValueError(f"Use an explicit relative import for {name} at {relative}:{n.lineno}")
            if (first in {"_lib", "_tools", "_refactor", relative.parts[0]} or
                    (root / first).is_dir() or (root / (first + ".py")).is_file()):
                target = origin(root, name, search=search)
                imports[name] = target.relative_to(root)
                if (isinstance(n, ast.ImportFrom) and n.module
                        and (target.is_dir() or target.name == "__init__.py")):
                    base = target if target.is_dir() else target.parent
                    for alias in n.names:
                        child = base / alias.name
                        if child.with_suffix(".py").is_file() or child.is_dir():
                            qname = name + "." + alias.name
                            imports[qname] = origin(root, qname, search=search).relative_to(root)
    return imports
