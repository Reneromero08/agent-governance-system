"""Inspect transitive import origins without executing initializers or drivers."""
import ast
from pathlib import Path

from _lib.runtime.imports import _dependencies, origin, plan
from _refactor.local_paths import local_path


def _package_branches(tree, package):
    """Imported helpers use package imports, even when also runnable directly."""
    if any(isinstance(n, ast.Name) and n.id == "__package__"
           and isinstance(n.ctx, (ast.Store, ast.Del)) for n in ast.walk(tree)):
        return
    for stmt in tree.body:
        if not isinstance(stmt, ast.If):
            continue
        test = stmt.test
        if isinstance(test, ast.Name) and test.id == "__package__":
            take = bool(package)
        elif (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.In)
              and isinstance(test.left, ast.Name) and test.left.id == "__package__"
              and isinstance(test.comparators[0], ast.Tuple)
              and all(isinstance(v, ast.Constant) and isinstance(v.value, str)
                      for v in test.comparators[0].elts)):
            take = package in {v.value for v in test.comparators[0].elts}
        else:
            continue
        if take:
            stmt.orelse = []
        else:
            stmt.body = []


def package_plan(root, relative, *, search=None):
    """Walk reachable static Lab imports and package initializers exactly once."""
    argv, imports = plan(root, relative, search=search)
    entry = Path(relative)
    checked = {entry}
    pending = [entry, *imports.values()]
    while pending:
        item = pending.pop()
        for parent in item.parents:
            if parent == Path("."):
                break
            init = parent / "__init__.py"
            if init not in checked and (root / init).is_file():
                key = ".".join(parent.parts)
                if origin(root, key, search=search) != root / init:
                    raise ValueError(f"Package collision: {key}")
                imports[key] = init
                pending.append(init)
        if item in checked or (root / item).is_dir():
            continue
        checked.add(item)
        path = local_path(root, item)
        module = ".".join(item.with_suffix("").parts)
        for name, dest in _dependencies(root, path, module, search, package_branches=_package_branches).items():
            if imports.setdefault(name, dest) != dest:
                raise ValueError(f"Conflicting origin: {name}")
            if dest not in checked and not (root / dest).is_dir():
                pending.append(dest)
    return argv, imports
