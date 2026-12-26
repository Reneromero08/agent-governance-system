"""Common path, dependency and process handling for reviewed Lab commands."""
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import sys

from _lib.env_paths import lab_root
from _lib.experiments import checked_bytes
from _lib.verification import require_checks
from .imports import origin
from _refactor.local_paths import local_path


@dataclass(frozen=True)
class Target:
    module: str
    purpose: str
    args: tuple[str, ...] = ()
    packages: tuple[str, ...] = ()
    lean: bool = False
    build: bool = False


def _module(target):
    require_checks()
    if not re.fullmatch(r"_(?:tools|refactor)(?:\.[a-zA-Z_]\w*)+", target.module):
        raise ValueError("Expected a Lab tool module")
    root = lab_root()
    expected = local_path(root, target.module.replace(".", "/") + ".py")
    if origin(root, target.module) != expected:
        raise ValueError(f"Target resolves to a different module: {target.module}")


def command(target, *, build_dir=None):
    """Build a fixed module invocation in this interpreter. No shell or forwarded options."""
    _module(target)
    if target.build != (build_dir is not None):
        raise ValueError("Build target needs --build-dir" if target.build else "Unexpected --build-dir")
    argv = [sys.executable, "-E", "-s", "-B", "-m", target.module, *target.args]
    if target.build:
        path = Path(build_dir).resolve(strict=True)
        if not path.is_dir():
            raise ValueError("Expected an existing Scratch directory")
        argv.extend(("--build-dir", str(path)))
    return argv


def preflight(target):
    """Probe the child interpreter's import paths without loading a research driver."""
    _module(target)
    if target.packages:
        probe = ("import importlib.util as u, sys\n"
                 "missing = [p for p in sys.argv[1:] if u.find_spec(p) is None]\n"
                 "if missing: sys.exit('Missing packages: ' + ', '.join(missing))")
        proc = subprocess.run([sys.executable, "-E", "-s", "-B", "-c", probe, *target.packages],
                              cwd=lab_root(), capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr.strip() or "Dependency probe failed")
    if target.lean:
        from _lib.lean_replay import compiler
        compiler("4.37.1")


def launch(target, *, build_dir=None):
    argv = command(target, build_dir=build_dir)
    preflight(target)
    return subprocess.run(argv, cwd=lab_root()).returncode


def load_reviewed(driver, digest, *, runner, modules):
    """Contain path edits made by a historical driver during a non-main import.

    Only for reviewed internal drivers with safe top-level code. This is not a sandbox.
    Restore declared helper modules and sys.path even after an import failure.
    """
    require_checks()
    root = lab_root()
    path = local_path(root, driver)
    checked_bytes(path, digest)
    saved_path = sys.path[:]
    saved = {name: sys.modules[name] for name in modules if name in sys.modules}
    for _, relative, pin in modules.values():
        checked_bytes(local_path(root, relative), pin)
    try:
        for name in modules:
            sys.modules.pop(name, None)
        result = runner(str(path))
        for name, (alias, relative, pin) in modules.items():
            actual = result.get(alias)
            expected = local_path(root, relative)
            if (actual is None or Path(actual.__file__).resolve() != expected
                    or sys.modules.get(name, actual) is not actual):
                raise ValueError(f"Unexpected module origin: {name}")
            checked_bytes(expected, pin)
        checked_bytes(path, digest)
        return result
    finally:
        sys.path[:] = saved_path
        for name in modules:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
