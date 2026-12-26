"""Read CAT_CAS inputs from Lab packages without changing module search order."""
from pathlib import Path, PureWindowsPath

from CAT_CAS._lib import paths
from _lib.env_paths import lab_root, repo_root
from _lib.evidence.files import sha256_file
from _refactor.local_paths import local_path


def resolve_input(name, *, expected=None):
    """Resolve a local input alias. Output writers must always choose independent destinations."""
    root = lab_root() / "CAT_CAS"
    if paths.cat_cas_root() != root or paths.repo_root() != repo_root():
        raise ValueError("Unexpected CAT_CAS import origin")
    win = PureWindowsPath(str(name))
    if win.anchor or ".." in win.parts or not win.parts:
        raise ValueError("Expected a relative CAT_CAS input")
    relative = Path(*win.parts)
    for prefix in (Path("THOUGHT/LAB/CAT_CAS"), Path("CAT_CAS")):
        if relative.is_relative_to(prefix):
            relative = relative.relative_to(prefix)
            break
    if any(":" in part for part in relative.parts):
        raise ValueError("Drive paths are not relative inputs")
    # Keep live-file precedence and schedule aliases in the canonical reader.
    candidate = paths.resolve_path(relative, base=root)
    result = local_path(root, candidate.relative_to(root))
    if expected is not None:
        sha256_file(result, expected=expected)
    return result
