"""Small read-only bindings between pinned evidence, files and declared Lean theorems."""
from hashlib import sha256
from pathlib import PurePosixPath
import re
import subprocess

from _lib.experiments import decode


def historical_json(root, path, revision, digest):
    """Read a manifest from an exact commit without touching the index or checkout."""
    path = PurePosixPath(path)
    if (not re.fullmatch("[0-9a-f]{40}", revision) or path.is_absolute() or ".." in path.parts
            or path.suffix != ".json"):
        raise ValueError("Expected a full revision and Lab-relative JSON file")
    raw = subprocess.check_output(["git", "cat-file", "blob", f"{revision}:THOUGHT/LAB/{path}"], cwd=root)
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Historical manifest drift at {revision}")
    return decode(raw)


def declarations(data, names):
    """Locate a literal theorem and its published query in a reviewed standalone source.

    This is a citation check. Only a separate live kernel pass validates proof dependencies.
    """
    from FORMALGEN.formalgen.lean_certifier import _strip_comments_and_strings

    source = _strip_comments_and_strings(data.decode())
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected distinct theorem names")
    result = {}
    for name in names:
        if not re.fullmatch(r"\w+", name):
            raise ValueError(f"Expected a local declaration name: {name}")
        found = list(re.finditer(rf"(?m)^[ \t]*theorem[ \t]+{name}(?=\s|:)", source))
        queries = re.findall(rf"(?m)^#print axioms (?:\w+\.)*{name}[ \t]*$", source)
        if len(found) != 1 or len(queries) != 1:
            raise ValueError(f"Missing or ambiguous declaration or query: {name}")
        result[name] = source.count("\n", 0, found[0].start()) + 1
    return result
