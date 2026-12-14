"""Check or explicitly launch a reviewed CAT_CAS script against the current HOLO API."""
import argparse
import ast
import hashlib
from importlib.machinery import PathFinder
from pathlib import Path
import sys
from types import ModuleType

LAB = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(LAB))
from _lib.env_paths import repo_root

CORE = Path("EIGEN_HOLO/holo/compression/image/holo_core.py")
RUST = Path("EIGEN_HOLO/eigen_buddy/core/rust_ffi/target/release")
SOURCES = Path("_tools/holo_sources.sha256")
LOOKUP = b'next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())'


def read(path):
    disk = LAB / path
    if path.is_absolute() or ".." in path.parts or disk.resolve() != disk or not disk.is_file():
        raise ValueError(f"Missing or redirected Lab file: {path}")
    return disk.read_bytes()


def sources():
    result = {}
    for line in read(SOURCES).decode().splitlines():
        digest, name = line.split("  ", 1)
        path = Path(name)
        if (not path.is_relative_to("CAT_CAS") or path.suffix != ".py" or ".." in path.parts
                or path in result or len(digest) != 64):
            raise ValueError(f"Invalid HOLO source entry: {name}")
        result[path] = digest
    if not result:
        raise ValueError("Empty HOLO source list")
    return result


def inputs(path, data):
    """Only flag known local prerequisites. Do not load models or native extensions."""
    for token, name in ((b"gold_pairs_quick.pt", "gold_training_data/gold_pairs_quick.pt"),
                        (b"qwen_0.5b", "gemini_update/qwen_0.5b")):
        target = path.parent / name
        if token in data and not (LAB / target).exists():
            yield str(target)
    if b"import catalytic_ffi" in data and not PathFinder.find_spec("catalytic_ffi", [str(LAB / RUST)]):
        yield str(RUST / "catalytic_ffi")


def prepare(path, digest):
    """Replace exactly one reviewed expression in memory. Keep file and line locations."""
    data = read(path)
    if hashlib.sha256(data).hexdigest() != digest or data.count(LOOKUP) != 1:
        raise ValueError(f"Unreviewed HOLO source or root lookup: {path}")
    root = repo_root()
    if root / "THOUGHT/LAB" != LAB or read(Path(".agent-root")).strip() != b"ags-lab-root-v1":
        raise ValueError("Unexpected Lab checkout")
    replacement = f"Path({ascii(str(root))})".encode("ascii")
    tree = ast.parse(data.replace(LOOKUP, replacement), str(LAB / path))
    names = sorted({a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                    and n.module == "holo_core" and not n.level for a in n.names})
    if not names:
        raise ValueError(f"No HOLO imports in {path}")
    return tree, dict(path=str(path), symbols=names, absent_local=list(inputs(path, data)))


def inspect(selected=None):
    """Static only. Verification of the real module is a separate, opt-in check."""
    approved = sources()
    if selected is not None:
        if selected not in approved:
            raise ValueError(f"Not a reviewed HOLO entry: {selected}")
        approved = {selected: approved[selected]}
    api = {n.name for n in ast.parse(read(CORE)).body if isinstance(n, ast.FunctionDef)}
    for path, sha in approved.items():
        try:
            tree, row = prepare(path, sha)
            compile(tree, str(LAB / path), "exec")
            missing = set(row["symbols"]) - api
            if missing:
                raise ValueError(f"Missing HOLO definitions: {sorted(missing)}")
            yield row
        except (OSError, SyntaxError, ValueError) as exc:
            yield dict(path=str(path), error=str(exc))


def check_api(rows):
    import importlib
    sys.path.insert(0, str((LAB / CORE).parent))
    core = importlib.import_module("holo_core")
    if Path(core.__file__).resolve() != LAB / CORE:
        raise ValueError("Unexpected HOLO module")
    for name in {n for row in rows for n in row["symbols"]}:
        if not callable(getattr(core, name, None)):
            raise ValueError(f"Unavailable HOLO function: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Import only the shared HOLO API")
    mode.add_argument("--run", type=Path, help="Execute one reviewed Lab-relative experiment")
    args = parser.parse_args()
    rows = list(inspect(args.run))
    for row in rows:
        if "error" in row:
            parser.error(row["error"])
    check_api(rows)
    if args.check:
        print(f"HOLO API OK for {len(rows)} scripts. No experiments executed.")
        return
    row, = rows
    if row["absent_local"]:
        parser.error("Absent local prerequisites: " + ", ".join(row["absent_local"]))
    path = args.run
    tree, _ = prepare(path, sources()[path])
    filename = str(LAB / path)
    sys.argv = [filename]
    sys.path.insert(0, str((LAB / path).parent))
    module = ModuleType("__main__")
    module.__file__ = filename
    sys.modules["__main__"] = module
    print(f"Compatibility run using current HOLO and corrected root: {path}", file=sys.stderr)
    exec(compile(tree, filename, "exec"), vars(module))


if __name__ == "__main__":
    main()
