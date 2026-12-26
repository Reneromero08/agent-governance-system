"""Join the pinned FormalGen catalogue to independent replay inputs, without running Lean."""
import ast

from _lib.experiments import decode
from _tools import catos_replay, qcat_proofs
from _tools.lab_drift import blobs

PROVIDER = "FORMALGEN/formalgen/theorem_library.py"
LIBRARY = "QCAT_HOLO/wave13_transfer/library.json"
CATALOGUE = "QCAT_HOLO/wave13_transfer/catalogue.json"
CATOS = "_tools/catos_frontier.sha256"


def _read(head, files, paths):
    issues = []
    data = dict(blobs(head, paths, issues, files))
    if issues or set(data) != set(paths):
        raise ValueError("Unverified theorem inputs at graph revision")
    return data


def _receipts(catos):
    waves = qcat_proofs.WAVES + qcat_proofs.SILENT_WAVES + qcat_proofs.NAMED_WAVES
    for index, (source, sha, result, digest, *_) in enumerate(waves, 1):
        yield f"wave{index}", source, sha, result, digest, "_tools/qcat_proofs.py"
    entries = catos_replay.pins()
    if catos != catos_replay.PINS.read_bytes():
        raise ValueError("CatOS pins differ from graph")
    base = catos_replay.FRONTIER.relative_to(catos_replay.LAB)
    for version in (444, 445, 446):
        names = [name for name in entries if f"_v{version}_" in name]
        proof, = [n for n in names if n.endswith(".lean")]
        result, = [n for n in names if n.endswith("_results.json")]
        yield (f"catos{version}", str(base / proof), entries[proof],
               str(base / result), entries[result], "_tools/catos_replay.py")


def join(library, catalogue, receipts, files):
    seen = set()
    modules = set()
    for module, source, sha, result, digest, checker in receipts:
        spec, entry = library[module], catalogue[module]
        if (module in modules or spec["path"] != source or spec["sha256"] != sha
                or entry["source"] != sha or files.get(source) != sha or files.get(result) != digest):
            raise ValueError(f"Proof or receipt pin mismatch in {module}")
        modules.add(module)
        names = {name for name, t in entry["theorems"].items() if t["named"] is True}
        if names != set(spec["named"]) or len(names) != len(spec["named"]):
            raise ValueError(f"Selection mismatch in {module}")
        for name, theorem in entry["theorems"].items():
            key = sha, theorem["lean"]
            if key in seen or not key[1].endswith("." + name):
                raise ValueError("Ambiguous declaration")
            seen.add(key)
            yield dict(path=source, line=1, target=result, sha256=sha, receipt_sha256=digest,
                       name=module + "." + name, checker=checker, **theorem,
                       kind="named" if name in names else "supporting")
    if modules != set(library) or modules != set(catalogue):
        raise ValueError("Incomplete theorem coverage")


def links(head, files, query=None):
    raw = _read(head, files, (PROVIDER, LIBRARY, CATALOGUE, CATOS))
    # Inspect the indexed provider as data. No import of a live research package.
    pins = {node.targets[0].id: node.value.value for node in ast.parse(raw[PROVIDER]).body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)}
    if pins.get("MANIFEST") != files[LIBRARY] or pins.get("INDEX_HASH") != files[CATALOGUE]:
        raise ValueError("FormalGen index mismatch")
    rows = list(join(decode(raw[LIBRARY]), decode(raw[CATALOGUE]), _receipts(raw[CATOS]), files))
    _read(head, files, {r[k] for r in rows for k in ("path", "target")})
    term = (query or "").casefold()
    return [r for r in rows if any(term in r[k].casefold()
            for k in ("name", "lean", "path", "target", "proposition", "binders"))]
