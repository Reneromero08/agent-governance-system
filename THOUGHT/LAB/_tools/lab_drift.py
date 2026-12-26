"""Review sealed paths and new architecture risks without executing a research driver."""
import ast
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path, PurePosixPath
import re
import subprocess
import warnings

from _lib.experiments import decode
from _lib.runtime.imports import path_edits
from _refactor.local_paths import local_path
from _tools import lab_inventory as inventory

LAB = inventory.LAB
PREFIX = inventory.PREFIX
REPORTS = "CAT_CAS/active/birth_of_a_compass/knowability_reports/"
# scientist_run.seal and kinetic_run.lock store p.name, including their
# external plan. Never infer provenance from whichever file has matching bytes.
LEGACY_MAPS = {REPORTS + "scientist_ledger.json": "085",
               REPORTS + "scientist_records.json": "085",
               REPORTS + "kinetic_ledger.json": "086"}


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=LAB)


def lab_name(name):
    name = name.removeprefix(PREFIX)
    p = PurePosixPath(name)
    if (p.is_absolute() or ".." in p.parts or not p.parts or str(p) != name
            or any(c in name for c in "\r\n\0\\")):
        raise ValueError("Expected a Lab-relative file")
    return name


def seal_target(src, key):
    name = lab_name(key)
    trial = LEGACY_MAPS.get(src)
    if not trial or "/" in key:
        return name
    if name == trial + ".plan.json":
        return "_research/gates/compass-counterfactual/" + name
    if name.endswith(".plan.json"):
        raise ValueError(f"Unexpected plan in {src}")
    return REPORTS + name


def seals(db, files, scope=None, *, drafts=None):
    """Find path pins even when the current digest can no longer resolve a hash edge."""
    base = PurePosixPath(lab_name(scope)) if scope else None
    for src, pin, ptr in db.execute(
            "SELECT path,sha,ptr FROM pins WHERE instr(path,?)=1 AND instr(ptr,'/seal/')=1", (PREFIX,)):
        key = ptr[len("/seal/"):]
        if "/" in key:
            continue
        try:
            name = seal_target(src[len(PREFIX):], key.replace("~1", "/").replace("~0", "~"))
        except ValueError:
            raise ValueError(f"Invalid named seal in {src} at {ptr}") from None
        if base and not PurePosixPath(name).is_relative_to(base):
            continue
        state = "sealed" if files.get(name) == pin else "seal mismatch or absent"
        if name not in files and drafts and drafts.get(name) == pin:
            state = "draft only (hash matches)"
        yield dict(path=src[len(PREFIX):], line=1, target=name, kind=state, pointer=ptr, sha256=pin)


def ledger_check(names):
    """Pre-edit check. Include unpublished ledgers and check them independently of graph freshness."""
    wanted = {lab_name(n) for n in names}
    from _tools.external_consumers import holds
    matches = holds(wanted)
    records = [p for p in LEGACY_MAPS if p.endswith("_records.json")]
    for raw in git("ls-files", "-co", "--exclude-standard", "-z", "--", "*_ledger.json", *records).split(b"\0"):
        if not raw:
            continue
        src = raw.decode()
        doc = decode(local_path(LAB, src).read_bytes())
        if not isinstance(doc, dict) or "seal" not in doc:
            continue
        seal = doc["seal"]
        if isinstance(seal, str) and re.fullmatch("[a-f0-9]{64}", seal):
            continue  # A scalar seal has no file names.
        if not isinstance(seal, dict):
            raise ValueError(f"Inspect unrecognized seal in {src}")
        for key in seal:
            name = seal_target(src, key)
            if name in wanted:
                matches.append((name, src))
            elif "/" not in key and src not in LEGACY_MAPS:
                # Unreviewed bare keys may refer to siblings or external paths.
                # A matching basename is a hold, never evidence of a valid pin.
                if any(PurePosixPath(p).name == key for p in wanted):
                    raise ValueError(f"Ambiguous input {key} in {src}. Check its writer.")
    return sorted(matches)


def blobs(rev, paths, issues, indexed=None):
    """Read immutable blobs with a single batch process. Never use the checkout as a fallback."""
    if not re.fullmatch("[a-f0-9]{40}", rev):
        raise ValueError("Expected a full revision")
    with subprocess.Popen(["git", "--no-optional-locks", "cat-file", "--batch"], cwd=LAB,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as cat:
        for name in sorted(paths):
            name = lab_name(name)
            cat.stdin.write(f"{rev}:{PREFIX}{name}\n".encode())
            cat.stdin.flush()
            header = cat.stdout.readline().split()
            if header[-1:] == [b"missing"]:
                if indexed is not None:
                    issues.append(name)
                continue
            if len(header) != 3 or header[1] != b"blob":
                raise ValueError(f"Unexpected Git object for {name}")
            raw = cat.stdout.read(int(header[2]))
            if cat.stdout.read(1) != b"\n":
                raise ValueError("Short Git batch read")
            if indexed is not None and sha256(raw).hexdigest() != indexed.get(name):
                issues.append(name)
                continue
            yield name, raw
        cat.stdin.close()
        if cat.wait():
            raise ValueError("Failed to read Git sources")


def sources(rev, paths, issues, indexed=None):
    for name, raw in blobs(rev, paths, issues, indexed):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(raw, filename=name)
        except (ValueError, SyntaxError):
            issues.append(name)
            continue
        yield name, tree


def inspect(path, tree, files):
    for row in inventory.writers(path, tree, files):
        yield dict(row, kind="tracked JSON writer", reuse="_lib/experiments/outputs.py")
    for line in path_edits(tree):
        yield dict(path=path, line=line, target="_lib/runtime/packages.py", kind="sys.path edit")
    for row in inventory.functions(path, tree, files, numeric=True):
        yield dict(row, kind="review numeric helper " + row["kind"])
    for row in inventory.functions(path, tree, files, numeric=False):
        yield row


def signature(row):
    return row["kind"], row["target"], row.get("signature")


def compare(changed, before, after, files, *, routes=None):
    """Match exact helper syntax in changed drivers and shared libraries. Ignore line motion."""
    prior = defaultdict(Counter)
    for path, tree in before:
        prior[path].update(map(signature, inspect(path, tree, files)))
    groups = defaultdict(set)
    new = []
    for path, tree in after:
        for row in inspect(path, tree, files):
            if row["kind"] == "same syntax":
                groups[row["target"]].add((path, row["name"]))
            if path not in changed:
                continue
            key = signature(row)
            if prior[path][key]:
                prior[path][key] -= 1
            else:
                new.append(row)
    for row in new:
        if row["kind"] != "same syntax":
            yield row
            continue
        if routes:
            from _tools.adapter_links import suggestions
            yield from suggestions(row, files, routes)
        matches = [(p, name) for p, name in groups[row["target"]] if p != row["path"]]
        if matches:
            target, name = min(matches, key=lambda x: ("_lib" not in Path(x[0]).parts, x))
            yield dict(row, target=target, kind=f"same syntax as {name}", matches=len(matches))


def drift(db, head, files, issues, against=None):
    if not re.fullmatch("[0-9a-f]{40}", head) or (against and not re.fullmatch("[0-9a-f]{7,40}", against)):
        raise ValueError("Use a Git commit ID as the drift baseline")
    base = git("rev-parse", "--verify", (against or head + "^") + "^{commit}").decode().strip()
    if subprocess.run(["git", "merge-base", "--is-ancestor", base, head], cwd=LAB).returncode:
        raise ValueError("Drift baseline must be an ancestor of the indexed revision")
    names = git("diff", "--no-ext-diff", "--no-renames", "--name-only", "--relative", "-z",
                base, head, "--", ".")
    changed = {p.decode() for p in names.split(b"\0") if p}
    for row in seals(db, files):
        if row["target"] in changed:
            yield dict(row, kind="changed input, " + row["kind"])
    drivers = {p for p in changed if p.endswith(".py") and p in files}
    if not drivers:
        return
    shared = {p for p in files if p.endswith(".py") and "_lib" in PurePosixPath(p).parts}
    from _tools.adapter_links import signatures
    try:
        routes = signatures(head, files)
    except ValueError as exc:
        # Preserve every other drift check when a reviewed example is unavailable.
        issues.append(f"Adapter review unavailable: {exc}")
        routes = {}
    yield from compare(drivers, sources(base, drivers, issues),
                       sources(head, drivers | shared, issues, files), files, routes=routes)
