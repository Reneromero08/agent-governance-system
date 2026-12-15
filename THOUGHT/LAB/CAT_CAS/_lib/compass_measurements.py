"""Read Compass measurement graphs without importing their generators.

FRAME: calibration. All graph paths are Lab-relative. Only a declared file
field binds a digest to a path. A hash of a computation is not a file.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from .compass_beliefs import vote, visible
from .compass_replay import buyer, journal, ordered_rows


LAB = Path(__file__).resolve().parents[2]
COMPASS = Path("CAT_CAS/active/birth_of_a_compass")
LIB = Path("CAT_CAS/_lib")
ADAPTIVE = COMPASS / "adaptive_memory"
ONLINE = COMPASS / "online_map"
RECALL = COMPASS / "rule_recall"
EXTERNAL = {Path("CAT_CAS/active/birth_of_a_distinction/world.py"), Path("_lib/formula.py")}

# These older reports used p.name for imports from a sibling directory.
# Resolve the declared producer, never an arbitrary equal basename.
ALIASES = {
    (COMPASS / experiment, "apparatus.py"): COMPASS / "automorphic_instruments/apparatus.py"
    for experiment in ("diagnosing_ambiguity", "divisor_tesseract", "radical_readout",
                       "selective_resolution", "budgeted_trust")
}
ALIASES[COMPASS / "divisor_tesseract", "blind.py"] = COMPASS / "blind_geometry/blind.py"
for filename in ("faults.json", "run.py", "policy.py"):
    ALIASES[COMPASS / "budgeted_trust", filename] = COMPASS / "selective_resolution" / filename
for filename in ("observer.py", "benchmark.py"):
    ALIASES[COMPASS / "selective_resolution", filename] = COMPASS / "diagnosing_ambiguity" / filename

# The V15.1 and V16 kernel records stored basenames for these imports.
# Keep each lookup local to the declaring directory and the exact producer.
BRIDGE = COMPASS / "neon_compass_aids/knowability_bridge"
for experiment, producer, filenames in (
    ("audit_v15_1", "v11_modular_core", ("plugin_factored_neural_patch.c",)),
    ("audit_v15_1", "", ("unite_4pillars_grand_v15_1.py",)),
    ("v16", "", ("compass_wall3_linear_s2m_50pct_clean_results.json",
                 "compass_wall3_sub2m_and_10ary_tree_results.json",
                 "unite_4pillars_closed_loop_v2.py", "unite_4pillars_grand_v3.py",
                 "holo_qemu_unified_4pillar_vm_v10.c")),
    ("v16", "v11_modular_core", ("plugin_factored_neural_patch.c", "plugin_wall4_gf2_probsat.c",
                                 "v11_legacy_ops.c", "v11_core_registry.c")),
    ("v16", "audit_v15_1", ("regression.py", "guarded_regression_receipt.json",
                            "hardening_receipt.json", "guarded_feedback_receipt.json", "guarded_feedback.py")),
):
    for filename in filenames:
        ALIASES[BRIDGE / experiment, filename] = BRIDGE / producer / filename

# Aliases in published records whose field names are not the file names.
LINKS = {
    ADAPTIVE / "policy.json": dict(paid="train_paid.jsonl", search="search.json", code="fit.py",
                                   selector="retention.py", alignment="../online_map/shrinkage.py",
                                   tracker=LIB / "compass_beliefs.py"),
    ADAPTIVE / "public.json": dict(actions="actions.jsonl", input="test_paid.jsonl", model="policy.json",
                                   driver="public_run.py"),
    ADAPTIVE / "results.json": dict(tape="test_tape.json", public="public.json", code="forget.py",
                                    scoring="scorecard.py"),
    ONLINE / "blind.json": dict(library=LIB / "compass_beliefs.py", engine="blind_replay.py",
                                projection="project_observations.py", scores="results.json",
                                observed="observed.jsonl"),
    RECALL / "blind.json": dict(input="observations.jsonl", actions="actions.jsonl",
                                policy="../adaptive_memory/policy.json", learner="slot.py", driver="blind.py"),
    RECALL / "results.json": dict(tape="tape.json", blind="blind.json", evaluation="recall.py",
                                  arithmetic="scores.py"),
}


def parse(raw):
    def unique(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError(f"Duplicate JSON key: {key}")
            obj[key] = value
        return obj
    return json.loads(raw, object_pairs_hook=unique)


def relative(home, name):
    """Canonical Compass paths and the two explicitly shared Lab inputs."""
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError(f"Invalid measurement path: {name!r}")
    target = Path(os.path.normpath(home / name))
    if ((not target.is_relative_to(COMPASS) and target not in EXTERNAL)
            or os.path.relpath(target, home) != name):
        raise ValueError(f"Invalid measurement path: {name!r}")
    return target


def adaptive_sources(sources, test):
    """The frozen adaptive source map is also embedded by later experiments."""
    yield LIB / "compass_replay.py", sources["io"]
    yield LIB / "compass_beliefs.py", sources["decoder"]
    yield ADAPTIVE / "panels.py", sources["engine"]
    yield ADAPTIVE / "PROTOCOL.md", sources["protocol"]
    yield ONLINE / "records.jsonl", sources["previous"]
    if test:
        yield ADAPTIVE / "policy.json", sources["policy"]
    if not isinstance(sources["parent"], dict) or not sources["parent"]:
        raise ValueError("Missing parent sources")
    for name, digest in sources["parent"].items():
        yield relative(COMPASS, name), digest


def dependencies(record, data):
    """Yield exact (target, SHA-256) edges for journal layouts and reports."""
    home = record.parent
    if not isinstance(data, dict):
        if record in LINKS or record.name.endswith("tape.json") or record.name == "results.json":
            raise ValueError(f"Expected object in {record}")
        return
    for field, name in LINKS.get(record, {}).items():
        yield name if isinstance(name, Path) else relative(home, name), data[field]
    if record == RECALL / "tape.json":
        sources = data["sources"]
        yield home / "observations.jsonl", data["observed"]
        yield home / "PROTOCOL.md", sources["registered"]
        yield home / "acquisition.py", sources["engine"]
        yield ADAPTIVE / "test_raw.jsonl", sources["previous"]
        yield from adaptive_sources(sources["parent"], True)
    if home == ADAPTIVE and record.name in ("train_tape.json", "test_tape.json"):
        yield from adaptive_sources(data["sources"], record.name == "test_tape.json")

    # Standard source maps bind paths relative to their declaring experiment.
    if record.name == "tape.json":
        if not (data.get("hashes") or data.get("sources")):
            raise ValueError("Missing tape sources")
        yield home / "records.jsonl", data["records"]
    elif record.name.endswith("_tape.json"):
        split = record.name.removesuffix("_tape.json")
        if not (data.get("hashes") or data.get("sources")):
            raise ValueError("Missing split tape sources")
        for field in ("paid", "raw"):
            yield home / f"{split}_{field}.jsonl", data[field]
    for key in ("hashes", "sources", "sha256"):
        mapping = data.get(key)
        if isinstance(mapping, dict):
            for name, digest in mapping.items():
                if key == "sources" and name in ("io", "decoder"):
                    source = "compass_replay.py" if name == "io" else "compass_beliefs.py"
                    yield LIB / source, digest
                elif key == "sha256" and home == COMPASS and name.startswith(("CAT_CAS/", "_lib/")):
                    yield Path(name), digest
                elif key == "hashes" or "." in name or "/" in name:
                    target = ALIASES.get((home, name))
                    yield target or relative(home, name), digest
        elif key in data and key != "sha256" and record.name.endswith("tape.json"):
            raise ValueError(f"Invalid source map: {key}")
    if record == ONLINE / "results.json":
        yield home / "decisions.jsonl", data["trace"]
    if record == COMPASS / "partial_trust/results.json":
        yield home / "forecasts.jsonl", data["forecasts"]


def is_record(path):
    return path.is_relative_to(COMPASS) and path.suffix == ".json" and ".." not in path.parts


def disk(path):
    file = LAB / path
    if file.resolve() != file or not file.is_file():
        raise ValueError(f"Missing or redirected measurement: {path}")
    return file.read_bytes()


class Measurements:
    """Read pinned records lazily so blind forecasts can precede access to truth."""

    def __init__(self, read=disk):
        self._read = read
        self.pins = {}
        self.parents = {}

    def _pin(self, path, digest, parent=None):
        if ".." in path.parts or not (path.is_relative_to(COMPASS) or path.is_relative_to(LIB) or path in EXTERNAL):
            raise ValueError(f"Invalid measurement path: {path}")
        if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError(f"Invalid digest for {path} in {parent}")
        if self.pins.setdefault(path, digest) != digest:
            raise ValueError(f"Conflicting hashes for {path} in {parent}")
        self.parents.setdefault(path, parent)

    def read(self, path):
        expected = self.pins[path]
        raw = self._read(path)
        actual = sha256(raw).hexdigest()
        if actual != expected:
            parent = self.parents[path]
            name = os.path.relpath(path, parent.parent) if parent else path.name
            raise ValueError(f"Evidence drift: {name} ({parent} -> {path}): expected {expected}, got {actual}")
        return raw

    def record(self, path, digest=None):
        if not is_record(path) or ".." in path.parts:
            raise ValueError(f"Unsupported measurement record: {path}")
        if digest is not None:
            self._pin(path, digest)
        data = parse(self.read(path))
        for target, sha in dependencies(path, data):
            self._pin(target, sha, path)
        return data

    def compare(self, path, actual):
        if self.read(path) != actual:
            raise ValueError(f"Replay differs: {path}")

    def journal(self, home, digest):
        """Load the original single-journal layout only after checking its source graph."""
        report = self.record(home / "results.json", digest)
        self.verify()
        return report, self.read(home / "records.jsonl")

    def verify(self):
        """Follow every declared edge, including shared parents and nested records."""
        seen = set()
        pending = list(self.pins)
        while pending:
            path = pending.pop()
            if path in seen:
                continue
            seen.add(path)
            if is_record(path):
                self.record(path)
                pending.extend(self.pins.keys() - seen)
            else:
                self.read(path)

    def paired_rows(self, home, split, order, worlds):
        """After blind prediction, verify the paid projection of every raw panel.

        The caller supplies the registered order and a function of (stream,
        sensor) returning one boolean per arm. True selects the direct site.
        """
        raw = self.read(home / f"{split}_raw.jsonl")
        paid = self.read(home / f"{split}_paid.jsonl")
        rows = list(ordered_rows(raw, order))
        for row, line in zip(rows, paid.splitlines(keepends=True), strict=True):
            s, i = row["s"], row["i"]
            zero, public = row["zero"], row["public"]
            if len(zero) != 64 or not 0 <= public < 1 << 48:
                raise ValueError(f"Invalid panel at {(s, i)}")
            view = visible([256 - n if public >> j & 1 else n for j, n in enumerate(zero[:48])])
            answers = []
            for direct in worlds(s, i):
                site = row["q" if direct else "mapped"]
                n = buyer(zero, row["truth"][int(not direct)])(site)
                answers.append([site, vote(n)])
            bits = {bit for site, bit in answers}
            if view is None or None in bits or len(bits) != 1 or journal([[view, answers]]) != line:
                raise ValueError(f"Paid projection differs at {(s, i)}")
        return rows
