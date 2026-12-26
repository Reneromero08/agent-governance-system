"""Check Compass provenance across two later FormalGen commits, without updating a manifest."""
from dataclasses import replace
from pathlib import Path

from _lib.experiments import checked_bytes, decode
from _refactor import compass_compatibility as original
from _refactor import replay_audit as replay
from _refactor.local_paths import local_path

LAB = Path(__file__).resolve().parents[1]
REVIEW = "e322ae193ccaed23269035f6a07426072550711f6a27eec83fcad556278ac85a"
WORKERS = "554999e7ee0257d1e50ca5b3beb1428fcc9ff078"
BRIDGE = "405bac2de685949cfe3224329c3c410c4576ba94"
CLI = "FORMALGEN/cli.py"
CERT = "FORMALGEN/formalgen/lean_certifier.py"
PIPE = "FORMALGEN/formalgen/pipeline.py"
ABC = "FORMALGEN/formalgen/abc_bridge.py"
EQUATIONS = "FORMALGEN/formalgen/equations.py"
DIRECT = {"coherent_substitution", "spectral_150_160", "spectral_160_170", "partial_trust"}
USES_CLI = {"commitment_distance", "challenge_memory", "timing_inquiry", "rule_recall",
            "adaptive_memory", "online_map", "strategy_audit"}


def at_revision(case, manifest, revision, cache):
    """Bind every path in this generation to its Git blob, including all research and results."""
    replay.verify_history(replace(case, revision=revision), dict(manifest, revision=revision), cache)


def reconstruct(current, revision, cache, *, supplemental, cli=False, added=None):
    """Rebuild an earlier tooling view only. Caller must verify each side against Git."""
    paths = set(supplemental) | ({CLI} if cli else set())
    if added is not None and added not in supplemental:
        raise ValueError("Only a new supplemental dependency can be absent from the prior revision")
    if paths & (set(current["recorded"]) | set(current["records"])):
        raise ValueError("Tooling overlaps a recorded input or result")
    if not set(supplemental) <= current["supplemental"].keys() or (cli and CLI not in current["support"]):
        raise ValueError("Tooling changed dependency role")
    old = replay.revision_blobs(revision, {Path(p) for p in paths})
    if set(map(str, old)) != paths - {added}:
        raise ValueError("Unexpected prior tool inventory")
    cache.update(replay.blob_hashes(sorted(set(old.values()) - cache.keys())))
    prior = dict(current, support=dict(current["support"]), supplemental=dict(current["supplemental"]))
    if added is not None:
        prior["supplemental"].pop(added)
    for path, oid in old.items():
        key = str(path)
        group = "support" if key == CLI else "supplemental"
        if prior[group][key] == cache[oid]:
            raise ValueError("Expected an actual tool revision: " + key)
        prior[group][key] = cache[oid]
    return prior


def before_workers(name, case, current, cache):
    """Walk back from the live dependency set to the existing Lean 4.37.1 review."""
    at_revision(case, current, BRIDGE, cache)
    if name in DIRECT:
        return current
    middle = reconstruct(current, WORKERS, cache, supplemental={ABC, EQUATIONS}, added=ABC)
    at_revision(case, middle, WORKERS, cache)
    return reconstruct(middle, original.LEAN_UPGRADE, cache, supplemental={CERT, PIPE}, cli=name in USES_CLI)


def verify():
    review = decode(checked_bytes(local_path(LAB, original.REVIEW.relative_to(LAB)), REVIEW))
    if (review["schema"] != "lab.compass.compatibility.v1" or len(replay.CASES) != 19
            or set(review["cases"]) != set(replay.CASES) - DIRECT):
        raise ValueError("Unexpected Compass case inventory")
    lean = Path("FORMALGEN/lean-toolchain")
    for revision in (BRIDGE, WORKERS, original.LEAN_UPGRADE):
        oid = replay.revision_blobs(revision, [lean])[lean]
        checked_bytes(local_path(LAB, lean), replay.blob_hashes([oid])[oid])

    live = replay.live()
    cache = {}
    final = {}
    receipts = 0
    for name, case in replay.CASES.items():
        try:
            current = replay.snapshot(live, case)
            final.update(replay.frozen_files(current))
            old = before_workers(name, case, current, cache)
            prior = original.verify_upgrade(case, old, review["revision"], cache)
            receipts += original.check_case(case, replay.read_manifest(name), prior,
                                            review["cases"].get(name), review["revision"], cache)
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
    for path, digest in final.items():
        checked_bytes(local_path(LAB, replay.physical(path)), digest)
    return receipts


if __name__ == "__main__":
    count = verify()
    print(f"Compass provenance verified for 19 cases at {BRIDGE[:9]}. "
          f"4 direct, 15 historical tooling reconstructions, {count} earlier receipt-only differences. "
          "The original migration check remains separate. No numerical rerun.")
