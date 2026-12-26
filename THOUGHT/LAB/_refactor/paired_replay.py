"""Audit frozen Compass pairs and optionally replay one through FormalGen, read-only."""
import argparse
import ast
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import sys
import subprocess

if __package__:
    from .local_paths import local_path
else:
    from local_paths import local_path

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from CAT_CAS._lib.compass_paths import study, identifier

COMPASS = LAB / "CAT_CAS/active/birth_of_a_compass"
GROUPS = (
    ("active_inquiry", "autonomous_expansion", "checking_the_instrument", "coordinate_invention",
     "coordinate_repair", "fresh_outcomes", "hidden_groups", "hidden_timescale", "independent_routes",
     "language_growth", "prediction_control", "prior_revision", "self_calibration", "when_to_stop"),
    ("blind_geometry", "complementary_observers", "discovery_law", "geometry_of_knowability",
     "independent_instruments", "instrument_invention", "teaching_invention"),
)
# The eight later verifiers bind these arguments inside their __main__ blocks.
# Select the original callbacks explicitly, without executing their write CLIs.
# Each Lean filename matches its theorem namespace.
COMPASS_PAIRS = {
    "adaptive_memory": ("Retention", "evaluate", "seal"),
    "challenge_memory": ("Challenge", "replay_and_audit", "certify"),
    "commitment_distance": ("Distance", "replay", "certify"),
    "online_map": ("Online", "evaluate", "seal"),
    "partial_trust": ("Trust", "evaluate", "seal"),
    "rule_recall": ("Recall", "replay_and_audit", "seal"),
    "strategy_audit": ("Strategy", "replay", "seal"),
    "timing_inquiry": ("Timing", "replay", "certify"),
}


def driver(path):
    tree = ast.parse(local_path(LAB, path.relative_to(LAB)).read_bytes())
    main, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "main"]
    return ast.dump(main)


def audit(lane):
    from FORMALGEN.formalgen.loader import mechanism_from_json
    from FORMALGEN.formalgen.paired import audit_pair, check_pair
    if lane not in COMPASS_PAIRS and not any(lane in group for group in GROUPS):
        raise ValueError("Unknown Compass lane")
    folder = COMPASS / study(lane)
    verifier = local_path(folder, "verify.py")
    paths = [local_path(folder, p.name) for p in folder.glob("evidence_*.json")]
    if len(paths) != 2:
        raise ValueError(f"Expected a local verifier and two local receipts in {lane}")
    receipts = sorted((json.loads(path.read_bytes()) for path in paths),
                      key=lambda obj: "verifier_sha256" in obj)
    if ("verifier_sha256" in receipts[0]
            or receipts[1].get("verifier_sha256") != hashlib.sha256(verifier.read_bytes()).hexdigest()):
        raise ValueError(f"Receipt or verifier hash differs in {lane}")
    files = [local_path(folder, obj["formalgen_certification"]["mechanism_file"]) for obj in receipts]
    if files[0] == files[1] or any(f.parent != folder for f in files):
        raise ValueError("Expected local mechanisms")
    mechanisms = [mechanism_from_json(f) for f in files]
    check_pair(files, mechanisms, receipts)
    audit_pair(folder, mechanisms)


def replay_compass(lane, verifier):
    from CAT_CAS._lib.compass_pairs import verify_pair
    namespace, callback, seal = COMPASS_PAIRS[lane]
    if callback == "replay_and_audit":
        def replay():
            return verifier.replay(), verifier.audit()
    else:
        replay = getattr(verifier, callback)
    return verify_pair(
        source=COMPASS / lane / f"{namespace}.lean",
        theorems=[f"{namespace}.{name}" for name in verifier.THEOREMS],
        files=verifier.FILES, proof_ids=verifier.IDS, names=verifier.NAMES,
        replay=replay, seal=getattr(verifier, seal), encode=verifier.encode,
    )


def check_current(lane=None):
    """Check the pinned sources under today's compiler, without issuing new receipts."""
    from FORMALGEN.formalgen.compass import _printed_axioms_qualified
    from FORMALGEN.formalgen.lean_certifier import (
        _parse_axiom_output, certify_lean_source, pinned_lean_version,
    )
    pins = json.loads(local_path(LAB, "FORMALGEN/formalgen/compass_pins.json").read_bytes())
    checked = reports = 0
    for name, pin in sorted(pins.items()):
        if lane is not None and identifier(name).parts[0] != lane:
            continue
        data = local_path(COMPASS, name).read_bytes()
        if hashlib.sha256(data).hexdigest() != pin["lean_sha256"]:
            raise ValueError(f"Changed proof source: {name}")
        source = data.decode("utf-8")
        result = certify_lean_source(source, timeout_seconds=180)
        if not result.passed:
            raise ValueError(f"{name}: {result.audit_errors} {result.compiler_output[:800]}")
        seen, errors = _parse_axiom_output(result.compiler_output)
        if errors or not seen or sorted(seen) != sorted(_printed_axioms_qualified(source)):
            raise ValueError(f"Incomplete axiom reports: {name}")
        reports += len(seen)
        checked += 1
    if not checked:
        raise ValueError("Missing pinned proof source")
    print(f"Lean {pinned_lean_version()} checked {checked} sources and {reports} axiom reports", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-current", action="store_true",
                        help="Check all pinned Compass proofs with the current FormalGen compiler")
    parser.add_argument("--replay", choices=[d for group in GROUPS for d in group] + list(COMPASS_PAIRS),
                        help="Additionally run the selected verifier's original callbacks and Lean")
    args = parser.parse_args()
    sys.path.insert(0, str(LAB))
    patterns = set()
    for group in GROUPS:
        pattern = driver(COMPASS / study(group[0]) / "verify.py")
        if pattern in patterns:
            raise ValueError("Expected distinct legacy drivers")
        patterns.add(pattern)
        for lane in group:
            if driver(COMPASS / study(lane) / "verify.py") != pattern:
                raise ValueError(f"Changed driver in {lane}")
            audit(lane)
        print(f"Checked {len(group)} verifier hashes, receipt pairs and typed chains ({group[0]} family)",
              flush=True)
    for lane in COMPASS_PAIRS:
        audit(lane)
    print(f"Checked {len(COMPASS_PAIRS)} verifier hashes, receipt pairs and typed chains (Compass policy)",
          flush=True)
    if args.verify_current or args.replay:
        check_current(None if args.verify_current else args.replay)
    if args.replay:
        # The pinned callbacks use their original sibling names and parent
        # depths. Keep the inventory and today's compiler on native paths.
        from _tools.compass_run import command
        subprocess.run(command(args.replay, [
            "-c", "import sys; from _refactor.paired_replay import replay_original; "
            "replay_original(sys.argv[1])", args.replay,
        ]), check=True)


def replay_original(lane):
    """Run from the verified study directory inside the historical layout."""
    if lane not in COMPASS_PAIRS and not any(lane in group for group in GROUPS):
        raise ValueError("Unknown verifier")
    if Path.cwd() != COMPASS / lane:
        raise ValueError("Expected the recorded study directory")
    folder = COMPASS / lane
    sys.path.insert(0, str(folder))
    spec = find_spec("verify")
    if spec is None or spec.origin != str(folder / "verify.py"):
        raise ValueError("Unexpected verifier")
    import verify
    if lane in COMPASS_PAIRS:
        from FORMALGEN.formalgen.lean_certifier import historical_compass_replay
        with historical_compass_replay():
            replay_compass(lane, verify)
    else:
        # Older lanes import FormalGen as a top-level package and provide their own proof policy.
        from formalgen.paired import verify_pair
        if verify.HERE != folder:
            raise ValueError("Unexpected verifier directory")
        from formalgen.lean_certifier import historical_compass_replay
        with historical_compass_replay():
            verify_pair(verify.HERE, verify.NAMES, verify.FILES, proof=verify.proof, bridge=verify.bridge,
                        replay=verify.replay, seal=verify.seal, encode=verify.encode)
    print("Exact replay passed", lane)


if __name__ == "__main__":
    main()
