"""Check both legacy Compass drivers without editing experiments or regenerating evidence."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

LAB = Path(__file__).resolve().parents[1]
COMPASS = LAB / "CAT_CAS/active/birth_of_a_compass"
GROUPS = (
    ("active_inquiry", "autonomous_expansion", "checking_the_instrument", "coordinate_invention",
     "coordinate_repair", "fresh_outcomes", "hidden_groups", "hidden_timescale", "independent_routes",
     "language_growth", "prediction_control", "prior_revision", "self_calibration", "when_to_stop"),
    ("blind_geometry", "complementary_observers", "discovery_law", "geometry_of_knowability",
     "independent_instruments", "instrument_invention", "teaching_invention"),
)


def driver(path):
    tree = ast.parse(path.read_bytes())
    main, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "main"]
    return ast.dump(main)


def audit(lane):
    from formalgen.loader import mechanism_from_json
    from formalgen.paired import audit_pair, check_pair
    folder = COMPASS / lane
    receipts = sorted((json.loads(path.read_bytes()) for path in folder.glob("evidence_*.json")),
                      key=lambda obj: "verifier_sha256" in obj)
    if len(receipts) != 2 or receipts[1]["verifier_sha256"] != hashlib.sha256(
            (folder / "verify.py").read_bytes()).hexdigest():
        raise ValueError(f"Receipt or verifier hash differs in {lane}")
    files = [folder / obj["formalgen_certification"]["mechanism_file"] for obj in receipts]
    if any(f.resolve() != f or f.parent != folder for f in files):
        raise ValueError("Expected local mechanisms")
    mechanisms = [mechanism_from_json(f) for f in files]
    check_pair(files, mechanisms, receipts)
    audit_pair(folder, mechanisms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", choices=[d for group in GROUPS for d in group],
                        help="Additionally run the selected verifier's original callbacks and Lean")
    args = parser.parse_args()
    sys.path.insert(0, str(LAB / "FORMALGEN"))
    patterns = set()
    for group in GROUPS:
        pattern = driver(COMPASS / group[0] / "verify.py")
        if pattern in patterns:
            raise ValueError("Expected distinct legacy drivers")
        patterns.add(pattern)
        for lane in group:
            if driver(COMPASS / lane / "verify.py") != pattern:
                raise ValueError(f"Changed driver in {lane}")
            audit(lane)
        print(f"Checked {len(group)} verifier hashes, receipt pairs and typed chains ({group[0]} family)",
              flush=True)
    if args.replay:
        from formalgen.paired import verify_pair
        sys.path.insert(0, str(COMPASS / args.replay))
        import verify
        if verify.HERE != COMPASS / args.replay:
            raise ValueError("Unexpected verifier")
        verify_pair(verify.HERE, verify.NAMES, verify.FILES, proof=verify.proof, bridge=verify.bridge,
                    replay=verify.replay, seal=verify.seal, encode=verify.encode)
        print("Exact replay passed", args.replay)


if __name__ == "__main__":
    main()
