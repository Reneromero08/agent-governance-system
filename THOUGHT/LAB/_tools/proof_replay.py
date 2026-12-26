"""Strict, read-only verification of QCAT Waves 1-2 and Eigen Buddy boundary proofs."""
import argparse
from hashlib import sha256
import json
import subprocess

from _lib import lean_replay, verification
from _lib.env_paths import lab_root
from _lib.experiments import compare_blocks, decode, inputs

LAB = lab_root()
WAVE = "QCAT_HOLO/wave1/qcat_v1_"
SUITE = WAVE + "holographic_catalysis_suite.py"
RESULT = WAVE + "holographic_catalysis_results.json"
PROOF = WAVE + "unitary_catalysis_and_renyi_cone.lean"
BOUNDARY = "EIGEN_HOLO/holo/container/boundary_law_v5.lean"
QCAT = {
    SUITE: "014bb8bcbf18e44a787580ab9d57f33a2bb74a0fae2b2f5f572a55f03c51ec06",
    RESULT: "5874ebc1b712bce3087ef46987bcb629c0ed6a1d5060be10e39bfda8408ccd41",
    PROOF: "94d8b0be06206a3b1aca8029afd5b31372ebc917d4a893622894438843a5261a",
}
PHASE29 = "828a386eafe9a769bcca17f5d838a8958370b60b"
PHASE29_SHA = "3030a75cfcdceb4c466a1d9f7ebb2a58d43becfe66c9af431910b7ffef502c5e"
PHASE30 = "1ea3aec43d6a9d6f073c3f76eb21e8b5fe6e617b"
EIGEN = {BOUNDARY: "b8b513d0fded5daea70844d344096a992d6b26a7e00e6862b35670cc9209e248"}
SECOND = "QCAT_HOLO/wave2/qcat_v2_multitile_happy"
QCAT2 = {
    SECOND + "_suite.py": "8c0b1d39b1013604b1bb9615563bf9db68910627dc4bf097b6ec0f5222eb8085",
    SECOND + "_results.json": "211b4fe333dc2ea99fa7a9c7637f1e7e1972cdee1bf31551c7d0bcf71fcc3ad5",
    SECOND + "_area_law_and_magic.lean": "2634d6b7d77ebc9350ca5eacbf4e22d9aa8729160208f068f6ce4949c5a8c58d",
}
LANES = {"qcat": QCAT, "qcat2": QCAT2, "eigen": EIGEN}


def qcat_blocks(data, result, lane="qcat"):
    """Only the three reviewed computations, in their original random stream order."""
    verification.require_checks()
    suite, = [p for p in LANES[lane] if p.endswith(".py")]
    if data != inputs(LAB, LANES[lane])[suite]:
        raise ValueError("Unreviewed QCAT source")
    namespace = {"__name__": "_qcat_replay", "__file__": str(LAB / suite)}
    # Execute only the pinned bytes. Never dispatch main or the old Lean wrapper.
    exec(compile(data, suite, "exec"), namespace)
    rng = namespace["np"].random.default_rng(20261226 if lane == "qcat" else 20261227)
    callbacks = {
        "part1_qcspace_exact_unitary": lambda: namespace["run_part1_qcspace"](rng),
        "part2_renyi_cone_and_correlated_catalysis": namespace["run_part2_renyi_and_correlated_catalysis"],
        "part3_holographic_513_perfect_tensor_catalyst": lambda: namespace["run_part3_holographic_513_catalyst"](rng),
    } if lane == "qcat" else {
        "part1_multitile_happy_area_law": lambda: namespace["run_part1_multitile_area_law"](rng),
        "part2_live_11q_multibulk_and_sabotage": lambda: namespace["run_part2_live_11q_multibulk"](rng),
        "part3_uni_helix_qcspace_magic_audit": lambda: namespace["run_part3_uni_helix_qcspace"](rng),
    }
    blocks = {k: v for k, v in result.items() if k.startswith("part") and k != "part4_lean_4371_verification"}
    return compare_blocks(lane, blocks, callbacks)


def _boundary_blob(revision, digest):
    data = subprocess.check_output(
        ["git", "cat-file", "blob", f"{revision}:THOUGHT/LAB/{BOUNDARY}"], cwd=LAB)
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Boundary Law historical source drift at {revision}")
    return data


def eigen_reports(binary, current):
    """Require both reviewed sources and every original name and axiom list in order."""
    verification.require_checks()
    if sha256(current).hexdigest() != EIGEN[BOUNDARY]:
        raise ValueError("Boundary Law live source drift")
    old = _boundary_blob(PHASE29, PHASE29_SHA)
    first = verification.reports(binary, old, expected=88)
    latest = verification.reports(binary, current, expected=92)
    for key in ("names", "axioms"):
        if first[key] != latest[key][:88]:
            raise ValueError(f"Boundary Law original {key} changed")
    return dict(latest, historical=dict(commit=PHASE29, **first))


def verify(lane):
    verification.require_checks()
    if lane == "eigen-history":
        data = _boundary_blob(PHASE30, EIGEN[BOUNDARY])
        report = eigen_reports(lean_replay.compiler("4.37.1"), data)
        return dict(lane=lane, lean="4.37.1", measurements=0, commit=PHASE30,
                    checkout_verified=False, **report)
    pins = LANES[lane]
    data = inputs(LAB, pins)
    binary = lean_replay.compiler("4.37.1")
    if lane != "eigen":
        proof, = [p for p in data if p.endswith(".lean")]
        suite, = [p for p in data if p.endswith(".py")]
        result = decode(next(v for p, v in data.items() if p.endswith(".json")))
        record = result["part4_lean_4371_verification"]
        verification.check_record(data[proof], "THOUGHT/LAB/" + proof, record, 10)
        report = verification.reports(binary, data[proof], expected=10, historical_lines=record["axioms"])
        blocks = qcat_blocks(data[suite], result, lane)
    else:
        report = eigen_reports(binary, data[BOUNDARY])
        blocks = 0
    inputs(LAB, pins)
    return dict(lane=lane, lean="4.37.1", measurements=blocks, **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", choices=(*LANES, "eigen-history"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = verify(args.lane)
    if args.json:
        print(json.dumps(result, indent=2))
    elif args.lane == "eigen-history":
        past = result["historical"]
        print(f"eigen-history | {past['commit']} ({len(past['names'])}) -> "
              f"{result['commit']} ({len(result['names'])}) | strict Lean reports | checkout unchecked")
    else:
        print(f"{args.lane} | {len(result['names'])} strict Lean reports | "
              f"{result['wrapped']} wrapped | {result['measurements']} measurement blocks")


if __name__ == "__main__":
    main()
