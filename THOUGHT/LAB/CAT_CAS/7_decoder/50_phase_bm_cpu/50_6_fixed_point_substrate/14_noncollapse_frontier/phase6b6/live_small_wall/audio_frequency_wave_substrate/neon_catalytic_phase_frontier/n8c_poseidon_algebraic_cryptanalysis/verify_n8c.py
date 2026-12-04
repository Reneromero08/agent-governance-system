#!/usr/bin/env python3
"""Independent pure-Python exact verifier for Stage N8-C Poseidon1 cryptanalysis.

Uses ONLY exact arbitrary-precision Python integer arithmetic from
`poseidon_koalabear_ref.py` (frozen Exp 51 / khovratovich/poseidon-tools spec).
Zero C code shared. Fails closed on any non-canonical value or mismatch.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from poseidon_koalabear_ref import (
    KOALABEAR_P,
    SPECIFICATION_DIGEST,
    IndependentZeroTestVerifier,
    PoseidonParameters,
    PoseidonReference,
    ZeroTestParameters,
    run_frozen_vector_checks,
)


def verify_cico1(rf: int, rp: int, witness: list[int]) -> dict[str, Any]:
    if len(witness) != 16 or any(not isinstance(x, int) or x < 0 or x >= KOALABEAR_P for x in witness):
        return {"verified": False, "reason": "noncanonical_or_bad_length"}
    if witness[15] != 0:
        return {"verified": False, "reason": f"input_constraint_violated: x[15]={witness[15]}"}
    engine = PoseidonReference(PoseidonParameters(KOALABEAR_P, 3, 16, rf, rp))
    perm = engine.permutation(witness)
    ok = (perm[0] == 0)
    return {
        "verified": ok,
        "input_x15": witness[15],
        "perm_out0": perm[0],
        "perm_out1": perm[1],
        "witness_sha256": hashlib.sha256(json.dumps(witness).encode("utf-8")).hexdigest(),
    }


def verify_zerotest(rf: int, rp: int, witness: list[int]) -> dict[str, Any]:
    if len(witness) != 16 or any(not isinstance(x, int) or x < 0 or x >= KOALABEAR_P for x in witness):
        return {"verified": False, "reason": "noncanonical_or_bad_length"}
    params = ZeroTestParameters(
        prime=KOALABEAR_P,
        beta=3,
        max_degree=7,
        ell=8,
        full_rounds=rf,
        partial_rounds=rp,
    )
    verifier = IndependentZeroTestVerifier(params)
    ev = verifier.evaluate(witness)
    return {
        "verified": bool(ev.accepted),
        "polynomial_degree": ev.polynomial_degree,
        "hash_root_a0": list(ev.hash_root),
        "polynomial_residual": list(ev.polynomial_residual),
        "hash_output_head4": list(ev.hash_output[:4]),
        "witness_sha256": hashlib.sha256(json.dumps(witness).encode("utf-8")).hexdigest(),
    }


def main() -> int:
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <ladder_results.json> [out_verified.json]", file=sys.stderr)
        return 1

    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2]) if len(sys.argv) >= 3 else None

    # 1. Verify all 4 frozen official test vectors first
    vec_checks = run_frozen_vector_checks()
    for name, ok in vec_checks.items():
        print(f"FROZEN_VECTOR {name}: {'PASS' if ok else 'FAIL'}")
    if not all(vec_checks.values()):
        print("FATAL: frozen vector check failed!", file=sys.stderr)
        return 1

    # 2. Load and independently verify every claimed witness
    data = json.loads(in_path.read_text(encoding="utf-8"))
    results = data.get("results", [])
    verified_entries = []
    n_cico1_pass = 0
    n_zt_pass = 0
    n_fail = 0

    for entry in results:
        prob = entry["problem"]
        rf = int(entry["rf"])
        rp = int(entry["rp"])
        solved = bool(entry["solved"])
        witness = [int(x) for x in entry["witness"]]
        if not solved:
            n_fail += 1
            print(f"UNSOLVED: {prob} RF={rf} RP={rp}")
            verified_entries.append({**entry, "independent_verification": {"verified": False, "reason": "not_solved"}})
            continue

        if prob == "CICO-1":
            vr = verify_cico1(rf, rp, witness)
            if vr["verified"]:
                n_cico1_pass += 1
            else:
                n_fail += 1
            print(
                f"VERIFY CICO-1    RF={rf} RP={rp:2d} (tot={rf+rp:2d}): "
                f"{'PASS' if vr['verified'] else 'FAIL'} | x15={vr.get('input_x15')} perm0={vr.get('perm_out0')} "
                f"| deg={entry['deg_univariate']} | t={entry['elapsed_sec']:.3f}s"
            )
        elif prob == "Zero-Test":
            vr = verify_zerotest(rf, rp, witness)
            if vr["verified"]:
                n_zt_pass += 1
            else:
                n_fail += 1
            print(
                f"VERIFY Zero-Test RF={rf} RP={rp:2d} (tot={rf+rp:2d}): "
                f"{'PASS' if vr['verified'] else 'FAIL'} | degP={vr.get('polynomial_degree')} "
                f"a0={vr.get('hash_root_a0')} res={vr.get('polynomial_residual')} "
                f"| deg_in={entry['deg_inner']} deg_res={entry['deg_univariate']} | t={entry['elapsed_sec']:.3f}s"
            )
        else:
            raise ValueError(f"Unknown problem type: {prob}")

        verified_entries.append({**entry, "independent_verification": vr})

    summary = {
        "specification_digest": SPECIFICATION_DIGEST,
        "prime": KOALABEAR_P,
        "frozen_vectors_passed": vec_checks,
        "total_entries": len(results),
        "cico1_verified_pass": n_cico1_pass,
        "zerotest_verified_pass": n_zt_pass,
        "failed_or_unsolved": n_fail,
        "all_verified": (n_fail == 0 and all(vec_checks.values())),
    }
    print("\n=== INDEPENDENT VERIFICATION SUMMARY ===")
    print(json.dumps(summary, indent=2))

    if out_path is not None:
        payload = {
            "summary": summary,
            "threads": data.get("threads"),
            "results": verified_entries,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote verified report -> {out_path}")

    return 0 if summary["all_verified"] else 1


if __name__ == "__main__":
    sys.exit(main())
