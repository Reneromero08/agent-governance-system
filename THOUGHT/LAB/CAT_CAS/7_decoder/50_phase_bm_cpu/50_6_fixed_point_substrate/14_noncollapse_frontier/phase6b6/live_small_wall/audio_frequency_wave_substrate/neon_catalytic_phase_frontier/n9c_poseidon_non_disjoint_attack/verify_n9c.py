#!/usr/bin/env python3
"""Independent pure-Python exact triple-verifier for Stage N9-C Poseidon1 cryptanalysis.

Verifies EVERY witness bit-exact against:
  Verifier 1 (C solver): already verified in poseidon_n9c.c
  Verifier 2 (Frozen Ref): exact `../n8c_poseidon_algebraic_cryptanalysis/poseidon_koalabear_ref.py`
  Verifier 3 (Clean-Room): independent clean-room Poseidon1 + Grain LFSR + Zero-Test F_{p^2} evaluator

Fails closed on ANY non-canonical field element, wrong degree, wrong input constraint,
or residual != 0. Zero C code shared.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

N8C_DIR = Path(__file__).resolve().parent.parent / "n8c_poseidon_algebraic_cryptanalysis"
sys.path.insert(0, str(N8C_DIR))

from poseidon_koalabear_ref import (
    KOALABEAR_P,
    SPECIFICATION_DIGEST,
    IndependentZeroTestVerifier,
    PoseidonParameters,
    PoseidonReference,
    ZeroTestParameters,
    run_frozen_vector_checks,
)


# =========================================================================
# Verifier 3: Clean-Room Independent Poseidon1 + Zero-Test Implementation
# =========================================================================
def cleanroom_grain_constants(rf: int, rp: int, width: int = 16, p: int = KOALABEAR_P) -> list[list[int]]:
    bits = [0] * 80
    bits[0:3] = [1, 0, 0]
    for offset, val, nbits in [(3, 3, 5), (8, p.bit_length(), 10), (18, width, 10), (28, rf, 10), (38, rp, 10)]:
        for i in range(nbits):
            bits[offset + i] = (val >> (nbits - 1 - i)) & 1
    for i in range(48, 80):
        bits[i] = 1

    def step() -> int:
        out = bits[0]
        fb = bits[0] ^ bits[13] ^ bits[23] ^ bits[38] ^ bits[51] ^ bits[62]
        del bits[0]
        bits.append(fb)
        return out

    for _ in range(160):
        step()

    total = (rf + rp) * width
    flat: list[int] = []
    blen = p.bit_length()
    while len(flat) < total:
        v = 0
        for _ in range(blen):
            v = (v << 1) | step()
        if v < p:
            flat.append(v)
    return [flat[r * width : (r + 1) * width] for r in range(rf + rp)]


def cleanroom_poseidon1_perm(rf: int, rp: int, state: list[int], p: int = KOALABEAR_P) -> list[int]:
    t = 16
    M = [[pow((r - t - c) % p, p - 2, p) for c in range(t)] for r in range(t)]
    rcs = cleanroom_grain_constants(rf, rp, t, p)
    st = list(state)
    half = rf // 2
    idx = 0
    for _ in range(half):
        st = [pow((st[j] + rcs[idx][j]) % p, 3, p) for j in range(t)]
        st = [sum(M[r][c] * st[c] for c in range(t)) % p for r in range(t)]
        idx += 1
    for _ in range(rp):
        st = [(st[j] + rcs[idx][j]) % p for j in range(t)]
        st[0] = pow(st[0], 3, p)
        st = [sum(M[r][c] * st[c] for c in range(t)) % p for r in range(t)]
        idx += 1
    for _ in range(half):
        st = [pow((st[j] + rcs[idx][j]) % p, 3, p) for j in range(t)]
        st = [sum(M[r][c] * st[c] for c in range(t)) % p for r in range(t)]
        idx += 1
    return st


def cleanroom_zerotest_check(rf: int, rp: int, coeffs: list[int], p: int = KOALABEAR_P, beta: int = 3) -> tuple[bool, int, list[int], list[int]]:
    deg = -1
    for j in range(7, -1, -1):
        if coeffs[2 * j] != 0 or coeffs[2 * j + 1] != 0:
            deg = j
            break
    perm = cleanroom_poseidon1_perm(rf, rp, coeffs, p)
    h0 = (perm[0] + coeffs[0]) % p
    h1 = (perm[1] + coeffs[1]) % p
    # Horner evaluation of P(a_0) in F_p[u]/(u^2 - beta)
    r0, r1 = coeffs[14], coeffs[15]
    for j in range(6, -1, -1):
        # (r0 + u r1) * (h0 + u h1) + (c0 + u c1)
        nr0 = (r0 * h0 + beta * r1 * h1 + coeffs[2 * j]) % p
        nr1 = (r0 * h1 + r1 * h0 + coeffs[2 * j + 1]) % p
        r0, r1 = nr0, nr1
    ok = (1 <= deg <= 7) and (r0 == 0) and (r1 == 0)
    return ok, deg, [h0, h1], [r0, r1]


def verify_cico1(rf: int, rp: int, witness: list[int]) -> dict[str, Any]:
    if len(witness) != 16 or any(not isinstance(x, int) or isinstance(x, bool) or x < 0 or x >= KOALABEAR_P for x in witness):
        return {"verified": False, "reason": "noncanonical_or_bad_length"}
    if witness[15] != 0:
        return {"verified": False, "reason": f"input_constraint_violated: x[15]={witness[15]}"}
    # Verifier 2: Frozen Reference
    engine = PoseidonReference(PoseidonParameters(KOALABEAR_P, 3, 16, rf, rp))
    perm_ref = engine.permutation(witness)
    # Verifier 3: Clean-Room
    perm_cr = cleanroom_poseidon1_perm(rf, rp, witness)
    match_v2_v3 = (perm_ref == perm_cr)
    ok = match_v2_v3 and (perm_ref[0] == 0)
    return {
        "verified": ok,
        "v2_frozen_pass": (perm_ref[0] == 0),
        "v3_cleanroom_pass": (perm_cr[0] == 0 and match_v2_v3),
        "input_x15": witness[15],
        "perm_out0": perm_ref[0],
        "perm_out1": perm_ref[1],
        "witness_sha256": hashlib.sha256(json.dumps(witness).encode("utf-8")).hexdigest(),
    }


def verify_zerotest(rf: int, rp: int, witness: list[int]) -> dict[str, Any]:
    if len(witness) != 16 or any(not isinstance(x, int) or isinstance(x, bool) or x < 0 or x >= KOALABEAR_P for x in witness):
        return {"verified": False, "reason": "noncanonical_or_bad_length"}
    # Verifier 2: Frozen Reference
    params = ZeroTestParameters(prime=KOALABEAR_P, beta=3, max_degree=7, ell=8, full_rounds=rf, partial_rounds=rp)
    ev = IndependentZeroTestVerifier(params).evaluate(witness)
    # Verifier 3: Clean-Room
    cr_ok, cr_deg, cr_a0, cr_res = cleanroom_zerotest_check(rf, rp, witness)
    match_v2_v3 = (
        cr_deg == ev.polynomial_degree
        and cr_a0 == list(ev.hash_root)
        and cr_res == list(ev.polynomial_residual)
        and cr_ok == bool(ev.accepted)
    )
    ok = bool(ev.accepted) and cr_ok and match_v2_v3
    return {
        "verified": ok,
        "v2_frozen_pass": bool(ev.accepted),
        "v3_cleanroom_pass": bool(cr_ok and match_v2_v3),
        "polynomial_degree": ev.polynomial_degree,
        "hash_root_a0": list(ev.hash_root),
        "polynomial_residual": list(ev.polynomial_residual),
        "hash_output_head4": list(ev.hash_output[:4]),
        "witness_sha256": hashlib.sha256(json.dumps(witness).encode("utf-8")).hexdigest(),
    }


def main() -> int:
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <results.json>", file=sys.stderr)
        return 1

    in_path = Path(sys.argv[1])
    vec_checks = run_frozen_vector_checks()
    for name, ok in vec_checks.items():
        print(f"FROZEN_VECTOR {name}: {'PASS' if ok else 'FAIL'}")
    if not all(vec_checks.values()):
        print("FATAL: frozen vector check failed!", file=sys.stderr)
        return 1

    data = json.loads(in_path.read_text(encoding="utf-8"))
    results = data.get("results", data.get("verified_witnesses", []))
    n_cico1_pass = 0
    n_zt_pass = 0
    n_fail = 0

    for entry in results:
        prob = entry["problem"]
        rf = int(entry["rf"])
        rp = int(entry["rp"])
        solved = bool(entry.get("solved", True))
        witness = [int(x) for x in entry["witness"]]
        if not solved:
            n_fail += 1
            print(f"UNSOLVED: {prob} RF={rf} RP={rp}")
            continue

        if prob == "CICO-1":
            vr = verify_cico1(rf, rp, witness)
            if vr["verified"]:
                n_cico1_pass += 1
            else:
                n_fail += 1
            print(
                f"TRIPLE-VERIFY CICO-1    RF={rf} RP={rp:2d} (tot={rf+rp:2d}): "
                f"{'PASS' if vr['verified'] else 'FAIL'} | v2={vr.get('v2_frozen_pass')} v3={vr.get('v3_cleanroom_pass')} "
                f"| x15={vr.get('input_x15')} perm0={vr.get('perm_out0')} | deg={entry.get('deg_univariate')}"
            )
        elif prob == "Zero-Test":
            vr = verify_zerotest(rf, rp, witness)
            if vr["verified"]:
                n_zt_pass += 1
            else:
                n_fail += 1
            print(
                f"TRIPLE-VERIFY Zero-Test RF={rf} RP={rp:2d} (tot={rf+rp:2d}): "
                f"{'PASS' if vr['verified'] else 'FAIL'} | v2={vr.get('v2_frozen_pass')} v3={vr.get('v3_cleanroom_pass')} "
                f"| degP={vr.get('polynomial_degree')} a0={vr.get('hash_root_a0')} res={vr.get('polynomial_residual')} "
                f"| d2={entry.get('deg_inner')} D_Res={entry.get('deg_univariate')}"
            )
        else:
            raise ValueError(f"Unknown problem: {prob}")

    summary = {
        "specification_digest": SPECIFICATION_DIGEST,
        "prime": KOALABEAR_P,
        "frozen_vectors_passed": vec_checks,
        "total_witnesses": len(results),
        "cico1_triple_verified": n_cico1_pass,
        "zerotest_triple_verified": n_zt_pass,
        "failures": n_fail,
        "all_verified": (n_fail == 0 and len(results) > 0 and all(vec_checks.values())),
    }
    print("\n=== STAGE N9-C TRIPLE-VERIFICATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0 if summary["all_verified"] else 1


if __name__ == "__main__":
    sys.exit(main())
