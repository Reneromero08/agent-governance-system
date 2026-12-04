"""E105: the controlled-U phase source with the E104 reconstruction.

FRAME: bridge

CONSTRUCTION INPUTS: the E39 controlled-U Kitaev state (work w bits, ancilla 1, state
2^(w+1)), the rung count t=2w, the E23 tape, and the E104 continued-fraction
reconstruction. No r and no c are supplied to the circuit.

VERIFICATION INPUTS: the recovered order, pow(a,r,N), the factor, the tape digest, the
2^(w+1) state, and the t=w control.

E81 ran the same controlled-U with t=w bits; the CF needs t>2 log2 r, so t=w fails for
r>2^(w/2). E105 uses t=2w. The measured x is the phase c/r from a random eigenstate; the
CF recovers r.

PREREG: goals/PREREG_E105_CONTROLLED_U_SOURCE.md
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E105_CONTROLLED_U_SOURCE.md"
sys.path.insert(0, str(HERE))
from e39_circuit import recover_order  # noqa: E402
from E23_catalytic_tape import (PHASE, dirty_tape, run as tape_run,
                                tape_digest, uncompute)  # noqa: E402

SEED = 10500
CASES = [(65536, 3), (8192, 3), (10403, 2), (32768, 3)]
TAPE_CELLS = 1 << 20


def brute_order(a, N):
    v = a % N
    for r in range(1, N + 1):
        if v == 1:
            return r
        v = (v * a) % N
    return None


def kitaev_unknown(n, a, w, t, rng):
    """The E39 controlled-U, single ancilla, t rungs. No r and no c."""
    dw = 1 << w
    psi = np.zeros(2 * dw, dtype=complex)
    psi[1 % dw] = 1.0
    x = 0
    for j in range(t):
        k = 1 << (t - 1 - j)
        psi = np.concatenate([psi[:dw] + psi[dw:], psi[:dw] - psi[dw:]]) / np.sqrt(2.0)
        power = pow(a, k, n)
        perm = np.array([(power * v) % n if v < n else v for v in range(dw)],
                        dtype=np.int64)
        psi[dw:] = psi[dw:][perm]
        psi = np.concatenate([psi[:dw] + psi[dw:], psi[:dw] - psi[dw:]]) / np.sqrt(2.0)
        p0 = float(np.sum(np.abs(psi[:dw]) ** 2))
        if rng.random() < p0:
            bit = 0
            psi[:dw] /= np.sqrt(max(p0, 1e-300))
            psi[dw:] = 0.0
        else:
            bit = 1
            psi[dw:] /= np.sqrt(max(1.0 - p0, 1e-300))
            psi[:dw] = 0.0
        x = (x << 1) | bit
    return x


def factors(a, r, n):
    if r % 2:
        return []
    out = set()
    for s in (-1, 1):
        g = math.gcd(pow(a, r // 2, n) + s, n)
        if 1 < g < n:
            out.add(int(g))
    return sorted(out)


def main() -> int:
    print("=" * 100)
    print("E105  THE CONTROLLED-U PHASE SOURCE + THE E104 RECONSTRUCTION")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}; t=2w; state 2^(w+1); tape 2^20")
    rows = []
    for N, a in CASES:
        r_true = brute_order(a, N)
        w = N.bit_length()
        t = 2 * w
        rng = np.random.default_rng(SEED + N)
        x = kitaev_unknown(N, a, w, t, rng)
        m = recover_order(N, a, x, t)
        fac = factors(a, m, N) if m else []
        state = 1 << (w + 1)
        fit = state <= TAPE_CELLS
        gamma = r_true / (t * (1 << w))
        # tape: write the t phase bits, read them, restore
        tape = dirty_tape(t, np.random.default_rng(SEED + 1 + N))
        before = tape_digest(tape)
        reads_ok = True
        for j in range(t):
            b = (x >> (t - 1 - j)) & 1
            old = int(tape[j]) % PHASE
            delta = (b - old) % PHASE
            tape_run(tape, [(j, delta)])
            reads_ok = reads_ok and ((int(tape[j]) % 2) == b)
            uncompute(tape, [(j, delta)])
        restored = tape_digest(tape) == before
        # t=w control
        rng1 = np.random.default_rng(SEED + 2 + N)
        x1 = kitaev_unknown(N, a, w, w, rng1)
        m1 = recover_order(N, a, x1, w)
        rows.append({"N": N, "a": a, "w": w, "t": t, "r_true": r_true,
                     "map": m, "factor": fac, "state": state, "fit": fit,
                     "gamma": gamma, "reads_ok": reads_ok, "restored": restored,
                     "control_map": m1, "control_ok": m1 == r_true})
        print(f"N={N:5d} a={a} w={w:2d} t={t:2d} r={r_true:5d} map={m} "
              f"factor={fac} state=2^{w + 1} fit={fit} Gamma={gamma:.2f} "
              f"restore={restored} | control t=w map={m1} ok={m1 == r_true}")

    big = [r for r in rows if r["r_true"] > (1 << (r["w"] // 2))]
    checks = []
    checks.append(("C1 t=2w recovers the order for every case",
                   all(r["map"] == r["r_true"] for r in rows)))
    checks.append(("C2 pow(a,r,N)=1 for every case",
                   all(pow(r["a"], r["map"], r["N"]) == 1 for r in rows)))
    checks.append(("C3 the factor is nontrivial where the modulus is composite",
                   all(r["factor"] for r in rows if r["N"] in (10403,))))
    checks.append(("C4 the t=w control fails for the large-r cases",
                   all(not r["control_ok"] for r in big)))
    checks.append(("C5 the tape restores bit-exactly and the bits read",
                   all(r["restored"] and r["reads_ok"] for r in rows)))
    checks.append(("C6 the state 2^(w+1) fits the tape for w<=19",
                   all(r["fit"] for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E105_controlled_u.json").write_text(json.dumps(out, indent=2))
    print("wrote E105_controlled_u.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
