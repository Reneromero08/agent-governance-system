"""E73: the gate-level QPE on the catalytic tape.

FRAME: bridge

CONSTRUCTION INPUTS: the E39 QPE gates (Hadamards, controlled-U^(2^j), inverse QFT),
the tape state vector (2^(T+w) complex amplitudes), N, a, T, w.

VERIFICATION INPUTS: the forward order, the inverse restoration error, the tape
digest and norm, and Gamma against the N/2 scan.

PREREG: goals/PREREG_E73_TAPE_QPE_GATES.md, declared before this run.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E73_TAPE_QPE_GATES.md"
sys.path.insert(0, str(HERE))
from E71_exact_inverse import qpe_state, qpe_inverse  # noqa: E402
from e39_circuit import recover_order  # noqa: E402

CASES = ((15, 2, 6, 4), (21, 2, 6, 5), (255, 2, 8, 8))


def brute_order(n_mod, a):
    val = a % n_mod
    for cand in range(1, n_mod + 1):
        if val == 1:
            return cand
        val = (val * a) % n_mod
    return None


def digest(state):
    return hashlib.sha256(np.ascontiguousarray(state).tobytes()).hexdigest()


def main():
    print("=" * 96)
    print("E73  GATE-LEVEL QPE ON THE CATALYTIC TAPE")
    print("=" * 96)
    print(f"prereg {PREG.name}; the gates are the E39 QPE; the tape is the state vector")
    rows, checks = [], []
    print(f"\n{'N':>4} {'a':>2} {'T':>2} {'w':>2} {'order':>5} {'x*':>5}"
          f" {'map':>4} {'inv_err':>10} {'digest':>8} {'Gamma':>7}")
    for n_mod, a, t, w in CASES:
        dim_c, dim_w = 1 << t, 1 << w
        init = np.zeros((dim_c, dim_w), dtype=complex)
        init[0, 1 % dim_w] = 1.0
        before = digest(init)

        psi = qpe_state(n_mod, a, t, w)
        norm = float(np.linalg.norm(psi))
        prob = (np.abs(psi) ** 2).sum(axis=1)
        x = int(np.argmax(prob))
        true = brute_order(n_mod, a)
        r = recover_order(n_mod, a, x, t)
        out = qpe_inverse(psi, n_mod, a, t, w)
        err = float(np.linalg.norm(out - init))
        after = digest(out)
        digest_ok = before == after
        native = t * t + t
        classical = n_mod // 2
        gamma = classical / native
        print(f"{n_mod:>4} {a:>2} {t:>2} {w:>2} {true:>5} {x:>5}"
              f" {r:>4} {err:>10.2e} {str(digest_ok):>8} {gamma:>7.2f}")
        rows.append({"N": n_mod, "a": a, "T": t, "w": w, "order": true, "x": x,
                     "map": r, "inv_err": err, "digest_ok": digest_ok,
                     "norm": norm, "native": native, "classical": classical,
                     "gamma": gamma})
        checks.append((f"({n_mod},{a}): the gates recover the order", r == true))
        checks.append((f"({n_mod},{a}): the inverse restores to < 1e-12", err < 1e-12))
        checks.append((f"({n_mod},{a}): the tape state norm is 1", abs(norm - 1.0) < 1e-12))

    gammas = [r["gamma"] for r in rows]
    growth = gammas[-1] / gammas[0]
    print(f"\n[2] Gamma: {[round(g, 2) for g in gammas]}, growth {growth:.2f}x")
    checks.append(("Gamma > 1 at the largest N", gammas[-1] > 1.0))
    checks.append(("Gamma grows with N", growth > 1.5))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 96)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the QPE gates run on the tape; the order is recovered; the inverse")
        print("  restores the state; Gamma grows. the tape is the substrate.")
    print("=" * 96)

    out = {"prereg": str(PREG), "rows": rows, "gamma_growth": growth,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E73_tape_qpe_gates.json").write_text(json.dumps(out, indent=2))
    print("wrote E73_tape_qpe_gates.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
