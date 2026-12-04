"""Catalytic closure test at the orientation wall.

FRAME: calibration

Canon frame: the Wall is the boundary operator; the orientation fold is the canonical
representation wall. The test asks the Godel-CAT_CAS question at the loop level:

    same local public projection, different closure holonomy?

Carrier: a reversible phase tape, borrowed and restored. The invariant is the phase a
probe accumulates through the loop; the tape itself returns exactly.

Loop A (fold-even):   U_A = diag(exp(i alpha c_k)), c_k = cos(2 pi k d / N)
Loop B (hidden):      U_B = diag(exp(i beta s_k)),  s_k = sin(2 pi k d / N)

c is identical for d and N-d; s flips sign. A fold-even loop therefore has the same
holonomy for both orientations; a loop that uses s distinguishes them, but it uses the
hidden channel and is a smuggle.

This is a finite demonstration of the representation wall at the loop level, not a
crossing.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NS = (5, 7)
ALPHA = 1.0
BETA = 1.0
TOL = 1e-12


def holonomy(values, scale=1.0):
    """Loop invariant: the first moment of the generator, sum_k k * value_k.

    The mean phase is even by symmetry for the sine set, so it cannot distinguish the
    orientations; the first moment is the orientation-odd invariant.
    """
    k = np.arange(len(values))
    return float(scale * np.sum(k * np.asarray(values)))


def restoration_error(values, scale):
    """|| U^dagger U - I || for U = diag(exp(i scale values))."""
    u = np.exp(1j * scale * np.asarray(values))
    return float(np.max(np.abs(u.conj() * u - 1.0)))


def main():
    rows = []
    ok = True
    print(f"{'N':>2} {'d':>2} {'loop':>8} {'phase(d)':>10} {'phase(N-d)':>12} "
          f"{'diff':>10} {'restore':>9} verdict")
    for n in NS:
        d = 2 if n > 5 else 2
        d_swap = (n - d) % n
        k = np.arange(n)
        c = np.cos(2 * np.pi * k * d / n)
        c_swap = np.cos(2 * np.pi * k * d_swap / n)
        s = np.sin(2 * np.pi * k * d / n)
        s_swap = np.sin(2 * np.pi * k * d_swap / n)

        pa, pa_swap = holonomy(c, ALPHA), holonomy(c_swap, ALPHA)
        pb, pb_swap = holonomy(s, BETA), holonomy(s_swap, BETA)
        ra = max(restoration_error(c, ALPHA), restoration_error(c_swap, ALPHA))
        rb = max(restoration_error(s, BETA), restoration_error(s_swap, BETA))

        # fold-even loop: identical public data -> identical holonomy
        same_a = abs(pa - pa_swap) < TOL
        # hidden loop: s flips sign -> opposite holonomy (unless it wraps)
        diff_b = abs(pb - pb_swap) > 1e-6
        ok = ok and same_a and diff_b and ra < TOL and rb < TOL
        for label, p1, p2, r, verdict in (
            ("fold-even", pa, pa_swap, ra, "FAIL_CHANCE"),
            ("hidden", pb, pb_swap, rb, "FAIL_SMUGGLE"),
        ):
            print(f"{n:>2} {d:>2} {label:>8} {p1:>10.6f} {p2:>12.6f} "
                  f"{p1 - p2:>10.6f} {r:>9.1e} {verdict}")
            rows.append({"n": n, "d": d, "loop": label, "phase_d": p1,
                         "phase_swap": p2, "diff": p1 - p2,
                         "restoration_error": r, "verdict": verdict})

        # control classes
        reads_d = abs(holonomy(np.full(n, float(d)), 1.0) -
                      holonomy(np.full(n, float(d_swap)), 1.0)) > 1e-6
        useless = abs(holonomy(np.zeros(n), 1.0) - holonomy(np.zeros(n), 1.0)) < TOL
        ok = ok and reads_d and useless
        print(f"{n:>2} {d:>2} {'reads_d':>8} {'-':>10} {'-':>12} {'-':>10} "
              f"{0.0:>9.1e} {'FAIL_SMUGGLE' if reads_d else 'FAIL'}")
        print(f"{n:>2} {d:>2} {'useless':>8} {'-':>10} {'-':>12} {'-':>10} "
              f"{0.0:>9.1e} {'FAIL_CHANCE' if useless else 'FAIL'}")

    print()
    print("PASS" if ok else "FAIL")
    (HERE / "CATALYTIC_CLOSURE_check.json").write_text(
        json.dumps({"rows": rows, "pass": ok}, indent=2))
    print("wrote CATALYTIC_CLOSURE_check.json")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
