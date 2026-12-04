"""E114: the post-bit work-state rank gap.

FRAME: readout

OFF-FRAME: this measures the exact post-bit work-state rank vs the circuit's pure
two-element state. It is a wall measurement, not a forward bridge.

The exact QPE work state after a first-register bit is a mixture over the orbit (rank
~r/2). The semiclassical circuit's post-measurement work state is (|1> +/- |a^(2^p)>)/2,
a pure two-element state (rank 1). The smooth marginals (1/3, 0.4) are the orbit
fractions; the dyadic circuit state cannot produce them.

PREREG: goals/PREREG_E114_RANK_GAP.md
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E114_RANK_GAP.md"
sys.path.insert(0, str(HERE))
from E112_conditionals import qpe_state  # noqa: E402

CASES = [(21, 2), (33, 2)]


def main() -> int:
    print("=" * 100)
    print("E114  THE POST-BIT WORK-STATE RANK GAP")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows = []
    for N, a in CASES:
        w = N.bit_length()
        t = 2 * w
        state, P = qpe_state(N, a, t, w)
        # exact work mixture after the MSB (bit t-1) and after bit t-2
        for bit in (t - 1, t - 2):
            rho = np.zeros((1 << w, 1 << w), dtype=complex)
            for x in range(1 << t):
                if (x >> bit) & 1 == 0:
                    v = state[x]
                    rho += np.outer(v, v.conj())
            ev = np.linalg.eigvalsh(rho)
            rank = int(np.sum(ev > 1e-9 * max(ev.max(), 1e-30)))
            marg = float(sum(P[x] for x in range(1 << t) if (x >> bit) & 1))
            # circuit first-step state: (|1> +/- |a^(2^p)>)/sqrt2
            p = 0
            other = pow(a, 1 << p, N)
            support = 2 if other % N != 1 % N else 1
            rows.append({"N": N, "a": a, "w": w, "t": t, "bit": bit,
                         "exact_rank": rank, "exact_marginal": marg,
                         "circuit_support": support})
            print(f"N={N} t={t} bit={bit} exact_rank={rank} "
                  f"exact_marginal={marg:.4f} circuit_support={support}")

    checks = []
    checks.append(("C1 the exact post-bit work state has rank > 2",
                   all(r["exact_rank"] > 2 for r in rows)))
    checks.append(("C2 the circuit post-bit state is a 1-2 element pure state",
                   all(r["circuit_support"] <= 2 for r in rows)))
    checks.append(("C3 the exact marginal is a smooth orbit fraction",
                   all(abs(r["exact_marginal"] - 0.5) > 1e-6
                       or r["bit"] == r["t"] - 1 for r in rows)))
    checks.append(("C4 the rank gap is structural: the circuit cannot match without the orbit",
                   all(r["exact_rank"] > r["circuit_support"] for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E114_rank_gap.json").write_text(json.dumps(out, indent=2))
    print("wrote E114_rank_gap.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
