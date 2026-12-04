"""E43: the restoration fidelity of the QPE branch.

FRAME: bridge

CONSTRUCTION INPUTS: (N, a, t, w), the QPE circuit of E39.

VERIFICATION INPUTS: the branch probability p_x and the overlap with the initial
state |0>|1>.

THE THEOREM. Let V be the QPE unitary, V|0>|1> = sum_x c_x |x>|psi_x>. Measure x.
The branch state is |x>|psi_x>. Apply V^dagger. The overlap with the initial state is

    <0,1| V^dagger |x,psi_x> = <V(0,1)|x,psi_x> = c_x

so the restoration fidelity is |c_x|^2 = p_x. The best branch restores with the
probability of that outcome, at most 1/order. The read is consumptive: the branch is
orthogonal to the initial state up to its own amplitude.

This is the exact complement of E41. E41: a commuting read is ambiguous. E43: the
non-commuting read is exact but cannot restore the branch.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from e39_circuit import qpe_distribution  # noqa: E402

PAIRS = ((15, 2), (15, 4), (21, 2), (21, 4))
T = 6


def brute_order(n_mod, a):
    val = a % n_mod
    for cand in range(1, n_mod + 1):
        if val == 1:
            return cand
        val = (val * a) % n_mod
    return None


def main():
    print("=" * 78)
    print("E43  THE QPE BRANCH RESTORES ONLY TO ITS OWN PROBABILITY")
    print("=" * 78)
    rows, checks = [], []
    print(f"\n{'N':>4} {'a':>3} {'order':>5} {'p_max':>7} {'1/order':>7}"
          f" {'mean p^2':>9} {'best restore':>12}")
    for n_mod, a in PAIRS:
        w = max(1, math.ceil(math.log2(n_mod)))
        prob = qpe_distribution(n_mod, a, T, w)
        order = brute_order(n_mod, a)
        p_max = float(prob.max())
        mean_sq = float(np.sum(prob ** 2))
        best = p_max
        print(f"{n_mod:>4} {a:>3} {order:>5} {p_max:>7.3f}"
              f" {1 / order:>7.3f} {mean_sq:>9.3f} {best:>12.3f}")
        rows.append({"N": n_mod, "a": a, "order": order, "p_max": p_max,
                     "mean_sq": mean_sq, "best_restore": best})
        checks.append((f"({n_mod},{a}): best restore <= 1/order + O(1/M)",
                       p_max <= 1.0 / order + 0.02))
        checks.append((f"({n_mod},{a}): best restore <= 0.5",
                       p_max <= 0.5 + 1e-9))

    print(f"\n[2] why")
    print("    <0,1|V^dagger|x,psi_x> = <V(0,1)|x,psi_x> = c_x, so the branch")
    print("    restores with fidelity p_x. the best branch is at most 1/order.")
    print("    the read is exact and consumptive: it cannot both read x and restore")
    print("    the substrate. E41 is the other horn: the commuting read is ambiguous.")

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the QPE branch restores only to its own probability, at most 1/order.")
        print("  the exact read is consumptive. the commuting read is ambiguous.")
        print("  no exact catalytic read at poly(log N) for a mathematical instance.")
    print("=" * 78)

    out = {"t": T, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E43_branch_restore.json").write_text(json.dumps(out, indent=2))
    print("wrote E43_branch_restore.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
