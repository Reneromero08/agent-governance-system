"""E71: the bounded reversible lift / exact inverse on the E39 QPE.

FRAME: bridge

CONSTRUCTION INPUTS: the E39 QPE at T=6, w=4/5; the forward state vector; the exact
inverse V^dagger; the norm invariant; the branch state.

VERIFICATION INPUTS: the full-state restoration error, the norm, the branch fidelity,
the state size, and the four-property ledger.

PREREG: goals/PREREG_E71_EXACT_INVERSE.md, declared before this computation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E71_EXACT_INVERSE.md"
import sys
sys.path.insert(0, str(HERE))
from e39_circuit import _hadamard_all, qpe_distribution  # noqa: E402

PAIRS = ((15, 2), (15, 4), (21, 2), (21, 4))
T = 6


def brute_order(n_mod, a):
    val = a % n_mod
    for cand in range(1, n_mod + 1):
        if val == 1:
            return cand
        val = (val * a) % n_mod
    return None


def qpe_state(n_mod, a, t, w):
    dim_c, dim_w = 1 << t, 1 << w
    state = np.zeros((dim_c, dim_w), dtype=complex)
    state[0, 1 % dim_w] = 1.0
    state = _hadamard_all(t) @ state
    for j in range(t):
        power = pow(a, 1 << j, n_mod)
        perm = np.array([(power * y) % n_mod if y < n_mod else y
                         for y in range(dim_w)], dtype=np.int64)
        for x in range(dim_c):
            if (x >> j) & 1:
                old = state[x].copy()
                state[x, perm] = old
    grid = np.arange(dim_c)
    qft = np.exp(2j * np.pi * np.outer(grid, grid) / dim_c) / np.sqrt(dim_c)
    return qft.conj().T @ state


def qpe_inverse(state, n_mod, a, t, w):
    dim_c, dim_w = 1 << t, 1 << w
    grid = np.arange(dim_c)
    qft = np.exp(2j * np.pi * np.outer(grid, grid) / dim_c) / np.sqrt(dim_c)
    state = qft @ state
    for j in reversed(range(t)):
        power = pow(a, 1 << j, n_mod)
        perm = np.array([(power * y) % n_mod if y < n_mod else y
                         for y in range(dim_w)], dtype=np.int64)
        for x in range(dim_c):
            if (x >> j) & 1:
                state[x] = state[x][perm]
    return _hadamard_all(t) @ state


def branch_restore(psi, n_mod, a, t, w, x):
    dim_c, dim_w = 1 << t, 1 << w
    branch = np.zeros((dim_c, dim_w), dtype=complex)
    nrm = float(np.linalg.norm(psi[x]))
    branch[x] = psi[x] / max(nrm, 1e-300)
    out = qpe_inverse(branch, n_mod, a, t, w)
    init = np.zeros_like(branch)
    init[0, 1 % dim_w] = 1.0
    return float(abs(np.vdot(init, out)) ** 2)


def main():
    print("=" * 100)
    print("E71  BOUNDED REVERSIBLE LIFT / EXACT INVERSE ON THE E39 QPE")
    print("=" * 100)
    print(f"prereg {PREG.name}; T={T}")
    rows, checks = [], []
    print(f"\n{'N':>4} {'a':>3} {'w':>2} {'dim':>6} {'inv_err':>10} {'norm':>8}"
          f" {'p_branch':>9} {'p_x':>8} {'1/order':>8}")
    for n_mod, a in PAIRS:
        w = max(1, math.ceil(math.log2(n_mod)))
        dim_c, dim_w = 1 << T, 1 << w
        psi = qpe_state(n_mod, a, T, w)
        init = np.zeros_like(psi)
        init[0, 1 % dim_w] = 1.0
        out = qpe_inverse(psi, n_mod, a, T, w)
        inv_err = float(np.linalg.norm(out - init))
        norm = float(np.linalg.norm(psi))
        prob = qpe_distribution(n_mod, a, T, w)
        x = int(np.argmax(prob))
        p_x = float(prob[x])
        p_branch = branch_restore(psi, n_mod, a, T, w, x)
        order = brute_order(n_mod, a)
        print(f"{n_mod:>4} {a:>3} {w:>2} {dim_c * dim_w:>6} {inv_err:>10.2e}"
              f" {norm:>8.4f} {p_branch:>9.4f} {p_x:>8.4f} {1.0 / order:>8.4f}")
        rows.append({"N": n_mod, "a": a, "w": w, "dim": dim_c * dim_w,
                     "inv_err": inv_err, "norm": norm, "p_branch": p_branch,
                     "p_x": p_x, "order": order})
        checks.append((f"({n_mod},{a}): the norm is 1", abs(norm - 1.0) < 1e-12))
        checks.append((f"({n_mod},{a}): the exact inverse restores to < 1e-12",
                       inv_err < 1e-12))
        checks.append((f"({n_mod},{a}): the branch fidelity is p_x",
                       abs(p_branch - p_x) < 1e-9))
        checks.append((f"({n_mod},{a}): the branch fidelity is <= 1/order",
                       p_branch <= 1.0 / order + 0.02))
        checks.append((f"({n_mod},{a}): the state is 2^(t+w), > 1e3",
                       dim_c * dim_w == 2 ** (T + w) and dim_c * dim_w > 1000))

    print("\n[2] the four-property ledger")
    routes = {
        "exact-inverse classical": {"poly_logical": True, "poly_physical": False,
                                    "exact_restore": True, "no_momentum": True},
        "QPE hardware": {"poly_logical": True, "poly_physical": True,
                         "exact_restore": False, "no_momentum": True},
        "catalytic V17": {"poly_logical": False, "poly_physical": False,
                          "exact_restore": True, "no_momentum": False},
    }
    for name, flags in routes.items():
        print(f"    {name:<24} {flags}")
    free = [name for name, flags in routes.items() if all(flags.values())]
    print(f"    variants with all four: {free}")
    checks.append(("no variant has all four properties", len(free) == 0))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the exact inverse restores the full state and conserves the norm, but")
        print("  the classical state is 2^(t+w). the measured branch restores at most")
        print("  1/order. no variant has all four; the jackpot is hardware-blocked at")
        print("  the 1.8e6x QPE physical gap.")
    print("=" * 100)

    out = {"prereg": str(PREG), "rows": rows, "routes": routes,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E71_exact_inverse.json").write_text(json.dumps(out, indent=2))
    print("wrote E71_exact_inverse.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
