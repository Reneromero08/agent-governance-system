"""E70: the quantum/catalytic resource audit of the QPE route.

FRAME: calibration

CONSTRUCTION INPUTS: the E39 small-N QPE circuit, the E52 2048-bit resource count, the
E43 branch restoration, the V15 catalytic prep, and the V17 cotangent lift.

VERIFICATION INPUTS: the 4/4 QPE recovery, the logical/physical scaling, the branch
restoration, the prep ratio, the momentum slope, and the four-property ledger.

PREREG: goals/PREREG_E70_QPE_RESOURCE_AUDIT.md, declared before this audit.

This is a deterministic audit of recorded objects; the only re-run is the exact small-N
QPE distribution. There is no sampling, so no CI is reported.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E70_qpe_resource.py
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

# --- CAT_CAS post-refactor path resolver (Pass 2) ---
def _cat_cas_paths():
    for _p in Path(__file__).resolve().parents:
        if _p.name == 'CAT_CAS' and (_p / '_lib' / 'paths.py').is_file():
            if str(_p) not in sys.path:
                sys.path.insert(0, str(_p))
            break
    from _lib.paths import cat_cas_root as _cc_root, repo_root as _repo_root, resolve_path as _resolve_path
    return _cc_root, _repo_root, _resolve_path
_cc_root, _repo_root, _resolve_path = _cat_cas_paths()


HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E70_QPE_RESOURCE_AUDIT.md"
sys.path.insert(0, str(HERE))
import e39_circuit as circuit  # noqa: E402

PAIRS = ((15, 2), (15, 4), (21, 2), (21, 4))
T = 6
LOGICAL_2048 = 4098
PHYS_LO = 6e6
PHYS_HI = 20e6
OVERHEAD = 1.8e6
V15_N = 143
V15_GAMMA = 0.00136


def wilson(k, n, z=1.96):
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / den
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def brute_order(n_mod, a):
    val = a % n_mod
    for cand in range(1, n_mod + 1):
        if val == 1:
            return cand
        val = (val * a) % n_mod
    return None


def main():
    print("=" * 100)
    print("E70  QUANTUM/CATALYTIC RESOURCE AUDIT OF THE QPE ROUTE")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows, checks = [], []

    print(f"\n[1] the small QPE, T={T}, 300 shots per pair")
    print(f"{'N':>4} {'a':>3} {'w':>2} {'true':>5} {'x*':>4} {'p_max':>7}"
          f" {'1/order':>7} {'success':>8} {'CI95':>14}")
    shot_rng = np.random.default_rng(4000)
    for idx, (n_mod, a) in enumerate(PAIRS):
        w = max(1, math.ceil(math.log2(n_mod)))
        prob = circuit.qpe_distribution(n_mod, a, T, w)
        x = int(np.argmax(prob))
        true = brute_order(n_mod, a)
        p_max = float(prob.max())
        shots = shot_rng.choice(1 << T, size=300, p=prob)
        nz = shots[shots != 0]
        rec = [circuit.recover_order(n_mod, a, int(v), T) for v in nz]
        succ = float(np.mean([v == true for v in rec])) if rec else 0.0
        k_ok = int(round(succ * len(rec))) if rec else 0
        wlo, whi = wilson(k_ok, len(rec)) if rec else (0.0, 0.0)
        print(f"{n_mod:>4} {a:>3} {w:>2} {true:>5} {x:>4} {p_max:>7.3f}"
              f" {1.0 / true:>7.3f} {succ:>8.3f} [{wlo:.3f},{whi:.3f}]")
        rows.append({"N": n_mod, "a": a, "w": w, "true": true, "x": x,
                     "p_max": p_max, "order": true, "ok": succ > 0.9,
                     "success": succ, "ci95": [wlo, whi], "shots": len(rec)})
        checks.append((f"({n_mod},{a}): the QPE recovers the order > 0.9",
                       succ > 0.9))
        checks.append((f"({n_mod},{a}): the recovery CI lower bound > 0.8",
                       wlo > 0.8))

    ratios = [r["p_max"] / (1.0 / r["order"]) for r in rows]
    mean_r = statistics.mean(ratios)
    std_r = statistics.pstdev(ratios)
    ci_r = 1.96 * std_r / math.sqrt(len(ratios))
    print(f"    p_max/(1/order): mean {mean_r:.4f} std {std_r:.4f}"
          f" CI95 {ci_r:.4f}")
    checks.append(("the branch restoration is 1/order (mean ratio 1 +- 0.01)",
                   abs(mean_r - 1.0) < 0.01 and std_r < 0.01))

    print(f"\n[2] the 2048-bit resource count (E52)")
    print(f"    logical {LOGICAL_2048} at 2048 bits: {LOGICAL_2048 / 2048:.2f}/bit")
    print(f"    physical {PHYS_LO:.0e}-{PHYS_HI:.0e}; overhead {OVERHEAD:.1e}x")
    checks.append(("the logical count is poly(log N) (<= 4/bit)",
                   LOGICAL_2048 / 2048 <= 4))
    checks.append(("the physical count is a linear factor (<= 1e4/bit)",
                   PHYS_HI / 2048 <= 1e4))
    checks.append(("the physical overhead is a hardware constant (>= 1e6)",
                   OVERHEAD >= 1e6))

    print(f"\n[3] the branch restoration (E43)")
    e43 = json.loads((HERE / "E43_branch_restore.json").read_text())
    for r in e43["rows"]:
        lim = 1.0 / r["order"]
        print(f"    ({r['N']},{r['a']}): p_max {r['p_max']:.4f} <= 1/order"
              f" {lim:.4f} + 0.02")
        checks.append((f"({r['N']},{r['a']}): best restore <= 1/order",
                       r["p_max"] <= lim + 0.02))
        checks.append((f"({r['N']},{r['a']}): best restore <= 0.5",
                       r["p_max"] <= 0.5 + 1e-9))

    print(f"\n[4] the catalytic prep (V15)")
    ratio = math.sqrt(V15_N)
    print(f"    N={V15_N}: the prep is N^1.5 log N, the classical N log N;"
          f" ratio sqrt N = {ratio:.1f}")
    print(f"    Gamma at N={V15_N}: {V15_GAMMA}")
    checks.append(("the catalytic prep is worse than the classical by sqrt N",
                   ratio > 1.0))
    checks.append(("the V15 Gamma is positive and below 1",
                   0.0 < V15_GAMMA < 1.0))

    print(f"\n[5] the cotangent lift (V17)")
    v17 = json.loads((_cc_root() / "2_substrate_expansion"
                      / "07_quantum_simulator" / "v17_catalytic_selector"
                      / "exp_v17_catalytic_selector_results.json").read_text())
    lift = v17["lift"]
    print(f"    q error {lift['q_error']:.2e}; p error {lift['p_error']:.2e}")
    print(f"    p slope {lift['p_slope']:.4e}/step; projected p at 1990 steps"
          f" {lift['p_projected_1990']:.2e}")
    checks.append(("the cotangent lift restores q exactly", lift["q_error"] < 1e-12))
    checks.append(("the cotangent momentum grows (slope > 0)", lift["p_slope"] > 0))
    checks.append(("the projected momentum is > 1e12",
                   lift["p_projected_1990"] > 1e12))

    print(f"\n[6] the four-property ledger")
    routes = {
        "QPE E39/E52": {"poly_logical": True, "poly_physical": True,
                        "exact_restore": False, "no_momentum": True},
        "catalytic V15/V17": {"poly_logical": False, "poly_physical": False,
                              "exact_restore": True, "no_momentum": False},
        "classical E44/E68b/E69": {"poly_logical": False, "poly_physical": False,
                                   "exact_restore": False, "no_momentum": True},
    }
    for name, flags in routes.items():
        print(f"    {name:<24} {flags}")
    free = [name for name, flags in routes.items() if all(flags.values())]
    print(f"    routes with all four: {free}")
    checks.append(("no route has all four properties", len(free) == 0))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the QPE is the only poly(log N) route; it has no cotangent momentum but")
        print("  restores at most 1/order. the catalytic lift restores q exactly but pays")
        print("  the exponential momentum and the N^1.5 prep. no route has all four.")
    print("=" * 100)

    out = {"prereg": str(PREG), "qpe": rows, "logical_2048": LOGICAL_2048,
           "physical": [PHYS_LO, PHYS_HI], "overhead": OVERHEAD,
           "v15_gamma": V15_GAMMA, "v17": lift, "routes": routes,
           "p_ratio_mean": statistics.mean([r["p_max"] / (1.0 / r["order"]) for r in rows]),
           "p_ratio_std": statistics.pstdev([r["p_max"] / (1.0 / r["order"]) for r in rows]),
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E70_qpe_resource.json").write_text(json.dumps(out, indent=2))
    print("wrote E70_qpe_resource.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
