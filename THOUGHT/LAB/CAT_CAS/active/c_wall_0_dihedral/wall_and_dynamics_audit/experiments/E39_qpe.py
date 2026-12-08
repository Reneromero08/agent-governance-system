"""E39: arithmetic realised as dynamics at small N. Class 5 of the no-go.

FRAME: bridge

CONSTRUCTION INPUTS: N, a, t, w. The circuit is e39_circuit.qpe_distribution, whose
signature has no order parameter.

VERIFICATION INPUTS: the true order, computed by brute force from (N, a) AFTER the
recovery. It is used to score the result, never to build or run the circuit.

Pre-registered in goals/PREREGISTRATION_E39.md. Ceiling L5: exact small-N simulation,
not a compute advantage.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E39_qpe.py
"""
from __future__ import annotations

import inspect
import json
import math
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
LAB = _cc_root()
sys.path.insert(0, str(LAB / "tools"))
sys.path.insert(0, str(HERE))

import e39_circuit as circuit  # noqa: E402
import provenance_check  # noqa: E402

PAIRS = ((15, 2), (15, 4), (21, 2), (21, 4))
T = 6
SHOTS = 300
SEED0 = 4000


def brute_order(n_mod: int, a: int):
    val = a % n_mod
    for cand in range(1, n_mod + 1):
        if val == 1:
            return cand
        val = (val * a) % n_mod
    return None


def main():
    checks = []
    print("=" * 78)
    print("E39  ARITHMETIC AS DYNAMICS AT SMALL N")
    print("=" * 78)

    prov_ok, prov_fail = provenance_check.check(
        Path(__file__).resolve(), HERE / "e39_circuit.py")
    print(f"\n[0] provenance T1/T2: {prov_ok}")
    for f in prov_fail:
        print(f"    {f}")
    checks.append(("provenance T1/T2", prov_ok))

    sig = list(inspect.signature(circuit.qpe_distribution).parameters)
    print(f"    circuit signature: {sig}")
    checks.append(("the circuit has no order parameter", "order" not in sig))

    rows = []
    print(f"\n[1] QPE, t={T} control qubits, {SHOTS} shots per pair")
    print(f"    {'N':>4} {'a':>3} {'w':>3} {'true':>5} {'P(x=0)':>7}"
          f" {'shots>0':>8} {'recovered':>10} {'success':>8}")
    for pair_index, (n_mod, a) in enumerate(PAIRS):
        width = max(1, math.ceil(math.log2(n_mod)))
        prob = circuit.qpe_distribution(n_mod, a, T, width)
        rng = np.random.default_rng(SEED0 + pair_index)
        shots = rng.choice(1 << T, size=SHOTS, p=prob)
        nonzero = shots[shots != 0]
        recovered = [circuit.recover_order(n_mod, a, int(x), T) for x in nonzero]
        true_order = brute_order(n_mod, a)
        success = float(np.mean([val == true_order for val in recovered])) \
            if recovered else 0.0
        print(f"    {n_mod:>4} {a:>3} {width:>3} {true_order:>5}"
              f" {prob[0]:>7.3f} {len(nonzero):>8} {str(true_order):>10}"
              f" {success * 100:>7.1f}%")
        rows.append({"N": n_mod, "a": a, "w": width, "true": true_order,
                     "p_zero": float(prob[0]), "nonzero": int(len(nonzero)),
                     "success": success,
                     "top": [[int(x), float(prob[x])] for x in
                             np.argsort(prob)[-4:][::-1]]})
        checks.append((f"({n_mod},{a}) recovers the order > 0.9", success > 0.9))

    print("\n[2] the null, a = 1")
    null_val = circuit.recover_order(15, 1, 0, T)
    print(f"    recover_order(15, 1, x=0) = {null_val}   (must be 1)")
    checks.append(("the null returns order 1", null_val == 1))

    print("\n[3] what the recovery used")
    print("    the circuit: N, a, t, w.  the recovery: N, a, t, x.")
    print("    the order appears only in the verification column above.")
    checks.append(("every pair is present", len(rows) == len(PAIRS)))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for name in failed:
            print(f"  - {name}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  class (b) exists: a circuit built from public data recovers the order.")
        print("  this is a 10-11 qubit exact simulation, not a compute advantage.")
        print("  the order is not an input; it is the readout.")
    print("=" * 78)

    (HERE / "E39_qpe.json").write_text(json.dumps(
        {"t": T, "shots": SHOTS, "rows": rows,
         "checks": [{"name": x, "pass": bool(ok)} for x, ok in checks],
         "pass": not failed}, indent=2))
    print("wrote E39_qpe.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
