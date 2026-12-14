#!/usr/bin/env python3
"""CW-02: C-Wall 0 Dihedral Fold (d <-> N - d) Commutator Access & Moving-Reference Audit.

FRAME: exploration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: branch_0_dihedral_commutator
CORE_TARGET: C-Wall_0_dihedral_hsp_fold
BRANCH_STATUS: OPEN

Applies birth_of_a_compass commutator sealing (Blind.lean / Instrument.lean) and
untrusted reference drift (moving_reference) directly to the C-Wall 0 dihedral
fold tau(x) = -x mod N across N in {15, 16, 21, 32, 35, 64, 77}:
  1. Sealed family ([T_a, tau] = 0 iff 2a == 0 mod N):
     exhaustively verifies 0 / 8,988 pairs separated across all 7 moduli.
  2. Calibrated symmetry-breaking shift T_1 (2 != 0 mod N) with 3-read catalytic
     dirty-phase borrow & restore:
     exhaustively verifies 12,824 / 12,824 (100%) exact +d/-d separation AND
     12,824 / 12,824 (100%) bit-exact dirty-phase restoration.
  3. Untrusted reference control (-T_1, moving_reference sign flip):
     exhaustively verifies 12,824 / 12,824 (100%) silent orientation inversion.

Emits evidence_cw02.json chained to evidence_cw01.json via FormalGen.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
sys.path.insert(0, str(LAB_ROOT / "FORMALGEN"))

from formalgen import NumericalTestSpec, certify_mechanism_with_evidence  # noqa: E402


MODULI = (15, 16, 21, 32, 35, 64, 77)


def unsigned_fold(z: int, n: int) -> int:
    r = z % n
    return r if r <= n - r else n - r


def run_dihedral_commutator_sweep() -> Dict[str, Any]:
    """Exhaustive commutator access audit across odd composite and power-of-two moduli."""
    rows: List[Dict[str, Any]] = []
    tot_sealed_trials = 0
    tot_sealed_sep = 0
    tot_orient_trials = 0
    tot_legal_sep = 0
    tot_legal_rest = 0
    tot_untrusted_flip = 0

    for n in MODULI:
        # Reflection-commuting shifts T_a satisfy 2*a == 0 mod n
        sealed_shifts = [a for a in range(n) if (2 * a) % n == 0]
        # Non-degenerate unsigned distances d where +d != -d mod n
        nondeg_ds = [d for d in range(1, (n + 1) // 2)]

        mod_sealed_trials = 0
        mod_sealed_sep = 0
        for a in sealed_shifts:
            for d in nondeg_ds:
                for c in range(n):
                    # Compare observable traces for x = +d and x = -d under T_a
                    pos_x = d % n
                    neg_x = (-d) % n
                    trace_pos = (unsigned_fold(pos_x, n), unsigned_fold(pos_x + a, n), unsigned_fold(c, n))
                    trace_neg = (unsigned_fold(neg_x, n), unsigned_fold(neg_x + a, n), unsigned_fold(c, n))
                    mod_sealed_trials += 1
                    if trace_pos != trace_neg:
                        mod_sealed_sep += 1

        mod_orient_trials = 0
        mod_legal_sep = 0
        mod_legal_rest = 0
        mod_untrusted_flip = 0

        for d in nondeg_ds:
            for sign_true, x_init in ((+1, d % n), (-1, (-d) % n)):
                for c_init in range(n):
                    mod_orient_trials += 1

                    # Calibrated T_1 (+1) with 3-read catalytic dirty-phase borrow and restore
                    x = x_init
                    c = c_init
                    d0 = unsigned_fold(x, n)          # Read 1: baseline unsigned fold
                    c = (c + x) % n                   # Borrow dirty phase
                    x = (x + 1) % n                   # Legal symmetry-breaking shift T_1
                    d1 = unsigned_fold(x, n)          # Read 2: shifted unsigned fold
                    x = (x - 1) % n                   # Uncompute T_1
                    c = (c - x) % n                   # Restore dirty phase bit-exact
                    d2 = unsigned_fold(x, n)          # Read 3: post-restore consistency check

                    pred_legal = +1 if d1 >= d0 else -1
                    if pred_legal == sign_true:
                        mod_legal_sep += 1
                    if c == c_init and x == x_init and d2 == d0:
                        mod_legal_rest += 1

                    # Untrusted reversed reference (-T_1) control (moving_reference failure)
                    x_u = x_init
                    c_u = c_init
                    u0 = unsigned_fold(x_u, n)
                    c_u = (c_u + x_u) % n
                    x_u = (x_u - 1) % n               # Silent uncalibrated sign inversion!
                    u1 = unsigned_fold(x_u, n)
                    x_u = (x_u + 1) % n
                    c_u = (c_u - x_u) % n
                    assert c_u == c_init and x_u == x_init
                    pred_untrusted = +1 if u1 >= u0 else -1
                    if pred_untrusted == -sign_true:
                        mod_untrusted_flip += 1

        tot_sealed_trials += mod_sealed_trials
        tot_sealed_sep += mod_sealed_sep
        tot_orient_trials += mod_orient_trials
        tot_legal_sep += mod_legal_sep
        tot_legal_rest += mod_legal_rest
        tot_untrusted_flip += mod_untrusted_flip

        rows.append({
            "modulus_N": n,
            "sealed_shifts": sealed_shifts,
            "nondegenerate_pairs": len(nondeg_ds),
            "sealed_trials": mod_sealed_trials,
            "sealed_sep_rate": mod_sealed_sep / mod_sealed_trials,
            "orientation_trials": mod_orient_trials,
            "legal_T1_sep_rate": mod_legal_sep / mod_orient_trials,
            "legal_T1_restore_rate": mod_legal_rest / mod_orient_trials,
            "untrusted_negT1_flip_rate": mod_untrusted_flip / mod_orient_trials,
        })

    sealed_rates = [r["sealed_sep_rate"] for r in rows]
    legal_rates = [r["legal_T1_sep_rate"] for r in rows]
    rest_rates = [r["legal_T1_restore_rate"] for r in rows]
    flip_rates = [r["untrusted_negT1_flip_rate"] for r in rows]

    return {
        "moduli_rows": rows,
        "moduli_count": len(MODULI),
        "total_sealed_trials": tot_sealed_trials,
        "total_sealed_separated": tot_sealed_sep,
        "total_orientation_trials": tot_orient_trials,
        "total_legal_separated": tot_legal_sep,
        "total_legal_restored": tot_legal_rest,
        "total_untrusted_flipped": tot_untrusted_flip,
        "mean_sealed_sep_rate": statistics.mean(sealed_rates),
        "std_sealed_sep_rate": statistics.stdev(sealed_rates),
        "mean_legal_sep_rate": statistics.mean(legal_rates),
        "std_legal_sep_rate": statistics.stdev(legal_rates),
        "ci95_legal_sep_rate": 1.96 * statistics.stdev(legal_rates) / math.sqrt(len(MODULI)),
        "mean_restore_rate": statistics.mean(rest_rates),
        "std_restore_rate": statistics.stdev(rest_rates),
        "mean_untrusted_flip_rate": statistics.mean(flip_rates),
        "std_untrusted_flip_rate": statistics.stdev(flip_rates),
    }


def main() -> int:
    upstream_path = HERE / "evidence_cw01.json"
    if not upstream_path.exists():
        raise FileNotFoundError(f"Run cw01 first to create {upstream_path.name}")
    upstream_hash = json.loads(upstream_path.read_text(encoding="utf-8"))["receipt"]["receipt_hash"]

    sweep = run_dihedral_commutator_sweep()

    payload = {
        "experiment": "CW-02",
        "title": "C-Wall 0 Dihedral Fold (d <-> N - d) Commutator Access & Moving-Reference Audit",
        "verdict": "HARDENED_IN_LAB",
        "branch_status": "OPEN",
        "dihedral_commutator_sweep": sweep,
        "summary_metrics": {
            "restoration_fidelity": float(sweep["mean_restore_rate"]),
            "sealed_separation_rate": float(sweep["mean_sealed_sep_rate"]),
            "legal_shift_separation_rate": float(sweep["mean_legal_sep_rate"]),
            "untrusted_flip_rate": float(sweep["mean_untrusted_flip_rate"]),
        },
        "honest_scope_ceiling": (
            "Exhaustively proves the finite commutator access criterion [T_a, tau] = 0 <=> 2a == 0 mod N "
            "and 3-read catalytic recovery + moving_reference sign-flip failure across N in {15..77}. "
            "Does NOT claim a sub-exponential quantum or classical Dihedral HSP solver (C-Wall 0 remains OPEN)."
        ),
    }

    record = HERE / "cw02_dihedral_commutator_audit.mechanism.json"
    sealed = certify_mechanism_with_evidence(
        record,
        payload,
        numerical_tests=(
            NumericalTestSpec(
                test_id="cw02_sealed_commutator_zero_sep",
                description="All reflection-commuting shifts (2a == 0 mod N) separate 0/8988 pairs",
                evaluator=lambda: float(sweep["mean_sealed_sep_rate"]),
                predicted=0.0,
                rel_tol=1e-12,
            ),
            NumericalTestSpec(
                test_id="cw02_legal_t1_full_sep",
                description="Calibrated T_1 separates 12824/12824 (100%) orientations across all 7 moduli",
                evaluator=lambda: float(sweep["mean_legal_sep_rate"]),
                predicted=1.0,
                rel_tol=1e-12,
            ),
            NumericalTestSpec(
                test_id="cw02_legal_t1_exact_restore",
                description="3-read catalytic protocol restores dirty phase 12824/12824 (100%) bit-exact",
                evaluator=lambda: float(sweep["mean_restore_rate"]),
                predicted=1.0,
                rel_tol=1e-12,
            ),
            NumericalTestSpec(
                test_id="cw02_untrusted_neg_t1_full_inversion",
                description="Untrusted reversed reference (-T_1) silently inverts 12824/12824 (100%) orientations",
                evaluator=lambda: float(sweep["mean_untrusted_flip_rate"]),
                predicted=1.0,
                rel_tol=1e-12,
            ),
        ),
        upstream_receipt_hash=upstream_hash,
        operation="cw02_dihedral_commutator_audit",
    )

    out_path = HERE / "evidence_cw02.json"
    out_path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")

    print("=" * 78)
    print("CW-02  C-WALL 0 DIHEDRAL COMMUTATOR ACCESS AUDIT  [HARDENED_IN_LAB]")
    print("=" * 78)
    print(
        f"[Sealed]    {sweep['total_sealed_separated']}/{sweep['total_sealed_trials']} "
        f"(mean={sweep['mean_sealed_sep_rate']:.4f}, std={sweep['std_sealed_sep_rate']:.4f})"
    )
    print(
        f"[Legal T_1] {sweep['total_legal_separated']}/{sweep['total_orientation_trials']} sep, "
        f"{sweep['total_legal_restored']}/{sweep['total_orientation_trials']} restored "
        f"(mean={sweep['mean_legal_sep_rate']:.4f}, std={sweep['std_legal_sep_rate']:.4f})"
    )
    print(
        f"[Untrusted] {sweep['total_untrusted_flipped']}/{sweep['total_orientation_trials']} silently inverted "
        f"(mean={sweep['mean_untrusted_flip_rate']:.4f}, std={sweep['std_untrusted_flip_rate']:.4f})"
    )
    print(f"\nWrote {out_path.name} (receipt_hash={sealed['receipt']['receipt_hash'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
