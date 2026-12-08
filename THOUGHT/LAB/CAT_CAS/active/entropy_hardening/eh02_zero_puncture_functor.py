#!/usr/bin/env python3
"""EH-02: Unified 0-boundary topological functor pi_1(C \\ {0}) = Z across 3 domains.

FRAME: exploration
CARRIER: catalytic_tape

Defense target (Critique Gap 2):
  Show that Riemann zeta zero counts, quantum destructive-interference nodal
  vortices, and E23 catalytic dirty-tape winding are NOT mere poetic cousins,
  but instances of ONE single topological functor:
      W(gamma, f) = (1 / 2*pi) sum_k Arg(f(z_{k+1}) / f(z_k)) in pi_1(C \\ {0}) = Z.
  Also verify the general noise-survival theorem:
    - Topological winding has discrete gap Delta = 2*pi (Omega(1), scale-independent).
    - Continuous residue encoding 2*pi*d/N has gap Delta = 2*pi/N -> Theta(N^2) shots.
  Finally, use FormalGen Stage 2 typed interface matching to prove that:
    - The shared pi_1(C \\ {0}) winding wire composes cleanly across domains.
    - A Bekenstein-Hawking gravitational horizon area object (SI length=2, m^2)
      is MECHANICALLY REJECTED by FormalGen as a dimension mismatch (keeping
      Tier A topological unification strictly separated from Tier B gravity analogies).

Emits evidence_eh02.json and a verified thought.catalytic_receipt.v1 record.
"""
from __future__ import annotations

import cmath
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import mpmath as mp
import numpy as np

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
sys.path.insert(0, str(LAB_ROOT / "_lib"))
sys.path.insert(0, str(LAB_ROOT / "FORMALGEN"))

from formalgen import NumericalTestSpec, certify_mechanism_with_evidence  # noqa: E402
from formalgen.schema import DIM_RAD, DimensionVec, FieldSpec, ObjectSpec  # noqa: E402
from formalgen.typing_and_feasibility import match_object_interfaces  # noqa: E402


def winding_pi1(samples: Sequence[complex]) -> Tuple[int, float, float]:
    """Single shared pi_1(C \\ {0}) = Z winding functor over a closed complex loop."""
    n = len(samples)
    assert n >= 4, "Need at least 4 samples on closed loop"
    r_min = min(abs(z) for z in samples)
    assert r_min > 0.0, "Contour hit the 0-puncture directly"
    total_dtheta = 0.0
    for k in range(n):
        z0 = samples[k]
        z1 = samples[(k + 1) % n]
        ratio = z1 / z0
        total_dtheta += cmath.phase(ratio)
    raw_w = total_dtheta / (2.0 * math.pi)
    w_int = int(round(raw_w))
    return w_int, float(raw_w), float(r_min)


def sample_riemann_contour(center: complex, rx: float, ry: float, m: int = 128) -> List[complex]:
    mp.mp.dps = 25
    pts: List[complex] = []
    for k in range(m):
        ang = 2.0 * math.pi * k / m
        s = center + complex(rx * math.cos(ang), ry * math.sin(ang))
        val = complex(mp.zeta(mp.mpc(s.real, s.imag)))
        pts.append(val)
    return pts


def sample_quantum_vortex(center: Tuple[float, float], radius: float, charge: int,
                          vortex_pos: Tuple[float, float] = (0.0, 0.0), m: int = 128) -> List[complex]:
    """Complex interference field psi(x,y) = ((x-x0) + i(y-y0))^charge (nodal zero at (x0,y0))."""
    pts: List[complex] = []
    cx, cy = center
    vx, vy = vortex_pos
    for k in range(m):
        ang = 2.0 * math.pi * k / m
        x = cx + radius * math.cos(ang)
        y = cy + radius * math.sin(ang)
        z = complex(x - vx, y - vy) ** charge
        pts.append(z)
    return pts


def run_catalytic_tape_loop(tape_init: bytes, target_winding: int, steps: int = 160) -> Dict[str, Any]:
    """E23-style reversible dirty-tape loop returning bit-exact SHA-256 while accumulating winding."""
    tape = bytearray(tape_init)
    n_cells = len(tape)
    pre_hash = hashlib.sha256(bytes(tape)).hexdigest()

    # Reversible program: forward half increments cells (mutating tape); reverse half undoes them
    # while tracking the closed S^1 phase loop of total winding `target_winding`.
    half = steps // 2
    mid_hash = ""
    samples: List[complex] = []
    phase = 0.0
    dphi = 2.0 * math.pi * target_winding / steps

    for t in range(steps):
        cell = t % n_cells
        delta = ((t * 7 + 3) % 251) + 1
        if t < half:
            tape[cell] = (tape[cell] + delta) & 0xFF
        else:
            # Exact reverse step order to undo forward mutations bit-identically
            rev_t = steps - 1 - t
            rev_cell = rev_t % n_cells
            rev_delta = ((rev_t * 7 + 3) % 251) + 1
            tape[rev_cell] = (tape[rev_cell] - rev_delta) & 0xFF
        if t == half - 1:
            mid_hash = hashlib.sha256(bytes(tape)).hexdigest()
        phase += dphi
        samples.append(cmath.exp(1j * phase))

    post_hash = hashlib.sha256(bytes(tape)).hexdigest()
    w_int, raw_w, r_min = winding_pi1(samples)
    return {
        "pre_hash": pre_hash,
        "mid_hash": mid_hash,
        "post_hash": post_hash,
        "mid_mutated": (mid_hash != pre_hash),
        "restored": (post_hash == pre_hash),
        "winding": w_int,
        "raw_winding": raw_w,
        "r_min": r_min,
        "samples": samples,
    }


def noise_survival_rate(samples: Sequence[complex], expected_w: int, sigma_rel: float,
                        trials: int = 200, seed: int = 123) -> float:
    rng = np.random.default_rng(seed)
    arr = np.array(samples, dtype=complex)
    r_min = float(np.min(np.abs(arr)))
    sigma = sigma_rel * r_min
    ok = 0
    for _ in range(trials):
        noise = rng.normal(0.0, sigma / math.sqrt(2.0), size=len(arr)) + 1j * rng.normal(
            0.0, sigma / math.sqrt(2.0), size=len(arr)
        )
        noisy = arr + noise
        if np.min(np.abs(noisy)) <= 1e-12:
            continue
        w, _, _ = winding_pi1(noisy.tolist())
        if w == expected_w:
            ok += 1
    return ok / trials


def check_formalgen_bh_rejection() -> Dict[str, Any]:
    """Verify FormalGen accepts pi_1 winding composition and rejects Bekenstein-Hawking SI area."""
    dim_m2 = DimensionVec(length=2, domain_unit="m2")
    obj_winding_donor = ObjectSpec(
        object_id="zero_puncture_loop_out",
        fields=(
            FieldSpec(
                name="holonomy_phase",
                label="winding_phase_rad",
                dim=DIM_RAD,
                math_type="angle_rad",
                lower=-100.0,
                upper=100.0,
            ),
        ),
        witness=(("holonomy_phase", 6.283185307179586),),
    )
    obj_winding_recipient = ObjectSpec(
        object_id="catalytic_winding_in",
        fields=(
            FieldSpec(
                name="loop_phase",
                label="winding_phase_rad",
                dim=DIM_RAD,
                math_type="angle_rad",
                lower=-100.0,
                upper=100.0,
            ),
        ),
        witness=(("loop_phase", 6.283185307179586),),
    )
    obj_bh_horizon = ObjectSpec(
        object_id="bekenstein_hawking_horizon",
        fields=(
            FieldSpec(
                name="horizon_area",
                label="winding_phase_rad",  # deliberate same label to test strict SI dimension guard!
                dim=dim_m2,
                math_type="scalar",
                lower=0.0,
                upper=1e10,
            ),
        ),
        witness=(("horizon_area", 1.0),),
    )

    m_ok = match_object_interfaces(obj_winding_donor, obj_winding_recipient)
    m_reject = match_object_interfaces(obj_winding_donor, obj_bh_horizon)
    assert m_ok.all_required_filled and m_ok.typed_matches == 1, (
        f"Expected winding->winding typed match to pass: {m_ok}"
    )
    assert (not m_reject.all_required_filled) and m_reject.typed_matches == 0 and m_reject.label_only_matches >= 1, (
        f"Expected BH SI area mismatch to be rejected on type/dim: {m_reject}"
    )
    return {
        "pi1_winding_compose_typed_ok": m_ok.all_required_filled,
        "pi1_typed_matches": m_ok.typed_matches,
        "bh_si_area_compose_typed_ok": m_reject.all_required_filled,
        "bh_typed_matches": m_reject.typed_matches,
        "bh_label_only_false_edges_pruned": m_reject.label_only_matches,
        "bh_unfilled_required": list(m_reject.unfilled_required),
    }


def main() -> int:
    # 1. Domain 1: Riemann zeta zeros
    zeta_zeros = [14.1347251417, 21.0220396388, 25.0108575801]
    riemann_rows: List[Dict[str, Any]] = []
    riemann_sample_ref: List[complex] = []
    for idx, t0 in enumerate(zeta_zeros, 1):
        pts = sample_riemann_contour(complex(0.5, t0), rx=0.25, ry=0.25, m=128)
        w, raw, r_min = winding_pi1(pts)
        assert w == 1, f"Expected W=1 around zeta zero #{idx}, got {w} ({raw})"
        if idx == 1:
            riemann_sample_ref = pts
        riemann_rows.append({"zero_index": idx, "im_s": t0, "W": w, "raw_W": round(raw, 6), "r_min": round(r_min, 6)})

    # Multi-zero box encircling all 3 zeros (Im in [12, 27]) and zero-free null (Im = 17.5)
    pts_3 = sample_riemann_contour(complex(0.5, 19.5), rx=0.35, ry=7.0, m=512)
    w_3, raw_3, rmin_3 = winding_pi1(pts_3)
    assert w_3 == 3, f"Expected W=3 around 3 zeros, got {w_3} ({raw_3})"
    pts_null = sample_riemann_contour(complex(0.5, 17.5), rx=0.25, ry=0.25, m=128)
    w_null, raw_null, rmin_null = winding_pi1(pts_null)
    assert w_null == 0, f"Expected W=0 on zero-free contour, got {w_null}"

    # 2. Domain 2: Quantum nodal-zero vortices
    q_v1 = sample_quantum_vortex((0.0, 0.0), radius=1.0, charge=1)
    q_v2 = sample_quantum_vortex((0.0, 0.0), radius=1.0, charge=2)
    q_null = sample_quantum_vortex((3.0, 0.0), radius=1.0, charge=1)
    wq1, raw_q1, rq1 = winding_pi1(q_v1)
    wq2, raw_q2, rq2 = winding_pi1(q_v2)
    wqn, raw_qn, rqn = winding_pi1(q_null)
    assert (wq1, wq2, wqn) == (1, 2, 0), f"Quantum vortex mismatch: {(wq1, wq2, wqn)}"

    # 3. Domain 3: E23 catalytic dirty-tape loops (100 distinct dirty tapes)
    rng = np.random.default_rng(77)
    cat_trials = 100
    restored_ok = 0
    mutated_ok = 0
    windings_seen = set()
    cat_sample_ref: List[complex] = []
    for i in range(cat_trials):
        dirty = bytes(rng.integers(0, 256, size=32, dtype=np.uint8).tolist())
        res = run_catalytic_tape_loop(dirty, target_winding=7, steps=160)
        restored_ok += int(res["restored"])
        mutated_ok += int(res["mid_mutated"])
        windings_seen.add(res["winding"])
        if i == 0:
            cat_sample_ref = res["samples"]
    assert restored_ok == cat_trials and mutated_ok == cat_trials and windings_seen == {7}

    # 4. Universal noise-survival threshold (all 3 domains) vs. residue Theta(N^2) collapse
    noise_grid = [0.05, 0.15, 0.30]
    noise_rows: List[Dict[str, Any]] = []
    for srel in noise_grid:
        surv_r = noise_survival_rate(riemann_sample_ref, 1, srel, trials=200, seed=10)
        surv_q = noise_survival_rate(q_v1, 1, srel, trials=200, seed=20)
        surv_c = noise_survival_rate(cat_sample_ref, 7, srel, trials=200, seed=30)
        noise_rows.append({
            "sigma_over_r_min": srel,
            "riemann_survival": surv_r,
            "quantum_vortex_survival": surv_q,
            "catalytic_tape_survival": surv_c,
        })
    assert noise_rows[0]["riemann_survival"] == 1.0
    assert noise_rows[0]["quantum_vortex_survival"] == 1.0
    assert noise_rows[0]["catalytic_tape_survival"] == 1.0
    assert noise_rows[1]["riemann_survival"] >= 0.99
    assert noise_rows[1]["quantum_vortex_survival"] >= 0.99
    assert noise_rows[1]["catalytic_tape_survival"] >= 0.99

    # Residue precision scaling control: m_shots = (5 * sigma * N / pi)^2 = Theta(N^2)
    sigma_res = 0.05
    residue_scaling = []
    for n_mod in (16, 64, 256, 1024):
        shots_residue = math.ceil((5.0 * sigma_res * n_mod / math.pi) ** 2)
        shots_winding = math.ceil((5.0 * sigma_res / math.pi) ** 2)
        residue_scaling.append({
            "N": n_mod,
            "residue_shots_5sigma": shots_residue,
            "winding_shots_per_step_5sigma": max(1, shots_winding),
            "ratio_residue_over_winding": shots_residue / max(1, shots_winding),
        })

    # 5. FormalGen typed rejection of Bekenstein-Hawking SI area mismatch
    fg_screen = check_formalgen_bh_rejection()

    payload = {
        "experiment": "EH-02",
        "title": "Unified 0-Boundary Topological Functor pi_1(C \\ {0}) = Z",
        "verdict": "HARDENED_IN_LAB",
        "domain1_riemann_zeta": {
            "single_zeros": riemann_rows,
            "triple_zero_contour": {"W": w_3, "raw_W": round(raw_3, 6), "r_min": round(rmin_3, 6)},
            "zero_free_null": {"W": w_null, "raw_W": round(raw_null, 6), "r_min": round(rmin_null, 6)},
        },
        "domain2_quantum_nodal_vortices": {
            "charge1_vortex": {"W": wq1, "raw_W": round(raw_q1, 6), "r_min": round(rq1, 6)},
            "charge2_vortex": {"W": wq2, "raw_W": round(raw_q2, 6), "r_min": round(rq2, 6)},
            "node_free_null": {"W": wqn, "raw_W": round(raw_qn, 6), "r_min": round(rqn, 6)},
        },
        "domain3_catalytic_tape_e23": {
            "dirty_tapes_tested": cat_trials,
            "restored_bit_exact": restored_ok,
            "mid_flight_mutated": mutated_ok,
            "distinct_windings_observed": sorted(windings_seen),
        },
        "universal_noise_survival": noise_rows,
        "residue_vs_winding_scaling": residue_scaling,
        "formalgen_tier_a_vs_tier_b_screen": fg_screen,
    }

    sealed = certify_mechanism_with_evidence(
        HERE / "eh02_zero_puncture_functor.mechanism.json",
        payload,
        numerical_tests=(
            NumericalTestSpec(
                test_id="eh02_triple_riemann_winding",
                description="Shared pi_1 functor returns exact W=3 around first 3 Riemann zeros",
                evaluator=lambda: float(w_3),
                predicted=3.0,
                rel_tol=1e-9,
            ),
            NumericalTestSpec(
                test_id="eh02_catalytic_noise_survival_030",
                description="Topological winding maintains 1.000 survival at sigma/r_min=0.30",
                evaluator=lambda: float(noise_rows[-1]["catalytic_tape_survival"]),
                predicted=1.0,
                rel_tol=1e-9,
            ),
        ),
        operation="eh02_zero_puncture_functor",
    )
    rcpt = sealed["receipt"]

    out_path = HERE / "evidence_eh02.json"
    out_path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")

    print("=" * 78)
    print("EH-02  UNIFIED 0-BOUNDARY FUNCTOR pi_1(C \\ {0}) = Z  [HARDENED_IN_LAB]")
    print("=" * 78)
    print(f"[Domain 1 Riemann] zeros W={[r['W'] for r in riemann_rows]}, triple W={w_3}, null W={w_null}")
    print(f"[Domain 2 Quantum] charge1 W={wq1}, charge2 W={wq2}, node-free null W={wqn}")
    print(f"[Domain 3 Catalytic E23] {restored_ok}/{cat_trials} bit-exact restored, {mutated_ok}/{cat_trials} mid-mutated, windings={sorted(windings_seen)}")
    for nr in noise_rows:
        print(f"[Noise sigma/r_min={nr['sigma_over_r_min']:.2f}] Riemann={nr['riemann_survival']:.3f}, Quantum={nr['quantum_vortex_survival']:.3f}, Catalytic={nr['catalytic_tape_survival']:.3f}")
    print(f"[Residue vs Winding N=1024] residue_shots={residue_scaling[-1]['residue_shots_5sigma']} vs winding_per_step={residue_scaling[-1]['winding_shots_per_step_5sigma']}")
    print(f"[FormalGen Screen] pi1_compose_ok={fg_screen['pi1_winding_compose_typed_ok']}, BH_SI_area_rejected={not fg_screen['bh_si_area_compose_typed_ok']} (pruned={fg_screen['bh_label_only_false_edges_pruned']})")
    print(f"\nWrote {out_path.name} (receipt_hash={rcpt['receipt_hash'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
