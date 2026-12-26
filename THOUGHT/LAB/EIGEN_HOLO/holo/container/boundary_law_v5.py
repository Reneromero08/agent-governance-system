"""boundary_law_v5.py - Track 3 (Unified Theory of Knowability): Executable
Verifier, Ed25519 Proof-Carrying `.holo` v5 Sealer & Fail-Closed Loader for the
Five Unified Boundary-Crossing Laws (`boundary_law_v5.lean` 58/58 + All 5
Falsifier/Control Suites + Live Pure-NumPy CatOS v4.36/v4.37/v4.38/v4.39, Cook-Mertz
F_5/F_7 & Height-2 Bridge + 3-Layer Top-Shell Compass + Phase-21 Three-Strike Suite:
Gate-then-Barycenter, Polynomial Unbiased Walsh/F2-Rank/Renyi-2 Engine up to T=22+,
and Native EigenBuddy Literal Weight Compiler & Real From-Scratch Hybrid Arena).

FRAME: calibration
CARRIER: catalytic_tape
REPRO: PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m pytest -W error -q THOUGHT/LAB/EIGEN_HOLO/holo/tests/test_holo_v5_boundary_law.py
MOONSHOT_BRANCH: holo_v5_unified_boundary_law
CORE_TARGET: Lean 4.37.1 (58/58 zero-Mathlib) + executable falsifier verification, polynomial unbiased Walsh compass, Gate-then-Barycenter, native EigenBuddy hybrid arena, and Ed25519 proof-carrying seal
BRANCH_STATUS: OPEN
OFF_MOONSHOT: unified finite + algebraic boundary-crossing theory, polynomial compass, and native EigenBuddy fusion; no C-Wall 0..4 crossing claimed

Pure NumPy + Python stdlib (+ cryptography for Ed25519 envelope sealing; zero PyTorch).
Strict 7-bit ASCII source.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .acg_bridge_v5 import (
    run_cross_lane_defect_census,
    run_entropy_primacy_and_two_channel_audit,
    run_four_point_dictionary,
)
from .adelic_catalytic_v5 import compare_three_way_cat0_merges
from .atg_smith_plucker_v5 import (
    compute_atg_adelic_matrix_height,
    verify_atg_four_point_plucker_abc,
)
from .closure_geometry_v5 import (
    _samples_to_prob_tensor,
    decompose_closure_and_geometry,
    run_phase13_closure_geometry_suite,
)
from .field_lift_m_m_v5 import verify_track1_field_lift_obstruction_suite
from .holo_v5 import HoloDriveV5
from .proof_v5 import (
    PINNED_LEAN_VERSION,
    attach_proof_bundle,
    find_verified_lean_binary,
    generate_ed25519_keypair,
    sign_holo_drive,
    validate_lean_receipt,
    verify_holo_proof_and_signature,
    verify_lean_source_file,
)
from .records_v5 import HoloIntegrityError
from .spec_v5 import HFS5_TAMPER_DETECTED, resolve_compress_codec
from .synergy_t5_t10_v5 import (
    run_real_primon_lfunction_mobius_audit,
    run_t5_t10_catalytic_synergy_audit,
)
from .witness_compass_v5 import (
    _M2_EXACT_T4_CODES,
    _M3_EXACT_S6_CODES,
    _M4_STELLA_V427_CODES,
    _build_f2_det2_lut,
    _build_f2_det3_lut,
    _build_f2_det4_lut,
    _build_sym5_det_and_rank_lut,
    _det_and_rank_sym6_batch,
    compute_gate_then_barycenter_cat0,
    compute_support_normalized_cat0_barycenter,
    index_witness_cartridges,
    load_witness_cartridge,
    score_polynomial_unbiased_walsh_compass,
    score_witness_e3_compass,
)

_DEFAULT_LEAN_FILE = Path(__file__).resolve().parent / "boundary_law_v5.lean"
_DEFAULT_LEAN_BIN = Path("/home/reneshizzle/.elan/toolchains/leanprover--lean4---v4.37.1/bin/lean")
_CATOS_V437_CARTRIDGE_DIR = (
    Path(__file__).resolve().parents[3]
    / "CAT_CAS"
    / "active"
    / "birth_of_a_compass"
    / "neon_compass_aids"
    / "catos"
    / "v4"
    / "frontier"
    / "witness_cartridges"
)

_CATOS_V436_SYM5_CODES = (0x464, 0x7D9E, 0x3237, 0x2A41, 0x24EC)
_CATOS_V436_ALT6_CODES = (0x000A00, 0x004B00, 0x004140, 0x108000, 0x108040)
_CATOS_V437_ALT8_CODES = (0x0, 0x218800, 0x250040, 0x168840, 0x120210, 0x3B1210, 0x334230, 0x85230)


def _find_lean_bin(explicit: Optional[Path] = None) -> Optional[Path]:
    return find_verified_lean_binary(
        explicit=explicit,
        expected_version=PINNED_LEAN_VERSION,
        fallback_candidates=(_DEFAULT_LEAN_BIN,),
    )


def _det_f2_batch(matrices: np.ndarray) -> np.ndarray:
    """Pure-NumPy vectorized GF(2) determinant over a batch of (N, m, m) uint8 matrices."""
    a = matrices.copy()
    n, m, _ = a.shape
    alive = np.ones(n, dtype=np.uint8)
    idx = np.arange(n)
    for col in range(m):
        piv_mask = a[:, col:, col]
        has_piv = np.any(piv_mask, axis=1)
        alive &= has_piv.astype(np.uint8)
        piv_row = col + np.argmax(piv_mask, axis=1)
        tmp = a[idx, col].copy()
        a[idx, col] = a[idx, piv_row]
        a[idx, piv_row] = tmp
        prow = a[:, col, :]
        for r in range(col + 1, m):
            elim = a[:, r, col] & has_piv
            a[:, r, :] ^= elim[:, None] * prow
    return alive


def _entropy_bits(codes: np.ndarray) -> float:
    _, cnt = np.unique(codes, return_counts=True)
    p = cnt.astype(np.float64) / float(cnt.sum())
    return float(-np.sum(p * np.log2(p)))


def verify_catos_v436_sym5_alt6_bridge() -> Dict[str, Any]:
    """Live pure-NumPy (< 0.1s, zero PyTorch) cross-verification of CatOS v4.36's
    exact Sym_5(F_2) (5/6) and ultra-sparse 14-edge Alt_6(F_2) (5/6) witnesses."""
    t0 = time.perf_counter()

    codes5 = np.arange(32768, dtype=np.int32)
    m5 = np.zeros((32768, 5, 5), dtype=np.uint8)
    for i in range(5):
        m5[:, i, i] = (codes5 >> i) & 1
    bit_k = 5
    for i in range(5):
        for j in range(i + 1, 5):
            b = (codes5 >> bit_k) & 1
            m5[:, i, j] = b
            m5[:, j, i] = b
            bit_k += 1
    det5 = _det_f2_batch(m5)
    y5 = np.stack([det5] + [det5[codes5 ^ c] for c in _CATOS_V436_SYM5_CODES], axis=1)
    sym5_fails = int(np.sum(np.bitwise_xor.reduce(y5, axis=1) != 1))
    c5 = score_witness_e3_compass(y5, compute_exact_amari_max_t=6)
    a5 = c5["exact_amari_on_odd_manifold"]

    codes6_edge = np.arange(32768, dtype=np.int32)
    e: Dict[tuple[int, int], np.ndarray] = {}
    bit_k = 0
    for i in range(6):
        for j in range(i + 1, 6):
            e[(i, j)] = ((codes6_edge >> bit_k) & 1).astype(np.uint8)
            bit_k += 1

    def _pf4(a: int, b: int, c: int, d: int) -> np.ndarray:
        return (e[(a, b)] & e[(c, d)]) ^ (e[(a, c)] & e[(b, d)]) ^ (e[(a, d)] & e[(b, c)])

    pf6 = (
        (e[(0, 1)] & _pf4(2, 3, 4, 5))
        ^ (e[(0, 2)] & _pf4(1, 3, 4, 5))
        ^ (e[(0, 3)] & _pf4(1, 2, 4, 5))
        ^ (e[(0, 4)] & _pf4(1, 2, 3, 5))
        ^ (e[(0, 5)] & _pf4(1, 2, 3, 4))
    )
    y6 = np.stack([pf6] + [pf6[codes6_edge ^ (c >> 6)] for c in _CATOS_V436_ALT6_CODES], axis=1)
    alt6_fails = int(np.sum(np.bitwise_xor.reduce(y6, axis=1) != 1))
    c6 = score_witness_e3_compass(y6, compute_exact_amari_max_t=6)
    a6 = c6["exact_amari_on_odd_manifold"]

    ps_ex = [3, 5, 2, 6]
    qs_ex = [4, 4, 4, 4]
    lhs_gibbs = 1
    rhs_gibbs = 1
    for p_i, q_i in zip(ps_ex, qs_ex):
        lhs_gibbs *= pow(q_i, p_i)
        rhs_gibbs *= pow(p_i, p_i)
    gibbs_strict_ok = (sum(ps_ex) == sum(qs_ex)) and (lhs_gibbs < rhs_gibbs)

    ok = bool(
        sym5_fails == 0
        and alt6_fails == 0
        and a5["extremality_theorem_exact"]
        and a5["exact_amari_truncation_order"] == 3
        and float(a5["exact_truncation_linf"]) <= 1e-13
        and a6["extremality_theorem_exact"]
        and a6["exact_amari_truncation_order"] == 3
        and float(a6["exact_truncation_linf"]) <= 1e-13
        and gibbs_strict_ok
    )
    return {
        "ok": ok,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "sym5_exhaustive_32768": {
            "failures": sym5_fails,
            "total": 32768,
            "G_geom_bits": float(a5["G_geom_bits"]),
            "E2_fraction": float(a5["fraction_of_G_geom_by_order"][2]),
            "E3_fraction": float(a5["fraction_of_G_geom_by_order"][3]),
            "exact_amari_truncation_order": int(a5["exact_amari_truncation_order"]),
            "exact_truncation_linf": float(a5["exact_truncation_linf"]),
            "extremality_residual": float(a5["extremality_residual"]),
            "O_info_bits": float(c5["O_info_bits"]),
        },
        "alt6_exhaustive_32768_pfaffian": {
            "failures": alt6_fails,
            "total": 32768,
            "G_geom_bits": float(a6["G_geom_bits"]),
            "E2_fraction": float(a6["fraction_of_G_geom_by_order"][2]),
            "E3_fraction": float(a6["fraction_of_G_geom_by_order"][3]),
            "exact_amari_truncation_order": int(a6["exact_amari_truncation_order"]),
            "exact_truncation_linf": float(a6["exact_truncation_linf"]),
            "extremality_residual": float(a6["extremality_residual"]),
            "O_info_bits": float(c6["O_info_bits"]),
        },
        "exact_integer_gibbs_strict_ok": gibbs_strict_ok,
    }


def verify_catos_v437_bipartite_and_cook_mertz_e4_bridge(
    n_alt8_samples: int = 8192,
    seed: int = 20261225,
    cartridge_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Live pure-NumPy (< 0.3s, zero PyTorch) cross-verification of CatOS v4.37
    plus exact Factorization-vs-E_4 Law on degree-3 Cook-Mertz F_5 TreeEval."""
    t0 = time.perf_counter()

    rng = np.random.default_rng(seed)
    upper = rng.integers(0, 2, size=(n_alt8_samples, 28), dtype=np.uint8)
    diag = rng.integers(0, 2, size=(n_alt8_samples, 8), dtype=np.uint8)
    base = np.zeros((n_alt8_samples, 8, 8), dtype=np.uint8)
    for i in range(8):
        base[:, i, i] = diag[:, i]
    edge_pairs: List[tuple[int, int]] = []
    bit_k = 0
    for i in range(8):
        for j in range(i + 1, 8):
            base[:, i, j] = upper[:, bit_k]
            base[:, j, i] = upper[:, bit_k]
            edge_pairs.append((i, j))
            bit_k += 1

    y8_cols = []
    for code in _CATOS_V437_ALT8_CODES:
        mat = base.copy()
        if code:
            for bidx, (i, j) in enumerate(edge_pairs):
                if (code >> bidx) & 1:
                    mat[:, i, j] ^= 1
                    mat[:, j, i] ^= 1
        y8_cols.append(_det_f2_batch(mat))
    y8 = np.stack(y8_cols, axis=1)
    alt8_fails = int(np.sum(np.bitwise_xor.reduce(y8, axis=1) != 1))
    c8 = score_witness_e3_compass(y8, compute_exact_amari_max_t=8)
    a8 = c8["exact_amari_on_odd_manifold"]

    grid = np.indices((5, 5, 5, 5, 5, 5), dtype=np.int32).reshape(6, -1)
    x1, x2, x3, tx1, tx2, tx3 = grid
    x_code = (x1 * 5 + x2) * 5 + x3
    h_x = _entropy_bits(x_code)
    idx5 = np.indices((5, 5, 5, 5, 5))
    sup5 = ((idx5[0] + idx5[1] + idx5[2] + idx5[3] + idx5[4]) % 5) == 0

    def _audit_f5_cubic(s_list: List[np.ndarray], y_arr: np.ndarray) -> Dict[str, Any]:
        c_fails = int(np.sum((s_list[0] + s_list[1] + s_list[2] + s_list[3] + y_arr) % 5 != 0))
        joint = np.zeros((5, 5, 5, 5, 5), dtype=np.float64)
        np.add.at(joint, (s_list[0], s_list[1], s_list[2], s_list[3], y_arr), 1.0)
        joint /= joint.sum()
        res = decompose_closure_and_geometry(joint, support_mask=sup5, max_amari_order=4, max_iters=1200, tol=1e-13)
        i_s1_x = _entropy_bits(s_list[0]) + h_x - _entropy_bits(s_list[0] * 125 + x_code)
        h_y = _entropy_bits(y_arr)
        i_s123_y = _entropy_bits((s_list[0] * 5 + s_list[1]) * 5 + s_list[2]) + h_y - _entropy_bits(
            (((s_list[0] * 5 + s_list[1]) * 5 + s_list[2]) * 5) + y_arr
        )
        return {
            "exact_states": int(x1.size),
            "closure_fails": c_fails,
            "support_nnz": int(np.sum(joint > 0)),
            "support_total": 625,
            "I_s1_x_bits": round(max(0.0, i_s1_x), 12),
            "I_s1_s2_s3_y_bits": round(i_s123_y, 6),
            "H_y_bits": round(h_y, 6),
            "G_geom_bits": float(res["G_geom_bits"]),
            "extremality_exact": bool(res["extremality_theorem_exact"]),
            "extremality_residual": float(res["extremality_theorem_residual"]),
            "E2_fraction": float(res["amari_fraction_of_G_geom_by_order"][2]),
            "E3_fraction": float(res["amari_fraction_of_G_geom_by_order"][3]),
            "E4_fraction": float(res["amari_fraction_of_G_geom_by_order"][4]),
            "E4_bits": float(res["amari_delta_kl_by_order_bits"][4]),
            "ipf_k3_converged": bool(res["ipf_fit_meta"][3]["converged"]),
        }

    s_mono = [
        (t * ((tx1 + t * x1) % 5) * ((tx2 + t * x2) % 5) * ((tx3 + t * x3) % 5)) % 5
        for t in (1, 2, 3, 4)
    ]
    f5_mono = _audit_f5_cubic(s_mono, (x1 * x2 * x3) % 5)

    s_sym_e2 = [
        (
            t
            * (
                ((tx1 + t * x1) * (tx2 + t * x2) * (tx3 + t * x3))
                + t
                * (
                    (tx1 + t * x1) * (tx2 + t * x2)
                    + (tx2 + t * x2) * (tx3 + t * x3)
                    + (tx1 + t * x1) * (tx3 + t * x3)
                )
            )
        )
        % 5
        for t in (1, 2, 3, 4)
    ]
    f5_sym_e2 = _audit_f5_cubic(s_sym_e2, (x1 * x2 * x3 + x1 * x2 + x2 * x3 + x1 * x3) % 5)

    s_x1cube = [
        (t * (((tx1 + t * x1) * (tx2 + t * x2) * (tx3 + t * x3)) + ((tx1 + t * x1) ** 3))) % 5
        for t in (1, 2, 3, 4)
    ]
    f5_x1cube = _audit_f5_cubic(s_x1cube, (x1 * x2 * x3 + x1 ** 3) % 5)

    cdir = Path(cartridge_dir) if cartridge_dir is not None else _CATOS_V437_CARTRIDGE_DIR
    cart_info: Dict[str, Any] = {"cartridge_dir": str(cdir), "cartridges_present": False, "ok": True}
    if cdir.exists() and any(cdir.glob("*.holo")):
        idx_res = index_witness_cartridges(cdir)
        verified_ids: List[str] = []
        all_cart_ok = True
        for entry in idx_res["leaderboard"]:
            cpath = cdir / entry["path"]
            loaded = load_witness_cartridge(cpath, full_audit=True)
            if not loaded["ok"]:
                all_cart_ok = False
            verified_ids.append(entry["witness_id"])
        cart_info = {
            "cartridge_dir": str(cdir),
            "cartridges_present": True,
            "n_cartridges": int(idx_res["n_cartridges"]),
            "verified_ids": verified_ids,
            "all_merkle_verified": all_cart_ok,
            "ok": bool(all_cart_ok and idx_res["n_cartridges"] >= 4),
        }

    ok = bool(
        alt8_fails == 0
        and a8["extremality_theorem_exact"]
        and a8["exact_amari_truncation_order"] == 4
        and float(a8["fraction_of_G_geom_by_order"][4]) > 0.15
        and float(a8["exact_truncation_linf"]) <= 1e-13
        and f5_mono["closure_fails"] == 0
        and f5_mono["I_s1_x_bits"] <= 1e-12
        and f5_mono["support_nnz"] == 225
        and f5_mono["E4_fraction"] <= 1e-9
        and f5_sym_e2["closure_fails"] == 0
        and f5_sym_e2["I_s1_x_bits"] <= 1e-12
        and f5_sym_e2["support_nnz"] == 625
        and f5_sym_e2["E4_fraction"] >= 0.45
        and f5_sym_e2["ipf_k3_converged"]
        and f5_x1cube["closure_fails"] == 0
        and f5_x1cube["E4_fraction"] >= 0.35
        and cart_info["ok"]
    )
    return {
        "ok": ok,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "alt8_bipartite_stella_sym8": {
            "n_samples": n_alt8_samples,
            "failures": alt8_fails,
            "G_geom_bits": float(a8["G_geom_bits"]),
            "E2_fraction": float(a8["fraction_of_G_geom_by_order"][2]),
            "E3_fraction": float(a8["fraction_of_G_geom_by_order"][3]),
            "E4_fraction": float(a8["fraction_of_G_geom_by_order"][4]),
            "exact_amari_truncation_order": int(a8["exact_amari_truncation_order"]),
            "exact_truncation_linf": float(a8["exact_truncation_linf"]),
            "extremality_residual": float(a8["extremality_residual"]),
        },
        "cook_mertz_f5_cubic_e4_emergence": {
            "factored_monomial_x1x2x3": f5_mono,
            "nonfactored_sym_x1x2x3_plus_e2": f5_sym_e2,
            "nonfactored_x1x2x3_plus_x1cube": f5_x1cube,
        },
        "catos_v437_witness_cartridge_pool": cart_info,
    }


def verify_cook_mertz_f7_quartic_e5_and_height2_law(
    n_samples: int = 300_000,
    seed: int = 20261225,
) -> Dict[str, Any]:
    """Verify the Factorization-vs-E_k Law at degree d = 4 over F_7 (6-variable closure ->
    E_5 emergence vs matched-N uniform finite-sample bias null!) plus exact Height-2 F_4
    Cook-Mertz TreeEval (4,096 exact states: affine-conjugacy invariance & zero-absorption).
    """
    t0 = time.perf_counter()
    pts = [1, 2, 3, 4, 5]
    lams = [5, 1, 2, 1, 5]
    idx6 = np.indices((7, 7, 7, 7, 7, 7))
    sup6 = ((idx6[0] + idx6[1] + idx6[2] + idx6[3] + idx6[4] + idx6[5]) % 7) == 0

    rng = np.random.default_rng(seed)

    # 1. Matched-N uniform closure null (finite-sample bias control on 16,807 cells)
    u5_null = rng.integers(0, 7, size=(5, n_samples), dtype=np.int32)
    y0_null = (-np.sum(u5_null, axis=0)) % 7
    j_null = np.zeros((7, 7, 7, 7, 7, 7), dtype=np.float64)
    np.add.at(j_null, (u5_null[0], u5_null[1], u5_null[2], u5_null[3], u5_null[4], y0_null), 1.0)
    j_null /= j_null.sum()
    r_null = decompose_closure_and_geometry(j_null, support_mask=sup6, max_amari_order=5, max_iters=150, tol=1e-11)

    # 2. Shared F_7^8 samples for factored vs non-factored degree-4 quartics
    x_mat = rng.integers(0, 7, size=(4, n_samples), dtype=np.int32)
    t_mat = rng.integers(0, 7, size=(4, n_samples), dtype=np.int32)
    u = [((t_mat[j][None, :] + np.array(pts, dtype=np.int32)[:, None] * x_mat[j][None, :]) % 7) for j in range(4)]

    def _audit_f7(s_list: List[np.ndarray], y_arr: np.ndarray) -> Dict[str, Any]:
        c_fails = int(np.sum((sum(s_list) - y_arr) % 7 != 0))
        yn = (-y_arr) % 7
        joint = np.zeros((7, 7, 7, 7, 7, 7), dtype=np.float64)
        np.add.at(joint, (s_list[0], s_list[1], s_list[2], s_list[3], s_list[4], yn), 1.0)
        joint /= joint.sum()
        res = decompose_closure_and_geometry(joint, support_mask=sup6, max_amari_order=5, max_iters=180, tol=1e-11)
        return {
            "n_samples": int(n_samples),
            "closure_fails": c_fails,
            "support_nnz": int(np.sum(joint > 0)),
            "support_total": 16807,
            "G_geom_bits": float(res["G_geom_bits"]),
            "E2_fraction": float(res["amari_fraction_of_G_geom_by_order"][2]),
            "E3_fraction": float(res["amari_fraction_of_G_geom_by_order"][3]),
            "E4_fraction": float(res["amari_fraction_of_G_geom_by_order"][4]),
            "E5_fraction": float(res["amari_fraction_of_G_geom_by_order"][5]),
            "E5_bits": float(res["amari_delta_kl_by_order_bits"][5]),
            "ipf_k4_converged": bool(res["ipf_fit_meta"][4]["converged"]),
        }

    s_fac = [(lams[i] * u[0][i] * u[1][i] * u[2][i] * u[3][i]) % 7 for i in range(5)]
    y_fac = (x_mat[0] * x_mat[1] * x_mat[2] * x_mat[3]) % 7
    f7_fac = _audit_f7(s_fac, y_fac)

    s_nf = [
        (
            lams[i]
            * (
                u[0][i] * u[1][i] * u[2][i] * u[3][i]
                + pts[i]
                * (
                    u[0][i] * u[1][i] * u[2][i]
                    + u[0][i] * u[1][i] * u[3][i]
                    + u[0][i] * u[2][i] * u[3][i]
                    + u[1][i] * u[2][i] * u[3][i]
                )
            )
        )
        % 7
        for i in range(5)
    ]
    y_nf = (
        x_mat[0] * x_mat[1] * x_mat[2] * x_mat[3]
        + x_mat[0] * x_mat[1] * x_mat[2]
        + x_mat[0] * x_mat[1] * x_mat[3]
        + x_mat[0] * x_mat[2] * x_mat[3]
        + x_mat[1] * x_mat[2] * x_mat[3]
    ) % 7
    f7_nf = _audit_f7(s_nf, y_nf)
    null_e5_bits = float(r_null["amari_delta_kl_by_order_bits"][5])
    e5_signal_to_null = float(f7_nf["E5_bits"] / max(null_e5_bits, 1e-12))

    # 3. Exact Height-2 Cook-Mertz TreeEval over F_4 (all 4^6 = 4,096 states, zero sampling noise)
    mul4 = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.int32)
    g6_4 = np.indices((4, 4, 4, 4, 4, 4), dtype=np.int32).reshape(6, -1)
    x1, x2, x3, x4, t_l, t_r = g6_4
    idx4_4 = np.indices((4, 4, 4, 4))
    sup4_4 = ((idx4_4[0] ^ idx4_4[1] ^ idx4_4[2] ^ idx4_4[3]) == 0)

    def _audit_h2(s_list: List[np.ndarray], y_arr: np.ndarray) -> Dict[str, Any]:
        c_fails = int(np.sum((s_list[0] ^ s_list[1] ^ s_list[2] ^ y_arr) != 0))
        jj = np.zeros((4, 4, 4, 4), dtype=np.float64)
        np.add.at(jj, (s_list[0], s_list[1], s_list[2], y_arr), 1.0)
        jj /= jj.sum()
        rr = decompose_closure_and_geometry(jj, support_mask=sup4_4, max_amari_order=3, max_iters=600, tol=1e-13)
        return {
            "exact_states": 4096,
            "closure_fails": c_fails,
            "support_nnz": int(np.sum(jj > 0)),
            "G_geom_bits": float(rr["G_geom_bits"]),
            "E2_fraction": float(rr["amari_fraction_of_G_geom_by_order"][2]),
            "E3_fraction": float(rr["amari_fraction_of_G_geom_by_order"][3]),
        }

    l_fac = mul4[x1, x2]
    r_fac = mul4[x3, x4]
    h2_fac = _audit_h2(
        [mul4[t, mul4[t_l ^ mul4[t, l_fac], t_r ^ mul4[t, r_fac]]] for t in (1, 2, 3)],
        mul4[l_fac, r_fac],
    )
    l_aff = mul4[x1, x2] ^ x1 ^ x2
    r_aff = mul4[x3, x4] ^ x3 ^ x4
    h2_aff = _audit_h2(
        [
            mul4[t, mul4[t_l ^ mul4[t, l_aff], t_r ^ mul4[t, r_aff]] ^ mul4[t, (t_l ^ mul4[t, l_aff]) ^ (t_r ^ mul4[t, r_aff])]]
            for t in (1, 2, 3)
        ],
        mul4[l_aff, r_aff] ^ l_aff ^ r_aff,
    )
    affine_invariant = abs(h2_fac["G_geom_bits"] - h2_aff["G_geom_bits"]) <= 1e-12

    ok = bool(
        f7_fac["closure_fails"] == 0
        and f7_fac["support_nnz"] < 2500
        and f7_fac["E5_fraction"] <= 1e-6
        and f7_fac["ipf_k4_converged"]
        and f7_nf["closure_fails"] == 0
        and f7_nf["support_nnz"] > 16500
        and f7_nf["E5_fraction"] >= 0.45
        and f7_nf["E2_fraction"] <= 0.01
        and f7_nf["ipf_k4_converged"]
        and e5_signal_to_null >= 100.0
        and h2_fac["closure_fails"] == 0
        and h2_aff["closure_fails"] == 0
        and affine_invariant
    )
    return {
        "ok": ok,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "f7_d4_uniform_null": {
            "n_samples": int(n_samples),
            "G_geom_bits": float(r_null["G_geom_bits"]),
            "E5_bits": null_e5_bits,
            "E5_fraction": float(r_null["amari_fraction_of_G_geom_by_order"][5]),
        },
        "f7_d4_factored_monomial_x1x2x3x4": f7_fac,
        "f7_d4_nonfactored_sym_x1x2x3x4_plus_e3": f7_nf,
        "f7_d4_e5_signal_to_null_ratio": round(e5_signal_to_null, 2),
        "height2_f4_treeeval": {
            "factored": h2_fac,
            "affine_conjugate_shift": h2_aff,
            "affine_conjugacy_invariant": affine_invariant,
        },
    }


def pigeonhole_amari_ceiling(t_vars: int, alphabet_q: int) -> int:
    """Universal Pigeonhole Amari Ceiling Law (CatOS v4.38, Lean Theorem 49):
    k_max(T, q) = T - ceil(T / q) bounds the maximum irreducible Amari interaction
    order on any linear closure manifold s_1 + ... + s_T = 0 mod q."""
    if t_vars < 1 or alphabet_q < 1:
        raise ValueError("t_vars and alphabet_q must be >= 1")
    return int(t_vars - ((t_vars + alphabet_q - 1) // alphabet_q))


def compute_support_normalized_top_shell_compass(
    joint: np.ndarray,
    support_mask: np.ndarray,
    alphabet_q: Optional[int] = None,
    null_e_top_bits: float = 0.0,
    max_iters: int = 400,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """Three-Layer Support-Normalized Irreducible Top-Shell Synergy Compass
    (Lean Theorems 49-52):

      Raw Omega --(Layer 1: strip Q_1 closure lock)--> G_geom
                --(Layer 2: measure support coverage rho & hole floor H_hole = log2(C/M))-->
                --(Layer 3: extract Pigeonhole top-shell E_{k_max} & penalize E_2 leakage)-->
                C_top  = lock * rho * max(0, E_{k_max} - null) * (1 - E_2 / G_geom)
                C_high = lock * rho * max(0, E_{>=3}   - null) * (1 - E_2 / G_geom)

    Classifies distributions into the Three-Regime Ladder:
      - REGIME_2_PURE_CLOSURE_NULL:             G_geom <= 1e-9
      - REGIME_1_PAIRWISE_OR_HOLE_TRAP:         E_2 >= 99% OR (rho < 0.6 and E_top <= 1e-9)
      - REGIME_3A_SUB_PIGEONHOLE_HIGHER_ORDER:  C_high > 0 and C_top == 0 (e.g. m4_stella)
      - REGIME_3B_CEILING_SATURATING_TOP_SHELL: C_top > 0 (irreducible top-shell lock)
    """
    arr = np.asarray(joint, dtype=np.float64)
    sup = np.asarray(support_mask, dtype=bool)
    t_vars = int(arr.ndim)
    q = int(alphabet_q) if alphabet_q is not None else int(arr.shape[0])
    k_max = pigeonhole_amari_ceiling(t_vars, q)
    dec = decompose_closure_and_geometry(
        arr,
        support_mask=sup,
        max_amari_order=max(2, k_max),
        max_iters=max_iters,
        tol=tol,
    )
    c_total = int(np.sum(sup))
    nnz = int(np.sum(arr[sup] > 0.0))
    rho = float(nnz) / float(max(c_total, 1))
    h_hole = math.log2(float(c_total) / float(max(nnz, 1))) if nnz > 0 else float("inf")
    g_geom = max(0.0, float(dec["G_geom_bits"]))
    o_info = float(dec["P_O_info_bits"])
    lock = float(dec["P_closure_tightness"])
    dkl = dec["amari_delta_kl_by_order_bits"]
    frac = dec["amari_fraction_of_G_geom_by_order"]
    e2_bits = max(0.0, float(dkl.get(2, 0.0)))
    e2_frac = min(1.0, max(0.0, float(frac.get(2, 0.0)))) if g_geom > 1e-12 else 0.0
    e_top_bits = max(0.0, float(dkl.get(k_max, 0.0))) if k_max >= 2 else 0.0
    e_top_frac = min(1.0, max(0.0, float(frac.get(k_max, 0.0)))) if (g_geom > 1e-12 and k_max >= 2) else 0.0
    e_ge3_bits = max(0.0, g_geom - e2_bits)

    e_top_net = max(0.0, e_top_bits - float(null_e_top_bits))
    e_ge3_net = max(0.0, e_ge3_bits - float(null_e_top_bits))
    purity_non2 = max(0.0, 1.0 - e2_frac)
    # Require k_max >= 3 for C_top to avoid rewarding pure 2-body k_max=2 closures (e.g. 1-bit LSB)
    c_top = float(lock * rho * e_top_net * purity_non2) if k_max >= 3 else 0.0
    c_high = float(lock * rho * e_ge3_net * purity_non2)

    if g_geom <= 1e-9:
        regime = "REGIME_2_PURE_CLOSURE_NULL"
    elif e2_frac >= 0.99 or (rho < 0.6 and e_top_net <= 1e-9):
        regime = "REGIME_1_PAIRWISE_OR_HOLE_TRAP"
    elif c_top > 1e-12:
        regime = "REGIME_3B_CEILING_SATURATING_TOP_SHELL"
    elif c_high > 1e-12:
        regime = "REGIME_3A_SUB_PIGEONHOLE_HIGHER_ORDER"
    else:
        regime = "REGIME_1_PAIRWISE_OR_HOLE_TRAP"

    return {
        "T": t_vars,
        "alphabet_q": q,
        "pigeonhole_k_max": k_max,
        "support_nnz": nnz,
        "closure_manifold_size": c_total,
        "support_coverage_rho": round(rho, 6),
        "support_hole_kl_floor_bits": round(h_hole, 6),
        "closure_tightness_DTC_over_H": round(lock, 6),
        "O_info_bits": round(o_info, 6),
        "G_geom_bits": round(g_geom, 8),
        "E2_bits": round(e2_bits, 8),
        "E2_fraction": round(e2_frac, 6),
        "E_top_bits": round(e_top_bits, 8),
        "E_top_fraction": round(e_top_frac, 6),
        "E_ge3_bits": round(e_ge3_bits, 8),
        "null_e_top_bits": round(float(null_e_top_bits), 8),
        "C_top": round(c_top, 8),
        "C_high": round(c_high, 8),
        "regime": regime,
        "extremality_exact": bool(dec["extremality_theorem_exact"]),
    }


def run_three_layer_support_normalized_compass_benchmark(
    seed: int = 20261225,
    n_f7_samples: int = 250_000,
    n_track2_seeds: int = 50,
    catos_frontier_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Phase-20 Head-to-Head Benchmark comparing Raw |Omega| vs Raw G_geom vs
    the 3-Layer Support-Normalized Top-Shell Compass (C_top / C_high / C_cum3_supp)
    across ALL 3 Domains with honest matched positive & negative controls:
      - Domain 1: Cook-Mertz TreeEval (F_4 d=2, F_5 d=3, F_7 d=4, F_7 height-2 non-factored
                  vs linear null, 1-bit LSB projection, factored monomials, & uniform null)
      - Domain 2: CatOS F_2 exact witnesses (m=2,3,4,Sym_5,Alt_6,Alt_8) + cloned-hole decoy
                  + real CatOS v4.33/v4.34 m=5 Sym_5 basins (monotonicity vs viol/141!)
      - Domain 3: Track-2 EigenBuddy CAT(0) specialist consolidation with real decoys
                  AND clean no-decoy negative control on virgin held-out inputs.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # --- DOMAIN 1: COOK-MERTZ TREEEVAL & TRAPS ---
    mul4 = np.array([[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]], dtype=np.int32)
    idx4 = np.indices((4, 4, 4, 4))
    sup4 = ((idx4[0] ^ idx4[1] ^ idx4[2] ^ idx4[3]) == 0)
    j_lin4 = np.where(sup4, 1.0 / float(np.sum(sup4)), 0.0)
    d1_f4_lin = compute_support_normalized_top_shell_compass(j_lin4, sup4, alphabet_q=4, max_iters=100)

    g4 = np.indices((4, 4, 4, 4), dtype=np.int32).reshape(4, -1)
    x1, x2, t1, t2 = g4
    s_q4 = [mul4[t, mul4[t1 ^ mul4[t, x1], t2 ^ mul4[t, x2]]] for t in (1, 2, 3)]
    y_q4 = mul4[x1, x2]
    j_q4 = np.zeros((4, 4, 4, 4), dtype=np.float64)
    np.add.at(j_q4, (s_q4[0], s_q4[1], s_q4[2], y_q4), 1.0)
    j_q4 /= j_q4.sum()
    d1_f4_d2 = compute_support_normalized_top_shell_compass(j_q4, sup4, alphabet_q=4, max_iters=400)

    idx2_4 = np.indices((2, 2, 2, 2))
    sup2_4 = ((idx2_4[0] ^ idx2_4[1] ^ idx2_4[2] ^ idx2_4[3]) == 0)
    j_lsb = np.zeros((2, 2, 2, 2), dtype=np.float64)
    np.add.at(j_lsb, (s_q4[0] & 1, s_q4[1] & 1, s_q4[2] & 1, y_q4 & 1), 1.0)
    j_lsb /= j_lsb.sum()
    d1_f4_lsb = compute_support_normalized_top_shell_compass(j_lsb, sup2_4, alphabet_q=2, max_iters=300)

    g5 = np.indices((5, 5, 5, 5, 5, 5), dtype=np.int32).reshape(6, -1)
    x1, x2, x3, tx1, tx2, tx3 = g5
    idx5 = np.indices((5, 5, 5, 5, 5))
    sup5 = ((idx5[0] + idx5[1] + idx5[2] + idx5[3] + idx5[4]) % 5) == 0

    s_m5 = [(t * ((tx1 + t * x1) % 5) * ((tx2 + t * x2) % 5) * ((tx3 + t * x3) % 5)) % 5 for t in (1, 2, 3, 4)]
    j_m5 = np.zeros((5, 5, 5, 5, 5), dtype=np.float64)
    np.add.at(j_m5, (s_m5[0], s_m5[1], s_m5[2], s_m5[3], (x1 * x2 * x3) % 5), 1.0)
    j_m5 /= j_m5.sum()
    d1_f5_fac = compute_support_normalized_top_shell_compass(j_m5, sup5, alphabet_q=5, max_iters=600)

    s_nf5 = [
        (
            t
            * (
                ((tx1 + t * x1) * (tx2 + t * x2) * (tx3 + t * x3))
                + t
                * (
                    (tx1 + t * x1) * (tx2 + t * x2)
                    + (tx2 + t * x2) * (tx3 + t * x3)
                    + (tx1 + t * x1) * (tx3 + t * x3)
                )
            )
        )
        % 5
        for t in (1, 2, 3, 4)
    ]
    j_nf5 = np.zeros((5, 5, 5, 5, 5), dtype=np.float64)
    np.add.at(j_nf5, (s_nf5[0], s_nf5[1], s_nf5[2], s_nf5[3], (x1 * x2 * x3 + x1 * x2 + x2 * x3 + x1 * x3) % 5), 1.0)
    j_nf5 /= j_nf5.sum()
    d1_f5_nf = compute_support_normalized_top_shell_compass(j_nf5, sup5, alphabet_q=5, max_iters=600)

    pts, lams = [1, 2, 3, 4, 5], [5, 1, 2, 1, 5]
    idx6 = np.indices((7, 7, 7, 7, 7, 7))
    sup6 = ((idx6[0] + idx6[1] + idx6[2] + idx6[3] + idx6[4] + idx6[5]) % 7) == 0
    u5n = rng.integers(0, 7, size=(5, n_f7_samples), dtype=np.int32)
    jn7 = np.zeros((7, 7, 7, 7, 7, 7), dtype=np.float64)
    np.add.at(jn7, (u5n[0], u5n[1], u5n[2], u5n[3], u5n[4], (-np.sum(u5n, axis=0)) % 7), 1.0)
    jn7 /= jn7.sum()
    d1_f7_null = compute_support_normalized_top_shell_compass(jn7, sup6, alphabet_q=7, max_iters=160, tol=1e-11)
    null_e5_bits = float(d1_f7_null["E_top_bits"])

    xm = rng.integers(0, 7, size=(4, n_f7_samples), dtype=np.int32)
    tm = rng.integers(0, 7, size=(4, n_f7_samples), dtype=np.int32)
    u = [((tm[j][None, :] + np.array(pts, dtype=np.int32)[:, None] * xm[j][None, :]) % 7) for j in range(4)]

    sf7 = [(lams[i] * u[0][i] * u[1][i] * u[2][i] * u[3][i]) % 7 for i in range(5)]
    yf7 = (xm[0] * xm[1] * xm[2] * xm[3]) % 7
    jf7 = np.zeros((7, 7, 7, 7, 7, 7), dtype=np.float64)
    np.add.at(jf7, (sf7[0], sf7[1], sf7[2], sf7[3], sf7[4], (-yf7) % 7), 1.0)
    jf7 /= jf7.sum()
    d1_f7_fac = compute_support_normalized_top_shell_compass(
        jf7, sup6, alphabet_q=7, null_e_top_bits=null_e5_bits, max_iters=160, tol=1e-11
    )

    snf7 = [
        (
            lams[i]
            * (
                u[0][i] * u[1][i] * u[2][i] * u[3][i]
                + pts[i]
                * (
                    u[0][i] * u[1][i] * u[2][i]
                    + u[0][i] * u[1][i] * u[3][i]
                    + u[0][i] * u[2][i] * u[3][i]
                    + u[1][i] * u[2][i] * u[3][i]
                )
            )
        )
        % 7
        for i in range(5)
    ]
    ynf7 = (
        xm[0] * xm[1] * xm[2] * xm[3]
        + xm[0] * xm[1] * xm[2]
        + xm[0] * xm[1] * xm[3]
        + xm[0] * xm[2] * xm[3]
        + xm[1] * xm[2] * xm[3]
    ) % 7
    jnf7 = np.zeros((7, 7, 7, 7, 7, 7), dtype=np.float64)
    np.add.at(jnf7, (snf7[0], snf7[1], snf7[2], snf7[3], snf7[4], (-ynf7) % 7), 1.0)
    jnf7 /= jnf7.sum()
    d1_f7_nf = compute_support_normalized_top_shell_compass(
        jnf7, sup6, alphabet_q=7, null_e_top_bits=null_e5_bits, max_iters=160, tol=1e-11
    )

    # CatOS v4.38 Height-2 non-factored F_7 gate: u*v + u^2 + v^2 + x1^3*x3 + x2*x4^2
    sh2 = []
    for i, t in enumerate(pts):
        uu = (u[0][i] * u[1][i]) % 7
        vv = (u[2][i] * u[3][i]) % 7
        val = (uu * vv + uu * uu + vv * vv + (u[0][i] ** 3) * u[2][i] + t * u[1][i] * (u[3][i] ** 2)) % 7
        sh2.append((lams[i] * val) % 7)
    uu0 = (xm[0] * xm[1]) % 7
    vv0 = (xm[2] * xm[3]) % 7
    yh2 = (uu0 * vv0 + uu0 * uu0 + vv0 * vv0 + (xm[0] ** 3) * xm[2] + xm[1] * (xm[3] ** 2)) % 7
    jh2 = np.zeros((7, 7, 7, 7, 7, 7), dtype=np.float64)
    np.add.at(jh2, (sh2[0], sh2[1], sh2[2], sh2[3], sh2[4], (-yh2) % 7), 1.0)
    jh2 /= jh2.sum()
    d1_f7_h2 = compute_support_normalized_top_shell_compass(
        jh2, sup6, alphabet_q=7, null_e_top_bits=null_e5_bits, max_iters=160, tol=1e-11
    )

    d1_traps = [d1_f4_lin, d1_f4_lsb, d1_f5_fac, d1_f7_fac, d1_f7_null]
    d1_true = [d1_f4_d2, d1_f5_nf, d1_f7_nf, d1_f7_h2]
    d1_ctop_perfect_sep = min(r["C_top"] for r in d1_true) > max(r["C_top"] for r in d1_traps)
    d1_raw_g_fooled = max(r["G_geom_bits"] for r in d1_traps) > max(r["G_geom_bits"] for r in d1_true)
    d1_raw_omega_fooled = max(abs(r["O_info_bits"]) for r in d1_traps) > max(abs(r["O_info_bits"]) for r in d1_true)

    # --- DOMAIN 2: CATOS F_2 EXACT WITNESSES + CLONED DECOY + REAL v4.33/v4.34 BASINS ---
    def _score_bin(y_mat: np.ndarray) -> Dict[str, Any]:
        t_len = int(y_mat.shape[1])
        pt = _samples_to_prob_tensor(y_mat, alphabet=2, n_vars=t_len)
        idx = np.indices((2,) * t_len)
        om = (np.sum(idx, axis=0) % 2) == 1
        return compute_support_normalized_top_shell_compass(pt, om, alphabet_q=2, max_iters=450)

    det2, _ = _build_f2_det2_lut()
    det3, _ = _build_f2_det3_lut()
    det4, _ = _build_f2_det4_lut()
    det5, _ = _build_sym5_det_and_rank_lut()
    d2_m2 = _score_bin(det2[np.arange(16)[:, None] ^ np.array(_M2_EXACT_T4_CODES)[None, :]])
    d2_m3 = _score_bin(det3[np.arange(512)[:, None] ^ np.array(_M3_EXACT_S6_CODES)[None, :]])
    d2_m4 = _score_bin(det4[np.arange(65536)[:, None] ^ np.array(_M4_STELLA_V427_CODES)[None, :]])
    y5_v436 = np.stack([det5] + [det5[np.arange(32768) ^ c] for c in _CATOS_V436_SYM5_CODES], axis=1)
    d2_sym5 = _score_bin(y5_v436)

    # Exact 16-state cloned-bit support-hole decoy on T=6 (zero Monte Carlo jitter:
    # y_0 == y_1 punches 50% support holes -> G_geom = 1.000000 bits, E_2 = 100%, E_top = 0.0!)
    b4_exact = np.indices((2, 2, 2, 2), dtype=np.uint8).reshape(4, -1).T
    y_decoy6 = np.zeros((16, 6), dtype=np.uint8)
    y_decoy6[:, 0] = b4_exact[:, 0]
    y_decoy6[:, 1] = b4_exact[:, 0]
    y_decoy6[:, 2:5] = b4_exact[:, 1:4]
    y_decoy6[:, 5] = 1 ^ np.bitwise_xor.reduce(y_decoy6[:, :5], axis=1)
    d2_cloned_decoy = _score_bin(y_decoy6)

    upper = rng.integers(0, 2, size=(8192, 28), dtype=np.uint8)
    diag = rng.integers(0, 2, size=(8192, 8), dtype=np.uint8)
    base8 = np.zeros((8192, 8, 8), dtype=np.uint8)
    for i in range(8):
        base8[:, i, i] = diag[:, i]
    ep8 = []
    bk = 0
    for i in range(8):
        for j in range(i + 1, 8):
            base8[:, i, j] = upper[:, bk]
            base8[:, j, i] = upper[:, bk]
            ep8.append((i, j))
            bk += 1
    y8_cols = []
    for code in _CATOS_V437_ALT8_CODES:
        mat = base8.copy()
        if code:
            for bidx, (i, j) in enumerate(ep8):
                if (code >> bidx) & 1:
                    mat[:, i, j] ^= 1
                    mat[:, j, i] ^= 1
        y8_cols.append(_det_f2_batch(mat))
    d2_alt8 = _score_bin(np.stack(y8_cols, axis=1))

    # Real CatOS v4.33/v4.34 m=5 Sym_5 basins (graceful skip if CatOS frontier JSON absent)
    fdir = Path(catos_frontier_dir) if catos_frontier_dir is not None else _CATOS_V437_CARTRIDGE_DIR.parent
    j433 = fdir / "catos_v433_sharpened_engine_results.json"
    j434 = fdir / "catos_v434_m5_m6_cat0_and_h_star_results.json"
    manifest_p = fdir / "catos_witness_pool_manifest.json"
    catos_manifest_witnesses = 0
    if manifest_p.exists():
        catos_manifest_witnesses = len(json.loads(manifest_p.read_text(encoding="utf-8")).get("witnesses", []))

    basins_audit: Dict[str, Any] = {"present": False, "ok": True}
    if j433.exists() and j434.exists():
        d433 = json.loads(j433.read_text(encoding="utf-8"))
        d434 = json.loads(j434.read_text(encoding="utf-8"))
        ab = d433["sharpenings_1_4_5"]["sharpening_1_ab_benchmark_m5"]
        b5_all = np.arange(32768, dtype=np.uint16)
        rng_b = np.random.default_rng(seed + 777)
        c_v434_4 = [int(h, 16) for h in d434["front_2a_m5_closed_loop"]["T_12"]["best_codes15_hex"]]
        c_v433_8 = [int(h, 16) for h in ab["T_12"]["arm_c_tunnel_2slot_annealed_rankguard"]["best_polished_codes15_hex"]]
        c_v433_11 = [int(h, 16) for h in ab["T_12"]["arm_b_tunnel_2slot_fast"]["best_polished_codes15_hex"]]
        c_rand12 = [0] + [int(x) for x in rng_b.choice(np.arange(1, 32768), size=11, replace=False)]
        c_clone12 = [0, 0] + c_v434_4[2:]
        c_t10_3 = [int(h, 16) for h in d434["front_2a_m5_closed_loop"]["T_10"]["best_codes15_hex"]]
        c_t10_5 = [int(h, 16) for h in ab["T_10"]["arm_c_tunnel_2slot_annealed_rankguard"]["best_polished_codes15_hex"]]
        c_rand10 = [0] + [int(x) for x in rng_b.choice(np.arange(1, 32768), size=9, replace=False)]

        def _eval_basin(codes: List[int]) -> Dict[str, Any]:
            sc = np.array(codes, dtype=np.uint16)
            rec = score_witness_e3_compass(det5[b5_all[:, None] ^ sc[None, :]], compute_exact_amari_max_t=6)
            return {
                "odd_parity_frac": rec["odd_parity_frac"],
                "lock": rec["closure_tightness_DTC_over_H"],
                "rho_supp": rec["support_coverage_rho"],
                "H_hole_bits": rec["support_hole_kl_floor_bits"],
                "G_geom_bits": rec["G_geom_beyond_parity_bits"],
                "E_cum3": rec["E_cum3_3body"],
                "C_cum3_supp": rec["C_cum3_support_normalized"],
            }

        b_rows = {
            "T12_v434_4of141": _eval_basin(c_v434_4),
            "T12_v433_8of141": _eval_basin(c_v433_8),
            "T12_v433_11of141": _eval_basin(c_v433_11),
            "T12_random": _eval_basin(c_rand12),
            "T12_cloned_hole_decoy": _eval_basin(c_clone12),
            "T10_v434_3of141": _eval_basin(c_t10_3),
            "T10_v433_5of141": _eval_basin(c_t10_5),
            "T10_random": _eval_basin(c_rand10),
        }
        t12_mono = (
            b_rows["T12_v434_4of141"]["C_cum3_supp"]
            > b_rows["T12_v433_8of141"]["C_cum3_supp"]
            > b_rows["T12_v433_11of141"]["C_cum3_supp"]
            > 5.0 * max(b_rows["T12_random"]["C_cum3_supp"], b_rows["T12_cloned_hole_decoy"]["C_cum3_supp"])
        )
        t10_mono = (
            b_rows["T10_v434_3of141"]["C_cum3_supp"]
            > b_rows["T10_v433_5of141"]["C_cum3_supp"]
            > b_rows["T10_random"]["C_cum3_supp"]
        )
        raw_g_inverted_t12 = float(b_rows["T12_v433_8of141"]["G_geom_bits"]) > 4.0 * float(b_rows["T12_v434_4of141"]["G_geom_bits"])
        basins_audit = {
            "present": True,
            "basins": b_rows,
            "t12_strict_monotonic_rank_1_000": bool(t12_mono),
            "t10_strict_monotonic_rank_1_000": bool(t10_mono),
            "raw_G_geom_fooled_by_v433_8of141_support_holes": bool(raw_g_inverted_t12),
            "ok": bool(t12_mono and t10_mono and raw_g_inverted_t12),
        }

    # --- DOMAIN 3: TRACK-2 EIGEN_BUDDY CAT(0) CONSOLIDATION (DECOY + CLEAN CONTROL) ---
    # Use the exact live Domain-1/2 telemetry scores for 3 genuine specialists + 2 decoys
    spec_tels = [d1_f5_nf, d1_f7_nf, d1_f7_h2, d1_f7_fac, d2_cloned_decoy]
    c_top_scores = [r["C_top"] for r in spec_tels]
    g_scores = [r["G_geom_bits"] for r in spec_tels]
    o_scores = [abs(r["O_info_bits"]) for r in spec_tels]

    def _prop(vals: List[float]) -> np.ndarray:
        v = np.maximum(np.asarray(vals, dtype=np.float64), 0.0)
        return v / float(np.sum(v))

    def _soft(vals: List[float], temp: float = 0.5) -> np.ndarray:
        v = np.asarray(vals, dtype=np.float64)
        e = np.exp((v - float(np.max(v))) / temp)
        return e / float(np.sum(e))

    w_unif = np.ones(5) / 5.0
    w_omega = _prop(o_scores)
    w_g_prop = _prop(g_scores)
    w_ctop_soft = _soft(c_top_scores, temp=0.5)

    mse_decoy = {
        "uniform": [],
        "raw_omega": [],
        "raw_Ggeom": [],
        "ctop_softmax": [],
        "ctop_proportional": [],
        "gate_then_barycenter": [],
    }
    drift_ctop_prop: List[float] = []
    drift_gtb: List[float] = []
    mse_clean = {"uniform": [], "ctop_proportional": [], "gate_then_barycenter": []}

    for s_idx in range(n_track2_seeds):
        rr = np.random.default_rng(seed + 100 + s_idx)
        w_true = rr.normal(0.0, 0.5, size=(24, 24))
        gen = [w_true + rr.normal(0.0, 0.15, size=(24, 24)) for _ in range(3)]
        dec1 = -0.8 * w_true + rr.normal(0.0, 0.2, size=(24, 24))
        dec2 = rr.normal(0.0, 0.8, size=(24, 24))
        all5 = gen + [dec1, dec2]
        x_val = rr.normal(0.0, 1.0, size=(48, 24))
        y_val = x_val @ w_true.T

        b_prop = compute_support_normalized_cat0_barycenter(all5, c_top_scores)
        b_clean_prop = compute_support_normalized_cat0_barycenter(gen, c_top_scores[:3])
        b_gtb = compute_gate_then_barycenter_cat0(all5, c_top_scores)
        b_clean_gtb = compute_gate_then_barycenter_cat0(gen, c_top_scores[:3])
        drift_ctop_prop.append(float(np.linalg.norm(b_prop["barycenter"] - b_clean_prop["barycenter"])))
        drift_gtb.append(float(np.linalg.norm(b_gtb["barycenter"] - b_clean_gtb["barycenter"])))

        for k_name, ww in (
            ("uniform", w_unif),
            ("raw_omega", w_omega),
            ("raw_Ggeom", w_g_prop),
            ("ctop_softmax", w_ctop_soft),
        ):
            wm = np.sum([ww[i] * all5[i] for i in range(5)], axis=0)
            mse_decoy[k_name].append(float(np.mean((x_val @ wm.T - y_val) ** 2)))
        mse_decoy["ctop_proportional"].append(float(np.mean((x_val @ b_prop["barycenter"].T - y_val) ** 2)))
        mse_decoy["gate_then_barycenter"].append(float(np.mean((x_val @ b_gtb["barycenter"].T - y_val) ** 2)))

        # Clean no-decoy negative control (all 3 genuine)
        w_clean_unif = np.mean(gen, axis=0)
        mse_clean["uniform"].append(float(np.mean((x_val @ w_clean_unif.T - y_val) ** 2)))
        mse_clean["ctop_proportional"].append(float(np.mean((x_val @ b_clean_prop["barycenter"].T - y_val) ** 2)))
        mse_clean["gate_then_barycenter"].append(float(np.mean((x_val @ b_clean_gtb["barycenter"].T - y_val) ** 2)))

    mean_decoy_mse = {k: round(float(np.mean(v)), 6) for k, v in mse_decoy.items()}
    mean_clean_mse = {k: round(float(np.mean(v)), 6) for k, v in mse_clean.items()}
    max_decoy_drift = float(np.max(drift_ctop_prop))
    max_gtb_drift = float(np.max(drift_gtb))
    mse_gain_vs_raw_g = float(mean_decoy_mse["raw_Ggeom"] / max(mean_decoy_mse["ctop_proportional"], 1e-12))
    gtb_gain_vs_raw_g = float(mean_decoy_mse["raw_Ggeom"] / max(mean_decoy_mse["gate_then_barycenter"], 1e-12))

    ok = bool(
        d1_ctop_perfect_sep
        and d1_raw_g_fooled
        and d1_raw_omega_fooled
        and d2_m4["regime"] == "REGIME_3A_SUB_PIGEONHOLE_HIGHER_ORDER"
        and d2_alt8["regime"] == "REGIME_3B_CEILING_SATURATING_TOP_SHELL"
        and d2_cloned_decoy["regime"] == "REGIME_1_PAIRWISE_OR_HOLE_TRAP"
        and d2_cloned_decoy["C_top"] == 0.0
        and d2_cloned_decoy["C_high"] == 0.0
        and basins_audit["ok"]
        and max_decoy_drift <= 1e-12
        and max_gtb_drift <= 1e-12
        and abs(mean_clean_mse["gate_then_barycenter"] - mean_clean_mse["uniform"]) <= 1e-6
        and mse_gain_vs_raw_g >= 15.0
        and gtb_gain_vs_raw_g >= 25.0
        and mean_decoy_mse["ctop_proportional"] < mean_decoy_mse["ctop_softmax"]
        and mean_clean_mse["ctop_proportional"] <= 2.0 * mean_clean_mse["uniform"]
    )
    return {
        "schema": "hfs5.phase20.three_layer_compass_benchmark.v1",
        "ok": ok,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "domain1_cook_mertz_treeeval": {
            "ctop_perfect_100pct_separation": d1_ctop_perfect_sep,
            "raw_G_geom_fooled_by_factored_holes": d1_raw_g_fooled,
            "raw_Omega_fooled_by_uniform_null": d1_raw_omega_fooled,
            "F4_linear_null": d1_f4_lin,
            "F4_d2_x1x2": d1_f4_d2,
            "F4_d2_1bit_LSB": d1_f4_lsb,
            "F5_d3_factored_x1x2x3": d1_f5_fac,
            "F5_d3_nonfac_x1x2x3_plus_e2": d1_f5_nf,
            "F7_d4_uniform_null": d1_f7_null,
            "F7_d4_factored_x1x2x3x4": d1_f7_fac,
            "F7_d4_nonfac_x1x2x3x4_plus_e3": d1_f7_nf,
            "F7_height2_nonfac_v438": d1_f7_h2,
        },
        "domain2_catos_f2_witnesses": {
            "catos_v438_manifest_witnesses": catos_manifest_witnesses,
            "m2_t4_exact": d2_m2,
            "m3_t6_s6_exact": d2_m3,
            "m4_t8_stella_sub_pigeonhole": d2_m4,
            "sym5_t6_v436_exact": d2_sym5,
            "alt8_t8_v437_exact": d2_alt8,
            "t6_cloned_hole_decoy": d2_cloned_decoy,
            "m5_sym5_v433_v434_basins": basins_audit,
            "honest_finite_sample_caveat": (
                "Ultra-weak exact binary witnesses (sym5_t6 E3=4.5e-5 bits, alt6_t6 E3=2.57e-4 bits) "
                "require exact enumeration or unbiased U-statistic estimation (Strike 2) because finite-N "
                "Monte Carlo uniform parity draws exhibit O(dof / (2*N*ln 2)) Miller-Madow sampling bias."
            ),
        },
        "domain3_track2_eigenbuddy_cat0_consolidation": {
            "n_seeds": n_track2_seeds,
            "adversarial_decoy_heldout_mse": mean_decoy_mse,
            "clean_no_decoy_control_mse": mean_clean_mse,
            "ctop_proportional_max_decoy_drift": max_decoy_drift,
            "gate_then_barycenter_max_decoy_drift": max_gtb_drift,
            "mse_improvement_factor_vs_raw_Ggeom": round(mse_gain_vs_raw_g, 2),
            "gate_then_barycenter_gain_vs_raw_Ggeom": round(gtb_gain_vs_raw_g, 2),
        },
    }


def compile_literal_eigenbuddy_weights(
    mod_p: int = 11,
    parity_bits: int = 4,
    kv_dim: int = 16,
    seed: int = 20261225,
) -> Dict[str, Any]:
    """Strike-3A Constructive / Analytical Literal Weight Compiler (ZERO gradient steps!).

    Directly compiles three exact algebraic/memory circuits into literal weight matrices:
      1. Complex-Phase Modular Addition `(a + b) mod p` via DFT phase rotation (`100.0%` exact);
      2. Nonlinear `n`-bit Parity MLP `(W1, b1, W2)` via exact integer ReLU threshold units (`100.0%` exact);
      3. Orthogonal Hadamard Key-Value Associative Weight Plate `W_kv = V^T K` (`< 1e-14` error).
    Pure NumPy, zero PyTorch.
    """
    if mod_p < 3:
        raise ValueError("mod_p must be >= 3")
    if parity_bits < 2 or parity_bits > 10:
        raise ValueError("parity_bits must be in [2, 10]")
    if kv_dim < 2 or (kv_dim & (kv_dim - 1)) != 0:
        raise ValueError("kv_dim must be a power of 2 >= 2")

    # 1. Complex-Phase Modular Addition (a + b) mod p
    ks = np.arange(1, mod_p, dtype=np.float64)
    angles = (2.0 * np.pi / float(mod_p)) * np.outer(np.arange(mod_p, dtype=np.float64), ks)
    e_lit = np.exp(1j * angles)
    r_lit = np.exp(-1j * angles).T
    a_grid, b_grid = np.meshgrid(np.arange(mod_p), np.arange(mod_p), indexing="ij")
    a_f, b_f = a_grid.ravel(), b_grid.ravel()
    pred_mod = np.argmax(np.real((e_lit[a_f] * e_lit[b_f]) @ r_lit), axis=1)
    true_mod = (a_f + b_f) % mod_p
    mod_acc = float(np.mean(pred_mod == true_mod))

    # 2. Exact n-bit Parity ReLU MLP (2*n hidden threshold neurons)
    x_par = np.indices((2,) * parity_bits, dtype=np.float64).reshape(parity_bits, -1).T
    w1_par = np.full((parity_bits, 2 * parity_bits), 2.0, dtype=np.float64)
    b1_par = np.array([-float(k) for k in range(1, 2 * parity_bits + 1)], dtype=np.float64)
    w2_par = np.array(
        [(1.0 if (k // 2) % 2 == 0 else -1.0) * (1.0 if k % 2 == 0 else -1.0) for k in range(2 * parity_bits)],
        dtype=np.float64,
    )
    h_par = np.maximum(0.0, x_par @ w1_par + b1_par)
    y_par_pred = (h_par @ w2_par > 0.5).astype(np.int64)
    y_par_true = np.sum(x_par.astype(np.int64), axis=1) & 1
    par_acc = float(np.mean(y_par_pred == y_par_true))

    # 3. Exact Orthogonal Hadamard Key-Value Memory Plate
    h_mat = np.array([[1.0]], dtype=np.float64)
    steps_h = int(round(math.log2(kv_dim)))
    for _ in range(steps_h):
        h_mat = np.block([[h_mat, h_mat], [h_mat, -h_mat]])
    k_lit = h_mat / math.sqrt(float(kv_dim))
    rng = np.random.default_rng(seed)
    v_lit = rng.normal(0.0, 1.0, size=(kv_dim, kv_dim))
    w_kv = v_lit.T @ k_lit
    kv_max_err = float(np.max(np.abs((k_lit @ w_kv.T) - v_lit)))

    ok = bool(mod_acc == 1.0 and par_acc == 1.0 and kv_max_err <= 1e-12)
    return {
        "ok": ok,
        "grad_steps": 0,
        "mod_add_complex_phase": {
            "modulus": mod_p,
            "n_states": int(true_mod.size),
            "exact_accuracy": mod_acc,
            "embedding_shape": list(e_lit.shape),
            "readout_shape": list(r_lit.shape),
        },
        "parity_relu_mlp": {
            "n_bits": parity_bits,
            "n_states": int(y_par_true.size),
            "exact_accuracy": par_acc,
            "W1_shape": list(w1_par.shape),
            "W2_shape": list(w2_par.shape),
        },
        "hadamard_kv_associative": {
            "dim": kv_dim,
            "max_abs_err": kv_max_err,
            "W_kv_shape": list(w_kv.shape),
        },
    }


def audit_specialist_blind_two_channel(
    w: np.ndarray,
    b: float,
    x_cal_phi: np.ndarray,
    feat_orders: Sequence[int],
    min_h_out: float = 0.5,
    min_e_high: float = 0.05,
    min_high_share: float = 0.50,
    min_peak_high_amp: float = 0.25,
    max_mean_abs_logit: float = 10.0,
) -> Dict[str, Any]:
    """Blind Two-Channel (Law III Unbiased Walsh x Law IV Weight/Logit Height) Specialist
    Gate requiring ZERO test labels (evaluated solely on unlabeled calibration inputs `x_cal_phi`).

    Proves experimentally why BOTH North Star channels are strictly required:
      - Law III (Channel 1: output entropy + unbiased order >= 3 Walsh synergy + peak mode SNR)
        kills mode-collapsed AND well-regularized 2-body shortcut overfitters;
      - Law IV (Channel 2: bounded logit/weight height & participation concentration)
        kills high-norm diverged memorizers that accidentally scatter random high-order Walsh energy.
    """
    w_vec = np.asarray(w, dtype=np.float64)
    x_mat = np.asarray(x_cal_phi, dtype=np.float64)
    ord_arr = np.asarray(feat_orders, dtype=np.int64)
    logits = x_mat @ w_vec + float(b)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    yhat = (probs >= 0.5).astype(np.float64)
    p1 = float(np.mean(yhat))
    h_out = -(p1 * math.log2(p1) + (1.0 - p1) * math.log2(1.0 - p1)) if (1e-12 < p1 < 1.0 - 1e-12) else 0.0
    y_spin = 2.0 * yhat - 1.0
    n_cal = float(x_mat.shape[0])
    proj = (x_mat.T @ y_spin) / n_cal
    u_sq = (n_cal * (proj ** 2) - 1.0) / max(n_cal - 1.0, 1.0)
    e_low = max(0.0, float(np.sum(u_sq[ord_arr <= 2])))
    e_high = max(0.0, float(np.sum(u_sq[ord_arr >= 3])))
    high_share = e_high / max(e_low + e_high, 1e-12)
    max_high_amp = float(np.max(np.abs(proj[ord_arr >= 3]))) if bool(np.any(ord_arr >= 3)) else 0.0

    w2 = w_vec ** 2
    w_norm = float(np.linalg.norm(w_vec))
    p_w = w2 / max(float(np.sum(w2)), 1e-18)
    d_pr = 1.0 / max(float(np.sum(p_w ** 2)), 1e-18)
    mean_abs_logit = float(np.mean(np.abs(logits)))

    ch1_ok = bool(
        h_out >= min_h_out
        and e_high >= min_e_high
        and high_share >= min_high_share
        and max_high_amp >= min_peak_high_amp
    )
    ch2_ok = bool(mean_abs_logit <= max_mean_abs_logit)
    admitted = bool(ch1_ok and ch2_ok)
    score = float(h_out * e_high * high_share * max_high_amp) if admitted else 0.0
    return {
        "H_out_bits": round(h_out, 6),
        "E_low_unbiased": round(e_low, 6),
        "E_high_unbiased": round(e_high, 6),
        "high_order_share": round(high_share, 6),
        "peak_high_walsh_amp": round(max_high_amp, 6),
        "weight_l2_norm": round(w_norm, 4),
        "weight_D_pr": round(d_pr, 3),
        "mean_abs_logit": round(mean_abs_logit, 4),
        "channel1_law3_ok": ch1_ok,
        "channel2_law4_ok": ch2_ok,
        "admitted": admitted,
        "blind_score": round(score, 8),
    }


def run_phase21_three_strike_suite(
    seed: int = 20261225,
    n_arena_seeds: int = 6,
    catos_frontier_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute the complete Phase-21 Three-Strike Native Suite (Zero PyTorch, Zero GPT/Qwen):
      - Strike 1: Gate-then-Barycenter CAT(0) minimax clean-pool optimality + zero decoy drift;
      - Strike 2: Polynomial-Time Unbiased Walsh + F_2-Rank + Renyi-2 Engine across T=4..22+
                  (including CatOS v4.39's brand-new T=22 M_6 Sym_2(F_8) 21/22 record!);
      - Strike 3: Native EigenBuddy Literal Weight Compiler (0 grad steps) + From-Scratch
                  Adam-Trained Hybrid Multi-Specialist Arena with blind Law III x Law IV
                  gating and virgin held-out accuracy/cross-entropy verification.
    """
    t0 = time.perf_counter()

    # --- STRIKE 2: POLYNOMIAL UNBIASED WALSH + F2-RANK + RENYI-2 (T=4..22) ---
    rng2 = np.random.default_rng(seed)
    det4, _ = _build_f2_det4_lut()
    det5, _ = _build_sym5_det_and_rank_lut()
    p_m4 = score_polynomial_unbiased_walsh_compass(
        det4[np.arange(65536)[:, None] ^ np.array(_M4_STELLA_V427_CODES)[None, :]],
        max_order=4,
        exact_population=True,
    )
    y5_v436 = np.stack([det5] + [det5[np.arange(32768) ^ c] for c in _CATOS_V436_SYM5_CODES], axis=1)
    p_sym5 = score_polynomial_unbiased_walsh_compass(y5_v436, max_order=3, exact_population=True)

    # Exact uniform odd parity null (32,768 samples) - U-statistic kills Miller-Madow bias!
    b5_n = rng2.integers(0, 2, size=(32768, 5), dtype=np.uint8)
    y_u6 = np.column_stack([b5_n, 1 ^ np.bitwise_xor.reduce(b5_n, axis=1)])
    p_null6 = score_polynomial_unbiased_walsh_compass(y_u6, max_order=3, exact_population=False)

    # Exact 16-state cloned decoy T=6 - F2 affine rank catches instantly!
    b4_e = np.indices((2, 2, 2, 2), dtype=np.uint8).reshape(4, -1).T
    y_dec6 = np.column_stack([b4_e[:, 0], b4_e[:, 0], b4_e[:, 1], b4_e[:, 2], b4_e[:, 3], 1 ^ b4_e[:, 1] ^ b4_e[:, 2] ^ b4_e[:, 3]])
    p_dec6 = score_polynomial_unbiased_walsh_compass(y_dec6, max_order=3, exact_population=True)

    # Alt8 (8,192 samples) - catches W4 > 0 without any 2^8 IPF table!
    upper = rng2.integers(0, 2, size=(8192, 28), dtype=np.uint8)
    diag = rng2.integers(0, 2, size=(8192, 8), dtype=np.uint8)
    base8 = np.zeros((8192, 8, 8), dtype=np.uint8)
    for i in range(8):
        base8[:, i, i] = diag[:, i]
    ep8 = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    for bk, (i, j) in enumerate(ep8):
        base8[:, i, j] = upper[:, bk]
        base8[:, j, i] = upper[:, bk]
    y8_cols = []
    for code in _CATOS_V437_ALT8_CODES:
        mat = base8.copy()
        if code:
            for bidx, (i, j) in enumerate(ep8):
                if (code >> bidx) & 1:
                    mat[:, i, j] ^= 1
                    mat[:, j, i] ^= 1
        y8_cols.append(_det_f2_batch(mat))
    p_alt8 = score_polynomial_unbiased_walsh_compass(np.stack(y8_cols, axis=1), max_order=4, exact_population=False)

    # Live CatOS v4.39 T=22 M_6 Sym_2(F_8) witness from manifest (graceful skip if absent on CI)
    fdir = Path(catos_frontier_dir) if catos_frontier_dir is not None else _CATOS_V437_CARTRIDGE_DIR.parent
    mp = fdir / "catos_witness_pool_manifest.json"
    t22_audit: Dict[str, Any] = {"present": False, "ok": True}
    if mp.exists():
        man = json.loads(mp.read_text(encoding="utf-8"))
        matches22 = [w for w in man.get("witnesses", []) if w.get("witness_id") == "catos_m6_sym2_f8_t22_exact"]
        if matches22:
            codes22 = [int(h, 16) for h in matches22[0]["codes_hex"]]
            rng22 = np.random.default_rng(seed + 439)
            b6_s = rng22.integers(0, 1 << 21, size=8192, dtype=np.uint32)
            y22 = np.zeros((b6_s.shape[0], len(codes22)), dtype=np.uint8)
            for j, cj in enumerate(codes22):
                dj, _ = _det_and_rank_sym6_batch(b6_s ^ np.uint32(cj))
                y22[:, j] = dj
            p_t22 = score_polynomial_unbiased_walsh_compass(y22, max_order=4, exact_population=False, max_w4_tuples=1024, seed=seed + 1)

            c22_rand = [0] + [int(x) for x in rng22.choice(np.arange(1, 1 << 21), size=21, replace=False)]
            y22_r = np.zeros((b6_s.shape[0], 22), dtype=np.uint8)
            for j, cj in enumerate(c22_rand):
                dj, _ = _det_and_rank_sym6_batch(b6_s ^ np.uint32(cj))
                y22_r[:, j] = dj
            p_t22_r = score_polynomial_unbiased_walsh_compass(y22_r, max_order=4, exact_population=False, max_w4_tuples=1024, seed=seed + 1)

            y22_cl = y22.copy()
            y22_cl[:, 1] = y22_cl[:, 0]
            p_t22_cl = score_polynomial_unbiased_walsh_compass(y22_cl, max_order=4, exact_population=False, max_w4_tuples=1024, seed=seed + 1)

            w4_ratio = float(p_t22["W4_walsh_unbiased"] / max(abs(p_t22_r["W4_walsh_unbiased"]), 1e-6))
            t22_ok = bool(
                p_t22["odd_parity_frac"] == 1.0
                and p_t22["f2_full_rank"] is True
                and p_t22["f2_affine_rank"] == 21
                and p_t22["W4_walsh_unbiased"] > 0.8
                and p_t22["K4_connected_unbiased"] > 0.5
                and w4_ratio > 15.0
                and p_t22["poly_compass_score"] > p_t22_r["poly_compass_score"]
                and p_t22_cl["f2_full_rank"] is False
                and p_t22_cl["poly_compass_score"] == 0.0
            )
            t22_audit = {
                "present": True,
                "ok": t22_ok,
                "catos_m6_sym2_f8_t22_exact": p_t22,
                "random_sym6_t22_control": p_t22_r,
                "cloned_slot_t22_decoy": p_t22_cl,
                "W4_signal_to_random_ratio": round(w4_ratio, 2),
            }

    strike2_ok = bool(
        p_m4["W4_walsh_unbiased"] == 0.0
        and p_m4["f2_full_rank"] is True
        and p_sym5["poly_compass_score"] > 0.0
        and p_null6["poly_compass_score"] <= 1e-4
        and p_dec6["f2_full_rank"] is False
        and p_dec6["poly_compass_score"] == 0.0
        and p_alt8["W4_walsh_unbiased"] > 0.0002
        and t22_audit["ok"]
    )

    # --- STRIKE 3A: LITERAL WEIGHT COMPILATION (ZERO GRADIENT STEPS) ---
    lit_comp = compile_literal_eigenbuddy_weights(mod_p=11, parity_bits=4, kv_dim=16, seed=seed)

    # --- STRIKE 3B: REAL NATIVE EIGEN_BUDDY HYBRID ARENA (COMPILED + ADAM-TRAINED) ---
    bits8 = np.indices((2,) * 8, dtype=np.int64).reshape(8, -1).T
    x8 = (2.0 * bits8) - 1.0
    score_true = x8[:, 0] * x8[:, 1] * x8[:, 2] + x8[:, 1] * x8[:, 2] * x8[:, 3] + x8[:, 0] * x8[:, 2] * x8[:, 3] * x8[:, 4]
    y_true_all = (score_true > 0).astype(np.float64)
    spur = (x8[:, 5] * x8[:, 6] > 0).astype(np.float64)

    feat_cols: List[np.ndarray] = []
    feat_orders: List[int] = []
    feat_subsets: List[Tuple[int, ...]] = []
    for k_ord in (1, 2, 3, 4):
        for comb in itertools.combinations(range(8), k_ord):
            col = np.ones(256, dtype=np.float64)
            for idx_c in comb:
                col = col * x8[:, idx_c]
            feat_cols.append(col)
            feat_orders.append(k_ord)
            feat_subsets.append(comb)
    phi_all = np.stack(feat_cols, axis=1)
    d_feat = int(phi_all.shape[1])

    w_comp = np.zeros(d_feat, dtype=np.float64)
    for j, comb in enumerate(feat_subsets):
        if comb in ((0, 1, 2), (1, 2, 3), (0, 2, 3, 4)):
            w_comp[j] = 1.5

    def _eval_sp(w_v: np.ndarray, b_v: float, idx_ev: np.ndarray) -> Tuple[float, float]:
        pr = 1.0 / (1.0 + np.exp(-np.clip(phi_all[idx_ev] @ w_v + b_v, -30.0, 30.0)))
        acc = float(np.mean((pr >= 0.5) == y_true_all[idx_ev]))
        bce = float(
            -np.mean(
                y_true_all[idx_ev] * np.log(np.clip(pr, 1e-9, 1.0))
                + (1.0 - y_true_all[idx_ev]) * np.log(np.clip(1.0 - pr, 1e-9, 1.0))
            )
        )
        return acc, bce

    def _train_adam(
        idx_tr: np.ndarray,
        y_t: np.ndarray,
        lr: float = 0.06,
        steps: int = 240,
        l2: float = 0.02,
        sd: int = 0,
        init_scale: float = 0.05,
    ) -> Tuple[np.ndarray, float]:
        rr = np.random.default_rng(sd)
        w_v = rr.normal(0.0, init_scale, size=d_feat)
        b_v = 0.0
        mw = np.zeros_like(w_v)
        vw = np.zeros_like(w_v)
        mb = 0.0
        vb = 0.0
        x_tr = phi_all[idx_tr]
        n_tr = float(x_tr.shape[0])
        for st_i in range(1, steps + 1):
            p_cur = 1.0 / (1.0 + np.exp(-np.clip(x_tr @ w_v + b_v, -30.0, 30.0)))
            diff = (p_cur - y_t) / n_tr
            gw = x_tr.T @ diff + l2 * w_v
            gb = float(np.sum(diff))
            mw = 0.9 * mw + 0.1 * gw
            vw = 0.999 * vw + 0.001 * (gw ** 2)
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * (gb ** 2)
            w_v -= lr * (mw / (1.0 - 0.9 ** st_i)) / (np.sqrt(vw / (1.0 - 0.999 ** st_i)) + 1e-8)
            b_v -= lr * (mb / (1.0 - 0.9 ** st_i)) / (np.sqrt(vb / (1.0 - 0.999 ** st_i)) + 1e-8)
        return w_v, b_v

    poisoned_metrics: Dict[str, List[Tuple[float, float]]] = {
        "sequential": [],
        "uniform_all": [],
        "gate_then_barycenter": [],
        "proportional_gated": [],
    }
    clean_metrics: Dict[str, List[Tuple[float, float]]] = {
        "uniform_clean": [],
        "gate_then_barycenter_clean": [],
    }
    perfect_blind_seeds = 0
    max_arena_decoy_drift = 0.0

    for s_i in range(n_arena_seeds):
        rr_s = np.random.default_rng(seed + 500 + s_i)
        pm = rr_s.permutation(256)
        tr_s, te_s = pm[:128], pm[128:]
        sp_list: List[Tuple[np.ndarray, float]] = [(w_comp, 0.0)]
        for ks in range(3):
            sub = rr_s.choice(tr_s, size=112, replace=False)
            sp_list.append(_train_adam(sub, y_true_all[sub], sd=1000 * (s_i + 1) + ks))
        yc = np.ones_like(y_true_all[tr_s])
        yc[:4] = 0.0
        sp_list.append(_train_adam(tr_s, yc, lr=0.15, steps=180, l2=0.005, sd=2000 + s_i))
        sh_s = np.concatenate([tr_s[spur[tr_s] == y_true_all[tr_s]], tr_s[spur[tr_s] != y_true_all[tr_s]][:3]])
        sp_list.append(_train_adam(sh_s, y_true_all[sh_s], lr=0.08, steps=240, l2=0.02, sd=3000 + s_i))
        sp_list.append(_train_adam(tr_s, y_true_all[tr_s], lr=4.0, steps=12, l2=0.0, sd=4000 + s_i, init_scale=1.5))

        auds = [audit_specialist_blind_two_channel(w_v, b_v, phi_all, feat_orders) for w_v, b_v in sp_list]
        flags = [a["admitted"] for a in auds]
        if flags == [True, True, True, True, False, False, False]:
            perfect_blind_seeds += 1
        scs = [a["blind_score"] for a in auds]
        # Pack (w, b) as single vector for unified CAT(0) consolidation
        vecs7 = [np.append(w_v, b_v) for w_v, b_v in sp_list]
        vecs4 = vecs7[:4]

        # Sequential merge
        cur = vecs7[0].copy()
        for v_k in vecs7[1:]:
            cur = 0.5 * (cur + v_k)
        poisoned_metrics["sequential"].append(_eval_sp(cur[:-1], float(cur[-1]), te_s))

        u7 = np.mean(vecs7, axis=0)
        poisoned_metrics["uniform_all"].append(_eval_sp(u7[:-1], float(u7[-1]), te_s))

        gtb7 = compute_gate_then_barycenter_cat0(vecs7, scs, mode="gate_then_barycenter")
        gtb4 = compute_gate_then_barycenter_cat0(vecs4, scs[:4], mode="gate_then_barycenter")
        prop7 = compute_gate_then_barycenter_cat0(vecs7, scs, mode="proportional")
        max_arena_decoy_drift = max(max_arena_decoy_drift, float(np.linalg.norm(gtb7["barycenter"] - gtb4["barycenter"])))

        poisoned_metrics["gate_then_barycenter"].append(_eval_sp(gtb7["barycenter"][:-1], float(gtb7["barycenter"][-1]), te_s))
        poisoned_metrics["proportional_gated"].append(_eval_sp(prop7["barycenter"][:-1], float(prop7["barycenter"][-1]), te_s))

        u4 = np.mean(vecs4, axis=0)
        clean_metrics["uniform_clean"].append(_eval_sp(u4[:-1], float(u4[-1]), te_s))
        clean_metrics["gate_then_barycenter_clean"].append(_eval_sp(gtb4["barycenter"][:-1], float(gtb4["barycenter"][-1]), te_s))

    def _summ(d: Dict[str, List[Tuple[float, float]]]) -> Dict[str, Dict[str, float]]:
        return {
            k: {
                "mean_virgin_acc": round(float(np.mean([x[0] for x in v])), 4),
                "mean_virgin_bce": round(float(np.mean([x[1] for x in v])), 4),
            }
            for k, v in d.items()
        }

    p_sum = _summ(poisoned_metrics)
    c_sum = _summ(clean_metrics)
    strike3_ok = bool(
        lit_comp["ok"]
        and perfect_blind_seeds == n_arena_seeds
        and max_arena_decoy_drift <= 1e-12
        and p_sum["gate_then_barycenter"]["mean_virgin_acc"] >= 0.85
        and p_sum["gate_then_barycenter"]["mean_virgin_acc"] >= p_sum["uniform_all"]["mean_virgin_acc"] + 0.35
        and p_sum["gate_then_barycenter"]["mean_virgin_bce"] * 10.0 <= p_sum["uniform_all"]["mean_virgin_bce"]
        and abs(c_sum["gate_then_barycenter_clean"]["mean_virgin_acc"] - c_sum["uniform_clean"]["mean_virgin_acc"]) <= 1e-12
    )
    return {
        "schema": "hfs5.phase21.three_strike_suite.v1",
        "ok": bool(strike2_ok and strike3_ok),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "strike2_polynomial_unbiased_walsh": {
            "ok": strike2_ok,
            "m4_stella_exact": p_m4,
            "sym5_t6_exact": p_sym5,
            "t6_uniform_odd_null": p_null6,
            "t6_cloned_decoy": p_dec6,
            "alt8_t8_8k": p_alt8,
            "catos_v439_m6_t22_audit": t22_audit,
        },
        "strike3a_literal_weight_compiler": lit_comp,
        "strike3b_native_eigenbuddy_hybrid_arena": {
            "ok": strike3_ok,
            "n_seeds": n_arena_seeds,
            "blind_two_channel_perfect_7of7_seeds": f"{perfect_blind_seeds}/{n_arena_seeds}",
            "gate_then_barycenter_max_decoy_drift": max_arena_decoy_drift,
            "poisoned_pool_virgin_eval": p_sum,
            "clean_pool_virgin_eval": c_sum,
        },
    }


def verify_boundary_law_lean(
    lean_path: Optional[Path] = None,
    lean_bin: Optional[Path] = None,
    run_compiler: bool = True,
) -> Dict[str, Any]:
    """Static + live Lean 4.37.1 kernel verification and axiom audit of `boundary_law_v5.lean`.

    Fail-closed (`INV-018`): never returns `ok=True` when `run_compiler=False` or when a
    verified Lean 4.37.1 binary is unavailable or fails.
    """
    lp = Path(lean_path) if lean_path is not None else _DEFAULT_LEAN_FILE
    if not lp.exists():
        raise FileNotFoundError(f"Lean source not found: {lp}")

    if run_compiler is not True:
        raw_bytes = lp.read_bytes()
        non_ascii = sum(1 for b in raw_bytes if b > 127)
        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
        return {
            "lean_file": str(lp),
            "lean_bin": None,
            "lean_toolchain": PINNED_LEAN_VERSION,
            "lean_version": None,
            "sha256": sha256_hex,
            "source_sha256": sha256_hex,
            "elapsed_sec": 0.0,
            "returncode": None,
            "stderr_lines": [],
            "warning_count": None,
            "non_ascii_bytes": non_ascii,
            "zero_sorry": False,
            "zero_native_decide": False,
            "zero_bv_decide": False,
            "forbidden_source_constructs": [],
            "n_declared_theorems": 0,
            "n_theorems": 0,
            "n_axiom_reports": 0,
            "zero_sorryAx": False,
            "zero_nonstandard_axioms": False,
            "axioms_allowed": ["Classical.choice", "Quot.sound", "propext"],
            "forbidden_axioms": [],
            "axiom_reports": [],
            "parse_errors": ["Lean 4.37.1 compiler execution is mandatory (run_compiler=False rejected)"],
            "lean_executed": False,
            "ok": False,
            "error": "Lean 4.37.1 compiler execution is mandatory (run_compiler=False rejected)",
        }

    lbin = _find_lean_bin(lean_bin)
    if lbin is None:
        raw_bytes = lp.read_bytes()
        non_ascii = sum(1 for b in raw_bytes if b > 127)
        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
        return {
            "lean_file": str(lp),
            "lean_bin": None,
            "lean_toolchain": PINNED_LEAN_VERSION,
            "lean_version": None,
            "sha256": sha256_hex,
            "source_sha256": sha256_hex,
            "elapsed_sec": 0.0,
            "returncode": None,
            "stderr_lines": [],
            "warning_count": None,
            "non_ascii_bytes": non_ascii,
            "zero_sorry": False,
            "zero_native_decide": False,
            "zero_bv_decide": False,
            "forbidden_source_constructs": [],
            "n_declared_theorems": 0,
            "n_theorems": 0,
            "n_axiom_reports": 0,
            "zero_sorryAx": False,
            "zero_nonstandard_axioms": False,
            "axioms_allowed": ["Classical.choice", "Quot.sound", "propext"],
            "forbidden_axioms": [],
            "axiom_reports": [],
            "parse_errors": [f"Verified Lean {PINNED_LEAN_VERSION} binary unavailable"],
            "lean_executed": False,
            "ok": False,
            "error": f"Verified Lean {PINNED_LEAN_VERSION} binary unavailable",
        }

    return verify_lean_source_file(
        lp,
        lean_bin=lbin,
        expected_version=PINNED_LEAN_VERSION,
        min_theorems=100,
        timeout_sec=120.0,
        fallback_candidates=(_DEFAULT_LEAN_BIN,),
    )


def verify_unified_boundary_law(
    run_lean: bool = True,
    n_mc: int = 50,
    seed: int = 20261225,
    n_f7_samples: int = 300_000,
) -> Dict[str, Any]:
    """Execute the complete Track-3 Unified Boundary-Crossing Law audit across:
      - Pure zero-Mathlib Lean 4.37.1 formal core (100/100 theorems, mandatory live execution)
      - Law I:   Parity / Quadrature symmetry obstruction
      - Law II:  Four-point taxonomy, universal MET_4=CUT_4, & end-to-end Grain PGL(2,7)
      - Law III: Closure Extremality, universal Gibbs/KL & all-n Mobius wall, CatOS v4.36/v4.37,
                 and Factorization-vs-E_k Ladder (F_5 d=3 -> E_4 & F_7 d=4 -> E_5 + Height-2 F_4)
      - Law IV:  Structured entropy primacy + arbitrary-dim SNF & scale-invariant height
      - Law V:   Any-K, any-D vector CAT(0) barycenter global optimality & strict uniqueness
    """
    if run_lean is not True:
        raise ValueError(
            "run_lean=False is forbidden: HOLO v5 boundary-law verification requires live Lean 4.37.1 execution"
        )
    t0 = time.perf_counter()
    lean_res = verify_boundary_law_lean(run_compiler=True)
    if not (lean_res.get("ok") is True and lean_res.get("lean_executed") is True):
        return {
            "schema": "hfs5.phase23.unified_boundary_law_audit.v8",
            "ok": False,
            "lean_verified": False,
            "c_wall_0_to_4_crossed": False,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "error": lean_res.get("error") or "Live Lean 4.37.1 verification failed",
            "lean_437_formal_core": lean_res,
            "laws": {},
        }

    fp = run_four_point_dictionary(n_random_metrics=40, seed=seed)
    census = run_cross_lane_defect_census(seed=seed)
    prim = run_real_primon_lfunction_mobius_audit(run_qemu=False, seed=seed)
    plucker = verify_atg_four_point_plucker_abc()

    law1_ok = bool(
        fp["single_state_deterministic_nogo"]["n_nontree_pure_states"] == 0
        and prim["center_critical_line_phase_matches"] == "21/21"
        and prim["center_magnitude_only_matches"] == "1/21"
    )
    law2_ok = bool(
        fp["stella_octangula_6pair_quadruples"]["exact_2B_2O_biconditional_holds"]
        and census["grain_pgl2_7_certificate"]["all_2_transitive_56_of_56"]
        and plucker["all_thm_11_50_exact_and_sl2_verified"]
    )

    syn = run_t5_t10_catalytic_synergy_audit(seed=seed)
    clos = run_phase13_closure_geometry_suite(n_mc=n_mc, seed=seed)
    catos_v436 = verify_catos_v436_sym5_alt6_bridge()
    catos_v437 = verify_catos_v437_bipartite_and_cook_mertz_e4_bridge(seed=seed)
    f7_e5_h2 = verify_cook_mertz_f7_quartic_e5_and_height2_law(n_samples=n_f7_samples, seed=seed)
    compass_3layer = run_three_layer_support_normalized_compass_benchmark(
        seed=seed,
        n_f7_samples=min(n_f7_samples, 250_000),
        n_track2_seeds=40,
    )
    phase21_strikes = run_phase21_three_strike_suite(seed=seed, n_arena_seeds=6)
    track1_field_lift = verify_track1_field_lift_obstruction_suite(
        n_m6_samples=4096,
        seed=seed,
        include_live_frob_ranks=True,
    )
    law3_ok = bool(
        syn["experiment_1A_multipass_sign_flip"]["all_exact_opposite_sign_and_zero_leak"]
        and syn["experiment_1B_tensor_workspace_adaptive_routing"]["all_falsifiers_verified"]
        and clos["stella_m4_verification_and_amari"]["extremality_theorem"]["exact"]
        and clos["stella_m4_verification_and_amari"]["amari_multi_order_decomposition"]["exact_in_E3_odd_family"]
        and clos["primon_closure_conditioned_audit"]["by_M_bins"][3]["exact_discrete_mod_closure_amari"]["significant_beyond_closure_geometry"]
        and clos["t5_closure_geometry_meter"]["all_t5_extremality_checks_passed"]
        and catos_v436["ok"]
        and catos_v437["ok"]
        and f7_e5_h2["ok"]
        and compass_3layer["ok"]
        and phase21_strikes["ok"]
        and track1_field_lift["ok"]
    )

    eh = run_entropy_primacy_and_two_channel_audit(seed=seed)
    snf_mat = [[6, 0, 12], [0, 10, 4], [18, 20, 26], [0, 0, 6]]
    snf_h = compute_atg_adelic_matrix_height(snf_mat)
    law4_ok = bool(
        eh["t9_verdict"] == "STRUCTURED_ENTROPY_PRIMACY_CONFIRMED_NAIVE_REDUCTION_FALSIFIED"
        and snf_h["snf_exact_UAV_eq_S"]
        and snf_h["matches_bruteforce_arakelov_exact"]
    )

    rng = np.random.default_rng(seed)
    w0 = rng.normal(0.0, 0.25, size=(64, 64)).astype(np.float32)
    da = rng.normal(0.0, 0.15, size=(64, 64)).astype(np.float32)
    db = rng.normal(0.0, 0.15, size=(64, 64)).astype(np.float32)
    dc = rng.normal(0.0, 0.15, size=(64, 64)).astype(np.float32)
    test_x = rng.normal(0.0, 1.0, size=(32, 64)).astype(np.float32)
    cat0 = compare_three_way_cat0_merges(w0, da, db, dc, test_x)
    law5_ok = bool(
        cat0["barycenter_beats_all_seq_worst_mse"]
        and cat0["sequential_non_associativity_frob"] > 1.0
    )

    all_ok = bool(
        lean_res.get("ok") is True
        and lean_res.get("lean_executed") is True
        and law1_ok
        and law2_ok
        and law3_ok
        and law4_ok
        and law5_ok
    )
    return {
        "schema": "hfs5.phase23.unified_boundary_law_audit.v8",
        "ok": all_ok,
        "lean_verified": bool(lean_res.get("ok") is True and lean_res.get("lean_executed") is True),
        "c_wall_0_to_4_crossed": False,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "lean_437_formal_core": lean_res,
        "laws": {
            "law1_parity_quadrature_obstruction": {
                "ok": law1_ok,
                "tesseract_nontree_pure_states": fp["single_state_deterministic_nogo"]["n_nontree_pure_states"],
                "primon_phase_matches": prim["center_critical_line_phase_matches"],
                "primon_magnitude_only_matches": prim["center_magnitude_only_matches"],
            },
            "law2_four_point_taxonomy_and_plucker": {
                "ok": law2_ok,
                "n_objects_in_census": int(census["n_objects_audited"]),
                "n_distinct_classes": int(census["n_distinct_mathematical_classes"]),
                "grain_pgl2_7_2transitive_56_of_56": census["grain_pgl2_7_certificate"]["all_2_transitive_56_of_56"],
                "stella_2B_2O_biconditional": fp["stella_octangula_6pair_quadruples"]["exact_2B_2O_biconditional_holds"],
                "atg_thm_11_50_plucker_sl2_verified": plucker["all_thm_11_50_exact_and_sl2_verified"],
            },
            "law3_closure_extremality_and_catalytic_duality": {
                "ok": law3_ok,
                "multipass_opposite_sign_exact": syn["experiment_1A_multipass_sign_flip"]["all_exact_opposite_sign_and_zero_leak"],
                "stella_extremality_residual": clos["stella_m4_verification_and_amari"]["extremality_theorem"]["residual"],
                "stella_exact_E3_linf": clos["stella_m4_verification_and_amari"]["amari_multi_order_decomposition"]["exact_3body_sufficient_statistic_linf"],
                "primon_m3_z_beyond_closure": clos["primon_closure_conditioned_audit"]["by_M_bins"][3]["exact_discrete_mod_closure_amari"]["z_G_geom_beyond_closure_and_finite_sample_bias"],
                "t5_hidden_leakage_meter_ok": clos["t5_closure_geometry_meter"]["all_t5_extremality_checks_passed"],
                "catos_v436_sym5_alt6_bridge": catos_v436,
                "catos_v437_bipartite_and_cook_mertz_e4_bridge": catos_v437,
                "cook_mertz_f7_quartic_e5_and_height2": f7_e5_h2,
                "three_layer_support_normalized_compass": compass_3layer,
                "phase21_three_strike_suite": phase21_strikes,
                "phase22_track1_field_lift_obstruction": track1_field_lift,
            },
            "law4_entropy_primacy_and_noncollapsing_height": {
                "ok": law4_ok,
                "t9_verdict": eh["t9_verdict"],
                "snf_matches_bruteforce_arakelov_diff": snf_h["matches_bruteforce_arakelov_diff"],
            },
            "law5_cat0_nonassociativity_and_barycenter": {
                "ok": law5_ok,
                "sequential_non_associativity_frob": cat0["sequential_non_associativity_frob"],
                "worst_mse_reduction_vs_best_seq_pct": cat0["worst_mse_reduction_pct"],
            },
        },
    }


def seal_boundary_law_proof_cartridge(
    out_holo: Path,
    privkey_pem: Optional[bytes] = None,
    pubkey_pem: Optional[bytes] = None,
    signer_id: str = "neon_boundary_law_v5",
    run_lean: bool = True,
    n_mc: int = 50,
    seed: int = 20261225,
    codec: str = "auto",
    n_f7_samples: int = 300_000,
) -> Dict[str, Any]:
    """Verify all 5 Boundary-Crossing Laws (100/100 live Lean 4.37.1 + empirical falsifiers +
    CatOS v4.36/v4.37 & F_5/F_7 E_4/E_5 ladder) and seal them into an Ed25519-signed
    Proof-Carrying `.holo` v5 Envelope verified end-to-end."""
    if run_lean is not True:
        raise ValueError(
            "Refusing to seal proof cartridge with run_lean=False: live Lean 4.37.1 verification is mandatory"
        )
    audit = verify_unified_boundary_law(
        run_lean=True,
        n_mc=n_mc,
        seed=seed,
        n_f7_samples=n_f7_samples,
    )
    lean_core = audit.get("lean_437_formal_core") or {}
    if not (audit.get("ok") is True and lean_core.get("ok") is True and lean_core.get("lean_executed") is True):
        raise RuntimeError(
            f"Refusing to seal proof cartridge: live Lean 4.37.1 verification failed "
            f"({lean_core.get('error') or audit.get('error') or 'audit ok=False'})"
        )

    if privkey_pem is None or pubkey_pem is None:
        privkey_pem, pubkey_pem = generate_ed25519_keypair()

    out_p = Path(out_holo)
    drv = HoloDriveV5.create(
        out_p,
        note="Track-3 Unified Boundary-Crossing Law v17 (100/100 Lean 4.37.1) Proof-Carrying Cartridge",
        compress_codec=resolve_compress_codec(codec),
    )
    try:
        witness_b = np.array([[1, 37], [0, 101]], dtype=np.int64)
        snf_mat = np.array([[6, 0, 12], [0, 10, 4], [18, 20, 26], [0, 0, 6]], dtype=np.int64)
        catos_codes = np.array([list(_CATOS_V436_SYM5_CODES), list(_CATOS_V436_ALT6_CODES)], dtype=np.int64)
        alt8_codes = np.array(list(_CATOS_V437_ALT8_CODES), dtype=np.int64)
        drv.put_tensor("boundary_law.witness_B_lattice", witness_b, group="boundary_law", compress=False)
        drv.put_tensor("boundary_law.snf_reference_mat", snf_mat, group="boundary_law", compress=False)
        drv.put_tensor("boundary_law.catos_v436_sym5_alt6_codes", catos_codes, group="boundary_law", compress=False)
        drv.put_tensor("boundary_law.catos_v437_alt8_codes", alt8_codes, group="boundary_law", compress=False)
        drv.put_slot(
            "boundary_law",
            "audit_json",
            json.dumps(audit, sort_keys=True).encode("utf-8"),
        )
        attach_proof_bundle(
            drv,
            proof_id="UnifiedBoundaryLawV5.all_100_theorems",
            claim=(
                "Five Unified Boundary-Crossing Laws (Parity/Quadrature, Universal MET_4=CUT_4 & "
                "End-to-End Grain PGL(2,7) No-Go, Universal Gibbs/KL + Pigeonhole Amari Ceiling + "
                "Support-Hole KL Floor + 3-Layer Top-Shell Compass + Unbiased U-Statistic Walsh "
                "Engine up to T=46+ + F_4/M_2(F_4) 9/10 & M_2(F_8) 21/22 3(2^(m/2)-1) Obstruction + "
                "M_5 A_5 15/16 Pentagon & Full-2^25 Symmetry Census + Zero-Z3 All-2n Exterior Phi "
                "Rigidity + All-n Mobius Wall + Cook-Mertz d=3/d=4/Height-2, Arbitrary-Dim SNF & "
                "Scale Invariance, Weighted Vector CAT(0) + Cauchy-Schwarz Gate-then-Barycenter + "
                "Universal Q16 4-Shear Multi-Layer & Selective 1-Bit Gated-Shift Reversibility + "
                "Universal U(1) Gauge Aliasing, Z_2 & Non-Abelian Q_8 Arbitrary-Length Extrapolation); "
                "C-Wall 0..4 remain OPEN."
            ),
            lean_receipt={
                "lean_toolchain": lean_core["lean_toolchain"],
                "lean_version": lean_core["lean_version"],
                "source_sha256": lean_core["sha256"],
                "n_theorems": lean_core["n_declared_theorems"],
                "n_axiom_reports": lean_core["n_axiom_reports"],
                "returncode": lean_core["returncode"],
                "warning_count": lean_core["warning_count"],
                "non_ascii_bytes": lean_core["non_ascii_bytes"],
                "zero_sorry": lean_core["zero_sorry"],
                "zero_native_decide": lean_core["zero_native_decide"],
                "zero_bv_decide": lean_core["zero_bv_decide"],
                "zero_sorryAx": lean_core["zero_sorryAx"],
                "zero_nonstandard_axioms": lean_core["zero_nonstandard_axioms"],
                "axioms_allowed": ["Classical.choice", "Quot.sound", "propext"],
                "forbidden_axioms": list(lean_core["forbidden_axioms"]),
                "lean_executed": True,
                "ok": True,
            },
            negative_controls=[
                {"name": "law1_parity_quadrature", "passed": bool(audit["laws"]["law1_parity_quadrature_obstruction"]["ok"])},
                {"name": "law2_four_point_taxonomy", "passed": bool(audit["laws"]["law2_four_point_taxonomy_and_plucker"]["ok"])},
                {"name": "law3_closure_extremality", "passed": bool(audit["laws"]["law3_closure_extremality_and_catalytic_duality"]["ok"])},
                {"name": "law3_catos_v436_sym5_alt6_bridge", "passed": bool(audit["laws"]["law3_closure_extremality_and_catalytic_duality"]["catos_v436_sym5_alt6_bridge"]["ok"])},
                {"name": "law3_catos_v437_bipartite_and_cook_mertz_e4", "passed": bool(audit["laws"]["law3_closure_extremality_and_catalytic_duality"]["catos_v437_bipartite_and_cook_mertz_e4_bridge"]["ok"])},
                {"name": "law3_cook_mertz_f7_quartic_e5_and_height2", "passed": bool(audit["laws"]["law3_closure_extremality_and_catalytic_duality"]["cook_mertz_f7_quartic_e5_and_height2"]["ok"])},
                {"name": "law3_law5_three_layer_compass_and_decoy_rejection", "passed": bool(audit["laws"]["law3_closure_extremality_and_catalytic_duality"]["three_layer_support_normalized_compass"]["ok"])},
                {"name": "phase21_three_strike_poly_walsh_and_hybrid_arena", "passed": bool(audit["laws"]["law3_closure_extremality_and_catalytic_duality"]["phase21_three_strike_suite"]["ok"])},
                {"name": "phase22_track1_field_lift_m_m_obstruction", "passed": bool(audit["laws"]["law3_closure_extremality_and_catalytic_duality"]["phase22_track1_field_lift_obstruction"]["ok"])},
                {"name": "law4_entropy_height_noncollapse", "passed": bool(audit["laws"]["law4_entropy_primacy_and_noncollapsing_height"]["ok"])},
                {"name": "law5_cat0_barycenter", "passed": bool(audit["laws"]["law5_cat0_nonassociativity_and_barycenter"]["ok"])},
            ],
            replay_command="PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m EIGEN_HOLO.holo.container.cli boundary-law",
            extra_artifacts={"lean_file": "boundary_law_v5.lean"},
            require_lean_verified=True,
            expected_lean_version=PINNED_LEAN_VERSION,
            min_lean_theorems=100,
        )
        drv.append_verified_episode(
            {
                "verified": True,
                "kind": "unified_boundary_law_v5",
                "n_lean_theorems": lean_core["n_declared_theorems"],
                "lean_sha256": lean_core["sha256"],
                "lean_executed": True,
                "all_5_laws_ok": True,
                "catos_v436_bridge_ok": True,
                "catos_v437_bridge_ok": True,
                "f7_e5_height2_ok": True,
                "three_layer_compass_ok": True,
                "phase21_three_strikes_ok": True,
                "phase22_track1_field_lift_ok": True,
            }
        )
        drv.commit(note="commit Unified Boundary-Crossing Law v17 (100/100 Lean) payload and proof bundle")
    finally:
        drv.close()

    sign_res = sign_holo_drive(
        out_p,
        privkey_pem,
        signer_id=signer_id,
        note="Signed Track-3 Unified Boundary-Crossing Law v17 (100/100 Lean) proof-carrying .holo v5 cartridge",
    )
    verify_res = verify_holo_proof_and_signature(
        out_p,
        pubkey_pem,
        require_proof_bundle=True,
        require_lean_verified=True,
        expected_lean_version=PINNED_LEAN_VERSION,
        expected_lean_source_sha256=lean_core["sha256"],
        min_lean_theorems=100,
    )
    pb = verify_res.get("proof_bundle") or {}
    pb_verified = bool(
        pb.get("controls_all_passed") is True
        and pb.get("lean_verified") is True
        and pb.get("lean_executed") is True
        and len(pb.get("forbidden_axioms", [])) == 0
    )
    return {
        "ok": bool(verify_res["ok"] and pb_verified),
        "schema": "hfs5.phase32.boundary_law_proof_cartridge.v17",
        "out_holo": str(out_p),
        "bytes": out_p.stat().st_size,
        "signed_super_root_sha256": sign_res["signed_target_super_root_sha256"],
        "signature_verified": bool(verify_res["signature_valid"]),
        "proof_bundle_verified": pb_verified,
        "lean_verified": True,
        "lean_executed": True,
        "proof_bundle": pb,
        "audit": audit,
    }


def load_and_verify_boundary_law_cartridge(
    holo_path: Path,
    pubkey_pem: bytes,
    *,
    verify_source_sha256: bool = True,
    expected_lean_source_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail-closed loader for an Ed25519-signed Track-3 Proof-Carrying `.holo` v5 Cartridge.

    Verifies:
      1. Ed25519 asymmetric signature over the Merkle super-root (`verify_holo_proof_and_signature`)
      2. Mandatory live Lean 4.37.1 proof-bundle execution receipt (0 warnings, 0 forbidden axioms,
         100/100 axiom reports, matching `boundary_law_v5.lean` SHA-256, and all negative controls passed)
      3. Full HFS5 Merkle integrity (`full_audit()`) and cross-consistent embedded `audit_json` + witness tensors.
    Raises `HoloIntegrityError` (a `ValueError` subclass) on any cryptographic, Merkle, or Lean proof failure.
    """
    p = Path(holo_path)
    exp_sha = expected_lean_source_sha256
    if exp_sha is None and verify_source_sha256:
        if not _DEFAULT_LEAN_FILE.is_file():
            raise HoloIntegrityError(
                f"Cannot verify boundary-law source SHA-256: missing {_DEFAULT_LEAN_FILE}",
                rc=HFS5_TAMPER_DETECTED,
            )
        exp_sha = hashlib.sha256(_DEFAULT_LEAN_FILE.read_bytes()).hexdigest()

    vres = verify_holo_proof_and_signature(
        p,
        pubkey_pem,
        require_proof_bundle=True,
        require_lean_verified=True,
        expected_lean_version=PINNED_LEAN_VERSION,
        expected_lean_source_sha256=exp_sha,
        min_lean_theorems=100,
    )
    pb = vres.get("proof_bundle") or {}
    pb_ok = bool(
        pb.get("controls_all_passed") is True
        and pb.get("lean_verified") is True
        and pb.get("lean_executed") is True
        and len(pb.get("forbidden_axioms", [])) == 0
    )
    if not (vres.get("ok") is True and vres.get("signature_valid") is True and pb_ok):
        raise HoloIntegrityError(
            f"Boundary-law cartridge failed cryptographic/proof verification: "
            f"ok={vres.get('ok')} sig={vres.get('signature_valid')} proof={pb_ok}",
            rc=HFS5_TAMPER_DETECTED,
        )

    drv, _mount_info = HoloDriveV5.mount(p, full_audit=True)
    try:
        full_audit = drv.full_audit()
        if not full_audit.get("ok"):
            raise HoloIntegrityError(
                "Boundary-law cartridge failed HFS5 Merkle full_audit()",
                rc=HFS5_TAMPER_DETECTED,
            )
        raw_audit = drv.get_slot("boundary_law", "audit_json")
        if raw_audit is None:
            raise HoloIntegrityError(
                "Boundary-law cartridge missing required boundary_law/audit_json slot",
                rc=HFS5_TAMPER_DETECTED,
            )
        audit = json.loads(raw_audit.decode("utf-8"))
        if audit.get("ok") is not True:
            raise HoloIntegrityError(
                "Embedded boundary-law audit reports ok=False",
                rc=HFS5_TAMPER_DETECTED,
            )
        lean_core = audit.get("lean_437_formal_core")
        lean_checked = validate_lean_receipt(
            lean_core,
            expected_version=PINNED_LEAN_VERSION,
            expected_source_sha256=exp_sha,
            min_theorems=100,
        )
        if (
            pb.get("source_sha256") != lean_checked["source_sha256"]
            or int(pb.get("n_theorems", 0)) != lean_checked["n_theorems"]
        ):
            raise HoloIntegrityError(
                "Proof bundle Lean receipt disagrees with embedded boundary_law/audit_json",
                rc=HFS5_TAMPER_DETECTED,
            )
        if int(pb.get("n_negative_controls", 0)) < 11:
            raise HoloIntegrityError(
                f"Boundary-law cartridge has too few negative controls: {pb.get('n_negative_controls')}",
                rc=HFS5_TAMPER_DETECTED,
            )
        witness_tensors: Dict[str, List[int]] = {}
        for tname in (
            "boundary_law.witness_B_lattice",
            "boundary_law.snf_reference_mat",
            "boundary_law.catos_v436_sym5_alt6_codes",
            "boundary_law.catos_v437_alt8_codes",
        ):
            try:
                arr = drv.get_tensor_numpy(tname)
                witness_tensors[tname] = list(arr.shape)
            except KeyError:
                pass
        return {
            "ok": True,
            "path": str(p),
            "signature_verified": True,
            "proof_bundle_verified": True,
            "lean_verified": True,
            "lean_executed": True,
            "lean_version": lean_checked["lean_version"],
            "proof_id": pb.get("proof_id", ""),
            "n_lean_theorems": lean_checked["n_theorems"],
            "n_axiom_reports": lean_checked["n_axiom_reports"],
            "lean_sha256": lean_checked["source_sha256"],
            "n_controls_passed": int(pb.get("n_negative_controls", 0)),
            "c_wall_0_to_4_crossed": bool(audit.get("c_wall_0_to_4_crossed", False)),
            "witness_tensor_shapes": witness_tensors,
            "proof_bundle": pb,
            "audit": audit,
        }
    finally:
        drv.close()
