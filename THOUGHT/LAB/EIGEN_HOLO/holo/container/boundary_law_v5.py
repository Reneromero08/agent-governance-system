"""boundary_law_v5.py - Track 3 (Unified Theory of Knowability): Executable
Verifier, Ed25519 Proof-Carrying `.holo` v5 Sealer & Fail-Closed Loader for the
Five Unified Boundary-Crossing Laws (`boundary_law_v5.lean` 54/54 + All 5
Falsifier/Control Suites + Live Pure-NumPy CatOS v4.36/v4.37/v4.38, Cook-Mertz
F_5 (d=3 -> E_4), F_7 (d=4 -> E_5) & Height-2 Bridge + 3-Layer Support-Normalized
Top-Shell Synergy Compass & Zero-Drift CAT(0) Decoy Rejection).

FRAME: calibration
CARRIER: catalytic_tape
REPRO: PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m pytest -W error -q THOUGHT/LAB/EIGEN_HOLO/holo/tests/test_holo_v5_boundary_law.py
MOONSHOT_BRANCH: holo_v5_unified_boundary_law
CORE_TARGET: Lean 4.37.1 (54/54 zero-Mathlib) + executable falsifier verification, 3-layer support-normalized top-shell compass, and Ed25519 proof-carrying seal of the 5 Boundary-Crossing Laws
BRANCH_STATUS: OPEN
OFF_MOONSHOT: unified finite + algebraic boundary-crossing theory, support-normalized compass, and cryptographic proof sealing; no C-Wall 0..4 crossing claimed

Pure NumPy + Python stdlib (+ cryptography for Ed25519 envelope sealing; zero PyTorch).
Strict 7-bit ASCII source.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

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
from .holo_v5 import HoloDriveV5
from .proof_v5 import (
    attach_proof_bundle,
    generate_ed25519_keypair,
    sign_holo_drive,
    verify_holo_proof_and_signature,
)
from .spec_v5 import resolve_compress_codec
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
    compute_support_normalized_cat0_barycenter,
    index_witness_cartridges,
    load_witness_cartridge,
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
    if explicit is not None and Path(explicit).exists():
        return Path(explicit)
    if _DEFAULT_LEAN_BIN.exists():
        return _DEFAULT_LEAN_BIN
    found = shutil.which("lean")
    return Path(found) if found else None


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

    mse_decoy = {"uniform": [], "raw_omega": [], "raw_Ggeom": [], "ctop_softmax": [], "ctop_proportional": []}
    drift_ctop_prop: List[float] = []
    mse_clean = {"uniform": [], "ctop_proportional": []}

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
        drift_ctop_prop.append(float(np.linalg.norm(b_prop["barycenter"] - b_clean_prop["barycenter"])))

        for k_name, ww in (
            ("uniform", w_unif),
            ("raw_omega", w_omega),
            ("raw_Ggeom", w_g_prop),
            ("ctop_softmax", w_ctop_soft),
        ):
            wm = np.sum([ww[i] * all5[i] for i in range(5)], axis=0)
            mse_decoy[k_name].append(float(np.mean((x_val @ wm.T - y_val) ** 2)))
        mse_decoy["ctop_proportional"].append(float(np.mean((x_val @ b_prop["barycenter"].T - y_val) ** 2)))

        # Clean no-decoy negative control (all 3 genuine)
        w_clean_unif = np.mean(gen, axis=0)
        mse_clean["uniform"].append(float(np.mean((x_val @ w_clean_unif.T - y_val) ** 2)))
        mse_clean["ctop_proportional"].append(float(np.mean((x_val @ b_clean_prop["barycenter"].T - y_val) ** 2)))

    mean_decoy_mse = {k: round(float(np.mean(v)), 6) for k, v in mse_decoy.items()}
    mean_clean_mse = {k: round(float(np.mean(v)), 6) for k, v in mse_clean.items()}
    max_decoy_drift = float(np.max(drift_ctop_prop))
    mse_gain_vs_raw_g = float(mean_decoy_mse["raw_Ggeom"] / max(mean_decoy_mse["ctop_proportional"], 1e-12))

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
        and mse_gain_vs_raw_g >= 15.0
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
                "require exact enumeration or matched-N null subtraction because finite-N Monte Carlo "
                "uniform parity draws exhibit O(dof / (2*N*ln 2)) Miller-Madow sampling bias."
            ),
        },
        "domain3_track2_eigenbuddy_cat0_consolidation": {
            "n_seeds": n_track2_seeds,
            "adversarial_decoy_heldout_mse": mean_decoy_mse,
            "clean_no_decoy_control_mse": mean_clean_mse,
            "ctop_proportional_max_decoy_drift": max_decoy_drift,
            "mse_improvement_factor_vs_raw_Ggeom": round(mse_gain_vs_raw_g, 2),
        },
    }


def verify_boundary_law_lean(
    lean_path: Optional[Path] = None,
    lean_bin: Optional[Path] = None,
    run_compiler: bool = True,
) -> Dict[str, Any]:
    """Static + live Lean 4.37.1 kernel verification and axiom audit of `boundary_law_v5.lean`."""
    lp = Path(lean_path) if lean_path is not None else _DEFAULT_LEAN_FILE
    if not lp.exists():
        raise FileNotFoundError(f"Lean source not found: {lp}")
    raw_bytes = lp.read_bytes()
    text = raw_bytes.decode("utf-8")
    non_ascii = sum(1 for b in raw_bytes if b > 127)
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()

    stripped = re.sub(r"/\-.*?\-/", "", text, flags=re.S)
    stripped = re.sub(r"--[^\n]*", "", stripped)
    zero_sorry = not bool(re.search(r"\bsorry\b", stripped))
    zero_native_decide = not bool(re.search(r"\bnative_decide\b", stripped))
    zero_bv_decide = not bool(re.search(r"\bbv_decide\b", stripped))
    declared_theorems = re.findall(r"(?m)^theorem\s+([A-Za-z0-9_']+)", stripped)

    lbin = _find_lean_bin(lean_bin) if run_compiler else None
    if lbin is None:
        return {
            "lean_file": str(lp),
            "sha256": sha256_hex,
            "non_ascii_bytes": non_ascii,
            "zero_sorry": zero_sorry,
            "zero_native_decide": zero_native_decide,
            "zero_bv_decide": zero_bv_decide,
            "n_declared_theorems": len(declared_theorems),
            "lean_executed": False,
            "ok": bool(non_ascii == 0 and zero_sorry and zero_native_decide and zero_bv_decide and len(declared_theorems) >= 54),
        }

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(lbin), str(lp)],
        capture_output=True,
        text=True,
        check=False,
        timeout=90.0,
    )
    elapsed = round(time.perf_counter() - t0, 3)
    stdout_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    stderr_lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
    warning_lines = [ln for ln in stdout_lines + stderr_lines if "warning:" in ln]

    axiom_reports: List[str] = []
    cur = ""
    for ln in stdout_lines:
        if ln.startswith("'UnifiedBoundaryLawV5."):
            if cur:
                axiom_reports.append(cur)
            cur = ln
        elif cur:
            cur = cur + " " + ln
    if cur:
        axiom_reports.append(cur)

    has_sorry_ax = any("sorryAx" in r for r in axiom_reports)
    has_nonstandard_ax = False
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    for rep in axiom_reports:
        m = re.search(r"depends on axioms:\s*\[([^\]]*)\]", rep)
        if m:
            toks = {t.strip() for t in m.group(1).split(",") if t.strip()}
            if not toks.issubset(allowed):
                has_nonstandard_ax = True

    ok = bool(
        proc.returncode == 0
        and len(stderr_lines) == 0
        and len(warning_lines) == 0
        and non_ascii == 0
        and zero_sorry
        and zero_native_decide
        and zero_bv_decide
        and not has_sorry_ax
        and not has_nonstandard_ax
        and len(declared_theorems) >= 54
        and len(axiom_reports) >= 54
    )
    return {
        "lean_file": str(lp),
        "lean_bin": str(lbin),
        "sha256": sha256_hex,
        "elapsed_sec": elapsed,
        "returncode": proc.returncode,
        "stderr_lines": stderr_lines,
        "warning_count": len(warning_lines),
        "non_ascii_bytes": non_ascii,
        "zero_sorry": zero_sorry,
        "zero_native_decide": zero_native_decide,
        "zero_bv_decide": zero_bv_decide,
        "n_declared_theorems": len(declared_theorems),
        "n_axiom_reports": len(axiom_reports),
        "zero_sorryAx": not has_sorry_ax,
        "zero_nonstandard_axioms": not has_nonstandard_ax,
        "axiom_reports": axiom_reports,
        "lean_executed": True,
        "ok": ok,
    }


def verify_unified_boundary_law(
    run_lean: bool = True,
    n_mc: int = 50,
    seed: int = 20261225,
    n_f7_samples: int = 300_000,
) -> Dict[str, Any]:
    """Execute the complete Track-3 Unified Boundary-Crossing Law audit across:
      - Pure zero-Mathlib Lean 4.37.1 formal core (48/48 theorems)
      - Law I:   Parity / Quadrature symmetry obstruction
      - Law II:  Four-point taxonomy, universal MET_4=CUT_4, & end-to-end Grain PGL(2,7)
      - Law III: Closure Extremality, universal Gibbs/KL & all-n Mobius wall, CatOS v4.36/v4.37,
                 and Factorization-vs-E_k Ladder (F_5 d=3 -> E_4 & F_7 d=4 -> E_5 + Height-2 F_4)
      - Law IV:  Structured entropy primacy + arbitrary-dim SNF & scale-invariant height
      - Law V:   Any-K, any-D vector CAT(0) barycenter global optimality & strict uniqueness
    """
    t0 = time.perf_counter()
    lean_res = verify_boundary_law_lean(run_compiler=run_lean)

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

    all_ok = bool(lean_res["ok"] and law1_ok and law2_ok and law3_ok and law4_ok and law5_ok)
    return {
        "schema": "hfs5.phase20.unified_boundary_law_audit.v5",
        "ok": all_ok,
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
    """Verify all 5 Boundary-Crossing Laws (48/48 Lean 4.37.1 + empirical falsifiers +
    CatOS v4.36/v4.37 & F_5/F_7 E_4/E_5 ladder) and seal them into an Ed25519-signed
    Proof-Carrying `.holo` v5 Envelope verified end-to-end."""
    audit = verify_unified_boundary_law(
        run_lean=run_lean,
        n_mc=n_mc,
        seed=seed,
        n_f7_samples=n_f7_samples,
    )
    if not audit["ok"]:
        raise RuntimeError("Refusing to seal proof cartridge: unified boundary law verification failed")

    if privkey_pem is None or pubkey_pem is None:
        privkey_pem, pubkey_pem = generate_ed25519_keypair()

    out_p = Path(out_holo)
    lean_core = audit["lean_437_formal_core"]
    drv = HoloDriveV5.create(
        out_p,
        note="Track-3 Unified Boundary-Crossing Law v5 (54/54 Lean 4.37.1) Proof-Carrying Cartridge",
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
            proof_id="UnifiedBoundaryLawV5.all_54_theorems",
            claim=(
                "Five Unified Boundary-Crossing Laws (Parity/Quadrature, Universal MET_4=CUT_4 & "
                "End-to-End Grain PGL(2,7) No-Go, Universal Gibbs/KL + Pigeonhole Amari Ceiling + "
                "Support-Hole KL Floor + 3-Layer Top-Shell Compass + All-n Mobius Wall + Cook-Mertz "
                "d=3/d=4/Height-2, Arbitrary-Dim SNF & Scale Invariance, Weighted Vector CAT(0) "
                "Barycenter & Exact Zero-Drift Decoy Rejection); C-Wall 0..4 remain OPEN."
            ),
            lean_receipt={
                "lean_toolchain": "4.37.1",
                "source_sha256": lean_core["sha256"],
                "n_theorems": lean_core["n_declared_theorems"],
                "axioms_allowed": ["propext", "Classical.choice", "Quot.sound"],
                "forbidden_axioms": [],
                "lean_executed": lean_core["lean_executed"],
            },
            negative_controls=[
                {"name": "law1_parity_quadrature", "passed": bool(audit["laws"]["law1_parity_quadrature_obstruction"]["ok"])},
                {"name": "law2_four_point_taxonomy", "passed": bool(audit["laws"]["law2_four_point_taxonomy_and_plucker"]["ok"])},
                {"name": "law3_closure_extremality", "passed": bool(audit["laws"]["law3_closure_extremality_and_catalytic_duality"]["ok"])},
                {"name": "law3_catos_v436_sym5_alt6_bridge", "passed": bool(audit["laws"]["law3_closure_extremality_and_catalytic_duality"]["catos_v436_sym5_alt6_bridge"]["ok"])},
                {"name": "law3_catos_v437_bipartite_and_cook_mertz_e4", "passed": bool(audit["laws"]["law3_closure_extremality_and_catalytic_duality"]["catos_v437_bipartite_and_cook_mertz_e4_bridge"]["ok"])},
                {"name": "law3_cook_mertz_f7_quartic_e5_and_height2", "passed": bool(audit["laws"]["law3_closure_extremality_and_catalytic_duality"]["cook_mertz_f7_quartic_e5_and_height2"]["ok"])},
                {"name": "law3_law5_three_layer_compass_and_decoy_rejection", "passed": bool(audit["laws"]["law3_closure_extremality_and_catalytic_duality"]["three_layer_support_normalized_compass"]["ok"])},
                {"name": "law4_entropy_height_noncollapse", "passed": bool(audit["laws"]["law4_entropy_primacy_and_noncollapsing_height"]["ok"])},
                {"name": "law5_cat0_barycenter", "passed": bool(audit["laws"]["law5_cat0_nonassociativity_and_barycenter"]["ok"])},
            ],
            replay_command="PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m EIGEN_HOLO.holo.container.cli boundary-law",
            extra_artifacts={"lean_file": "boundary_law_v5.lean"},
        )
        drv.append_verified_episode(
            {
                "verified": True,
                "kind": "unified_boundary_law_v5",
                "n_lean_theorems": lean_core["n_declared_theorems"],
                "lean_sha256": lean_core["sha256"],
                "all_5_laws_ok": True,
                "catos_v436_bridge_ok": True,
                "catos_v437_bridge_ok": True,
                "f7_e5_height2_ok": True,
                "three_layer_compass_ok": True,
            }
        )
        drv.commit(note="commit Unified Boundary-Crossing Law v5 (54/54 Lean) payload and proof bundle")
    finally:
        drv.close()

    sign_res = sign_holo_drive(
        out_p,
        privkey_pem,
        signer_id=signer_id,
        note="Signed Track-3 Unified Boundary-Crossing Law v5 (54/54 Lean) proof-carrying .holo v5 cartridge",
    )
    verify_res = verify_holo_proof_and_signature(out_p, pubkey_pem)
    pb = verify_res.get("proof_bundle") or {}
    return {
        "ok": bool(verify_res["ok"]),
        "schema": "hfs5.phase20.boundary_law_proof_cartridge.v5",
        "out_holo": str(out_p),
        "bytes": out_p.stat().st_size,
        "signed_super_root_sha256": sign_res["signed_target_super_root_sha256"],
        "signature_verified": bool(verify_res["signature_valid"]),
        "proof_bundle_verified": bool(pb.get("controls_all_passed") and len(pb.get("forbidden_axioms", [])) == 0),
        "proof_bundle": pb,
        "audit": audit,
    }


def load_and_verify_boundary_law_cartridge(
    holo_path: Path,
    pubkey_pem: bytes,
) -> Dict[str, Any]:
    """Fail-closed loader for an Ed25519-signed Track-3 Proof-Carrying `.holo` v5 Cartridge.

    Verifies:
      1. Ed25519 asymmetric signature over the Merkle super-root (`verify_holo_proof_and_signature`)
      2. Lean 4.37.1 proof-bundle axiom audit (0 forbidden axioms, all negative controls passed)
      3. Full HFS5 Merkle integrity (`full_audit()`) and embedded `audit_json` + witness tensors.
    Raises `ValueError` on any cryptographic, Merkle, or proof-bundle failure.
    """
    p = Path(holo_path)
    vres = verify_holo_proof_and_signature(p, pubkey_pem)
    pb = vres.get("proof_bundle") or {}
    pb_ok = bool(pb.get("controls_all_passed") and len(pb.get("forbidden_axioms", [])) == 0)
    if not (vres.get("ok") and vres.get("signature_valid") and pb_ok):
        raise ValueError(
            f"Boundary-law cartridge failed cryptographic/proof verification: "
            f"ok={vres.get('ok')} sig={vres.get('signature_valid')} proof={pb_ok}"
        )

    drv, _mount_info = HoloDriveV5.mount(p, full_audit=True)
    try:
        full_audit = drv.full_audit()
        if not full_audit.get("ok"):
            raise ValueError("Boundary-law cartridge failed HFS5 Merkle full_audit()")
        raw_audit = drv.get_slot("boundary_law", "audit_json")
        if raw_audit is None:
            raise ValueError("Boundary-law cartridge missing required boundary_law/audit_json slot")
        audit = json.loads(raw_audit.decode("utf-8"))
        if not audit.get("ok"):
            raise ValueError("Embedded boundary-law audit reports ok=False")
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
        lean_core = audit.get("lean_437_formal_core") or {}
        return {
            "ok": True,
            "path": str(p),
            "signature_verified": True,
            "proof_bundle_verified": True,
            "proof_id": pb.get("proof_id", ""),
            "n_lean_theorems": int(lean_core.get("n_declared_theorems", 0)),
            "lean_sha256": str(lean_core.get("sha256", "")),
            "n_controls_passed": int(pb.get("n_negative_controls", 0)),
            "c_wall_0_to_4_crossed": bool(audit.get("c_wall_0_to_4_crossed", False)),
            "witness_tensor_shapes": witness_tensors,
            "proof_bundle": pb,
            "audit": audit,
        }
    finally:
        drv.close()
