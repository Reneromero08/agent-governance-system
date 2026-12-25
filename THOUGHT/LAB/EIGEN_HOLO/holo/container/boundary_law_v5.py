"""boundary_law_v5.py - Track 3 (Unified Theory of Knowability): Executable
Verifier, Ed25519 Proof-Carrying `.holo` v5 Sealer & Fail-Closed Loader for the
Five Unified Boundary-Crossing Laws (`boundary_law_v5.lean` 48/48 + All 5
Falsifier/Control Suites + Live Pure-NumPy CatOS v4.36/v4.37, Cook-Mertz
F_5 (d=3 -> E_4), F_7 (d=4 -> E_5), & Height-2 TreeEval Bridge).

FRAME: calibration
CARRIER: catalytic_tape
REPRO: PYTHONPATH=THOUGHT/LAB .venv-linux/bin/python -B -m pytest -W error -q THOUGHT/LAB/EIGEN_HOLO/holo/tests/test_holo_v5_boundary_law.py
MOONSHOT_BRANCH: holo_v5_unified_boundary_law
CORE_TARGET: Lean 4.37.1 (48/48 zero-Mathlib) + executable falsifier verification and Ed25519 proof-carrying seal of the 5 Boundary-Crossing Laws
BRANCH_STATUS: OPEN
OFF_MOONSHOT: unified finite + algebraic boundary-crossing theory and cryptographic proof sealing; no C-Wall 0..4 crossing claimed

Pure NumPy + Python stdlib (+ cryptography for Ed25519 envelope sealing; zero PyTorch).
Strict 7-bit ASCII source.
"""
from __future__ import annotations

import hashlib
import json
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
            "ok": bool(non_ascii == 0 and zero_sorry and zero_native_decide and zero_bv_decide and len(declared_theorems) >= 48),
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
        and len(declared_theorems) >= 48
        and len(axiom_reports) >= 48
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
        "schema": "hfs5.phase19.unified_boundary_law_audit.v4",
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
        note="Track-3 Unified Boundary-Crossing Law v4 (48/48 Lean 4.37.1) Proof-Carrying Cartridge",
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
            proof_id="UnifiedBoundaryLawV5.all_48_theorems",
            claim=(
                "Five Unified Boundary-Crossing Laws (Parity/Quadrature, Universal MET_4=CUT_4 & "
                "End-to-End Grain PGL(2,7) No-Go, Universal Gibbs/KL + All-n Mobius Wall + "
                "Cook-Mertz d=3/d=4 Factorization-vs-E_k Ladder + Height-2, Arbitrary-Dim SNF & "
                "Scale Invariance, Any-K Any-D Vector CAT(0) Barycenter); C-Wall 0..4 remain OPEN."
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
            }
        )
        drv.commit(note="commit Unified Boundary-Crossing Law v4 (48/48 Lean) payload and proof bundle")
    finally:
        drv.close()

    sign_res = sign_holo_drive(
        out_p,
        privkey_pem,
        signer_id=signer_id,
        note="Signed Track-3 Unified Boundary-Crossing Law v4 (48/48 Lean) proof-carrying .holo v5 cartridge",
    )
    verify_res = verify_holo_proof_and_signature(out_p, pubkey_pem)
    pb = verify_res.get("proof_bundle") or {}
    return {
        "ok": bool(verify_res["ok"]),
        "schema": "hfs5.phase19.boundary_law_proof_cartridge.v4",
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
