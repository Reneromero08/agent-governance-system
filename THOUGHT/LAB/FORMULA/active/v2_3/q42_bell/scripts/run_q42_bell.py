#!/usr/bin/env python3
"""Stage 4/6 verification script for Q42 (q42_bell, prediction P-012).

Implements exact CHSH / Horodecki observables, the parametric orthogonal X/Z
CSS majority-vote logical channel (Df in {0, 1, 2, 3}, d = 2*Df + 1), exact
[[5,1,3]] Laflamme and [[9,1,3]] Shor stabilizer Bell-pair channels (both
combinatorial/factorized enumeration and direct full density-matrix syndrome
projection cross-checks at p = 0.05), low-noise OLS scaling, bisected p_crit,
fixed p = 0.05 R-QEC-02 and SIGMA-QEC-01 metrics, and exact separable/product
classical controls (C2).

Post-Stage-6 scope-boundary diagnostics (added transparently in response to
Refuters A and B without altering any P-012 falsifier):
  - Quantum Singleton / Hamming bounds and depolarizing no-cloning /
    entanglement-breaking / PPT-separability thresholds vs toy CSS p_crit.
  - Genuine CSS code Steane [[7,1,3]] (full 4^7 = 16,384 enumeration) and
    generalized [[d^2, 1, d]] Shor CSS family (d = 1, 3, 5, 7, 9).
  - Crossover noise p* where real codes fall below unprotected Df = 0.
  - Marginal fidelity F_marg = 1 - p_L vs Bell entanglement fidelity
    F_ent = (1 - p_L)^2, CSS Df=0 total error vs isotropic depolarizing.
  - Variance decomposition and Simpson's paradox check in pooled_adj_ols.
  - SIGMA-QEC-01 linear drift across p in [0.001, 0.05].
  - Non-hollow chain verification distinguishing q07->q42 (sigma=1/2) from
    q25->q07->q42 (sigma=1/16).

When q42_bell.mechanism.json is present in the question directory, this script
seals results/evidence_q42.json via FormalGen
certify_mechanism_with_evidence(...) chained to Q7's verified receipt hash,
using direct numerical NumericalTestSpec assertions (zero boolean-collapsed
1.0 == 1.0 tests).
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy import optimize, stats

# ----------------------------------------------------------------- constants
SCRIPT_PATH = Path(__file__).resolve()
QDIR = SCRIPT_PATH.parents[1]
V23_ROOT = QDIR.parent
LAB_ROOT = V23_ROOT.parents[2]  # THOUGHT/LAB
RESULTS_DIR = QDIR / "results"
METRICS_PATH = RESULTS_DIR / "q42_metrics.json"
MECHANISM_PATH = QDIR / "q42_bell.mechanism.json"
EVIDENCE_PATH = RESULTS_DIR / "evidence_q42.json"

Q7_RECEIPT_HASH = "87e0065e63aa168a6c0a3b7c0195ba60fe6f5f667d0cfb030d3f34155f6474a0"

DF_VALUES = (0, 1, 2, 3)
P_LOW_GRID = tuple(float(x) for x in np.geomspace(0.005, 0.05, 10))
P_CONTROL_GRID = (0.0, 0.005, 0.01, 0.05, 0.10, 0.20)
P_CONTROL_EXT_GRID = (0.0, 0.005, 0.01, 0.05, 0.10, 0.20, 0.50, 0.75, 1.0)
P_FIXED = 0.05

# Single-qubit Pauli matrices (exact complex128)
I2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
PAULI_LIST = (I2, X2, Y2, Z2)
PAULI_XYZ = (X2, Y2, Z2)

# Canonical CHSH operator maximizing |Phi+> = (|00> + |11>) / sqrt(2)
B_CHSH_CANON = math.sqrt(2.0) * (np.kron(Z2, Z2) + np.kron(X2, X2))

# Bell and classical basis states
PHI_PLUS = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
KET_00 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
KET_11 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.complex128)

RHO_PHI_PLUS = np.outer(PHI_PLUS, PHI_PLUS.conj())
RHO_SEP = 0.5 * (np.outer(KET_00, KET_00.conj()) + np.outer(KET_11, KET_11.conj()))
RHO_PROD = np.outer(KET_00, KET_00.conj())


# ----------------------------------------------------------- matrix utilities
def kron_all(mats: Sequence[np.ndarray]) -> np.ndarray:
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def validate_density_matrix(rho: np.ndarray, tol: float = 1e-10) -> Dict[str, float]:
    """Validate 4x4 Hermitian PSD trace-1 density matrix."""
    if rho.shape != (4, 4):
        raise ValueError(f"Expected 4x4 density matrix, got {rho.shape}")
    herm_err = float(np.max(np.abs(rho - rho.conj().T)))
    tr_err = float(abs(np.trace(rho) - 1.0))
    eigvals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    min_eig = float(np.min(eigvals))
    if herm_err > tol or tr_err > tol or min_eig < -tol:
        raise ValueError(
            f"Invalid density matrix: herm_err={herm_err:.3e}, "
            f"tr_err={tr_err:.3e}, min_eig={min_eig:.3e}"
        )
    return {"herm_err": herm_err, "tr_err": tr_err, "min_eig": min_eig}


def chsh_observables(rho: np.ndarray) -> Dict[str, Any]:
    """Exact Horodecki S_max and canonical S_canon for a 2-qubit density matrix."""
    dm_diag = validate_density_matrix(rho)
    t_mat = np.zeros((3, 3), dtype=np.float64)
    for i, si in enumerate(PAULI_XYZ):
        for j, sj in enumerate(PAULI_XYZ):
            t_mat[i, j] = float(np.real(np.trace(rho @ np.kron(si, sj))))
    u_vals = np.linalg.eigvalsh(t_mat.T @ t_mat)
    u_sorted = np.sort(np.maximum(0.0, u_vals))[::-1]
    s_max = 2.0 * math.sqrt(float(u_sorted[0] + u_sorted[1]))
    s_canon = float(np.real(np.trace(rho @ B_CHSH_CANON)))
    s_canon_from_t = math.sqrt(2.0) * (float(t_mat[2, 2]) + float(t_mat[0, 0]))
    if abs(s_canon - s_canon_from_t) > 1e-12:
        raise AssertionError(f"S_canon mismatch: {s_canon} vs {s_canon_from_t}")
    return {
        "S_max": s_max,
        "S_canon": s_canon,
        "T_xx": float(t_mat[0, 0]),
        "T_yy": float(t_mat[1, 1]),
        "T_zz": float(t_mat[2, 2]),
        "T_max_offdiag": float(np.max(np.abs(t_mat - np.diag(np.diag(t_mat))))),
        "u_sorted": [float(v) for v in u_sorted],
        "dm_min_eig": dm_diag["min_eig"],
        "dm_tr_err": dm_diag["tr_err"],
        "dm_herm_err": dm_diag["herm_err"],
    }


def apply_pauli_channel_qubit0(rho: np.ndarray, probs: Tuple[float, float, float, float]) -> np.ndarray:
    """Apply logical Pauli channel (p_I, p_X, p_Y, p_Z) on qubit 0 of a 2-qubit state."""
    out = np.zeros_like(rho)
    for prob, op in zip(probs, PAULI_LIST):
        if prob == 0.0:
            continue
        k = np.kron(op, I2)
        out += prob * (k @ rho @ k.conj().T)
    return out


def apply_pauli_channel_both(rho: np.ndarray, probs: Tuple[float, float, float, float]) -> np.ndarray:
    """Apply identical logical Pauli channel independently to both qubits (diagnostic)."""
    out = apply_pauli_channel_qubit0(rho, probs)
    out2 = np.zeros_like(rho)
    for prob, op in zip(probs, PAULI_LIST):
        if prob == 0.0:
            continue
        k = np.kron(I2, op)
        out2 += prob * (k @ out @ k.conj().T)
    return out2


def apply_single_qubit_depolarizing_n(
    rho: np.ndarray,
    n_total_qubits: int,
    target_qubit: int,
    p: float,
) -> np.ndarray:
    """Apply single-qubit depolarizing noise p on target_qubit of an n-qubit density matrix."""
    if p == 0.0:
        return rho.copy()
    dim = 1 << n_total_qubits
    left = 1 << target_qubit
    right = dim >> (target_qubit + 1)
    r6 = rho.reshape((left, 2, right, left, 2, right))
    out = (1.0 - p) * r6
    w = p / 3.0
    x_term = r6[:, ::-1, :, :, ::-1, :]
    z_term = r6.copy()
    z_term[:, 0, :, :, 1, :] *= -1.0
    z_term[:, 1, :, :, 0, :] *= -1.0
    y_term = np.empty_like(r6)
    y_term[:, 0, :, :, 0, :] = r6[:, 1, :, :, 1, :]
    y_term[:, 1, :, :, 1, :] = r6[:, 0, :, :, 0, :]
    y_term[:, 0, :, :, 1, :] = -r6[:, 1, :, :, 0, :]
    y_term[:, 1, :, :, 0, :] = -r6[:, 0, :, :, 1, :]
    return (out + w * (x_term + y_term + z_term)).reshape((dim, dim))


def pauli_symplectic_from_str(s: str) -> Tuple[int, int]:
    """Convert Pauli string to symplectic bitmasks (x_mask, z_mask), MSB = qubit 0."""
    x_mask = 0
    z_mask = 0
    for ch in s:
        x_mask <<= 1
        z_mask <<= 1
        if ch in ("X", "Y"):
            x_mask |= 1
        if ch in ("Z", "Y"):
            z_mask |= 1
    return x_mask, z_mask


def pauli_anticommutes(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    """Return 1 if symplectic Paulis a and b anticommute, else 0."""
    return ((a[0] & b[1]) ^ (a[1] & b[0])).bit_count() & 1


def apply_pauli_str_to_state(x_mask: int, z_mask: int, vec: np.ndarray, n_qubits: int) -> np.ndarray:
    """Apply Hermitian Pauli product (with phase i^{x dot z}) to a statevector."""
    idx = np.arange(1 << n_qubits, dtype=np.int64)
    perm = idx ^ x_mask
    z_bits = idx & z_mask
    parity = np.zeros_like(idx)
    tmp = z_bits.copy()
    while np.any(tmp):
        parity ^= tmp & 1
        tmp >>= 1
    sign = np.where(parity == 0, 1.0, -1.0).astype(np.complex128)
    y_count = (x_mask & z_mask).bit_count()
    phase = (1.0j) ** (y_count % 4)
    out = np.empty_like(vec)
    out[perm] = phase * sign * vec
    return out


# -------------------------------------------- 1. parametric orthogonal X/Z CSS
def css_logical_error_rate(p: float, df: int) -> float:
    """Exact majority-vote logical flip rate p_L(p, t) for q = 2*p/3, d = 2*t + 1.

    NOTE: This parametric surrogate treats X and Z as independent (2*Df+1)-qubit
    majority votes and violates the Quantum Singleton bound n >= 4*Df+1 and
    Quantum Hamming bound for every Df >= 1.
    """
    q = 2.0 * p / 3.0
    n = 2 * df + 1
    return float(
        sum(
            math.comb(n, k) * (q ** k) * ((1.0 - q) ** (n - k))
            for k in range(df + 1, n + 1)
        )
    )


def css_logical_error_rate_exact(p_frac: Fraction, df: int) -> Fraction:
    """Exact rational majority-vote logical flip rate p_L(p, t)."""
    q = Fraction(2, 3) * p_frac
    n = 2 * df + 1
    total = Fraction(0)
    for k in range(df + 1, n + 1):
        total += math.comb(n, k) * (q ** k) * ((1 - q) ** (n - k))
    return total


def css_pauli_probs(p: float, df: int) -> Tuple[float, float, float, float]:
    """Independent X and Z logical flips with probability p_L."""
    pl = css_logical_error_rate(p, df)
    return ((1.0 - pl) ** 2, pl * (1.0 - pl), pl * pl, pl * (1.0 - pl))


def css_bell_density_matrix(p: float, df: int) -> np.ndarray:
    """Exact 4x4 Bell density matrix for orthogonal X/Z CSS surrogate channel."""
    pl = css_logical_error_rate(p, df)
    t_xx = 1.0 - 2.0 * pl
    t_zz = 1.0 - 2.0 * pl
    t_yy = -((1.0 - 2.0 * pl) ** 2)
    rho_t = 0.25 * (
        np.kron(I2, I2)
        + t_xx * np.kron(X2, X2)
        + t_yy * np.kron(Y2, Y2)
        + t_zz * np.kron(Z2, Z2)
    )
    rho_k = apply_pauli_channel_qubit0(RHO_PHI_PLUS, css_pauli_probs(p, df))
    if float(np.max(np.abs(rho_t - rho_k))) > 1e-14:
        raise AssertionError("CSS tensor and Kraus density matrices disagree")
    return rho_t


def css_bell_chsh(p: float, df: int) -> Dict[str, Any]:
    return chsh_observables(css_bell_density_matrix(p, df))


# -------------------------------------------- 2. exact [[5,1,3]] Laflamme code
class Code513:
    """Exact [[5,1,3]] perfect stabilizer code (d=3, Df=1)."""

    GEN_STRS = ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")
    XL_STR = "XXXXX"
    ZL_STR = "ZZZZZ"

    def __init__(self) -> None:
        self.gens = [pauli_symplectic_from_str(g) for g in self.GEN_STRS]
        self.xl = pauli_symplectic_from_str(self.XL_STR)
        self.zl = pauli_symplectic_from_str(self.ZL_STR)
        self.syndrome_to_recovery: Dict[int, Tuple[int, int]] = {0: (0, 0)}
        for q in range(5):
            for ch in ("X", "Y", "Z"):
                s = ["I"] * 5
                s[q] = ch
                sym = pauli_symplectic_from_str("".join(s))
                syn = self.syndrome(sym)
                if syn in self.syndrome_to_recovery:
                    raise AssertionError("Duplicate [[5,1,3]] syndrome")
                self.syndrome_to_recovery[syn] = sym
        if len(self.syndrome_to_recovery) != 16:
            raise AssertionError("Expected 16 syndromes for [[5,1,3]]")

        self.counts = np.zeros((6, 4), dtype=np.int64)
        for code in range(1024):
            tmp = code
            x_mask = 0
            z_mask = 0
            wt = 0
            for _ in range(5):
                d = tmp & 3
                tmp >>= 2
                x_mask <<= 1
                z_mask <<= 1
                if d in (1, 2):
                    x_mask |= 1
                if d in (2, 3):
                    z_mask |= 1
                if d != 0:
                    wt += 1
            err = (x_mask, z_mask)
            syn = self.syndrome(err)
            rec = self.syndrome_to_recovery[syn]
            net = (err[0] ^ rec[0], err[1] ^ rec[1])
            if self.syndrome(net) != 0:
                raise AssertionError("Recovery failed to restore [[5,1,3]] code space")
            has_x = pauli_anticommutes(net, self.zl)
            has_z = pauli_anticommutes(net, self.xl)
            if not has_x and not has_z:
                lop = 0
            elif has_x and not has_z:
                lop = 1
            elif has_x and has_z:
                lop = 2
            else:
                lop = 3
            self.counts[wt, lop] += 1
        if int(np.sum(self.counts)) != 1024:
            raise AssertionError("Expected 1024 enumerated Pauli strings")
        self.ket0_l = self._build_codeword_0()
        self.ket1_l = apply_pauli_str_to_state(self.xl[0], self.xl[1], self.ket0_l, 5)
        self._verify_codewords()

    def syndrome(self, sym: Tuple[int, int]) -> int:
        syn = 0
        for g in self.gens:
            syn = (syn << 1) | pauli_anticommutes(sym, g)
        return syn

    def _build_codeword_0(self) -> np.ndarray:
        psi = np.zeros(32, dtype=np.complex128)
        psi[0] = 1.0
        for gx, gz in self.gens:
            psi = psi + apply_pauli_str_to_state(gx, gz, psi, 5)
        norm = float(np.linalg.norm(psi))
        if abs(norm - 4.0) > 1e-12:
            raise AssertionError(f"Unexpected [[5,1,3]] projector norm: {norm}")
        return psi / norm

    def _verify_codewords(self) -> None:
        if abs(np.vdot(self.ket0_l, self.ket0_l) - 1.0) > 1e-13:
            raise AssertionError("|0_L> not normalized")
        if abs(np.vdot(self.ket1_l, self.ket1_l) - 1.0) > 1e-13:
            raise AssertionError("|1_L> not normalized")
        if abs(np.vdot(self.ket0_l, self.ket1_l)) > 1e-13:
            raise AssertionError("|0_L> and |1_L> not orthogonal")
        for g in self.gens:
            for ket in (self.ket0_l, self.ket1_l):
                g_ket = apply_pauli_str_to_state(g[0], g[1], ket, 5)
                if float(np.linalg.norm(g_ket - ket)) > 1e-13:
                    raise AssertionError("Stabilizer failed to fix [[5,1,3]] codeword")
        z0 = apply_pauli_str_to_state(self.zl[0], self.zl[1], self.ket0_l, 5)
        z1 = apply_pauli_str_to_state(self.zl[0], self.zl[1], self.ket1_l, 5)
        if float(np.linalg.norm(z0 - self.ket0_l)) > 1e-13:
            raise AssertionError("Z_L |0_L> != |0_L>")
        if float(np.linalg.norm(z1 + self.ket1_l)) > 1e-13:
            raise AssertionError("Z_L |1_L> != -|1_L>")

    def pauli_probs(self, p: float) -> Tuple[float, float, float, float]:
        probs = np.zeros(4, dtype=np.float64)
        for wt in range(6):
            pw = ((1.0 - p) ** (5 - wt)) * ((p / 3.0) ** wt)
            probs += pw * self.counts[wt]
        if abs(float(np.sum(probs)) - 1.0) > 1e-14:
            raise AssertionError(f"[[5,1,3]] probs sum to {np.sum(probs)}")
        return (float(probs[0]), float(probs[1]), float(probs[2]), float(probs[3]))

    def logical_error_metrics(self, p: float) -> Dict[str, float]:
        pi, px, py, pz = self.pauli_probs(p)
        p_ent_err = px + py + pz
        p_x_marg = px + py
        p_z_marg = pz + py
        return {
            "p_I": pi,
            "p_X": px,
            "p_Y": py,
            "p_Z": pz,
            "p_ent_err": p_ent_err,
            "p_x_marg": p_x_marg,
            "p_z_marg": p_z_marg,
            "p_marg_avg": 0.5 * (p_x_marg + p_z_marg),
        }

    def bell_density_matrix_enum(self, p: float) -> np.ndarray:
        return apply_pauli_channel_qubit0(RHO_PHI_PLUS, self.pauli_probs(p))

    def _logical_isometry_64x4(self) -> np.ndarray:
        v = np.zeros((64, 4), dtype=np.complex128)
        e0 = np.array([1.0, 0.0], dtype=np.complex128)
        e1 = np.array([0.0, 1.0], dtype=np.complex128)
        v[:, 0] = np.kron(self.ket0_l, e0)
        v[:, 1] = np.kron(self.ket0_l, e1)
        v[:, 2] = np.kron(self.ket1_l, e0)
        v[:, 3] = np.kron(self.ket1_l, e1)
        return v

    def direct_dm_syndrome_projection(self, rho_logical_in: np.ndarray, p: float) -> Dict[str, Any]:
        """Full 64 x 64 density-matrix simulation with exact syndrome projection + recovery."""
        v_l = self._logical_isometry_64x4()
        rho_6 = v_l @ rho_logical_in @ v_l.conj().T
        for q in range(5):
            rho_6 = apply_single_qubit_depolarizing_n(rho_6, 6, q, p)
        noisy_herm = float(np.max(np.abs(rho_6 - rho_6.conj().T)))
        noisy_tr_err = float(abs(np.trace(rho_6) - 1.0))

        rho_rec = np.zeros((4, 4), dtype=np.complex128)
        for syn in range(16):
            rx, rz = self.syndrome_to_recovery[syn]
            u_s = np.empty_like(v_l)
            for col in range(4):
                u_s[:, col] = apply_pauli_str_to_state(rx << 1, rz << 1, v_l[:, col], 6)
            for gi, g in enumerate(self.gens):
                expected_eig = -1.0 if ((syn >> (3 - gi)) & 1) else 1.0
                gv = apply_pauli_str_to_state(g[0] << 1, g[1] << 1, u_s[:, 0], 6)
                if float(np.linalg.norm(gv - expected_eig * u_s[:, 0])) > 1e-12:
                    raise AssertionError(f"[[5,1,3]] syndrome {syn} generator {gi} mismatch")
            rho_rec += u_s.conj().T @ rho_6 @ u_s
        obs = chsh_observables(rho_rec)
        return {
            "rho_L": rho_rec,
            "obs": obs,
            "noisy_64_herm_err": noisy_herm,
            "noisy_64_tr_err": noisy_tr_err,
        }


# -------------------------------------------- 3. exact [[9,1,3]] Shor code
class Code913Shor:
    """Exact [[9,1,3]] Shor stabilizer code (d=3, Df=1)."""

    GEN_STRS = (
        "ZZIIIIIII",
        "IZZIIIIII",
        "IIIZZIIII",
        "IIIIZZIII",
        "IIIIIIZZI",
        "IIIIIIIZZ",
        "XXXXXXIII",
        "IIIXXXXXX",
    )
    XL_STR = "ZIIZIIZII"
    ZL_STR = "XXXIIIIII"

    def __init__(self) -> None:
        self.gens = [pauli_symplectic_from_str(g) for g in self.GEN_STRS]
        self.xl = pauli_symplectic_from_str(self.XL_STR)
        self.zl = pauli_symplectic_from_str(self.ZL_STR)
        self.block_counts = np.zeros((4, 2, 2), dtype=np.int64)
        for code in range(64):
            tmp = code
            nx = 0
            nz = 0
            wt = 0
            for _ in range(3):
                d = tmp & 3
                tmp >>= 2
                if d in (1, 2):
                    nx += 1
                if d in (2, 3):
                    nz += 1
                if d != 0:
                    wt += 1
            fx = 1 if nx >= 2 else 0
            fz = nz & 1
            self.block_counts[wt, fx, fz] += 1
        if int(np.sum(self.block_counts)) != 64:
            raise AssertionError("Expected 64 3-qubit block Pauli strings")

        bit_rec_pos = {0: None, 2: 0, 3: 1, 1: 2}
        phase_rec_pos = {0: None, 2: 0, 3: 3, 1: 6}
        self.syndrome_to_recovery: Dict[int, Tuple[int, int]] = {}
        for syn in range(256):
            rx = 0
            rz = 0
            for b in range(3):
                bsyn = (syn >> (6 - 2 * b)) & 3
                pos = bit_rec_pos[bsyn]
                if pos is not None:
                    rx |= 1 << (8 - (3 * b + pos))
            psyn = syn & 3
            ppos = phase_rec_pos[psyn]
            if ppos is not None:
                rz |= 1 << (8 - ppos)
            self.syndrome_to_recovery[syn] = (rx, rz)

        plus_b = np.zeros(8, dtype=np.complex128)
        plus_b[0] = 1.0 / math.sqrt(2.0)
        plus_b[7] = 1.0 / math.sqrt(2.0)
        minus_b = np.zeros(8, dtype=np.complex128)
        minus_b[0] = 1.0 / math.sqrt(2.0)
        minus_b[7] = -1.0 / math.sqrt(2.0)
        self.ket0_l = kron_all((plus_b, plus_b, plus_b))
        self.ket1_l = kron_all((minus_b, minus_b, minus_b))
        self._verify_codewords()

    def _verify_codewords(self) -> None:
        if abs(np.vdot(self.ket0_l, self.ket0_l) - 1.0) > 1e-13:
            raise AssertionError("Shor |0_L> not normalized")
        if abs(np.vdot(self.ket1_l, self.ket1_l) - 1.0) > 1e-13:
            raise AssertionError("Shor |1_L> not normalized")
        if abs(np.vdot(self.ket0_l, self.ket1_l)) > 1e-13:
            raise AssertionError("Shor codewords not orthogonal")
        for g in self.gens:
            for ket in (self.ket0_l, self.ket1_l):
                g_ket = apply_pauli_str_to_state(g[0], g[1], ket, 9)
                if float(np.linalg.norm(g_ket - ket)) > 1e-13:
                    raise AssertionError("Stabilizer failed to fix Shor codeword")
        x0 = apply_pauli_str_to_state(self.xl[0], self.xl[1], self.ket0_l, 9)
        z0 = apply_pauli_str_to_state(self.zl[0], self.zl[1], self.ket0_l, 9)
        z1 = apply_pauli_str_to_state(self.zl[0], self.zl[1], self.ket1_l, 9)
        if float(np.linalg.norm(x0 - self.ket1_l)) > 1e-13:
            raise AssertionError("Shor X_L |0_L> != |1_L>")
        if float(np.linalg.norm(z0 - self.ket0_l)) > 1e-13:
            raise AssertionError("Shor Z_L |0_L> != |0_L>")
        if float(np.linalg.norm(z1 + self.ket1_l)) > 1e-13:
            raise AssertionError("Shor Z_L |1_L> != -|1_L>")

    def pauli_probs(self, p: float) -> Tuple[float, float, float, float]:
        block_p = np.zeros((2, 2), dtype=np.float64)
        for wt in range(4):
            pw = ((1.0 - p) ** (3 - wt)) * ((p / 3.0) ** wt)
            block_p += pw * self.block_counts[wt]
        if abs(float(np.sum(block_p)) - 1.0) > 1e-14:
            raise AssertionError(f"Shor block probs sum to {np.sum(block_p)}")
        probs = np.zeros(4, dtype=np.float64)
        for fx0 in (0, 1):
            for fz0 in (0, 1):
                p0 = block_p[fx0, fz0]
                for fx1 in (0, 1):
                    for fz1 in (0, 1):
                        p1 = block_p[fx1, fz1]
                        for fx2 in (0, 1):
                            for fz2 in (0, 1):
                                p2 = block_p[fx2, fz2]
                                has_x = 1 if (fz0 + fz1 + fz2) >= 2 else 0
                                has_z = (fx0 + fx1 + fx2) & 1
                                if not has_x and not has_z:
                                    lop = 0
                                elif has_x and not has_z:
                                    lop = 1
                                elif has_x and has_z:
                                    lop = 2
                                else:
                                    lop = 3
                                probs[lop] += p0 * p1 * p2
        if abs(float(np.sum(probs)) - 1.0) > 1e-14:
            raise AssertionError(f"Shor logical probs sum to {np.sum(probs)}")
        return (float(probs[0]), float(probs[1]), float(probs[2]), float(probs[3]))

    def logical_error_metrics(self, p: float) -> Dict[str, float]:
        pi, px, py, pz = self.pauli_probs(p)
        p_ent_err = px + py + pz
        p_x_marg = px + py
        p_z_marg = pz + py
        return {
            "p_I": pi,
            "p_X": px,
            "p_Y": py,
            "p_Z": pz,
            "p_ent_err": p_ent_err,
            "p_x_marg": p_x_marg,
            "p_z_marg": p_z_marg,
            "p_marg_avg": 0.5 * (p_x_marg + p_z_marg),
        }

    def bell_density_matrix_factorized(self, p: float) -> np.ndarray:
        return apply_pauli_channel_qubit0(RHO_PHI_PLUS, self.pauli_probs(p))

    def _logical_isometry_1024x4(self) -> np.ndarray:
        v = np.zeros((1024, 4), dtype=np.complex128)
        e0 = np.array([1.0, 0.0], dtype=np.complex128)
        e1 = np.array([0.0, 1.0], dtype=np.complex128)
        v[:, 0] = np.kron(self.ket0_l, e0)
        v[:, 1] = np.kron(self.ket0_l, e1)
        v[:, 2] = np.kron(self.ket1_l, e0)
        v[:, 3] = np.kron(self.ket1_l, e1)
        return v

    def direct_dm_syndrome_projection(self, rho_logical_in: np.ndarray, p: float) -> Dict[str, Any]:
        """Full 1024 x 1024 density-matrix simulation with exact 256-syndrome projection."""
        v_l = self._logical_isometry_1024x4()
        rho_10 = v_l @ rho_logical_in @ v_l.conj().T
        for q in range(9):
            rho_10 = apply_single_qubit_depolarizing_n(rho_10, 10, q, p)
        noisy_herm = float(np.max(np.abs(rho_10 - rho_10.conj().T)))
        noisy_tr_err = float(abs(np.trace(rho_10) - 1.0))

        nz_rows = np.flatnonzero(np.max(np.abs(v_l), axis=1) > 0.0)
        v_nz = v_l[nz_rows, :]

        rho_rec = np.zeros((4, 4), dtype=np.complex128)
        for syn in range(256):
            rx, rz = self.syndrome_to_recovery[syn]
            rx10 = rx << 1
            rz10 = rz << 1
            perm_rows = nz_rows ^ rx10
            z_bits = nz_rows & rz10
            parity = np.zeros_like(nz_rows)
            tmp = z_bits.copy()
            while np.any(tmp):
                parity ^= tmp & 1
                tmp >>= 1
            sign = np.where(parity == 0, 1.0, -1.0).astype(np.complex128)
            y_cnt = (rx10 & rz10).bit_count()
            phase = (1.0j) ** (y_cnt % 4)
            u_nz = (phase * sign)[:, None] * v_nz
            if syn in (0, 1, 2, 3, 128, 192, 255):
                col0 = np.zeros(1024, dtype=np.complex128)
                col0[perm_rows] = u_nz[:, 0]
                for gi, g in enumerate(self.gens):
                    expected_eig = -1.0 if ((syn >> (7 - gi)) & 1) else 1.0
                    gv = apply_pauli_str_to_state(g[0] << 1, g[1] << 1, col0, 10)
                    if float(np.linalg.norm(gv - expected_eig * col0)) > 1e-12:
                        raise AssertionError(f"Shor syndrome {syn} generator {gi} mismatch")
            sub = rho_10[np.ix_(perm_rows, perm_rows)]
            rho_rec += u_nz.conj().T @ sub @ u_nz
        obs = chsh_observables(rho_rec)
        return {
            "rho_L": rho_rec,
            "obs": obs,
            "noisy_1024_herm_err": noisy_herm,
            "noisy_1024_tr_err": noisy_tr_err,
        }


# -------------------------- 4. scope-boundary real CSS codes (diagnostics)
def steane_713_pauli_probs(p: float) -> Tuple[float, float, float, float]:
    """Exact Steane [[7,1,3]] CSS code (d=3, Df=1) via full 4^7 = 16,384 enumeration."""
    h_rows = (
        (0, 0, 0, 1, 1, 1, 1),
        (0, 1, 1, 0, 0, 1, 1),
        (1, 0, 1, 0, 1, 0, 1),
    )
    col_to_q = {(h_rows[0][q] << 2) | (h_rows[1][q] << 1) | h_rows[2][q]: q for q in range(7)}
    gens = [pauli_symplectic_from_str("".join("X" if b else "I" for b in r)) for r in h_rows]
    gens += [pauli_symplectic_from_str("".join("Z" if b else "I" for b in r)) for r in h_rows]
    xl = pauli_symplectic_from_str("XXXXXXX")
    zl = pauli_symplectic_from_str("ZZZZZZZ")

    lut: Dict[int, Tuple[int, int]] = {}
    for syn in range(64):
        z_syn = (syn >> 3) & 7
        x_syn = syn & 7
        rx = (1 << (6 - col_to_q[x_syn])) if x_syn else 0
        rz = (1 << (6 - col_to_q[z_syn])) if z_syn else 0
        lut[syn] = (rx, rz)

    probs = np.zeros(4, dtype=np.float64)
    p_i = 1.0 - p
    p_xyz = p / 3.0
    for code in range(16384):
        tmp = code
        xm = 0
        zm = 0
        wt = 0
        for _ in range(7):
            d = tmp & 3
            tmp >>= 2
            xm <<= 1
            zm <<= 1
            if d in (1, 2):
                xm |= 1
            if d in (2, 3):
                zm |= 1
            if d != 0:
                wt += 1
        syn = 0
        for g in gens:
            syn = (syn << 1) | pauli_anticommutes((xm, zm), g)
        rx, rz = lut[syn]
        net = (xm ^ rx, zm ^ rz)
        has_x = pauli_anticommutes(net, zl)
        has_z = pauli_anticommutes(net, xl)
        lop = 0 if (not has_x and not has_z) else (1 if (has_x and not has_z) else (2 if has_x else 3))
        probs[lop] += (p_i ** (7 - wt)) * (p_xyz ** wt)
    return (float(probs[0]), float(probs[1]), float(probs[2]), float(probs[3]))


def steane_713_counts() -> np.ndarray:
    """Precompute exact weight x logical counts for Steane [[7,1,3]] (16,384 strings)."""
    h_rows = (
        (0, 0, 0, 1, 1, 1, 1),
        (0, 1, 1, 0, 0, 1, 1),
        (1, 0, 1, 0, 1, 0, 1),
    )
    col_to_q = {(h_rows[0][q] << 2) | (h_rows[1][q] << 1) | h_rows[2][q]: q for q in range(7)}
    gens = [pauli_symplectic_from_str("".join("X" if b else "I" for b in r)) for r in h_rows]
    gens += [pauli_symplectic_from_str("".join("Z" if b else "I" for b in r)) for r in h_rows]
    xl = pauli_symplectic_from_str("XXXXXXX")
    zl = pauli_symplectic_from_str("ZZZZZZZ")
    lut = {
        syn: (
            (1 << (6 - col_to_q[syn & 7])) if (syn & 7) else 0,
            (1 << (6 - col_to_q[(syn >> 3) & 7])) if ((syn >> 3) & 7) else 0,
        )
        for syn in range(64)
    }
    counts = np.zeros((8, 4), dtype=np.int64)
    for code in range(16384):
        tmp = code
        xm = zm = wt = 0
        for _ in range(7):
            d = tmp & 3
            tmp >>= 2
            xm <<= 1
            zm <<= 1
            if d in (1, 2):
                xm |= 1
            if d in (2, 3):
                zm |= 1
            if d != 0:
                wt += 1
        syn = 0
        for g in gens:
            syn = (syn << 1) | pauli_anticommutes((xm, zm), g)
        rx, rz = lut[syn]
        net = (xm ^ rx, zm ^ rz)
        has_x = pauli_anticommutes(net, zl)
        has_z = pauli_anticommutes(net, xl)
        lop = 0 if (not has_x and not has_z) else (1 if (has_x and not has_z) else (2 if has_x else 3))
        counts[wt, lop] += 1
    return counts


def probs_from_weight_counts(counts: np.ndarray, n: int, p: float) -> Tuple[float, float, float, float]:
    out = np.zeros(4, dtype=np.float64)
    for wt in range(n + 1):
        out += counts[wt] * ((1.0 - p) ** (n - wt)) * ((p / 3.0) ** wt)
    return (float(out[0]), float(out[1]), float(out[2]), float(out[3]))


def generalized_shor_pauli_probs(p: float, df: int) -> Tuple[float, float, float, float]:
    """Exact factorized [[d^2, 1, d]] Shor CSS code logical Pauli probs (d = 2*df + 1)."""
    if df == 0:
        return (1.0 - p, p / 3.0, p / 3.0, p / 3.0)
    d = 2 * df + 1
    p_i = 1.0 - p
    p_xyz = p / 3.0
    block_p = np.zeros((2, 2), dtype=np.float64)
    for nx in range(d + 1):
        for ny in range(d - nx + 1):
            for nz in range(d - nx - ny + 1):
                ni = d - nx - ny - nz
                coeff = math.factorial(d) // (
                    math.factorial(ni) * math.factorial(nx) * math.factorial(ny) * math.factorial(nz)
                )
                prob = coeff * (p_i ** ni) * (p_xyz ** (nx + ny + nz))
                fx = 1 if (nx + ny) >= (df + 1) else 0
                fz = (ny + nz) & 1
                block_p[fx, fz] += prob
    dp = np.zeros((2, d + 1), dtype=np.float64)
    dp[0, 0] = 1.0
    for _ in range(d):
        nxt = np.zeros((2, d + 1), dtype=np.float64)
        for pfx in (0, 1):
            for cfz in range(d + 1):
                cur = dp[pfx, cfz]
                if cur == 0.0:
                    continue
                for fx in (0, 1):
                    for fz in (0, 1):
                        if cfz + fz <= d:
                            nxt[pfx ^ fx, cfz + fz] += cur * block_p[fx, fz]
        dp = nxt
    return (
        float(np.sum(dp[0, : df + 1])),
        float(np.sum(dp[0, df + 1 :])),
        float(np.sum(dp[1, df + 1 :])),
        float(np.sum(dp[1, : df + 1])),
    )


# ------------------------------------------------------- statistical helpers
def ols_fit(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    """OLS fit cross-checked between closed-form normal equations and scipy.stats."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    xm = float(np.mean(xa))
    ym = float(np.mean(ya))
    dx = xa - xm
    dy = ya - ym
    sxx = float(np.sum(dx * dx))
    sxy = float(np.sum(dx * dy))
    slope = sxy / sxx
    intercept = ym - slope * xm
    yhat = slope * xa + intercept
    ss_res = float(np.sum((ya - yhat) ** 2))
    ss_tot = float(np.sum(dy * dy))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    res = stats.linregress(xa, ya)
    if abs(slope - res.slope) > 1e-12 or abs(intercept - res.intercept) > 1e-12:
        raise AssertionError("OLS closed-form and scipy.stats.linregress disagree")
    return {
        "n": int(len(xa)),
        "slope": float(slope),
        "intercept": float(intercept),
        "R2": float(r2),
        "ss_res": float(ss_res),
        "slope_se": float(res.stderr),
        "intercept_se": float(res.intercept_stderr),
    }


def bisect_p_crit(chsh_fn: Callable[[float], float], lo: float = 0.0, hi: float = 0.74, tol: float = 1e-11) -> float:
    """Bisect p_crit where chsh_fn(p) == 2.0, cross-checked against Brent's method."""
    f_lo = chsh_fn(lo) - 2.0
    f_hi = chsh_fn(hi) - 2.0
    if not (f_lo > 0.0 and f_hi < 0.0):
        raise ValueError(f"Invalid bracket [{lo}, {hi}]: f_lo={f_lo}, f_hi={f_hi}")
    a, b = lo, hi
    while (b - a) > tol:
        mid = 0.5 * (a + b)
        if chsh_fn(mid) > 2.0:
            a = mid
        else:
            b = mid
    p_bis = 0.5 * (a + b)
    p_brent = float(optimize.brentq(lambda p: chsh_fn(p) - 2.0, lo, hi, xtol=1e-13, rtol=1e-13))
    if abs(p_bis - p_brent) > 1e-9:
        raise AssertionError(f"Bisection and brentq disagree: {p_bis} vs {p_brent}")
    return float(p_bis)


# ----------------------------------------------------------- main experiment
def run_experiment() -> Dict[str, Any]:
    code5 = Code513()
    code9 = Code913Shor()
    cnt7 = steane_713_counts()

    # Exact rational cross-check at p = 0.05 = 1/20
    exact_css_p05: Dict[str, Any] = {}
    for df in DF_VALUES:
        pl_frac = css_logical_error_rate_exact(Fraction(1, 20), df)
        pl_flt = css_logical_error_rate(P_FIXED, df)
        if abs(float(pl_frac) - pl_flt) > 1e-15:
            raise AssertionError(f"Exact rational vs float p_L mismatch for Df={df}")
        exact_css_p05[str(df)] = {
            "p_L_exact_fraction": f"{pl_frac.numerator}/{pl_frac.denominator}",
            "p_L_float": pl_flt,
            "abs_diff": abs(float(pl_frac) - pl_flt),
        }

    # --- C1 (a): Low-noise scaling on 10 log-spaced p in [0.005, 0.05] ---
    log_p = [math.log(p) for p in P_LOW_GRID]
    per_df_ols: Dict[str, Any] = {}
    pooled_x: List[float] = []
    pooled_y_raw: List[float] = []
    pooled_y_adj: List[float] = []
    per_df_points: Dict[str, List[Dict[str, float]]] = {}
    all_per_df_pass = True
    ss_within_x = 0.0

    for df in DF_VALUES:
        target_slope = float(df + 1)
        offset = math.log(math.comb(2 * df + 1, df + 1) * ((2.0 / 3.0) ** (df + 1)))
        log_pl_list: List[float] = []
        pts: List[Dict[str, float]] = []
        gx: List[float] = []
        for p, lp in zip(P_LOW_GRID, log_p):
            pl = css_logical_error_rate(p, df)
            lpl = math.log(pl)
            log_pl_list.append(lpl)
            gx.append(target_slope * lp)
            pooled_x.append(target_slope * lp)
            pooled_y_raw.append(lpl)
            pooled_y_adj.append(lpl - offset)
            pts.append({"p": p, "p_L": pl, "log_p": lp, "log_p_L": lpl, "log_p_L_adj": lpl - offset})
        mx = float(np.mean(gx))
        ss_within_x += float(np.sum((np.asarray(gx) - mx) ** 2))
        fit = ols_fit(log_p, log_pl_list)
        rel_err = (fit["slope"] - target_slope) / target_slope
        passed = bool(fit["R2"] >= 0.999 and abs(rel_err) <= 0.05)
        all_per_df_pass = all_per_df_pass and passed
        per_df_ols[str(df)] = {
            **fit,
            "target_slope": target_slope,
            "normalized_slope": float(fit["slope"] / target_slope),
            "rel_err_vs_target": float(rel_err),
            "combinatoric_log_offset": float(offset),
            "passed": passed,
        }
        per_df_points[str(df)] = pts

    ss_tot_x = float(np.sum((np.asarray(pooled_x) - float(np.mean(pooled_x))) ** 2))
    between_df_x_frac = float((ss_tot_x - ss_within_x) / ss_tot_x)
    within_df_x_frac = float(ss_within_x / ss_tot_x)
    x_fix = [(df + 1) * math.log(P_FIXED) for df in DF_VALUES]
    y_fix = [
        math.log(css_logical_error_rate(P_FIXED, df))
        - math.log(math.comb(2 * df + 1, df + 1) * ((2.0 / 3.0) ** (df + 1)))
        for df in DF_VALUES
    ]
    fixed_p05_pooled_diag = ols_fit(x_fix, y_fix)

    pooled_adj = ols_fit(pooled_x, pooled_y_adj)
    pooled_adj_pass = bool(pooled_adj["R2"] >= 0.999 and 0.98 <= pooled_adj["slope"] <= 1.02)
    pooled_raw = ols_fit(pooled_x, pooled_y_raw)

    # Diagnostic low-noise scaling for [[5,1,3]], [[9,1,3]], and Steane [[7,1,3]]
    diag_code_ols: Dict[str, Any] = {}
    for label, err_fn in (
        ("code_513_p_ent", lambda p: code5.logical_error_metrics(p)["p_ent_err"]),
        ("code_513_p_marg_avg", lambda p: code5.logical_error_metrics(p)["p_marg_avg"]),
        ("code_913_p_ent", lambda p: code9.logical_error_metrics(p)["p_ent_err"]),
        ("code_913_p_marg_avg", lambda p: code9.logical_error_metrics(p)["p_marg_avg"]),
        ("steane_713_p_ent", lambda p: 1.0 - probs_from_weight_counts(cnt7, 7, p)[0]),
    ):
        ys = [math.log(err_fn(p)) for p in P_LOW_GRID]
        diag_code_ols[label] = ols_fit(log_p, ys)

    # --- C1 (b): Bisected critical thresholds p_crit(Df) where CHSH(p) == 2.0 ---
    p_crit_css: Dict[str, float] = {}
    for df in DF_VALUES:
        p_crit_css[str(df)] = bisect_p_crit(lambda p, d=df: css_bell_chsh(p, d)["S_max"])
    p_crit_513 = bisect_p_crit(lambda p: chsh_observables(code5.bell_density_matrix_enum(p))["S_max"])
    p_crit_913 = bisect_p_crit(lambda p: chsh_observables(code9.bell_density_matrix_factorized(p))["S_max"])
    p_crit_713 = bisect_p_crit(
        lambda p: chsh_observables(apply_pauli_channel_qubit0(RHO_PHI_PLUS, probs_from_weight_counts(cnt7, 7, p)))["S_max"],
        lo=0.0,
        hi=0.5,
    )
    p_crit_513_2side = bisect_p_crit(
        lambda p: chsh_observables(apply_pauli_channel_both(RHO_PHI_PLUS, code5.pauli_probs(p)))["S_max"]
    )
    p_crit_913_2side = bisect_p_crit(
        lambda p: chsh_observables(apply_pauli_channel_both(RHO_PHI_PLUS, code9.pauli_probs(p)))["S_max"]
    )
    p_crit_713_2side = bisect_p_crit(
        lambda p: chsh_observables(apply_pauli_channel_both(RHO_PHI_PLUS, probs_from_weight_counts(cnt7, 7, p)))["S_max"],
        lo=0.0,
        hi=0.5,
    )
    p_crit_css_0_2side = bisect_p_crit(
        lambda p: chsh_observables(apply_pauli_channel_both(RHO_PHI_PLUS, css_pauli_probs(p, 0)))["S_max"]
    )

    pc_list = [p_crit_css[str(df)] for df in DF_VALUES]
    strictly_monotonic = bool(all(pc_list[i] < pc_list[i + 1] for i in range(len(pc_list) - 1)))
    ratio_3_to_0 = float(pc_list[3] / pc_list[0])
    ratio_pass = bool(ratio_3_to_0 >= 1.5)

    # --- C1 (c): Fixed sub-threshold check at p = 0.05 ---
    pl0_p05 = css_logical_error_rate(P_FIXED, 0)
    fixed_p05_css: Dict[str, Any] = {}
    for df in DF_VALUES:
        pl = css_logical_error_rate(P_FIXED, df)
        obs = css_bell_chsh(P_FIXED, df)
        f_marg = 1.0 - pl
        f_ent = f_marg ** 2
        p_ent_err = 1.0 - f_ent
        r_nines = -math.log10(max(pl, 1e-16))
        sigma_eff = (pl / pl0_p05) ** (1.0 / df) if df >= 1 else None
        fixed_p05_css[str(df)] = {
            "d": 2 * df + 1,
            "Df": df,
            "p_L": pl,
            "p_L_total": p_ent_err,
            "F_marg": f_marg,
            "F_ent": f_ent,
            "S_from_F_marg": 2.0 * math.sqrt(2.0) * (2.0 * f_marg - 1.0),
            "S_from_F_ent": 2.0 * math.sqrt(2.0) * (2.0 * f_ent - 1.0),
            "R_QEC_02_nines": r_nines,
            "SIGMA_QEC_01": sigma_eff,
            "CHSH_S_max": obs["S_max"],
            "CHSH_S_canon": obs["S_canon"],
            "T_xx": obs["T_xx"],
            "T_yy": obs["T_yy"],
            "T_zz": obs["T_zz"],
            "dm_min_eig": obs["dm_min_eig"],
            "dm_tr_err": obs["dm_tr_err"],
            "dm_herm_err": obs["dm_herm_err"],
            "chsh_abs_max_minus_canon": abs(obs["S_max"] - obs["S_canon"]),
        }

    # Exact [[5,1,3]] at p = 0.05
    rho_513_enum = code5.bell_density_matrix_enum(P_FIXED)
    obs_513_enum = chsh_observables(rho_513_enum)
    dm_513_bell = code5.direct_dm_syndrome_projection(RHO_PHI_PLUS, P_FIXED)
    diff_513_dm = float(np.max(np.abs(rho_513_enum - dm_513_bell["rho_L"])))
    err_513_p05 = code5.logical_error_metrics(P_FIXED)
    obs_513_2side = chsh_observables(apply_pauli_channel_both(RHO_PHI_PLUS, code5.pauli_probs(P_FIXED)))

    # Exact [[9,1,3]] Shor at p = 0.05
    rho_913_fact = code9.bell_density_matrix_factorized(P_FIXED)
    obs_913_fact = chsh_observables(rho_913_fact)
    dm_913_bell = code9.direct_dm_syndrome_projection(RHO_PHI_PLUS, P_FIXED)
    diff_913_dm = float(np.max(np.abs(rho_913_fact - dm_913_bell["rho_L"])))
    err_913_p05 = code9.logical_error_metrics(P_FIXED)
    obs_913_2side = chsh_observables(apply_pauli_channel_both(RHO_PHI_PLUS, code9.pauli_probs(P_FIXED)))

    # Genuine CSS Steane [[7,1,3]] diagnostic at p = 0.05
    p7_05 = probs_from_weight_counts(cnt7, 7, P_FIXED)
    obs_713_1side = chsh_observables(apply_pauli_channel_qubit0(RHO_PHI_PLUS, p7_05))
    obs_713_2side = chsh_observables(apply_pauli_channel_both(RHO_PHI_PLUS, p7_05))

    # Unprotected isotropic single-qubit depolarizing reference
    depol_0_probs = (1.0 - P_FIXED, P_FIXED / 3.0, P_FIXED / 3.0, P_FIXED / 3.0)
    obs_depol0_p05 = chsh_observables(apply_pauli_channel_qubit0(RHO_PHI_PLUS, depol_0_probs))
    obs_depol0_2side_p05 = chsh_observables(apply_pauli_channel_both(RHO_PHI_PLUS, depol_0_probs))

    # --- Scope-boundary diagnostics (generalized Shor, physical limits, drift) ---
    gen_shor_family: Dict[str, Any] = {}
    shor_pc1_list: List[float] = []
    for df in (0, 1, 2, 3, 4):
        d = 2 * df + 1
        pr05 = generalized_shor_pauli_probs(P_FIXED, df)
        s1 = chsh_observables(apply_pauli_channel_qubit0(RHO_PHI_PLUS, pr05))["S_max"]
        s2 = chsh_observables(apply_pauli_channel_both(RHO_PHI_PLUS, pr05))["S_max"]
        pc1 = bisect_p_crit(
            lambda p, t=df: chsh_observables(apply_pauli_channel_qubit0(RHO_PHI_PLUS, generalized_shor_pauli_probs(p, t)))["S_max"],
            lo=0.0,
            hi=0.5,
        )
        pc2 = bisect_p_crit(
            lambda p, t=df: chsh_observables(apply_pauli_channel_both(RHO_PHI_PLUS, generalized_shor_pauli_probs(p, t)))["S_max"],
            lo=0.0,
            hi=0.5,
        )
        shor_pc1_list.append(pc1)
        gen_shor_family[f"[[{d*d},1,{d}]]"] = {
            "d": d,
            "Df": df,
            "p_ent_err_05": float(1.0 - pr05[0]),
            "S_max_1side_05": s1,
            "S_max_2side_05": s2,
            "p_crit_1side": pc1,
            "p_crit_2side": pc2,
        }
    shor_1side_strictly_increasing = bool(all(shor_pc1_list[i] < shor_pc1_list[i + 1] for i in range(3)))

    # Crossover points where real codes fall below unprotected Df=0 (1-sided)
    s0_1s = lambda p: css_bell_chsh(p, 0)["S_max"]
    s5_1s = lambda p: chsh_observables(code5.bell_density_matrix_enum(p))["S_max"]
    s9_1s = lambda p: chsh_observables(code9.bell_density_matrix_factorized(p))["S_max"]
    s7_1s = lambda p: chsh_observables(apply_pauli_channel_qubit0(RHO_PHI_PLUS, probs_from_weight_counts(cnt7, 7, p)))["S_max"]
    crossover_513 = float(optimize.brentq(lambda p: s5_1s(p) - s0_1s(p), 0.01, 0.20, xtol=1e-12))
    crossover_913 = float(optimize.brentq(lambda p: s9_1s(p) - s0_1s(p), 0.01, 0.20, xtol=1e-12))
    crossover_713 = float(optimize.brentq(lambda p: s7_1s(p) - s0_1s(p), 0.01, 0.20, xtol=1e-12))

    # Quantum Singleton / Hamming bounds vs surrogate CSS p_crit for Df = 0..4
    surrogate_bounds_diag: Dict[str, Any] = {}
    for df in range(5):
        n_toy = 2 * df + 1
        n_singleton = 4 * df + 1
        ham_lhs = sum(math.comb(n_toy, j) * (3 ** j) for j in range(df + 1))
        ham_rhs = 1 << (n_toy - 1)
        pc_toy = bisect_p_crit(lambda p, d=df: css_bell_chsh(p, d)["S_max"])
        surrogate_bounds_diag[str(df)] = {
            "n_toy": n_toy,
            "n_singleton_min": n_singleton,
            "violates_quantum_singleton": bool(n_toy < n_singleton),
            "hamming_lhs": ham_lhs,
            "hamming_rhs": ham_rhs,
            "violates_quantum_hamming": bool(ham_lhs > ham_rhs),
            "p_crit": pc_toy,
            "exceeds_depol_nocloning_0p25": bool(pc_toy > 0.25),
            "exceeds_depol_eb_0p50": bool(pc_toy > 0.50),
        }

    # PPT separability threshold for single-qubit independent-XZ channel (Df=0)
    def min_pt_eig_xz(p_val: float) -> float:
        r = css_bell_density_matrix(p_val, 0)
        r_pt = r.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
        return float(np.min(np.linalg.eigvalsh(0.5 * (r_pt + r_pt.conj().T))))

    p_ppt_sep_xz = float(optimize.brentq(min_pt_eig_xz, 0.0, 0.74, xtol=1e-12))

    # SIGMA-QEC-01 drift across p in [0.001, 0.05]
    sigma_drift: Dict[str, Any] = {}
    for p_val in (0.001, 0.0015, 0.0018, 0.005, 0.01, 0.02, 0.05):
        pl0_v = css_logical_error_rate(p_val, 0)
        sigma_drift[str(p_val)] = {
            str(df): (css_logical_error_rate(p_val, df) / pl0_v) ** (1.0 / df)
            for df in (1, 2, 3)
        }
    sigma_df1_ratio_05_to_001 = float(sigma_drift["0.05"]["1"] / sigma_drift["0.001"]["1"])

    chsh_df0_p05 = fixed_p05_css["0"]["CHSH_S_max"]
    c1c_css_pass = bool(
        all(fixed_p05_css[str(df)]["CHSH_S_max"] > chsh_df0_p05 and fixed_p05_css[str(df)]["CHSH_S_max"] > 2.65 for df in (1, 2, 3))
    )
    c1c_513_pass = bool(obs_513_enum["S_max"] > chsh_df0_p05 and obs_513_enum["S_max"] > 2.65 and diff_513_dm < 1e-12)
    c1c_913_pass = bool(obs_913_fact["S_max"] > chsh_df0_p05 and obs_913_fact["S_max"] > 2.65 and diff_913_dm < 1e-12)
    c1_p012_literal_pass = bool(
        all_per_df_pass and pooled_adj_pass and strictly_monotonic and ratio_pass and c1c_css_pass and c1c_513_pass and c1c_913_pass
    )
    real_code_pcrit_extends = bool(
        p_crit_513 > p_crit_css["0"]
        and p_crit_913 > p_crit_css["0"]
        and p_crit_713 > p_crit_css["0"]
        and shor_1side_strictly_increasing
    )

    # --- C2: Separable and product controls across all channels and noise rates ---
    control_rows: List[Dict[str, Any]] = []
    max_s_max_ctrl = 0.0
    max_s_canon_ctrl = 0.0
    max_s_max_ctrl_pinned = 0.0
    max_s_canon_ctrl_pinned = 0.0

    for p in P_CONTROL_EXT_GRID:
        in_pinned = p in P_CONTROL_GRID
        channels: List[Tuple[str, Tuple[float, float, float, float]]] = [
            (f"css_df{df}", css_pauli_probs(p, df)) for df in DF_VALUES
        ]
        channels.append(("code_513", code5.pauli_probs(p)))
        channels.append(("code_913", code9.pauli_probs(p)))
        for ch_name, probs in channels:
            for st_name, rho_in in (("separable", RHO_SEP), ("product", RHO_PROD)):
                obs = chsh_observables(apply_pauli_channel_qubit0(rho_in, probs))
                max_s_max_ctrl = max(max_s_max_ctrl, obs["S_max"])
                max_s_canon_ctrl = max(max_s_canon_ctrl, obs["S_canon"])
                if in_pinned:
                    max_s_max_ctrl_pinned = max(max_s_max_ctrl_pinned, obs["S_max"])
                    max_s_canon_ctrl_pinned = max(max_s_canon_ctrl_pinned, obs["S_canon"])
                    control_rows.append(
                        {
                            "channel": ch_name,
                            "state": st_name,
                            "p": p,
                            "S_max": obs["S_max"],
                            "S_canon": obs["S_canon"],
                            "T_xx": obs["T_xx"],
                            "T_yy": obs["T_yy"],
                            "T_zz": obs["T_zz"],
                        }
                    )

    dm_ctrl_checks: Dict[str, Any] = {}
    max_dm_ctrl_diff = 0.0
    for st_name, rho_in in (("separable", RHO_SEP), ("product", RHO_PROD)):
        dm5 = code5.direct_dm_syndrome_projection(rho_in, P_FIXED)
        ref5 = apply_pauli_channel_qubit0(rho_in, code5.pauli_probs(P_FIXED))
        dm9 = code9.direct_dm_syndrome_projection(rho_in, P_FIXED)
        ref9 = apply_pauli_channel_qubit0(rho_in, code9.pauli_probs(P_FIXED))
        d5 = float(np.max(np.abs(dm5["rho_L"] - ref5)))
        d9 = float(np.max(np.abs(dm9["rho_L"] - ref9)))
        max_dm_ctrl_diff = max(max_dm_ctrl_diff, d5, d9)
        dm_ctrl_checks[f"code_513_{st_name}"] = {
            "S_max": dm5["obs"]["S_max"],
            "S_canon": dm5["obs"]["S_canon"],
            "max_dm_diff": d5,
        }
        dm_ctrl_checks[f"code_913_{st_name}"] = {
            "S_max": dm9["obs"]["S_max"],
            "S_canon": dm9["obs"]["S_canon"],
            "max_dm_diff": d9,
        }
        max_s_max_ctrl = max(max_s_max_ctrl, dm5["obs"]["S_max"], dm9["obs"]["S_max"])
        max_s_canon_ctrl = max(max_s_canon_ctrl, dm5["obs"]["S_canon"], dm9["obs"]["S_canon"])

    c2_pass = bool(max_s_max_ctrl <= 2.0 + 1e-9 and max_s_canon_ctrl <= 2.0 + 1e-9)

    # Honest adjudication: C1 literal P-012 thresholds pass on the surrogate model +
    # 1-sided p=0.05 real codes, but Stage 6 refutation proved real stabilizer codes
    # invert 1-sided p_crit < 0.2197, so C1 earns PARTIALLY_VERIFIED, not VERIFIED.
    if not c1_p012_literal_pass:
        c1_status = "FALSIFIED"
    elif real_code_pcrit_extends:
        c1_status = "VERIFIED"
    else:
        c1_status = "PARTIALLY_VERIFIED"
    c2_status = "VERIFIED" if c2_pass else "FALSIFIED"
    order = {"FALSIFIED": 0, "UNSUPPORTED": 1, "PARTIALLY_VERIFIED": 2, "VERIFIED": 3}
    overall_status = min((c1_status, c2_status), key=lambda s: order[s])

    metrics: Dict[str, Any] = {
        "question": "Q42",
        "slug": "q42_bell",
        "prediction_id": "P-012",
        "date": "2026-12-26",
        "registry_ids": ["DF-QEC-01", "NABLA_S-QEC-02", "R-QEC-02", "SIGMA-QEC-01"],
        "config": {
            "df_values": list(DF_VALUES),
            "p_low_grid": list(P_LOW_GRID),
            "p_control_grid": list(P_CONTROL_GRID),
            "p_control_ext_grid": list(P_CONTROL_EXT_GRID),
            "p_fixed": P_FIXED,
            "chsh_bell_bound": 2.0,
            "tsirelson_bound": 2.0 * math.sqrt(2.0),
            "control_tolerance": 1e-9,
        },
        "c1_scaling": {
            "per_df_ols": per_df_ols,
            "pooled_adj_ols": {**pooled_adj, "passed": pooled_adj_pass},
            "pooled_adj_variance_decomp": {
                "within_df_x_frac": within_df_x_frac,
                "between_df_x_frac": between_df_x_frac,
                "fixed_p05_only_pooled_ols": fixed_p05_pooled_diag,
                "simpsons_paradox_present": bool(
                    pooled_adj["slope"] > 1.0
                    and all(per_df_ols[str(d)]["normalized_slope"] <= 1.0 + 1e-12 for d in DF_VALUES)
                ),
            },
            "pooled_raw_ols_diagnostic": pooled_raw,
            "code_low_noise_ols_diagnostic": diag_code_ols,
            "points": per_df_points,
            "all_per_df_passed": all_per_df_pass,
        },
        "c1_p_crit": {
            "css_majority": p_crit_css,
            "code_513": p_crit_513,
            "code_913_shor": p_crit_913,
            "steane_713_diag": p_crit_713,
            "strictly_monotonic": strictly_monotonic,
            "ratio_df3_over_df0": ratio_3_to_0,
            "ratio_ge_1p5": ratio_pass,
            "real_code_1side_pcrit_extends_over_df0": real_code_pcrit_extends,
            "two_sided_diagnostic": {
                "css_df0": p_crit_css_0_2side,
                "code_513": p_crit_513_2side,
                "code_913_shor": p_crit_913_2side,
                "steane_713": p_crit_713_2side,
            },
        },
        "c1_fixed_p05": {
            "exact_css_rational_crosscheck": exact_css_p05,
            "css_majority": fixed_p05_css,
            "unprotected_isotropic_depol_p05": obs_depol0_p05,
            "unprotected_isotropic_depol_2side_p05_diag": obs_depol0_2side_p05,
            "css_df0_total_err_vs_isotropic_ratio": float(
                fixed_p05_css["0"]["p_L_total"] / P_FIXED
            ),
            "code_513": {
                "d": 3,
                "Df": 1,
                "error_metrics": err_513_p05,
                "R_QEC_02_nines_ent": -math.log10(max(err_513_p05["p_ent_err"], 1e-16)),
                "R_QEC_02_nines_marg_avg": -math.log10(max(err_513_p05["p_marg_avg"], 1e-16)),
                "SIGMA_QEC_01_ent": err_513_p05["p_ent_err"] / P_FIXED,
                "SIGMA_QEC_01_marg_avg": err_513_p05["p_marg_avg"] / pl0_p05,
                "enum_CHSH": obs_513_enum,
                "direct_dm_64_CHSH": dm_513_bell["obs"],
                "direct_dm_64_noisy_herm_err": dm_513_bell["noisy_64_herm_err"],
                "direct_dm_64_noisy_tr_err": dm_513_bell["noisy_64_tr_err"],
                "max_dm_vs_enum_diff": diff_513_dm,
                "two_sided_CHSH_diag": obs_513_2side,
            },
            "code_913_shor": {
                "d": 3,
                "Df": 1,
                "error_metrics": err_913_p05,
                "R_QEC_02_nines_ent": -math.log10(max(err_913_p05["p_ent_err"], 1e-16)),
                "R_QEC_02_nines_marg_avg": -math.log10(max(err_913_p05["p_marg_avg"], 1e-16)),
                "SIGMA_QEC_01_ent": err_913_p05["p_ent_err"] / P_FIXED,
                "SIGMA_QEC_01_marg_avg": err_913_p05["p_marg_avg"] / pl0_p05,
                "factorized_CHSH": obs_913_fact,
                "direct_dm_1024_CHSH": dm_913_bell["obs"],
                "direct_dm_1024_noisy_herm_err": dm_913_bell["noisy_1024_herm_err"],
                "direct_dm_1024_noisy_tr_err": dm_913_bell["noisy_1024_tr_err"],
                "max_dm_vs_fact_diff": diff_913_dm,
                "two_sided_CHSH_diag": obs_913_2side,
            },
            "steane_713_diag": {
                "d": 3,
                "Df": 1,
                "p_I": p7_05[0],
                "p_X": p7_05[1],
                "p_Y": p7_05[2],
                "p_Z": p7_05[3],
                "p_ent_err": float(1.0 - p7_05[0]),
                "p_x_marg": float(p7_05[1] + p7_05[2]),
                "one_sided_CHSH": obs_713_1side,
                "two_sided_CHSH": obs_713_2side,
                "p_marg_ratio_vs_toy_css_df1": float(
                    (p7_05[1] + p7_05[2]) / fixed_p05_css["1"]["p_L"]
                ),
            },
            "css_passed": c1c_css_pass,
            "code_513_passed": c1c_513_pass,
            "code_913_passed": c1c_913_pass,
        },
        "scope_boundary_diagnostics": {
            "surrogate_quantum_bounds": surrogate_bounds_diag,
            "depol_zero_capacity_nocloning_p": 0.25,
            "depol_entanglement_breaking_p": 0.50,
            "indep_xz_ppt_separability_p": p_ppt_sep_xz,
            "generalized_shor_family": gen_shor_family,
            "generalized_shor_1side_df0_to_df3_ratio": float(shor_pc1_list[3] / shor_pc1_list[0]),
            "generalized_shor_1side_strictly_increasing": shor_1side_strictly_increasing,
            "one_sided_crossover_vs_df0": {
                "code_513": crossover_513,
                "code_913_shor": crossover_913,
                "steane_713": crossover_713,
            },
            "sigma_qec_01_drift_across_p": sigma_drift,
            "sigma_df1_ratio_0p05_over_0p001": sigma_df1_ratio_05_to_001,
        },
        "c2_controls": {
            "pinned_grid_count": len(control_rows),
            "extended_grid_max_S_max": max_s_max_ctrl,
            "extended_grid_max_S_canon": max_s_canon_ctrl,
            "pinned_grid_max_S_max": max_s_max_ctrl_pinned,
            "pinned_grid_max_S_canon": max_s_canon_ctrl_pinned,
            "max_dm_p05_diff": max_dm_ctrl_diff,
            "direct_dm_p05_checks": dm_ctrl_checks,
            "rows": control_rows,
            "passed": c2_pass,
        },
        "verdict_summary": {
            "C1_p012_literal_passed": c1_p012_literal_pass,
            "C1_real_code_pcrit_extends": real_code_pcrit_extends,
            "C1": c1_status,
            "C2": c2_status,
            "overall": overall_status,
        },
    }
    return metrics


def build_numerical_tests(m: Dict[str, Any]) -> List[Any]:
    """Direct numerical FormalGen NumericalTestSpec checks (zero boolean 1==1 tests)."""
    fg_dir = str(LAB_ROOT / "FORMALGEN")
    if fg_dir not in sys.path:
        sys.path.insert(0, fg_dir)
    from formalgen.pipeline import NumericalTestSpec

    tests: List[NumericalTestSpec] = []
    # C1 (a): Per-Df OLS slopes (within 5%) and R2 >= 0.999
    for df in DF_VALUES:
        row = m["c1_scaling"]["per_df_ols"][str(df)]
        tests.append(
            NumericalTestSpec(
                test_id=f"c1_per_df{df}_slope",
                description=f"Per-Df={df} log(p_L) vs log(p) OLS slope within 5% of Df+1={df+1}",
                evaluator=lambda v=row["slope"]: v,
                predicted=float(df + 1),
                rel_tol=0.05,
            )
        )
        tests.append(
            NumericalTestSpec(
                test_id=f"c1_per_df{df}_r2",
                description=f"Per-Df={df} log(p_L) vs log(p) OLS R2 >= 0.999",
                evaluator=lambda v=row["R2"]: v,
                predicted=1.0,
                rel_tol=0.001,
            )
        )
    # C1 (a): Combinatoric-offset-adjusted pooled OLS slope in [0.98, 1.02], R2 >= 0.999
    pa = m["c1_scaling"]["pooled_adj_ols"]
    tests.append(
        NumericalTestSpec(
            test_id="c1_pooled_adj_slope",
            description="Combinatoric-offset-adjusted pooled OLS slope in [0.98, 1.02]",
            evaluator=lambda v=pa["slope"]: v,
            predicted=1.0,
            rel_tol=0.02,
        )
    )
    tests.append(
        NumericalTestSpec(
            test_id="c1_pooled_adj_r2",
            description="Combinatoric-offset-adjusted pooled OLS R2 >= 0.999",
            evaluator=lambda v=pa["R2"]: v,
            predicted=1.0,
            rel_tol=0.001,
        )
    )
    # C1 (b): Direct numeric p_crit values (surrogate CSS Df=0..3, ratio, and real-code inversions)
    pc = m["c1_p_crit"]["css_majority"]
    pc0_exact = 0.75 * (1.0 - 1.0 / math.sqrt(2.0))
    for key, pred in (
        ("0", pc0_exact),
        ("1", 0.3617714317),
        ("2", 0.4306601972),
        ("3", 0.4726436816),
    ):
        tests.append(
            NumericalTestSpec(
                test_id=f"c1_p_crit_css_df{key}",
                description=f"Surrogate CSS Df={key} bisected p_crit matches analytic root",
                evaluator=lambda v=pc[key]: v,
                predicted=pred,
                rel_tol=1e-6,
            )
        )
    tests.append(
        NumericalTestSpec(
            test_id="c1_p_crit_ratio_df3_over_df0",
            description="Surrogate CSS ratio p_crit(3) / p_crit(0) >= 1.5 (exact 2.151609)",
            evaluator=lambda v=m["c1_p_crit"]["ratio_df3_over_df0"]: v,
            predicted=2.151608568,
            rel_tol=1e-6,
        )
    )
    min_pc_step = min(pc[str(i + 1)] - pc[str(i)] for i in range(3))
    tests.append(
        NumericalTestSpec(
            test_id="c1_p_crit_min_monotonic_step",
            description="Minimum positive step p_crit(Df+1) - p_crit(Df) across Df=0..3",
            evaluator=lambda v=min_pc_step: v,
            predicted=0.0419834844,
            rel_tol=1e-5,
        )
    )
    tests.append(
        NumericalTestSpec(
            test_id="c1_p_crit_code513_1side",
            description="Real [[5,1,3]] 1-sided p_crit (inverted below unprotected 0.219670)",
            evaluator=lambda v=m["c1_p_crit"]["code_513"]: v,
            predicted=0.1840901592,
            rel_tol=1e-6,
        )
    )
    tests.append(
        NumericalTestSpec(
            test_id="c1_p_crit_code913_1side",
            description="Real [[9,1,3]] Shor 1-sided p_crit (inverted below unprotected 0.219670)",
            evaluator=lambda v=m["c1_p_crit"]["code_913_shor"]: v,
            predicted=0.1782456883,
            rel_tol=1e-6,
        )
    )
    # C1 (c): Direct numeric p=0.05 CHSH values, exact rational CSS Df=2 identities, and DM diffs
    for df in DF_VALUES:
        f_exact = float(1 - css_logical_error_rate_exact(Fraction(1, 20), df))
        s_exact = 2.0 * math.sqrt(2.0) * (2.0 * f_exact - 1.0)
        tests.append(
            NumericalTestSpec(
                test_id=f"c1_p05_css_df{df}_smax",
                description=f"CSS Df={df} Horodecki S_max at p=0.05 matches exact rational value",
                evaluator=lambda v=m["c1_fixed_p05"]["css_majority"][str(df)]["CHSH_S_max"]: v,
                predicted=s_exact,
                rel_tol=1e-12,
            )
        )
    f2_exact = Fraction(2024287, 2025000)
    tests.append(
        NumericalTestSpec(
            test_id="c1_p05_css_df2_f_marg",
            description="Exact CSS Df=2 marginal fidelity F_marg = 1 - p_L(0.05, 2) = 2024287/2025000",
            evaluator=lambda v=m["c1_fixed_p05"]["css_majority"]["2"]["F_marg"]: v,
            predicted=float(f2_exact),
            rel_tol=1e-12,
        )
    )
    tests.append(
        NumericalTestSpec(
            test_id="c1_p05_css_df2_f_ent",
            description="Exact CSS Df=2 Bell entanglement fidelity F_ent = (2024287/2025000)^2",
            evaluator=lambda v=m["c1_fixed_p05"]["css_majority"]["2"]["F_ent"]: v,
            predicted=float(f2_exact ** 2),
            rel_tol=1e-12,
        )
    )
    tests.append(
        NumericalTestSpec(
            test_id="c1_p05_css_df2_chsh_sq",
            description="Exact CSS Df=2 Horodecki squared CHSH = 8*(2*F_marg - 1)^2",
            evaluator=lambda v=m["c1_fixed_p05"]["css_majority"]["2"]["CHSH_S_max"] ** 2: v,
            predicted=float(8 * (2 * f2_exact - 1) ** 2),
            rel_tol=1e-12,
        )
    )
    c5 = m["c1_fixed_p05"]["code_513"]
    c9 = m["c1_fixed_p05"]["code_913_shor"]
    tests.append(
        NumericalTestSpec(
            test_id="c1_p05_code513_smax",
            description="Exact [[5,1,3]] 1-sided Horodecki S_max at p=0.05 (> 2.65 and > Df=0)",
            evaluator=lambda v=c5["enum_CHSH"]["S_max"]: v,
            predicted=2.744208437,
            rel_tol=1e-7,
        )
    )
    tests.append(
        NumericalTestSpec(
            test_id="c1_p05_code513_dm_diff",
            description="[[5,1,3]] 64x64 DM vs 1024-string enumeration max abs diff <= 1e-12",
            evaluator=lambda v=c5["max_dm_vs_enum_diff"]: v,
            predicted=0.0,
            rel_tol=1e-12,
        )
    )
    tests.append(
        NumericalTestSpec(
            test_id="c1_p05_code913_smax",
            description="Exact [[9,1,3]] Shor 1-sided Horodecki S_max at p=0.05 (> 2.65 and > Df=0)",
            evaluator=lambda v=c9["factorized_CHSH"]["S_max"]: v,
            predicted=2.731745095,
            rel_tol=1e-7,
        )
    )
    tests.append(
        NumericalTestSpec(
            test_id="c1_p05_code913_s_canon",
            description="Exact [[9,1,3]] Shor 1-sided canonical S_canon at p=0.05",
            evaluator=lambda v=c9["factorized_CHSH"]["S_canon"]: v,
            predicted=2.731421374,
            rel_tol=1e-7,
        )
    )
    tests.append(
        NumericalTestSpec(
            test_id="c1_p05_code913_dm_diff",
            description="[[9,1,3]] Shor 1024x1024 DM vs factorized channel max abs diff <= 1e-12",
            evaluator=lambda v=c9["max_dm_vs_fact_diff"]: v,
            predicted=0.0,
            rel_tol=1e-12,
        )
    )
    # C2: Direct numerical classical control bounds (zero booleans)
    cc = m["c2_controls"]
    tests.append(
        NumericalTestSpec(
            test_id="c2_pinned_max_s_max",
            description="Pinned grid (72 rows) max Horodecki S_max equals classical bound 2.0",
            evaluator=lambda v=cc["pinned_grid_max_S_max"]: v,
            predicted=2.0,
            rel_tol=5e-10,
        )
    )
    tests.append(
        NumericalTestSpec(
            test_id="c2_extended_max_s_max",
            description="Extended grid (p up to 1.0) max Horodecki S_max equals 2.0",
            evaluator=lambda v=cc["extended_grid_max_S_max"]: v,
            predicted=2.0,
            rel_tol=5e-10,
        )
    )
    tests.append(
        NumericalTestSpec(
            test_id="c2_pinned_max_s_canon",
            description="Pinned grid max canonical S_canon equals sqrt(2)",
            evaluator=lambda v=cc["pinned_grid_max_S_canon"]: v,
            predicted=math.sqrt(2.0),
            rel_tol=1e-9,
        )
    )
    tests.append(
        NumericalTestSpec(
            test_id="c2_dm_p05_max_diff",
            description="Direct DM C2 controls at p=0.05 match enumeration within 1e-12",
            evaluator=lambda v=cc["max_dm_p05_diff"]: v,
            predicted=0.0,
            rel_tol=1e-12,
        )
    )
    tests.append(
        NumericalTestSpec(
            test_id="c2_dm_p05_code513_sep_smax",
            description="[[5,1,3]] 64x64 DM separable control S_max at p=0.05",
            evaluator=lambda v=cc["direct_dm_p05_checks"]["code_513_separable"]["S_max"]: v,
            predicted=1.940448395062,
            rel_tol=1e-8,
        )
    )
    tests.append(
        NumericalTestSpec(
            test_id="c2_dm_p05_code913_sep_smax",
            description="[[9,1,3]] 1024x1024 DM separable control S_max at p=0.05",
            evaluator=lambda v=cc["direct_dm_p05_checks"]["code_913_separable"]["S_max"]: v,
            predicted=1.901669869765,
            rel_tol=1e-8,
        )
    )
    return tests


def seal_evidence(metrics: Dict[str, Any]) -> Dict[str, Any]:
    fg_dir = str(LAB_ROOT / "FORMALGEN")
    if fg_dir not in sys.path:
        sys.path.insert(0, fg_dir)
    from formalgen.loader import mechanism_from_json
    from formalgen.pipeline import FormalGenPipeline, certify_mechanism_with_evidence

    tests = build_numerical_tests(metrics)
    payload = {
        "schema": "formula.q42_evidence.v2",
        "question": "Q42",
        "slug": "q42_bell",
        "prediction_id": "P-012",
        "verdict_summary": metrics["verdict_summary"],
        "c1_per_df_ols": {
            k: {
                "slope": v["slope"],
                "target_slope": v["target_slope"],
                "normalized_slope": v["normalized_slope"],
                "rel_err_vs_target": v["rel_err_vs_target"],
                "R2": v["R2"],
                "intercept": v["intercept"],
                "passed": v["passed"],
            }
            for k, v in metrics["c1_scaling"]["per_df_ols"].items()
        },
        "c1_pooled_adj_ols": metrics["c1_scaling"]["pooled_adj_ols"],
        "c1_pooled_adj_variance_decomp": metrics["c1_scaling"]["pooled_adj_variance_decomp"],
        "c1_pooled_raw_ols_diagnostic": metrics["c1_scaling"]["pooled_raw_ols_diagnostic"],
        "c1_p_crit": metrics["c1_p_crit"],
        "c1_fixed_p05_css": {
            k: {
                "p_L": v["p_L"],
                "p_L_total": v["p_L_total"],
                "F_marg": v["F_marg"],
                "F_ent": v["F_ent"],
                "S_from_F_ent": v["S_from_F_ent"],
                "CHSH_S_max": v["CHSH_S_max"],
                "CHSH_S_canon": v["CHSH_S_canon"],
                "R_QEC_02_nines": v["R_QEC_02_nines"],
                "SIGMA_QEC_01": v["SIGMA_QEC_01"],
            }
            for k, v in metrics["c1_fixed_p05"]["css_majority"].items()
        },
        "c1_fixed_p05_code_513": {
            "p_ent_err": metrics["c1_fixed_p05"]["code_513"]["error_metrics"]["p_ent_err"],
            "S_max": metrics["c1_fixed_p05"]["code_513"]["enum_CHSH"]["S_max"],
            "S_canon": metrics["c1_fixed_p05"]["code_513"]["enum_CHSH"]["S_canon"],
            "max_dm_vs_enum_diff": metrics["c1_fixed_p05"]["code_513"]["max_dm_vs_enum_diff"],
            "two_sided_S_max": metrics["c1_fixed_p05"]["code_513"]["two_sided_CHSH_diag"]["S_max"],
        },
        "c1_fixed_p05_code_913": {
            "p_ent_err": metrics["c1_fixed_p05"]["code_913_shor"]["error_metrics"]["p_ent_err"],
            "S_max": metrics["c1_fixed_p05"]["code_913_shor"]["factorized_CHSH"]["S_max"],
            "S_canon": metrics["c1_fixed_p05"]["code_913_shor"]["factorized_CHSH"]["S_canon"],
            "max_dm_vs_fact_diff": metrics["c1_fixed_p05"]["code_913_shor"]["max_dm_vs_fact_diff"],
            "two_sided_S_max": metrics["c1_fixed_p05"]["code_913_shor"]["two_sided_CHSH_diag"]["S_max"],
        },
        "scope_boundary_diagnostics": metrics["scope_boundary_diagnostics"],
        "c2_controls_summary": {
            k: v for k, v in metrics["c2_controls"].items() if k != "rows"
        },
        "upstream_q07_receipt_hash": Q7_RECEIPT_HASH,
    }
    sealed = certify_mechanism_with_evidence(
        MECHANISM_PATH,
        payload,
        numerical_tests=tests,
        upstream_receipt_hash=Q7_RECEIPT_HASH,
        operation="evidence_q42_bell_p012_v2",
        fail_on_reject=True,
    )
    EVIDENCE_PATH.write_text(
        json.dumps(sealed, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )

    q25_path = V23_ROOT / "q25_sigma" / "q25_sigma.mechanism.json"
    q07_path = V23_ROOT / "q07_multiscale" / "q07_multiscale.mechanism.json"
    pipe = FormalGenPipeline()
    r25 = pipe.register_mechanism(mechanism_from_json(q25_path))
    pipe.register_mechanism(
        mechanism_from_json(q07_path), parent_receipt_hash=r25.canonical_receipt["receipt_hash"]
    )
    r42 = pipe.register_mechanism(
        mechanism_from_json(MECHANISM_PATH), parent_receipt_hash=Q7_RECEIPT_HASH
    )
    ch07_42 = pipe.certify_chain(("q07_multiscale", "q42_bell"), require_equations=True)
    ch25_07_42 = pipe.certify_chain(("q25_sigma", "q07_multiscale", "q42_bell"), require_equations=True)
    return {
        "sealed": sealed,
        "r42_accepted": r42.accepted,
        "chain_q07_q42": ch07_42,
        "chain_q25_q07_q42": ch25_07_42,
    }


def print_report(m: Dict[str, Any], fg_info: Dict[str, Any] | None) -> None:
    print("=== Q42 (q42_bell) CHSH Bell Protection Verification (P-012, post-Stage-6) ===")
    print(f"p_low_grid (10 log-spaced): [{P_LOW_GRID[0]:.6f}, ..., {P_LOW_GRID[-1]:.6f}]")
    print("")
    print("--- C1 (a): Per-Df OLS log(p_L) vs log(p) ---")
    print("Df  d  target  slope      norm_slp  rel_err     R2          intercept   pass")
    for df in DF_VALUES:
        r = m["c1_scaling"]["per_df_ols"][str(df)]
        print(
            f"{df}   {2*df+1}  {r['target_slope']:.1f}     "
            f"{r['slope']:.6f}   {r['normalized_slope']:.6f}  {r['rel_err_vs_target']:+.4%}    "
            f"{r['R2']:.8f}  {r['intercept']:+.6f}   {r['passed']}"
        )
    pa = m["c1_scaling"]["pooled_adj_ols"]
    vd = m["c1_scaling"]["pooled_adj_variance_decomp"]
    pr = m["c1_scaling"]["pooled_raw_ols_diagnostic"]
    print(
        f"Pooled adjusted OLS (n={pa['n']}): slope={pa['slope']:.6f}, "
        f"intercept={pa['intercept']:+.6f}, R2={pa['R2']:.8f}, pass={pa['passed']}"
    )
    print(
        f"Pooled X-variance: within_Df={vd['within_df_x_frac']:.4%}, "
        f"between_Df={vd['between_df_x_frac']:.4%}, "
        f"fixed_p05_R2={vd['fixed_p05_only_pooled_ols']['R2']:.8f}, "
        f"simpsons_paradox={vd['simpsons_paradox_present']}"
    )
    print(
        f"Pooled raw OLS diag (n={pr['n']}): slope={pr['slope']:.6f}, "
        f"intercept={pr['intercept']:+.6f}, R2={pr['R2']:.8f}"
    )
    print("")
    print("--- C1 (b): Bisected critical thresholds p_crit (CHSH(p) = 2.0) ---")
    for df in DF_VALUES:
        print(f"  CSS surrogate Df={df} (d={2*df+1}): p_crit={m['c1_p_crit']['css_majority'][str(df)]:.9f}")
    print(f"  [[5,1,3]] (d=3, Df=1): p_crit={m['c1_p_crit']['code_513']:.9f}")
    print(f"  [[9,1,3]] (d=3, Df=1): p_crit={m['c1_p_crit']['code_913_shor']:.9f}")
    print(f"  Steane [[7,1,3]] diag: p_crit={m['c1_p_crit']['steane_713_diag']:.9f}")
    print(
        f"  Surrogate strictly monotonic={m['c1_p_crit']['strictly_monotonic']}, "
        f"p_crit(3)/p_crit(0)={m['c1_p_crit']['ratio_df3_over_df0']:.6f}, "
        f"real_code_1side_extends={m['c1_p_crit']['real_code_1side_pcrit_extends_over_df0']}"
    )
    d2 = m["c1_p_crit"]["two_sided_diagnostic"]
    print(
        f"  Two-sided diag p_crit: css_df0={d2['css_df0']:.9f}, "
        f"513={d2['code_513']:.9f}, 913={d2['code_913_shor']:.9f}, 713={d2['steane_713']:.9f}"
    )
    print("")
    print("--- C1 (c): Fixed p = 0.05 sub-threshold check ---")
    for df in DF_VALUES:
        r = m["c1_fixed_p05"]["css_majority"][str(df)]
        sig_s = "N/A     " if r["SIGMA_QEC_01"] is None else f"{r['SIGMA_QEC_01']:.6f}"
        print(
            f"  CSS Df={df}: p_L={r['p_L']:.9e}, p_tot={r['p_L_total']:.6f}, "
            f"F_marg={r['F_marg']:.6f}, F_ent={r['F_ent']:.6f}, S(F_ent)={r['S_from_F_ent']:.6f}, "
            f"S_max={r['CHSH_S_max']:.9f}, R={r['R_QEC_02_nines']:.4f}, sigma={sig_s}"
        )
    c5 = m["c1_fixed_p05"]["code_513"]
    c9 = m["c1_fixed_p05"]["code_913_shor"]
    c7 = m["c1_fixed_p05"]["steane_713_diag"]
    print(
        f"  [[5,1,3]]: p_ent={c5['error_metrics']['p_ent_err']:.9e}, "
        f"S_max={c5['enum_CHSH']['S_max']:.9f}, dm_diff={c5['max_dm_vs_enum_diff']:.3e}, "
        f"two_sided_S_max={c5['two_sided_CHSH_diag']['S_max']:.9f}"
    )
    print(
        f"  [[9,1,3]]: p_ent={c9['error_metrics']['p_ent_err']:.9e}, "
        f"S_max={c9['factorized_CHSH']['S_max']:.9f}, S_canon={c9['factorized_CHSH']['S_canon']:.9f}, "
        f"dm_diff={c9['max_dm_vs_fact_diff']:.3e}, two_sided_S_max={c9['two_sided_CHSH_diag']['S_max']:.9f}"
    )
    print(
        f"  Steane [[7,1,3]] diag: p_marg={c7['p_x_marg']:.6f} ({c7['p_marg_ratio_vs_toy_css_df1']:.2f}x toy Df=1), "
        f"S_1s={c7['one_sided_CHSH']['S_max']:.6f}, S_2s={c7['two_sided_CHSH']['S_max']:.6f}"
    )
    print(
        f"  CSS Df=0 p_L_total/isotropic_p={m['c1_fixed_p05']['css_df0_total_err_vs_isotropic_ratio']:.4f}x, "
        f"exact CSS Df=2 p_L(1/20)={m['c1_fixed_p05']['exact_css_rational_crosscheck']['2']['p_L_exact_fraction']}"
    )
    print("")
    print("--- Stage 6 Scope-Boundary Diagnostics ---")
    sd = m["scope_boundary_diagnostics"]
    print(
        f"  Limits: depol_nocloning={sd['depol_zero_capacity_nocloning_p']:.4f}, "
        f"indep_xz_PPT_sep={sd['indep_xz_ppt_separability_p']:.4f}, "
        f"depol_EB={sd['depol_entanglement_breaking_p']:.4f}"
    )
    for k, v in sd["generalized_shor_family"].items():
        print(
            f"  Gen Shor {k:10s}: S_1s(0.05)={v['S_max_1side_05']:.6f}, "
            f"S_2s(0.05)={v['S_max_2side_05']:.6f}, p_crit_1s={v['p_crit_1side']:.6f}, p_crit_2s={v['p_crit_2side']:.6f}"
        )
    print(
        f"  Gen Shor Df=0..3 ratio={sd['generalized_shor_1side_df0_to_df3_ratio']:.4f}, "
        f"strictly_increasing={sd['generalized_shor_1side_strictly_increasing']}"
    )
    xo = sd["one_sided_crossover_vs_df0"]
    print(
        f"  1-sided crossover p* vs Df=0: 513={xo['code_513']:.6f}, "
        f"913={xo['code_913_shor']:.6f}, 713={xo['steane_713']:.6f}"
    )
    print(
        f"  SIGMA-QEC-01(Df=1) drift: p=0.001->{sd['sigma_qec_01_drift_across_p']['0.001']['1']:.6f}, "
        f"p=0.005->{sd['sigma_qec_01_drift_across_p']['0.005']['1']:.6f}, "
        f"p=0.05->{sd['sigma_qec_01_drift_across_p']['0.05']['1']:.6f} "
        f"(ratio={sd['sigma_df1_ratio_0p05_over_0p001']:.2f}x)"
    )
    print("")
    print("--- C2: Separable and product classical controls ---")
    cc = m["c2_controls"]
    print(
        f"  Pinned grid ({cc['pinned_grid_count']} rows): "
        f"max_S_max={cc['pinned_grid_max_S_max']:.12f}, max_S_canon={cc['pinned_grid_max_S_canon']:.12f}"
    )
    print(
        f"  Extended grid (p up to 1.0): max_S_max={cc['extended_grid_max_S_max']:.12f}, "
        f"max_dm_p05_diff={cc['max_dm_p05_diff']:.3e}, pass={cc['passed']}"
    )
    print("")
    if fg_info is not None:
        cert = fg_info["sealed"]["formalgen_certification"]
        rec = fg_info["sealed"]["receipt"]
        n_run = len(cert["numerical_results"])
        n_pass = sum(1 for r in cert["numerical_results"] if r["passed"])
        out07 = fg_info["chain_q07_q42"].get("computed_output")
        out25 = fg_info["chain_q25_q07_q42"].get("computed_output")
        print(
            f"FormalGen certification: accepted={cert['accepted']}, "
            f"lean_status={cert['lean_status']}, numerical_tests={n_pass}/{n_run}"
        )
        print(
            f"FormalGen chain q07_multiscale -> q42_bell: "
            f"certified={fg_info['chain_q07_q42']['certified']}, "
            f"scope={fg_info['chain_q07_q42'].get('scope')}, "
            f"output={out07}"
        )
        print(
            f"FormalGen chain q25_sigma -> q07_multiscale -> q42_bell: "
            f"certified={fg_info['chain_q25_q07_q42']['certified']}, "
            f"scope={fg_info['chain_q25_q07_q42'].get('scope')}, "
            f"output={out25}"
        )
        print(
            f"Non-hollow bridge check (output differs for sigma=1/2 vs 1/16): "
            f"{out07 != out25}"
        )
        print(f"formalgen_lean_lock_sha256={cert['lean_lock_sha256']}")
        print(f"formalgen_receipt_sha256={rec['receipt_hash']}")
        print(f"mechanism_receipt_hash={cert['mechanism_receipt_hash']}")
        print(f"upstream_receipt_hash={cert['upstream_receipt_hash']}")
    vs = m["verdict_summary"]
    print(
        f"Claim statuses: C1={vs['C1']} (p012_literal={vs['C1_p012_literal_passed']}, "
        f"real_code_pcrit_extends={vs['C1_real_code_pcrit_extends']}), "
        f"C2={vs['C2']} -> Overall={vs['overall']}"
    )


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = run_experiment()
    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    fg_info = None
    if MECHANISM_PATH.is_file():
        fg_info = seal_evidence(metrics)
    print_report(metrics, fg_info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
