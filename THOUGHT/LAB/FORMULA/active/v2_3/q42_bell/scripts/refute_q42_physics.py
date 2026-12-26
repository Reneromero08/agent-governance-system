#!/usr/bin/env python3
"""Adversarial Refuter A script for Q42 (q42_bell, prediction P-012).

Lens: Quantum channel physics, noise model sensitivity, two-sided vs
single-sided thresholds, independent OLS/Horodecki verification, ablation,
permutation, seed-sensitivity, mundane controls, and C2 adversarial states.

Zero code is imported from run_q42_bell.py. Every channel, observable,
optimizer, and statistical check is independently re-derived from scratch.
Strict 7-bit ASCII only.
"""
from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy import optimize, stats

SCRIPT_PATH = Path(__file__).resolve()
QDIR = SCRIPT_PATH.parents[1]
METRICS_PATH = QDIR / "results" / "q42_metrics.json"

# --------------------------------------------------------- basic Pauli algebra
I2 = np.eye(2, dtype=np.complex128)
X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
PMAP = {"I": I2, "X": X2, "Y": Y2, "Z": Z2}
PLIST = (I2, X2, Y2, Z2)
PXYZ = (X2, Y2, Z2)

KET_00 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
KET_11 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.complex128)
KET_P = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
KET_M = np.array([1.0, -1.0], dtype=np.complex128) / math.sqrt(2.0)
KET_PI = np.array([1.0, 1.0j], dtype=np.complex128) / math.sqrt(2.0)
PHI_PLUS = (KET_00 + KET_11) / math.sqrt(2.0)
RHO_PHI_PLUS = np.outer(PHI_PLUS, PHI_PLUS.conj())
RHO_SEP = 0.5 * (np.outer(KET_00, KET_00.conj()) + np.outer(KET_11, KET_11.conj()))
RHO_PROD = np.outer(KET_00, KET_00.conj())


def kron_seq(mats: Sequence[np.ndarray]) -> np.ndarray:
    res = mats[0]
    for m in mats[1:]:
        res = np.kron(res, m)
    return res


def pauli_matrix_from_str(s: str) -> np.ndarray:
    return kron_seq([PMAP[c] for c in s])


def check_dm(rho: np.ndarray, tol: float = 1e-10) -> Tuple[float, float, float]:
    if rho.shape != (4, 4):
        raise ValueError(f"Expected 4x4, got {rho.shape}")
    herm = float(np.max(np.abs(rho - rho.conj().T)))
    tr = float(abs(np.trace(rho) - 1.0))
    ev = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    minev = float(np.min(ev))
    if herm > tol or tr > tol or minev < -tol:
        raise ValueError(f"Invalid DM: herm={herm:.3e}, tr={tr:.3e}, minev={minev:.3e}")
    return herm, tr, minev


def corr_matrix_t(rho: np.ndarray) -> np.ndarray:
    check_dm(rho)
    t = np.empty((3, 3), dtype=np.float64)
    for i, si in enumerate(PXYZ):
        for j, sj in enumerate(PXYZ):
            t[i, j] = float(np.real(np.trace(rho @ np.kron(si, sj))))
    return t


def horodecki_s_max(rho: np.ndarray) -> Dict[str, Any]:
    """Compute S_max independently via SVD of T and via eigvalsh(T^T @ T)."""
    t = corr_matrix_t(rho)
    sv = np.linalg.svd(t, compute_uv=False)
    s_svd = 2.0 * math.sqrt(float(sv[0] * sv[0] + sv[1] * sv[1]))
    u = np.sort(np.maximum(0.0, np.linalg.eigvalsh(t.T @ t)))[::-1]
    s_eig = 2.0 * math.sqrt(float(u[0] + u[1]))
    if abs(s_svd - s_eig) > 1e-12:
        raise AssertionError(f"SVD vs eigvalsh Horodecki mismatch: {s_svd} vs {s_eig}")
    b_canon = math.sqrt(2.0) * (np.kron(Z2, Z2) + np.kron(X2, X2))
    s_canon = float(np.real(np.trace(rho @ b_canon)))
    return {
        "S_max": s_svd,
        "S_max_eig": s_eig,
        "S_canon": s_canon,
        "T": t,
        "sv": sv,
    }


def _unit_vec(theta: float, phi: float) -> np.ndarray:
    st = math.sin(theta)
    return np.array([st * math.cos(phi), st * math.sin(phi), math.cos(theta)], dtype=np.float64)


def _bloch_op(v: np.ndarray) -> np.ndarray:
    return v[0] * X2 + v[1] * Y2 + v[2] * Z2


def chsh_operator_expectation(
    rho: np.ndarray, a: np.ndarray, ap: np.ndarray, b: np.ndarray, bp: np.ndarray
) -> float:
    oa = _bloch_op(a)
    oap = _bloch_op(ap)
    ob = _bloch_op(b)
    obp = _bloch_op(bp)
    chsh_op = np.kron(oa, ob + obp) + np.kron(oap, ob - obp)
    return float(np.real(np.trace(rho @ chsh_op)))


def optimize_chsh_bloch(
    rho: np.ndarray, n_starts: int = 24, seed: int = 20261226
) -> Dict[str, Any]:
    """Direct numerical maximization of |CHSH(a, a', b, b')| over S^2 x 4."""
    t = corr_matrix_t(rho)
    rng = np.random.default_rng(seed)

    def neg_abs_s(angles: np.ndarray) -> float:
        a = _unit_vec(float(angles[0]), float(angles[1]))
        ap = _unit_vec(float(angles[2]), float(angles[3]))
        b = _unit_vec(float(angles[4]), float(angles[5]))
        bp = _unit_vec(float(angles[6]), float(angles[7]))
        val = float(a @ t @ (b + bp) + ap @ t @ (b - bp))
        return -abs(val)

    best_val = -1.0
    best_x = np.zeros(8, dtype=np.float64)
    bounds = [(0.0, math.pi), (0.0, 2.0 * math.pi)] * 4

    # Seed one start from canonical CHSH angles and rest random on sphere
    inits: List[np.ndarray] = [
        np.array([0.0, 0.0, math.pi / 2.0, 0.0, math.pi / 4.0, 0.0, math.pi / 4.0, math.pi])
    ]
    for _ in range(n_starts):
        x0 = np.empty(8, dtype=np.float64)
        for k in range(4):
            x0[2 * k] = math.acos(float(rng.uniform(-1.0, 1.0)))
            x0[2 * k + 1] = float(rng.uniform(0.0, 2.0 * math.pi))
        inits.append(x0)

    for x0 in inits:
        res = optimize.minimize(neg_abs_s, x0, method="L-BFGS-B", bounds=bounds)
        val = -float(res.fun)
        if val > best_val:
            best_val = val
            best_x = res.x.copy()

    # Verify winning angles with full 4x4 CHSH matrix expectation value
    a = _unit_vec(float(best_x[0]), float(best_x[1]))
    ap = _unit_vec(float(best_x[2]), float(best_x[3]))
    b = _unit_vec(float(best_x[4]), float(best_x[5]))
    bp = _unit_vec(float(best_x[6]), float(best_x[7]))
    s_matrix = abs(chsh_operator_expectation(rho, a, ap, b, bp))
    return {
        "S_opt_tensor": best_val,
        "S_opt_4x4": s_matrix,
        "matrix_vs_tensor_diff": abs(best_val - s_matrix),
    }


def apply_pauli_q0(rho: np.ndarray, probs: Tuple[float, float, float, float]) -> np.ndarray:
    out = np.zeros_like(rho)
    for w, pmat in zip(probs, PLIST):
        if w != 0.0:
            k = np.kron(pmat, I2)
            out += w * (k @ rho @ k.conj().T)
    return out


def apply_pauli_q1(rho: np.ndarray, probs: Tuple[float, float, float, float]) -> np.ndarray:
    out = np.zeros_like(rho)
    for w, pmat in zip(probs, PLIST):
        if w != 0.0:
            k = np.kron(I2, pmat)
            out += w * (k @ rho @ k.conj().T)
    return out


def apply_pauli_both(rho: np.ndarray, probs: Tuple[float, float, float, float]) -> np.ndarray:
    return apply_pauli_q1(apply_pauli_q0(rho, probs), probs)


def apply_biased_pauli_n_single(
    rho: np.ndarray, n_qubits: int, target: int, probs: Tuple[float, float, float, float]
) -> np.ndarray:
    """Apply arbitrary single-qubit Pauli channel via explicit 2x2 einsum contraction."""
    left = 1 << target
    right = 1 << (n_qubits - target - 1)
    r6 = rho.reshape((left, 2, right, left, 2, right))
    out = np.zeros_like(r6)
    for w, op in zip(probs, PLIST):
        if w == 0.0:
            continue
        # Contract op on ket index (axis 1) and op.conj() on bra index (axis 4)
        tmp = np.einsum("ab,lbrjdm->larjdm", op, r6, optimize=True)
        tmp = np.einsum("cd,larjdm->larjcm", op.conj(), tmp, optimize=True)
        out += w * tmp
    dim = 1 << n_qubits
    return out.reshape((dim, dim))


def depol_probs(p: float) -> Tuple[float, float, float, float]:
    return (1.0 - p, p / 3.0, p / 3.0, p / 3.0)


def biased_pauli_probs(p: float, eta: float, dominant: str = "Z") -> Tuple[float, float, float, float]:
    """Biased noise with total error probability p; dominant/other ratio = 2*eta."""
    p_other = p / (2.0 * (eta + 1.0))
    p_dom = p - 2.0 * p_other
    if dominant == "Z":
        return (1.0 - p, p_other, p_other, p_dom)
    if dominant == "X":
        return (1.0 - p, p_dom, p_other, p_other)
    if dominant == "Y":
        return (1.0 - p, p_other, p_dom, p_other)
    raise ValueError(f"Unknown dominant Pauli: {dominant}")


# ----------------------------------------- 1. independent CSS majority channel
def css_pl_binom(p: float, df: int) -> float:
    return float(stats.binom.sf(df, 2 * df + 1, 2.0 * p / 3.0))


def css_pl_exact(p_frac: Fraction, df: int) -> Fraction:
    q = Fraction(2, 3) * p_frac
    n = 2 * df + 1
    tot = Fraction(0)
    for k in range(df + 1, n + 1):
        tot += math.comb(n, k) * (q ** k) * ((1 - q) ** (n - k))
    return tot


def apply_css_channel(
    rho: np.ndarray, p: float, df: int, two_sided: bool = False, q_override: Tuple[float, float] | None = None
) -> np.ndarray:
    """Apply sequential independent X and Z logical flip channels."""
    if q_override is None:
        pl_x = css_pl_binom(p, df)
        pl_z = pl_x
    else:
        qx, qz = q_override
        pl_x = float(stats.binom.sf(df, 2 * df + 1, qx))
        pl_z = float(stats.binom.sf(df, 2 * df + 1, qz))
    probs = ((1.0 - pl_x) * (1.0 - pl_z), pl_x * (1.0 - pl_z), pl_x * pl_z, (1.0 - pl_x) * pl_z)
    if two_sided:
        return apply_pauli_both(rho, probs)
    return apply_pauli_q0(rho, probs)


# ----------------------------------------- 2. independent [[5,1,3]] matrix code
class IndependentCode513:
    GENS = ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")
    XL_STR = "XXXXX"
    ZL_STR = "ZZZZZ"

    def __init__(self) -> None:
        self.g_mats = [pauli_matrix_from_str(g) for g in self.GENS]
        self.xl_mat = pauli_matrix_from_str(self.XL_STR)
        self.zl_mat = pauli_matrix_from_str(self.ZL_STR)
        eye32 = np.eye(32, dtype=np.complex128)

        # Verify mutual commutativity of generators and logical operators
        for i in range(4):
            for j in range(i + 1, 4):
                comm = float(np.max(np.abs(self.g_mats[i] @ self.g_mats[j] - self.g_mats[j] @ self.g_mats[i])))
                if comm > 1e-13:
                    raise AssertionError("[[5,1,3]] generators do not commute")
        for g in self.g_mats:
            if float(np.max(np.abs(g @ self.xl_mat - self.xl_mat @ g))) > 1e-13:
                raise AssertionError("X_L fails to commute with stabilizer")
            if float(np.max(np.abs(g @ self.zl_mat - self.zl_mat @ g))) > 1e-13:
                raise AssertionError("Z_L fails to commute with stabilizer")
        if float(np.max(np.abs(self.xl_mat @ self.zl_mat + self.zl_mat @ self.xl_mat))) > 1e-13:
            raise AssertionError("X_L and Z_L do not anticommute")

        # Build exact 32x32 syndrome projectors and verify completeness
        self.proj: List[np.ndarray] = []
        p_sum = np.zeros((32, 32), dtype=np.complex128)
        for syn in range(16):
            pr = eye32.copy()
            for gi, gm in enumerate(self.g_mats):
                sign = -1.0 if ((syn >> (3 - gi)) & 1) else 1.0
                pr = pr @ (0.5 * (eye32 + sign * gm))
            if abs(np.trace(pr) - 2.0) > 1e-12:
                raise AssertionError(f"[[5,1,3]] projector {syn} trace != 2")
            self.proj.append(pr)
            p_sum += pr
        if float(np.max(np.abs(p_sum - eye32))) > 1e-12:
            raise AssertionError("[[5,1,3]] syndrome projectors fail completeness")

        # Logical basis vectors inside P_0 via Z_L eigenbasis
        p0 = self.proj[0]
        vals, vecs = np.linalg.eigh(0.5 * (p0 + p0.conj().T))
        code_basis = vecs[:, vals > 0.5]
        if code_basis.shape != (32, 2):
            raise AssertionError("[[5,1,3]] code space dimension != 2")
        z_sub = code_basis.conj().T @ self.zl_mat @ code_basis
        zv, zvecs = np.linalg.eigh(0.5 * (z_sub + z_sub.conj().T))
        # zv sorted ascending: -1 is |1_L>, +1 is |0_L>
        ket1 = code_basis @ zvecs[:, 0]
        ket0 = code_basis @ zvecs[:, 1]
        # Fix relative phase so <1_L|X_L|0_L> = +1
        phase = np.vdot(ket1, self.xl_mat @ ket0)
        if abs(abs(phase) - 1.0) > 1e-12:
            raise AssertionError("[[5,1,3]] X_L failed to map |0_L> to |1_L>")
        ket1 = ket1 * (phase / abs(phase))
        self.v_code = np.column_stack([ket0, ket1])  # 32 x 2

        # Find unique weight-<=1 matrix recovery R_s such that R_s Pi_s R_s = P_0
        self.rec_mats: Dict[int, np.ndarray] = {0: eye32}
        self.rec_strs: Dict[int, str] = {0: "IIIII"}
        for q in range(5):
            for ch in ("X", "Y", "Z"):
                chars = ["I"] * 5
                chars[q] = ch
                s_str = "".join(chars)
                rm = pauli_matrix_from_str(s_str)
                # Identify syndrome syn where rm @ P_s @ rm == P_0
                found = None
                for syn in range(16):
                    if float(np.max(np.abs(rm @ self.proj[syn] @ rm - p0))) < 1e-12:
                        found = syn
                        break
                if found is None or found in self.rec_mats:
                    raise AssertionError(f"Recovery mapping error for {s_str}")
                self.rec_mats[found] = rm
                self.rec_strs[found] = s_str
        if len(self.rec_mats) != 16:
            raise AssertionError("Expected 16 recoveries for [[5,1,3]]")

        # Exact 1024-string matrix enumeration (no symplectic code!)
        self.counts = np.zeros((6, 4), dtype=np.int64)
        self.str_entries: List[Tuple[int, int, int, int, int, int]] = []  # (nx, ny, nz, wt, syn, lop)
        pnames = ("I", "X", "Y", "Z")
        for code in range(1024):
            tmp = code
            chars = []
            nx = ny = nz = 0
            for _ in range(5):
                d = tmp & 3
                tmp >>= 2
                ch = pnames[d]
                chars.append(ch)
                if d == 1:
                    nx += 1
                elif d == 2:
                    ny += 1
                elif d == 3:
                    nz += 1
            e_str = "".join(chars)
            em = pauli_matrix_from_str(e_str)
            # Determine syndrome by commuting with generators
            syn = 0
            for gm in self.g_mats:
                # Anticommutes iff gm @ em + em @ gm == 0
                if float(np.max(np.abs(gm @ em + em @ gm))) < 1e-12:
                    syn = (syn << 1) | 1
                else:
                    syn = syn << 1
            net_mat = self.rec_mats[syn] @ em
            log_2x2 = self.v_code.conj().T @ net_mat @ self.v_code
            # Match up to global phase against I, X, Y, Z
            lop = -1
            for idx, target_p in enumerate(PLIST):
                ov = abs(np.trace(target_p.conj().T @ log_2x2)) / 2.0
                if abs(ov - 1.0) < 1e-12:
                    lop = idx
                    break
            if lop < 0:
                raise AssertionError(f"Non-Pauli logical action for {e_str}")
            wt = nx + ny + nz
            self.counts[wt, lop] += 1
            self.str_entries.append((nx, ny, nz, wt, syn, lop))
        if int(np.sum(self.counts)) != 1024:
            raise AssertionError("Expected 1024 strings in [[5,1,3]]")

    def pauli_probs(self, single_probs: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        pi, px, py, pz = single_probs
        out = np.zeros(4, dtype=np.float64)
        for nx, ny, nz, wt, _syn, lop in self.str_entries:
            w = (pi ** (5 - wt)) * (px ** nx) * (py ** ny) * (pz ** nz)
            out[lop] += w
        if abs(float(np.sum(out)) - 1.0) > 1e-13:
            raise AssertionError("[[5,1,3]] probs do not sum to 1")
        return (float(out[0]), float(out[1]), float(out[2]), float(out[3]))

    def pauli_probs_depol_exact(self, p_frac: Fraction) -> List[Fraction]:
        out = [Fraction(0)] * 4
        for wt in range(6):
            pw = ((1 - p_frac) ** (5 - wt)) * ((p_frac / 3) ** wt)
            for lop in range(4):
                out[lop] += pw * int(self.counts[wt, lop])
        return out

    def pauli_probs_custom_recovery(
        self, single_probs: Tuple[float, float, float, float], rec_map: Dict[int, np.ndarray]
    ) -> Tuple[float, float, float, float]:
        """Ablation / permutation helper: recompute channel with arbitrary recovery map."""
        pi, px, py, pz = single_probs
        pnames = ("I", "X", "Y", "Z")
        out = np.zeros(4, dtype=np.float64)
        for code in range(1024):
            tmp = code
            chars = []
            nx = ny = nz = 0
            for _ in range(5):
                d = tmp & 3
                tmp >>= 2
                chars.append(pnames[d])
                if d == 1:
                    nx += 1
                elif d == 2:
                    ny += 1
                elif d == 3:
                    nz += 1
            em = pauli_matrix_from_str("".join(chars))
            syn = 0
            for gm in self.g_mats:
                syn = (syn << 1) | (1 if float(np.max(np.abs(gm @ em + em @ gm))) < 1e-12 else 0)
            net_mat = rec_map[syn] @ em
            # Project onto code space P_0 (if rec_map[syn] puts state outside code space, probability leaks!)
            log_2x2 = self.v_code.conj().T @ net_mat @ self.v_code
            w = (pi ** (5 - (nx + ny + nz))) * (px ** nx) * (py ** ny) * (pz ** nz)
            for idx, target_p in enumerate(PLIST):
                ov = abs(np.trace(target_p.conj().T @ log_2x2)) / 2.0
                if abs(ov - 1.0) < 1e-12:
                    out[idx] += w
                    break
        return (float(out[0]), float(out[1]), float(out[2]), float(out[3]))

    def direct_dm_64(
        self,
        rho_in: np.ndarray,
        single_probs: Tuple[float, float, float, float],
        apply_recovery: bool = True,
    ) -> Dict[str, Any]:
        """Full 64x64 density matrix simulation with explicit Kraus & syndrome projectors."""
        v_l = np.kron(self.v_code, I2)  # 64 x 4
        rho_6 = v_l @ rho_in @ v_l.conj().T
        for q in range(5):
            # Explicit 64x64 Kraus operators I^(q) x P x I^(5-q)
            nxt = np.zeros_like(rho_6)
            left = np.eye(1 << q, dtype=np.complex128)
            right = np.eye(1 << (5 - q), dtype=np.complex128)
            for w, op in zip(single_probs, PLIST):
                if w == 0.0:
                    continue
                k64 = np.kron(np.kron(left, op), right)
                nxt += w * (k64 @ rho_6 @ k64.conj().T)
            rho_6 = nxt
        herm_err = float(np.max(np.abs(rho_6 - rho_6.conj().T)))
        tr_err = float(abs(np.trace(rho_6) - 1.0))

        # Apply exact syndrome projection (and optionally recovery)
        if apply_recovery:
            rho_dec = np.zeros((4, 4), dtype=np.complex128)
            for syn in range(16):
                op64 = np.kron(self.rec_mats[syn] @ self.proj[syn], I2)
                branch = op64 @ rho_6 @ op64.conj().T
                rho_dec += v_l.conj().T @ branch @ v_l
            return {
                "rho_L": rho_dec,
                "herm_err_64": herm_err,
                "tr_err_64": tr_err,
                "obs": horodecki_s_max(rho_dec),
            }
        else:
            # Ablation: no recovery, project onto P_0 only (post-selected) and full unrecovered trace
            op_p0 = np.kron(self.proj[0], I2)
            branch0 = op_p0 @ rho_6 @ op_p0.conj().T
            p0_mass = float(np.real(np.trace(branch0)))
            rho_post = (v_l.conj().T @ branch0 @ v_l) / p0_mass
            return {
                "rho_L_post_p0": rho_post,
                "p0_mass": p0_mass,
                "herm_err_64": herm_err,
                "tr_err_64": tr_err,
                "obs_post_p0": horodecki_s_max(rho_post),
            }


# ----------------------------------------- 3. independent [[9,1,3]] Shor code
class IndependentCode913Shor:
    GENS = (
        "ZZIIIIIII",
        "IZZIIIIII",
        "IIIZZIIII",
        "IIIIZZIII",
        "IIIIIIZZI",
        "IIIIIIIZZ",
        "XXXXXXIII",
        "IIIXXXXXX",
    )

    def __init__(self) -> None:
        # Full 4^9 = 262,144 vectorized Pauli enumeration (no 3-block shortcut!)
        codes = np.arange(4 ** 9, dtype=np.int32)
        # Extract base-4 digits d_q for q = 0..8 (q=0 is MSB)
        # 0->I, 1->X, 2->Y, 3->Z
        d = np.empty((9, codes.size), dtype=np.uint8)
        tmp = codes.copy()
        for q in range(8, -1, -1):
            d[q] = tmp & 3
            tmp >>= 2
        has_x = (d == 1) | (d == 2)  # X or Y
        has_z = (d == 2) | (d == 3)  # Y or Z
        self.nx_all = np.sum((d == 1), axis=0, dtype=np.uint8)
        self.ny_all = np.sum((d == 2), axis=0, dtype=np.uint8)
        self.nz_all = np.sum((d == 3), axis=0, dtype=np.uint8)
        self.wt_all = self.nx_all + self.ny_all + self.nz_all

        # Syndrome bits (8 bits) computed directly from anticommutation with GENS
        gx = np.array([[1 if c in ("X", "Y") else 0 for c in g] for g in self.GENS], dtype=np.uint8)
        gz = np.array([[1 if c in ("Z", "Y") else 0 for c in g] for g in self.GENS], dtype=np.uint8)
        # syn_bits[gi] = parity( sum_q (gx[gi,q]*has_z[q] ^ gz[gi,q]*has_x[q]) )
        syn = np.zeros(codes.size, dtype=np.uint16)
        for gi in range(8):
            ac = np.zeros(codes.size, dtype=np.uint8)
            for q in range(9):
                if gx[gi, q]:
                    ac ^= has_z[q]
                if gz[gi, q]:
                    ac ^= has_x[q]
            syn = (syn << 1) | ac
        self.syn_all = syn

        # Standard Shor minimum-weight recovery lookup from 8-bit syndrome
        bit_pos = {0: -1, 2: 0, 3: 1, 1: 2}
        phase_pos = {0: -1, 2: 0, 3: 3, 1: 6}
        rec_x = np.zeros((256, 9), dtype=np.uint8)
        rec_z = np.zeros((256, 9), dtype=np.uint8)
        for s in range(256):
            for b in range(3):
                bp = bit_pos[(s >> (6 - 2 * b)) & 3]
                if bp >= 0:
                    rec_x[s, 3 * b + bp] = 1
            pp = phase_pos[s & 3]
            if pp >= 0:
                rec_z[s, pp] = 1
        self.rec_x_tbl = rec_x
        self.rec_z_tbl = rec_z

        # Net error = err XOR rec
        net_x = has_x.T ^ rec_x[syn]  # (262144, 9)
        net_z = has_z.T ^ rec_z[syn]  # (262144, 9)

        # Verify every recovered Pauli commutes with all 8 stabilizers!
        for gi in range(8):
            ac = np.zeros(codes.size, dtype=np.uint8)
            for q in range(9):
                if gx[gi, q]:
                    ac ^= net_z[:, q]
                if gz[gi, q]:
                    ac ^= net_x[:, q]
            if np.any(ac != 0):
                raise AssertionError(f"Shor recovery failed stabilizer {gi}")

        # Logical operators: X_L = Z_0 Z_3 Z_6, Z_L = X_0 X_1 X_2
        # Logical X flip occurs iff net error anticommutes with Z_L (odd X_0,X_1,X_2 vs net_z)
        log_x = (net_z[:, 0] ^ net_z[:, 1] ^ net_z[:, 2]) & 1
        # Logical Z flip occurs iff net error anticommutes with X_L (odd Z_0,Z_3,Z_6 vs net_x)
        log_z = (net_x[:, 0] ^ net_x[:, 3] ^ net_x[:, 6]) & 1
        # Note: verify X_L and Z_L agree with alternate representatives X_3 X_4 X_5, etc.
        log_x_alt = (net_z[:, 3] ^ net_z[:, 4] ^ net_z[:, 5]) & 1
        if np.any(log_x != log_x_alt):
            raise AssertionError("Shor logical X inconsistent across stabilizer reps")
        # Map (log_x, log_z) -> 0=I, 1=X, 2=Y, 3=Z
        lop = np.where((log_x == 0) & (log_z == 0), 0,
              np.where((log_x == 1) & (log_z == 0), 1,
              np.where((log_x == 1) & (log_z == 1), 2, 3))).astype(np.uint8)
        self.lop_all = lop

        # Also store logical (I,X,Y,Z) for RAW (unrecovered) net check using exact depolarizing counts
        self.counts = np.zeros((10, 4), dtype=np.int64)
        for wt in range(10):
            m = self.wt_all == wt
            for k in range(4):
                self.counts[wt, k] = int(np.sum(self.lop_all[m] == k))
        if int(np.sum(self.counts)) != 4 ** 9:
            raise AssertionError("Expected 262144 enumerated Shor Pauli strings")

        # Build exact 9-qubit codewords |0_L>, |1_L>
        plus_b = np.zeros(8, dtype=np.complex128)
        plus_b[0] = plus_b[7] = 1.0 / math.sqrt(2.0)
        minus_b = np.zeros(8, dtype=np.complex128)
        minus_b[0] = 1.0 / math.sqrt(2.0)
        minus_b[7] = -1.0 / math.sqrt(2.0)
        self.ket0 = kron_seq((plus_b, plus_b, plus_b))
        self.ket1 = kron_seq((minus_b, minus_b, minus_b))
        self.v_code = np.column_stack([self.ket0, self.ket1])  # 512 x 2

    def pauli_probs(self, single_probs: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        pi, px, py, pz = single_probs
        weights = (
            (pi ** (9 - self.wt_all.astype(np.float64)))
            * (px ** self.nx_all.astype(np.float64))
            * (py ** self.ny_all.astype(np.float64))
            * (pz ** self.nz_all.astype(np.float64))
        )
        out = [float(np.sum(weights[self.lop_all == k])) for k in range(4)]
        if abs(sum(out) - 1.0) > 1e-13:
            raise AssertionError(f"Shor probs sum to {sum(out)}")
        return (out[0], out[1], out[2], out[3])

    def pauli_probs_depol_exact(self, p_frac: Fraction) -> List[Fraction]:
        out = [Fraction(0)] * 4
        for wt in range(10):
            pw = ((1 - p_frac) ** (9 - wt)) * ((p_frac / 3) ** wt)
            for lop in range(4):
                out[lop] += pw * int(self.counts[wt, lop])
        return out

    def ml_decoder_probs(self, single_probs: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        """Exact degenerate maximum-likelihood (ML) decoder over all 256 syndromes."""
        pi, px, py, pz = single_probs
        weights = (
            (pi ** (9 - self.wt_all.astype(np.float64)))
            * (px ** self.nx_all.astype(np.float64))
            * (py ** self.ny_all.astype(np.float64))
            * (pz ** self.nz_all.astype(np.float64))
        )
        # Group coset probability P(syn, lop) for syn in 0..255, lop in 0..3
        # Using minimum-weight decoder's lop as canonical coset label for each syndrome
        coset = np.zeros((256, 4), dtype=np.float64)
        idx = self.syn_all.astype(np.int64) * 4 + self.lop_all.astype(np.int64)
        np.add.at(coset.ravel(), idx, weights)
        # For each syndrome s, pick lop* maximizing coset[s, lop]; residual is lop ^ lop*
        # XOR map for {0=I,1=X,2=Y,3=Z} matches Pauli multiplication mod phase!
        out = np.zeros(4, dtype=np.float64)
        for s in range(256):
            best_lop = int(np.argmax(coset[s]))
            for lop in range(4):
                out[lop ^ best_lop] += coset[s, lop]
        return (float(out[0]), float(out[1]), float(out[2]), float(out[3]))

    def direct_dm_1024(self, rho_in: np.ndarray, single_probs: Tuple[float, float, float, float]) -> Dict[str, Any]:
        """Full 1024x1024 DM simulation using einsum Kraus & exact 256-syndrome projection."""
        v_l = np.kron(self.v_code, I2)  # 1024 x 4
        rho_10 = v_l @ rho_in @ v_l.conj().T
        for q in range(9):
            rho_10 = apply_biased_pauli_n_single(rho_10, 10, q, single_probs)
        herm_err = float(np.max(np.abs(rho_10 - rho_10.conj().T)))
        tr_err = float(abs(np.trace(rho_10) - 1.0))

        nz_rows = np.flatnonzero(np.max(np.abs(v_l), axis=1) > 0.0)
        v_nz = v_l[nz_rows, :]
        rho_rec = np.zeros((4, 4), dtype=np.complex128)
        for s in range(256):
            rx = 0
            rz = 0
            for q in range(9):
                rx = (rx << 1) | int(self.rec_x_tbl[s, q])
                rz = (rz << 1) | int(self.rec_z_tbl[s, q])
            rx10 = rx << 1
            rz10 = rz << 1
            perm_rows = nz_rows ^ rx10
            # Exact Z sign via popcount
            signs = np.array(
                [-1.0 if (int(r & rz10).bit_count() & 1) else 1.0 for r in nz_rows],
                dtype=np.complex128,
            )
            phase = (1.0j) ** ((rx10 & rz10).bit_count() % 4)
            u_nz = (phase * signs)[:, None] * v_nz
            sub = rho_10[np.ix_(perm_rows, perm_rows)]
            rho_rec += u_nz.conj().T @ sub @ u_nz
        return {
            "rho_L": rho_rec,
            "herm_err_1024": herm_err,
            "tr_err_1024": tr_err,
            "obs": horodecki_s_max(rho_rec),
        }


# --------------------------------- generalized [[d^2, 1, d]] Shor CSS family
def generalized_shor_pauli_probs(p: float, df: int) -> Tuple[float, float, float, float]:
    """Exact factorized d-block-of-d Shor code [[d^2, 1, d]] for d = 2*df + 1.

    Under isotropic single-qubit depolarizing noise p:
    Each qubit suffers X/Y with prob q = 2p/3 and Z/Y with prob q = 2p/3,
    with joint P(X)=P(Y)=P(Z)=p/3.
    Within each d-qubit block:
      f_x = 1 iff >= df+1 qubits have X or Y (majority bit flip -> Z on block)
      f_z = 1 iff odd number of qubits have Z or Y (phase flip -> X on block)
    Across d blocks:
      Z_L iff odd number of blocks have f_x = 1
      X_L iff >= df+1 blocks have f_z = 1
    """
    d = 2 * df + 1
    # Build exact joint (f_x, f_z) table for a single d-qubit block via multinomial sum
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
    # Exact DP over d independent blocks tracking (parity_fx in {0,1}, count_fz in 0..d)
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
    p_i_l = float(np.sum(dp[0, : df + 1]))
    p_x_l = float(np.sum(dp[0, df + 1 :]))
    p_z_l = float(np.sum(dp[1, : df + 1]))
    p_y_l = float(np.sum(dp[1, df + 1 :]))
    if abs((p_i_l + p_x_l + p_y_l + p_z_l) - 1.0) > 1e-12:
        raise AssertionError(f"Generalized Shor d={d} probs sum != 1")
    return (p_i_l, p_x_l, p_y_l, p_z_l)


# ------------------------------------------------------- stat & root helpers
def ols(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    res = stats.linregress(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
    return {
        "n": len(x),
        "slope": float(res.slope),
        "intercept": float(res.intercept),
        "R2": float(res.rvalue ** 2),
        "slope_se": float(res.stderr),
    }


def find_p_crit(fn: Callable[[float], float], lo: float = 0.0, hi: float = 0.74) -> float:
    flo = fn(lo) - 2.0
    fhi = fn(hi) - 2.0
    if flo <= 0.0 or fhi >= 0.0:
        raise ValueError(f"No sign change in [{lo}, {hi}]: flo={flo}, fhi={fhi}")
    return float(optimize.brentq(lambda p: fn(p) - 2.0, lo, hi, xtol=1e-13, rtol=1e-13))


def find_crossing(fn_a: Callable[[float], float], fn_b: Callable[[float], float], lo: float, hi: float) -> float | None:
    fa = fn_a(lo) - fn_b(lo)
    fb = fn_a(hi) - fn_b(hi)
    if fa * fb > 0.0:
        return None
    return float(optimize.brentq(lambda p: fn_a(p) - fn_b(p), lo, hi, xtol=1e-12, rtol=1e-12))


def css_scaling_check(p_grid: Sequence[float], mode: str = "single", offset_mode: str = "brief") -> Dict[str, Any]:
    """Evaluate per-Df and pooled adjusted OLS under varying grids and error definitions."""
    lp = [math.log(p) for p in p_grid]
    per_df: Dict[int, Dict[str, Any]] = {}
    px_all: List[float] = []
    py_adj_all: List[float] = []
    all_pass = True
    for df in (0, 1, 2, 3):
        t_sl = float(df + 1)
        off = math.log(math.comb(2 * df + 1, df + 1) * ((2.0 / 3.0) ** (df + 1)))
        if offset_mode == "double":
            off += math.log(2.0)
        elif offset_mode == "q_p3":
            off = math.log(math.comb(2 * df + 1, df + 1) * ((1.0 / 3.0) ** (df + 1)))
        elif offset_mode == "none":
            off = 0.0
        ys = []
        for p, lpi in zip(p_grid, lp):
            pl = css_pl_binom(p, df)
            val = pl if mode == "single" else (1.0 - (1.0 - pl) ** 2)
            lv = math.log(val)
            ys.append(lv)
            px_all.append(t_sl * lpi)
            py_adj_all.append(lv - off)
        fit = ols(lp, ys)
        rel = (fit["slope"] - t_sl) / t_sl
        ok = (fit["R2"] >= 0.999) and (abs(rel) <= 0.05)
        all_pass = all_pass and ok
        per_df[df] = {**fit, "rel_err": rel, "pass": ok}
    pfit = ols(px_all, py_adj_all)
    pok = (pfit["R2"] >= 0.999) and (0.98 <= pfit["slope"] <= 1.02)
    return {"per_df": per_df, "all_per_df_pass": all_pass, "pooled": pfit, "pooled_pass": pok}


def random_separable_state(rng: np.random.Generator, n_terms: int) -> np.ndarray:
    weights = rng.dirichlet(np.ones(n_terms))
    rho = np.zeros((4, 4), dtype=np.complex128)
    for w in weights:
        a = rng.normal(size=2) + 1.0j * rng.normal(size=2)
        a /= np.linalg.norm(a)
        b = rng.normal(size=2) + 1.0j * rng.normal(size=2)
        b /= np.linalg.norm(b)
        psi = np.kron(a, b)
        rho += float(w) * np.outer(psi, psi.conj())
    return 0.5 * (rho + rho.conj().T)


def werner_state(v: float) -> np.ndarray:
    return v * RHO_PHI_PLUS + (1.0 - v) * 0.25 * np.eye(4, dtype=np.complex128)


def main() -> int:
    ref = json.loads(METRICS_PATH.read_text(encoding="ascii"))
    print("=================================================================")
    print("ADVERSARIAL REFUTER A: Q42 (q42_bell, P-012) INDEPENDENT ATTACK")
    print("=================================================================")

    c5 = IndependentCode513()
    c9 = IndependentCode913Shor()

    # ------------------------------------------------- PART 1: EXACT RE-DERIVATION
    print("\n[PART 1] Independent exact re-derivation (zero shared code)")
    print("1A. [[5,1,3]] weight x logical count table (sum=1024):")
    for wt in range(6):
        print(f"    wt={wt}: I={c5.counts[wt,0]:3d} X={c5.counts[wt,1]:3d} Y={c5.counts[wt,2]:3d} Z={c5.counts[wt,3]:3d}")
    probs5_exact = c5.pauli_probs_depol_exact(Fraction(1, 20))
    probs5_flt = c5.pauli_probs(depol_probs(0.05))
    dm5_bell = c5.direct_dm_64(RHO_PHI_PLUS, depol_probs(0.05))
    ref5_bell = apply_pauli_q0(RHO_PHI_PLUS, probs5_flt)
    diff5_dm_enum = float(np.max(np.abs(dm5_bell["rho_L"] - ref5_bell)))
    diff5_vs_ref = abs(dm5_bell["obs"]["S_max"] - ref["c1_fixed_p05"]["code_513"]["enum_CHSH"]["S_max"])
    print(f"    Exact Fraction p=1/20: p_I={probs5_exact[0]}, p_X={probs5_exact[1]}, p_Y={probs5_exact[2]}, p_Z={probs5_exact[3]}")
    print(f"    Float p=0.05: p_I={probs5_flt[0]:.12f}, p_X={probs5_flt[1]:.12f}, p_Y={probs5_flt[2]:.12f}, p_Z={probs5_flt[3]:.12f}")
    print(f"    Symmetry check |p_X-p_Y|={abs(probs5_flt[1]-probs5_flt[2]):.3e}, |p_X-p_Z|={abs(probs5_flt[1]-probs5_flt[3]):.3e}")
    print(f"    64x64 explicit-Kraus DM: herm={dm5_bell['herm_err_64']:.3e}, tr_err={dm5_bell['tr_err_64']:.3e}, dm_vs_enum={diff5_dm_enum:.3e}")
    print(f"    S_max={dm5_bell['obs']['S_max']:.12f}, S_canon={dm5_bell['obs']['S_canon']:.12f}, diff_vs_metrics={diff5_vs_ref:.3e}")

    print("1B. [[9,1,3]] Shor FULL 4^9=262144 Pauli enumeration + 1024x1024 DM:")
    for wt in range(10):
        print(f"    wt={wt}: I={c9.counts[wt,0]:5d} X={c9.counts[wt,1]:5d} Y={c9.counts[wt,2]:5d} Z={c9.counts[wt,3]:5d}")
    probs9_exact = c9.pauli_probs_depol_exact(Fraction(1, 20))
    probs9_flt = c9.pauli_probs(depol_probs(0.05))
    probs9_ml = c9.ml_decoder_probs(depol_probs(0.05))
    dm9_bell = c9.direct_dm_1024(RHO_PHI_PLUS, depol_probs(0.05))
    ref9_bell = apply_pauli_q0(RHO_PHI_PLUS, probs9_flt)
    diff9_dm_enum = float(np.max(np.abs(dm9_bell["rho_L"] - ref9_bell)))
    diff9_vs_ref = abs(dm9_bell["obs"]["S_max"] - ref["c1_fixed_p05"]["code_913_shor"]["factorized_CHSH"]["S_max"])
    # Check generalized Shor d=3 against 262144 enumeration
    probs9_gen = generalized_shor_pauli_probs(0.05, 1)
    diff9_gen = max(abs(a - b) for a, b in zip(probs9_gen, probs9_flt))
    print(f"    Full 262144 p=0.05: p_I={probs9_flt[0]:.12f}, p_X={probs9_flt[1]:.12f}, p_Y={probs9_flt[2]:.12f}, p_Z={probs9_flt[3]:.12f}")
    print(f"    Exact Fraction p_I={float(probs9_exact[0]):.12f}, diff_vs_gen_shor={diff9_gen:.3e}")
    print(f"    1024x1024 einsum-Kraus DM: herm={dm9_bell['herm_err_1024']:.3e}, tr_err={dm9_bell['tr_err_1024']:.3e}, dm_vs_262k={diff9_dm_enum:.3e}")
    print(f"    S_max={dm9_bell['obs']['S_max']:.12f}, S_canon={dm9_bell['obs']['S_canon']:.12f}, diff_vs_metrics={diff9_vs_ref:.3e}")
    print(f"    Degenerate ML decoder p=0.05: p_ent={1.0-probs9_ml[0]:.9f} (vs min-wt {1.0-probs9_flt[0]:.9f}), S_max={horodecki_s_max(apply_pauli_q0(RHO_PHI_PLUS, probs9_ml))['S_max']:.9f}")

    # Check exact Choi-state agreement on a random 4x4 state for [[5,1,3]]
    rng_choi = np.random.default_rng(1337)
    gmat = rng_choi.normal(size=(4, 4)) + 1.0j * rng_choi.normal(size=(4, 4))
    rho_rand = gmat @ gmat.conj().T
    rho_rand /= np.trace(rho_rand)
    dm5_rand = c5.direct_dm_64(rho_rand, depol_probs(0.05))
    enum5_rand = apply_pauli_q0(rho_rand, probs5_flt)
    print(f"    [[5,1,3]] random 4x4 state DM vs enum max diff: {float(np.max(np.abs(dm5_rand['rho_L'] - enum5_rand))):.3e}")

    print("1C. Independent Bloch-sphere CHSH optimization vs Horodecki 2*sqrt(u1+u2):")
    opt_targets = [
        ("css_df0_p05", apply_css_channel(RHO_PHI_PLUS, 0.05, 0)),
        ("css_df1_p05", apply_css_channel(RHO_PHI_PLUS, 0.05, 1)),
        ("css_df3_p05", apply_css_channel(RHO_PHI_PLUS, 0.05, 3)),
        ("code513_p05", apply_pauli_q0(RHO_PHI_PLUS, probs5_flt)),
        ("code913_p05", apply_pauli_q0(RHO_PHI_PLUS, probs9_flt)),
        ("code913_p05_2side", apply_pauli_both(RHO_PHI_PLUS, probs9_flt)),
        ("code913_p20", apply_pauli_q0(RHO_PHI_PLUS, c9.pauli_probs(depol_probs(0.20)))),
        ("rho_sep", RHO_SEP),
        ("rho_prod", RHO_PROD),
        ("werner_inv_sqrt2", werner_state(1.0 / math.sqrt(2.0))),
        ("random_mixed_4x4", rho_rand),
    ]
    max_horo_gap = 0.0
    max_opt_over_horo = -1.0
    for name, rho_t in opt_targets:
        h = horodecki_s_max(rho_t)
        o = optimize_chsh_bloch(rho_t, n_starts=24, seed=2026)
        gap = o["S_opt_tensor"] - h["S_max"]
        max_horo_gap = max(max_horo_gap, abs(gap))
        max_opt_over_horo = max(max_opt_over_horo, gap)
        print(f"    {name:18s}: Horodecki={h['S_max']:.9f}, S_canon={h['S_canon']:.9f}, Opt4x4={o['S_opt_4x4']:.9f}, opt-horo={gap:+.3e}")
    print(f"    Max |opt - Horodecki|={max_horo_gap:.3e}, max (opt - Horodecki)={max_opt_over_horo:+.3e}")

    # ------------------------------------------------- PART 2: REPRODUCE P-012
    print("\n[PART 2] Independent check of EVERY P-012 falsifier clause")
    p_low = tuple(float(x) for x in np.geomspace(0.005, 0.05, 10))
    sc_base = css_scaling_check(p_low, mode="single", offset_mode="brief")
    print("2A. C1(a) CSS scaling on 10 log-spaced p in [0.005, 0.05]:")
    for df in (0, 1, 2, 3):
        r = sc_base["per_df"][df]
        print(f"    Df={df}: slope={r['slope']:.6f} (rel={r['rel_err']:+.4%}), R2={r['R2']:.8f}, pass={r['pass']}")
    print(f"    Pooled adj: slope={sc_base['pooled']['slope']:.6f}, intercept={sc_base['pooled']['intercept']:+.6f}, R2={sc_base['pooled']['R2']:.8f}, pass={sc_base['pooled_pass']}")

    pc_css = {df: find_p_crit(lambda p, d=df: horodecki_s_max(apply_css_channel(RHO_PHI_PLUS, p, d))["S_max"]) for df in (0, 1, 2, 3)}
    pc_513 = find_p_crit(lambda p: horodecki_s_max(apply_pauli_q0(RHO_PHI_PLUS, c5.pauli_probs(depol_probs(p))))["S_max"])
    pc_913 = find_p_crit(lambda p: horodecki_s_max(apply_pauli_q0(RHO_PHI_PLUS, c9.pauli_probs(depol_probs(p))))["S_max"])
    pc_913_ml = find_p_crit(lambda p: horodecki_s_max(apply_pauli_q0(RHO_PHI_PLUS, c9.ml_decoder_probs(depol_probs(p))))["S_max"])
    mono = pc_css[0] < pc_css[1] < pc_css[2] < pc_css[3]
    ratio = pc_css[3] / pc_css[0]
    print("2B. C1(b) Critical thresholds p_crit (1-sided CHSH = 2.0):")
    print(f"    CSS Df=0..3: {[round(pc_css[d], 9) for d in (0,1,2,3)]}, mono={mono}, ratio3/0={ratio:.6f}")
    print(f"    [[5,1,3]] p_crit={pc_513:.9f} (vs CSS Df=0: {pc_513 - pc_css[0]:+.6f} -> LOWER THAN UNPROTECTED!)")
    print(f"    [[9,1,3]] p_crit={pc_913:.9f} (vs CSS Df=0: {pc_913 - pc_css[0]:+.6f} -> LOWER THAN UNPROTECTED!)")
    print(f"    [[9,1,3]] ML p_crit={pc_913_ml:.9f} (vs min-wt: {pc_913_ml - pc_913:+.6f})")

    s_css_p05 = {df: horodecki_s_max(apply_css_channel(RHO_PHI_PLUS, 0.05, df))["S_max"] for df in (0, 1, 2, 3)}
    s_513_p05 = dm5_bell["obs"]["S_max"]
    s_913_p05 = dm9_bell["obs"]["S_max"]
    c1c_ok = (
        all(s_css_p05[d] > s_css_p05[0] and s_css_p05[d] > 2.65 for d in (1, 2, 3))
        and s_513_p05 > s_css_p05[0] and s_513_p05 > 2.65
        and s_913_p05 > s_css_p05[0] and s_913_p05 > 2.65
    )
    print("2C. C1(c) Fixed p=0.05 (1-sided):")
    print(f"    CSS Df=0..3: {[round(s_css_p05[d], 9) for d in (0,1,2,3)]}")
    print(f"    [[5,1,3]]={s_513_p05:.9f}, [[9,1,3]]={s_913_p05:.9f}, C1(c)_pass={c1c_ok}")
    # Check exact Fraction CSS p_L(1/20, df)
    for df in (0, 1, 2, 3):
        fr = css_pl_exact(Fraction(1, 20), df)
        print(f"    CSS Df={df} exact p_L(1/20) = {fr.numerator}/{fr.denominator} = {float(fr):.12e}")

    # --------------------------------- PART 3: THRESHOLD & GRID SENSITIVITY
    print("\n[PART 3] Attack 1: p-grid density, spacing, and range sensitivity")
    grids = [
        ("n=3_log_[0.005,0.05]", list(np.geomspace(0.005, 0.05, 3))),
        ("n=5_log_[0.005,0.05]", list(np.geomspace(0.005, 0.05, 5))),
        ("n=10_log_[0.005,0.05]", list(np.geomspace(0.005, 0.05, 10))),
        ("n=20_log_[0.005,0.05]", list(np.geomspace(0.005, 0.05, 20))),
        ("n=50_log_[0.005,0.05]", list(np.geomspace(0.005, 0.05, 50))),
        ("n=200_log_[0.005,0.05]", list(np.geomspace(0.005, 0.05, 200))),
        ("n=10_lin_[0.005,0.05]", list(np.linspace(0.005, 0.05, 10))),
        ("n=50_lin_[0.005,0.05]", list(np.linspace(0.005, 0.05, 50))),
        ("sub_[0.005,0.015]", list(np.geomspace(0.005, 0.015, 10))),
        ("sub_[0.005,0.025]", list(np.geomspace(0.005, 0.025, 10))),
        ("sub_[0.01,0.05]", list(np.geomspace(0.01, 0.05, 10))),
        ("sub_[0.02,0.05]", list(np.geomspace(0.02, 0.05, 10))),
        ("sub_[0.03,0.05]", list(np.geomspace(0.03, 0.05, 10))),
        ("sub_[0.04,0.05]", list(np.geomspace(0.04, 0.05, 10))),
        ("out_[0.001,0.01]", list(np.geomspace(0.001, 0.01, 10))),
        ("out_[0.005,0.075]", list(np.geomspace(0.005, 0.075, 10))),
        ("out_[0.005,0.10]", list(np.geomspace(0.005, 0.10, 10))),
        ("out_[0.005,0.15]", list(np.geomspace(0.005, 0.15, 10))),
        ("out_[0.005,0.20]", list(np.geomspace(0.005, 0.20, 10))),
        ("out_[0.005,0.30]", list(np.geomspace(0.005, 0.30, 10))),
        ("out_[0.05,0.20]", list(np.geomspace(0.05, 0.20, 10))),
    ]
    print("    grid                     df3_slope  df3_rel%  df3_R2    pool_sl   pool_R2   perDF  pool")
    for label, g in grids:
        sc = css_scaling_check(g, mode="single", offset_mode="brief")
        d3 = sc["per_df"][3]
        pf = sc["pooled"]
        print(
            f"    {label:24s} {d3['slope']:9.5f}  {d3['rel_err']*100:+7.3f}%  "
            f"{d3['R2']:.6f}  {pf['slope']:.6f}  {pf['R2']:.6f}  {str(sc['all_per_df_pass']):5s}  {str(sc['pooled_pass']):5s}"
        )

    # Exact breakdown p_max on [0.005, p_max] (50 log-spaced points)
    break_df3 = None
    break_pool = None
    for pm in np.linspace(0.05, 0.745, 696):
        sc = css_scaling_check(list(np.geomspace(0.005, float(pm), 50)), mode="single", offset_mode="brief")
        if break_df3 is None and not sc["all_per_df_pass"]:
            break_df3 = float(pm)
        if break_pool is None and not sc["pooled_pass"]:
            break_pool = float(pm)
    b3_s = "None(<=0.745)" if break_df3 is None else f"{break_df3:.3f}"
    bp_s = "None(<=0.745)" if break_pool is None else f"{break_pool:.3f}"
    print(f"    Breakdown p_max on [0.005, p_max]: per_Df fails at p_max={b3_s}, pooled fails at p_max={bp_s}")

    # Real-code [[5,1,3]] and [[9,1,3]] scaling sensitivity
    print("3B. [[5,1,3]] & [[9,1,3]] low-noise OLS sensitivity (target slope = 2.0):")
    for label, g in [
        ("[0.005,0.015]", list(np.geomspace(0.005, 0.015, 10))),
        ("[0.005,0.05]", list(np.geomspace(0.005, 0.05, 10))),
        ("[0.02,0.05]", list(np.geomspace(0.02, 0.05, 10))),
        ("[0.03,0.05]", list(np.geomspace(0.03, 0.05, 10))),
        ("[0.04,0.05]", list(np.geomspace(0.04, 0.05, 10))),
        ("[0.005,0.10]", list(np.geomspace(0.005, 0.10, 10))),
    ]:
        lg = [math.log(x) for x in g]
        y5 = [math.log(1.0 - c5.pauli_probs(depol_probs(x))[0]) for x in g]
        y9 = [math.log(1.0 - c9.pauli_probs(depol_probs(x))[0]) for x in g]
        f5, f9 = ols(lg, y5), ols(lg, y9)
        print(f"    {label:14s}: 513_sl={f5['slope']:.5f} (R2={f5['R2']:.6f}), 913_sl={f9['slope']:.5f} (R2={f9['R2']:.6f})")

    # Crossover points where [[5,1,3]] and [[9,1,3]] lose to unprotected Df=0
    print("3C. Fixed-p crossover & 2.65-margin sensitivity (1-sided & 2-sided):")
    s0_1s = lambda p: horodecki_s_max(apply_css_channel(RHO_PHI_PLUS, p, 0, two_sided=False))["S_max"]
    s5_1s = lambda p: horodecki_s_max(apply_pauli_q0(RHO_PHI_PLUS, c5.pauli_probs(depol_probs(p))))["S_max"]
    s9_1s = lambda p: horodecki_s_max(apply_pauli_q0(RHO_PHI_PLUS, c9.pauli_probs(depol_probs(p))))["S_max"]
    s0_2s = lambda p: horodecki_s_max(apply_css_channel(RHO_PHI_PLUS, p, 0, two_sided=True))["S_max"]
    s5_2s = lambda p: horodecki_s_max(apply_pauli_both(RHO_PHI_PLUS, c5.pauli_probs(depol_probs(p))))["S_max"]
    s9_2s = lambda p: horodecki_s_max(apply_pauli_both(RHO_PHI_PLUS, c9.pauli_probs(depol_probs(p))))["S_max"]
    print(f"    1-sided crossover vs Df=0: [[5,1,3]] p*={find_crossing(s5_1s, s0_1s, 0.01, 0.20):.6f}, [[9,1,3]] p*={find_crossing(s9_1s, s0_1s, 0.01, 0.20):.6f}")
    print(f"    2-sided crossover vs Df=0: [[5,1,3]] p*={find_crossing(s5_2s, s0_2s, 0.01, 0.20):.6f}, [[9,1,3]] p*={find_crossing(s9_2s, s0_2s, 0.01, 0.20):.6f}")
    print(f"    1-sided p where S_max=2.65: Df=0 {optimize.brentq(lambda p: s0_1s(p)-2.65, 0.01, 0.15):.6f}, 513 {optimize.brentq(lambda p: s5_1s(p)-2.65, 0.01, 0.15):.6f}, 913 {optimize.brentq(lambda p: s9_1s(p)-2.65, 0.01, 0.15):.6f}")
    print(f"    2-sided p where S_max=2.65: Df=0 {optimize.brentq(lambda p: s0_2s(p)-2.65, 0.005, 0.10):.6f}, 513 {optimize.brentq(lambda p: s5_2s(p)-2.65, 0.01, 0.10):.6f}, 913 {optimize.brentq(lambda p: s9_2s(p)-2.65, 0.01, 0.10):.6f}")

    # --------------------------------- PART 4: TWO-SIDED & NOISE SENSITIVITY
    print("\n[PART 4] Attack 2: Two-sided encoding & noise model sensitivity")
    print("4A. Two-sided encoding (both Alice & Bob noisy/encoded) at p=0.05 and p_crit:")
    pc_css_2s = {df: find_p_crit(lambda p, d=df: horodecki_s_max(apply_css_channel(RHO_PHI_PLUS, p, d, two_sided=True))["S_max"]) for df in (0, 1, 2, 3)}
    s_css_2s_p05 = {df: horodecki_s_max(apply_css_channel(RHO_PHI_PLUS, 0.05, df, two_sided=True))["S_max"] for df in (0, 1, 2, 3)}
    pc_513_2s = find_p_crit(s5_2s)
    pc_913_2s = find_p_crit(s9_2s)
    s5_2s_p05 = horodecki_s_max(apply_pauli_both(RHO_PHI_PLUS, probs5_flt))
    s9_2s_p05 = horodecki_s_max(apply_pauli_both(RHO_PHI_PLUS, probs9_flt))
    print(f"    CSS 2-sided p=0.05 S_max: {[round(s_css_2s_p05[d], 9) for d in (0,1,2,3)]} (Df=0..3)")
    print(f"    CSS 2-sided p_crit:       {[round(pc_css_2s[d], 9) for d in (0,1,2,3)]}, ratio3/0={pc_css_2s[3]/pc_css_2s[0]:.6f}")
    print(f"    [[5,1,3]] 2-sided p=0.05: S_max={s5_2s_p05['S_max']:.9f} (>2.65: {s5_2s_p05['S_max']>2.65}), p_crit={pc_513_2s:.9f}")
    print(f"    [[9,1,3]] 2-sided p=0.05: S_max={s9_2s_p05['S_max']:.9f} (>2.65: {s9_2s_p05['S_max']>2.65} <-- FAILS 2.65!), S_canon={s9_2s_p05['S_canon']:.9f}, p_crit={pc_913_2s:.9f}")
    print(f"    Unprotected 1-sided p=0.05 S_max={s_css_p05[0]:.9f} vs [[9,1,3]] 2-sided={s9_2s_p05['S_max']:.9f} (2s < 1s unprot!)")

    print("4B. Generalized [[d^2, 1, d]] Shor CSS family (real quantum codes, d=1,3,5,7,9):")
    shor_pcs = {}
    shor_s05 = {}
    shor_s05_2s = {}
    for df in (0, 1, 2, 3, 4):
        d = 2 * df + 1
        if df == 0:
            # Standard single-qubit depolarizing
            p_fn = depol_probs
        else:
            p_fn = lambda p, t=df: generalized_shor_pauli_probs(p, t)
        pr05 = p_fn(0.05)
        s1 = horodecki_s_max(apply_pauli_q0(RHO_PHI_PLUS, pr05))["S_max"]
        s2 = horodecki_s_max(apply_pauli_both(RHO_PHI_PLUS, pr05))["S_max"]
        pc1 = find_p_crit(lambda p, f=p_fn: horodecki_s_max(apply_pauli_q0(RHO_PHI_PLUS, f(p)))["S_max"], lo=0.0, hi=0.5)
        pc2 = find_p_crit(lambda p, f=p_fn: horodecki_s_max(apply_pauli_both(RHO_PHI_PLUS, f(p)))["S_max"], lo=0.0, hi=0.5)
        shor_pcs[df] = pc1
        shor_s05[df] = s1
        shor_s05_2s[df] = s2
        print(f"    [[{d*d:2d},1,{d}]] Df={df}: p_ent(0.05)={1-pr05[0]:.6e}, S_1s(0.05)={s1:.6f}, S_2s(0.05)={s2:.6f}, p_crit_1s={pc1:.6f}, p_crit_2s={pc2:.6f}")
    shor_mono = all(shor_pcs[i] < shor_pcs[i + 1] for i in range(3))
    print(f"    REAL Shor family Df=0..3 strictly monotonic p_crit_1s? {shor_mono}, ratio3/0={shor_pcs[3]/shor_pcs[0]:.6f}")

    print("4C. Biased Pauli noise sensitivity at fixed total p=0.05 (1-sided):")
    for dom in ("Z", "X"):
        for eta in (1.0, 3.0, 10.0, 100.0):
            sp = biased_pauli_probs(0.05, eta=eta, dominant=dom)
            qx = sp[1] + sp[2]
            qz = sp[2] + sp[3]
            s_u = horodecki_s_max(apply_pauli_q0(RHO_PHI_PLUS, sp))["S_max"]
            s_c1 = horodecki_s_max(apply_css_channel(RHO_PHI_PLUS, 0.05, 1, q_override=(qx, qz)))["S_max"]
            s_5 = horodecki_s_max(apply_pauli_q0(RHO_PHI_PLUS, c5.pauli_probs(sp)))
            s_9 = horodecki_s_max(apply_pauli_q0(RHO_PHI_PLUS, c9.pauli_probs(sp)))
            print(
                f"    {dom}-bias eta={eta:5.1f}: unprot={s_u:.5f}, css1={s_c1:.5f}, "
                f"513={s_5['S_max']:.5f} (canon={s_5['S_canon']:.5f}), "
                f"913={s_9['S_max']:.5f} (canon={s_9['S_canon']:.5f})"
            )

    # --------------------------------- PART 5: p_L_total VS SINGLE-BASIS p_L
    print("\n[PART 5] Attack 3: Total logical error p_L_total = 1 - p_I vs single-basis p_L")
    sc_tot_brief = css_scaling_check(p_low, mode="total", offset_mode="brief")
    sc_tot_dbl = css_scaling_check(p_low, mode="total", offset_mode="double")
    sc_qp3 = css_scaling_check(p_low, mode="single", offset_mode="q_p3")
    print("    p_L_total (brief offset, no log 2):")
    for df in (0, 1, 2, 3):
        r = sc_tot_brief["per_df"][df]
        print(f"      Df={df}: slope={r['slope']:.6f} (rel={r['rel_err']:+.4%}), R2={r['R2']:.8f}, pass={r['pass']}")
    print(f"      Pooled: slope={sc_tot_brief['pooled']['slope']:.6f}, intercept={sc_tot_brief['pooled']['intercept']:+.6f} (shifted by +log(2)=+0.6931!), R2={sc_tot_brief['pooled']['R2']:.8f}, pass={sc_tot_brief['pooled_pass']}")
    print(f"    p_L_total (corrected +log(2) offset): slope={sc_tot_dbl['pooled']['slope']:.6f}, intercept={sc_tot_dbl['pooled']['intercept']:+.6f}, R2={sc_tot_dbl['pooled']['R2']:.8f}")
    print(f"    Wrong q=p/3 offset diagnostic: pooled slope={sc_qp3['pooled']['slope']:.6f}, intercept={sc_qp3['pooled']['intercept']:+.6f}, R2={sc_qp3['pooled']['R2']:.8f}")

    # Df=0 discrepancy: CSS independent X/Z vs isotropic depolarizing
    p05_css0_tot = 1.0 - (1.0 - css_pl_binom(0.05, 0)) ** 2
    p05_iso_tot = 0.05
    print(f"    Df=0 at p=0.05: CSS p_L_total=1-p_I={p05_css0_tot:.9f} vs isotropic depol p={p05_iso_tot:.9f} (ratio={p05_css0_tot/p05_iso_tot:.6f})")

    # SIGMA-QEC-01 drift check across p and Df
    print("    SIGMA-QEC-01 = (p_L(p,Df)/p_L(p,0))^(1/Df) drift check:")
    for p in (0.005, 0.01, 0.02, 0.05):
        s_vals = [(css_pl_binom(p, df) / css_pl_binom(p, 0)) ** (1.0 / df) for df in (1, 2, 3)]
        s_513_e = (1.0 - c5.pauli_probs(depol_probs(p))[0]) / p
        s_913_e = (1.0 - c9.pauli_probs(depol_probs(p))[0]) / p
        print(f"      p={p:.3f}: CSS Df1..3={[round(v,5) for v in s_vals]}, 513_ent={s_513_e:.5f}, 913_ent={s_913_e:.5f}")

    # --------------------------------- PART 6: SHUFFLE, ABLATION, LEVERAGE, SEEDS
    print("\n[PART 6] Attack 4: Variance decomposition, permutations, ablations, seeds & MC")
    # 6A. Variance decomposition of pooled_adj_ols
    xs_pool = []
    ys_pool = []
    df_means_x = []
    df_means_y = []
    ss_within = 0.0
    for df in (0, 1, 2, 3):
        t_sl = float(df + 1)
        off = math.log(math.comb(2 * df + 1, df + 1) * ((2.0 / 3.0) ** (df + 1)))
        gx = [t_sl * math.log(p) for p in p_low]
        gy = [math.log(css_pl_binom(p, df)) - off for p in p_low]
        mx, my = float(np.mean(gx)), float(np.mean(gy))
        df_means_x.append(mx)
        df_means_y.append(my)
        xs_pool.extend(gx)
        ys_pool.extend(gy)
        ss_within += float(np.sum((np.array(gx) - mx) ** 2))
    ss_tot_x = float(np.sum((np.array(xs_pool) - np.mean(xs_pool)) ** 2))
    print(f"    6A. Pooled X variance: within-Df={ss_within/ss_tot_x:.4%}, between-Df={(ss_tot_x-ss_within)/ss_tot_x:.4%}")
    # Single fixed-p pooled OLS at p=0.05 (4 points only!)
    x_fix = [(df + 1) * math.log(0.05) for df in (0, 1, 2, 3)]
    y_fix = [math.log(css_pl_binom(0.05, df)) - math.log(math.comb(2 * df + 1, df + 1) * ((2.0 / 3.0) ** (df + 1))) for df in (0, 1, 2, 3)]
    f_fix = ols(x_fix, y_fix)
    print(f"        Fixed single p=0.05 (zero p-scaling!): pooled slope={f_fix['slope']:.6f}, R2={f_fix['R2']:.8f}")

    # 6B. Permutation / shuffle controls across 5 seeds
    print("    6B. Permutation / shuffle controls (5 seeds):")
    shuf_within_r2 = []
    shuf_df_slopes = []
    shuf_rec_smax = []
    for seed in (10, 20, 30, 40, 50):
        rng = np.random.default_rng(seed)
        # Shuffle log(p_L) across p inside Df=3
        ys3 = np.array([math.log(css_pl_binom(p, 3)) for p in p_low])
        rng.shuffle(ys3)
        shuf_within_r2.append(ols([math.log(p) for p in p_low], ys3)["R2"])
        # Shuffle Df labels across pooled y
        ys_sh = np.array(ys_pool)
        rng.shuffle(ys_sh)
        shuf_df_slopes.append(ols(xs_pool, ys_sh)["slope"])
        # Permute the 15 nontrivial [[5,1,3]] syndrome recoveries
        perm_keys = list(range(1, 16))
        perm_vals = perm_keys.copy()
        rng.shuffle(perm_vals)
        bad_map = {0: c5.rec_mats[0]}
        for k, v in zip(perm_keys, perm_vals):
            bad_map[k] = c5.rec_mats[v]
        # Build channel with permuted recovery: leaked states have zero overlap with code space,
        # so trace over leaked syndromes is lost (report code-space survival & S_max conditioned on P_0)
        bp = c5.pauli_probs_custom_recovery(depol_probs(0.05), bad_map)
        s_bp = sum(bp)
        bp_norm = tuple(x / s_bp for x in bp)
        shuf_rec_smax.append((s_bp, horodecki_s_max(apply_pauli_q0(RHO_PHI_PLUS, bp_norm))["S_max"]))
    print(f"        Df=3 shuffled p_L R2s: {[round(x, 4) for x in shuf_within_r2]}")
    print(f"        Pooled shuffled y slopes: {[round(x, 4) for x in shuf_df_slopes]}")
    print(f"        [[5,1,3]] permuted recovery (P0_survival, cond_S_max): {[(round(a,4), round(b,4)) for a,b in shuf_rec_smax]}")

    # 6C. Ablation: remove recovery on [[5,1,3]]
    dm5_norec = c5.direct_dm_64(RHO_PHI_PLUS, depol_probs(0.05), apply_recovery=False)
    print(f"    6C. Ablation [[5,1,3]] NO recovery (syn=0 post-select): p0_mass={dm5_norec['p0_mass']:.6f}, S_max={dm5_norec['obs_post_p0']['S_max']:.6f}")
    # Also compute unrecovered physical qubit error rate (no correction, just identity encoding)
    s_raw5 = horodecki_s_max(apply_pauli_q0(RHO_PHI_PLUS, depol_probs(0.05)))["S_max"]
    print(f"        Ablation raw single qubit p=0.05: S_max={s_raw5:.6f} (no gain vs Df=0)")
    # Ablation: pooled raw unadjusted OLS
    y_raw_all = []
    for df in (0, 1, 2, 3):
        for p in p_low:
            y_raw_all.append(math.log(css_pl_binom(p, df)))
    f_raw = ols(xs_pool, y_raw_all)
    print(f"        Ablation pooled UNADJUSTED OLS: slope={f_raw['slope']:.6f}, R2={f_raw['R2']:.6f} (fails [0.98,1.02] & R2>=0.999)")

    # 6D. Seed sensitivity: 20 random log-uniform 10-point sub-grids inside [0.005, 0.05]
    seed_pass_cnt = 0
    df3_slopes_rnd = []
    pool_slopes_rnd = []
    for seed in range(100, 120):
        rng = np.random.default_rng(seed)
        g_rnd = np.exp(rng.uniform(math.log(0.005), math.log(0.05), size=10))
        sc_r = css_scaling_check(g_rnd, mode="single", offset_mode="brief")
        if sc_r["all_per_df_pass"] and sc_r["pooled_pass"]:
            seed_pass_cnt += 1
        df3_slopes_rnd.append(sc_r["per_df"][3]["slope"])
        pool_slopes_rnd.append(sc_r["pooled"]["slope"])
    print(f"    6D. Random 10-pt sub-grid seeds (20 seeds in [0.005,0.05]): pass={seed_pass_cnt}/20, df3_slope=[{min(df3_slopes_rnd):.5f}, {max(df3_slopes_rnd):.5f}], pool_slope=[{min(pool_slopes_rnd):.5f}, {max(pool_slopes_rnd):.5f}]")

    # 6E. Independent Monte Carlo Pauli sampling cross-check (5 seeds x 200,000 shots) at p=0.05
    print("    6E. Monte Carlo cross-check for [[5,1,3]] and [[9,1,3]] at p=0.05 (5 seeds x 200k shots):")
    p5_true_ent = 1.0 - probs5_flt[0]
    p9_true_ent = 1.0 - probs9_flt[0]
    # Build lookup arrays for exact MC sampling of Pauli strings
    w5 = np.array([(0.95 ** (5 - wt)) * ((0.05 / 3.0) ** wt) for _nx, _ny, _nz, wt, _s, _l in c5.str_entries])
    l5 = np.array([lop for _nx, _ny, _nz, _wt, _s, lop in c5.str_entries], dtype=np.uint8)
    cdf5 = np.cumsum(w5)
    cdf5[-1] = 1.0
    mc5_errs = []
    mc9_errs = []
    for seed in (1, 2, 3, 4, 5):
        rng = np.random.default_rng(seed + 5000)
        draws5 = rng.random(200_000)
        idx5 = np.searchsorted(cdf5, draws5)
        mc5_errs.append(float(np.mean(l5[idx5] != 0)))
        # Direct 9-qubit independent sampling for Shor (no CDF table needed!)
        # 0=I, 1=X, 2=Y, 3=Z with probs [0.95, 0.05/3, 0.05/3, 0.05/3]
        u = rng.random((200_000, 9))
        is_x = (u >= 0.95) & (u < 0.95 + 0.10 / 3.0)
        is_z = u >= 0.95 + 0.05 / 3.0
        # Per-block majority bit flip and odd phase flip
        fx = np.zeros((200_000, 3), dtype=np.uint8)
        fz = np.zeros((200_000, 3), dtype=np.uint8)
        for b in range(3):
            sl = slice(3 * b, 3 * b + 3)
            fx[:, b] = (np.sum(is_x[:, sl], axis=1) >= 2).astype(np.uint8)
            fz[:, b] = (np.sum(is_z[:, sl], axis=1) & 1).astype(np.uint8)
        err_x = np.sum(fz, axis=1) >= 2
        err_z = (np.sum(fx, axis=1) & 1) == 1
        mc9_errs.append(float(np.mean(err_x | err_z)))
    print(f"        [[5,1,3]] MC mean={np.mean(mc5_errs):.6f} vs exact={p5_true_ent:.6f} (z={(np.mean(mc5_errs)-p5_true_ent)/(math.sqrt(p5_true_ent*(1-p5_true_ent)/1e6)):+.2f})")
    print(f"        [[9,1,3]] MC mean={np.mean(mc9_errs):.6f} vs exact={p9_true_ent:.6f} (z={(np.mean(mc9_errs)-p9_true_ent)/(math.sqrt(p9_true_ent*(1-p9_true_ent)/1e6)):+.2f})")

    # --------------------------------- PART 7: ADVERSARIAL C2 ATTACKS
    print("\n[PART 7] Attack 5: Adversarial C2 controls (trying to exceed CHSH=2.0)")
    p_c2 = [0.0, 0.005, 0.01, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0]
    ket_0p = np.kron(np.array([1.0, 0.0], dtype=np.complex128), KET_P)
    ket_1m = np.kron(np.array([0.0, 1.0], dtype=np.complex128), KET_M)
    named_c2: List[Tuple[str, np.ndarray]] = [
        ("rho_sep_ZZ", RHO_SEP),
        ("rho_prod_00", RHO_PROD),
        ("rho_prod_++", np.outer(np.kron(KET_P, KET_P), np.kron(KET_P, KET_P).conj())),
        ("rho_prod_+i+i", np.outer(np.kron(KET_PI, KET_PI), np.kron(KET_PI, KET_PI).conj())),
        ("rho_sep_XX", 0.5 * (np.outer(np.kron(KET_P, KET_P), np.kron(KET_P, KET_P).conj()) + np.outer(np.kron(KET_M, KET_M), np.kron(KET_M, KET_M).conj()))),
        ("rho_sep_0+1-", 0.5 * (np.outer(ket_0p, ket_0p.conj()) + np.outer(ket_1m, ket_1m.conj()))),
        ("werner_0.0", werner_state(0.0)),
        ("werner_1/3_sep", werner_state(1.0 / 3.0)),
        ("werner_0.5_ent_lhv", werner_state(0.5)),
        ("werner_inv_sqrt2-1e-6", werner_state(1.0 / math.sqrt(2.0) - 1e-6)),
        ("werner_inv_sqrt2", werner_state(1.0 / math.sqrt(2.0))),
    ]
    # Extremal separable Bell-diagonal octahedron boundary: |c1|+|c2|+|c3|=1
    oct_pts = [
        (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        (0.5, 0.5, 0.0), (0.5, -0.5, 0.0), (0.5, 0.0, 0.5),
        (0.0, 0.5, 0.5), (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        (0.7, 0.3, 0.0), (0.99, 0.01, 0.0),
    ]
    for c1, c2, c3 in oct_pts:
        rho_bd = 0.25 * (
            np.kron(I2, I2) + c1 * np.kron(X2, X2) + c2 * np.kron(Y2, Y2) + c3 * np.kron(Z2, Z2)
        )
        named_c2.append((f"oct_({c1:.2f},{c2:.2f},{c3:.2f})", rho_bd))

    max_named_s = 0.0
    worst_named = ("", "", 0.0)
    for p in p_c2:
        ch_list = [
            ("css0", apply_css_channel, (p, 0, False)),
            ("css1", apply_css_channel, (p, 1, False)),
            ("css2", apply_css_channel, (p, 2, False)),
            ("css3", apply_css_channel, (p, 3, False)),
            ("css3_2s", apply_css_channel, (p, 3, True)),
            ("c513", lambda r, pr: apply_pauli_q0(r, pr), (c5.pauli_probs(depol_probs(p)),)),
            ("c513_2s", lambda r, pr: apply_pauli_both(r, pr), (c5.pauli_probs(depol_probs(p)),)),
            ("c913", lambda r, pr: apply_pauli_q0(r, pr), (c9.pauli_probs(depol_probs(p)),)),
            ("c913_2s", lambda r, pr: apply_pauli_both(r, pr), (c9.pauli_probs(depol_probs(p)),)),
        ]
        for ch_name, fn, args in ch_list:
            for st_name, rho_in in named_c2:
                rho_out = fn(rho_in, *args)
                sm = horodecki_s_max(rho_out)["S_max"]
                if sm > max_named_s:
                    max_named_s = sm
                    worst_named = (st_name, ch_name, p)
    print(f"    7A. Named separable + octahedron + Werner(v<=1/sqrt(2)) across 10 p x 9 channels: max S_max={max_named_s:.15f} at {worst_named}")

    # Check Werner v = 1/sqrt(2) + 1e-3 (just barely violates CHSH before noise)
    wv_above = werner_state(1.0 / math.sqrt(2.0) + 1e-3)
    print(f"    7B. Control sanity Werner(1/sqrt(2)+1e-3) at p=0: S_max={horodecki_s_max(wv_above)['S_max']:.9f} (must exceed 2.0)")

    # 500 random separable mixed states across 5 seeds
    max_rand_sep_s = 0.0
    for seed in (1001, 1002, 1003, 1004, 1005):
        rng = np.random.default_rng(seed)
        for j in range(100):
            nt = (1, 2, 4, 8)[j % 4]
            rho_s = random_separable_state(rng, nt)
            for p in (0.0, 0.05, 0.20):
                for rho_out in (
                    apply_css_channel(rho_s, p, 3, False),
                    apply_pauli_q0(rho_s, c5.pauli_probs(depol_probs(p))),
                    apply_pauli_both(rho_s, c9.pauli_probs(depol_probs(p))),
                ):
                    sm = horodecki_s_max(rho_out)["S_max"]
                    if sm > max_rand_sep_s:
                        max_rand_sep_s = sm
    print(f"    7C. 500 random separable mixed states (5 seeds, M in {{1,2,4,8}}): max S_max={max_rand_sep_s:.15f} (<=2+1e-9: {max_rand_sep_s <= 2.0 + 1e-9})")

    # Direct full DM C2 checks at p=0.05 and p=0.20
    dm_c2_max = 0.0
    for p in (0.05, 0.20):
        sp = depol_probs(p)
        for st_name, rho_in in (("sep_ZZ", RHO_SEP), ("prod_00", RHO_PROD), ("werner_inv_sqrt2", werner_state(1.0 / math.sqrt(2.0)))):
            d5 = c5.direct_dm_64(rho_in, sp)["obs"]["S_max"]
            d9 = c9.direct_dm_1024(rho_in, sp)["obs"]["S_max"]
            dm_c2_max = max(dm_c2_max, d5, d9)
            print(f"    7D. Direct DM C2 p={p:.2f} {st_name:16s}: 513_64={d5:.9f}, 913_1024={d9:.9f}")
    print(f"    Direct DM C2 max S_max={dm_c2_max:.15f}")

    # --------------------------------- SUMMARY VERDICT
    print("\n=================================================================")
    print("SUMMARY OF P-012 FALSIFIER CHECKS (INDEPENDENT RECOMPUTATION)")
    print("=================================================================")
    p012_c1_pass = bool(sc_base["all_per_df_pass"] and sc_base["pooled_pass"] and mono and (ratio >= 1.5) and c1c_ok)
    p012_c2_pass = bool(max_named_s <= 2.0 + 1e-9 and max_rand_sep_s <= 2.0 + 1e-9 and dm_c2_max <= 2.0 + 1e-9)
    print(f"C1(a) per-Df OLS:          PASS={sc_base['all_per_df_pass']}")
    print(f"C1(a) pooled adj OLS:      PASS={sc_base['pooled_pass']}")
    print(f"C1(b) CSS p_crit mono:     PASS={mono} (ratio={ratio:.6f} >= 1.5: {ratio >= 1.5})")
    print(f"C1(c) p=0.05 (1-sided):    PASS={c1c_ok}")
    print(f"C2 classical/sep controls: PASS={p012_c2_pass}")
    print(f"Overall P-012 falsifiers:  C1={p012_c1_pass}, C2={p012_c2_pass}")
    print("Adversarial stress findings (beyond strict 1-sided P-012 wording):")
    print(f"  - [[9,1,3]] 2-sided p=0.05 S_max={s9_2s_p05['S_max']:.9f} (< 2.65 AND < 1-sided unprot {s_css_p05[0]:.9f})")
    print(f"  - [[5,1,3]] 1-sided p_crit={pc_513:.6f} < CSS Df=0 p_crit={pc_css[0]:.6f}")
    print(f"  - [[9,1,3]] 1-sided p_crit={pc_913:.6f} < CSS Df=0 p_crit={pc_css[0]:.6f}")
    print(f"  - Generalized Shor [[d^2,1,d]] Df=0..3 p_crit_1s={[round(shor_pcs[d],4) for d in (0,1,2,3)]} (monotonic={shor_mono})")
    print(f"  - CSS Df=0 p_L_total=1-p_I={p05_css0_tot:.6f} vs isotropic depol p=0.050000")
    print(f"  - Pooled adj OLS X variance dominated by between-Df={(ss_tot_x-ss_within)/ss_tot_x:.2%} (fixed p=0.05 R2={f_fix['R2']:.6f})")
    return 0 if (p012_c1_pass and p012_c2_pass) else 2


if __name__ == "__main__":
    raise SystemExit(main())
