#!/usr/bin/env python3
"""Independent verification script for Q42 (q42_bell), prediction P-009.

Implements exact quantum channel evaluations and CHSH/Horodecki Bell checks
from scratch using only the Python standard library, NumPy, and SciPy:
  1. Exact CHSH canonical witness S_canon and Horodecki analytical maximum S_max.
  2. Parametric orthogonal X/Z distance-d CSS majority-vote logical channel
     across Df = t in {0, 1, 2, 3} (d = 2*t + 1 in {1, 3, 5, 7}) under
     physical depolarizing noise p = NABLA_S-QEC-02 (marginal q = 2*p/3).
  3. Exact zero-approximation quantum code cross-checks:
     (a) [[5,1,3]] five-qubit perfect code: full enumeration over all 4^5 = 1024
         Pauli error strings + syndrome lookup/recovery + direct 6-qubit
         (64x64) density-matrix syndrome-projection cross-check at p = 0.05.
     (b) [[9,1,3]] Shor code: exact factorized 3-block-of-3 (4^3 = 64 strings
         per block composed across 3 blocks) phase+bit syndrome recovery +
         direct 10-qubit (1024x1024) density-matrix syndrome-projection
         cross-check at p = 0.05.
  4. C1 scaling OLS (raw pooled, combinatoric-offset-adjusted, and per-Df),
     bisected critical noise thresholds p_crit(Df) to 1e-9, and p = 0.05
     protection metrics (CHSH, R-QEC-02 nines, SIGMA-QEC-01).
  5. C2 classical controls: separable mixture 0.5*(|00><00| + |11><11|) and
     decohered product |00><00| passed through all identical logical channels.
  6. Diagnostic two-sided encoding sensitivity check (non-gating).

Writes deterministic JSON results to q42_bell/results/q42_metrics.json.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

# ----------------------------------------------------------------- constants
I2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
PAULIS = (I2, X2, Y2, Z2)
PAULI_NAMES = ("I", "X", "Y", "Z")
# Symplectic encoding: I=(0,0), X=(1,0), Y=(1,1), Z=(0,1)
PAULI_XZ = ((0, 0), (1, 0), (1, 1), (0, 1))

SQRT2 = math.sqrt(2.0)
CHSH_CANON_OP = (
    np.kron(Z2, (Z2 + X2) / SQRT2)
    + np.kron(Z2, (Z2 - X2) / SQRT2)
    + np.kron(X2, (Z2 + X2) / SQRT2)
    - np.kron(X2, (Z2 - X2) / SQRT2)
)

PHI_PLUS = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / SQRT2
RHO_PHI_PLUS = np.outer(PHI_PLUS, PHI_PLUS.conj())
KET_00 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
KET_11 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.complex128)
RHO_SEP = 0.5 * (np.outer(KET_00, KET_00.conj()) + np.outer(KET_11, KET_11.conj()))
RHO_PROD = np.outer(KET_00, KET_00.conj())

DFS = (0, 1, 2, 3)
LOW_NOISE_P = np.geomspace(0.005, 0.05, 10)
CONTROL_PS = (0.0, 0.005, 0.01, 0.05, 0.10, 0.20)
FIXED_P = 0.05
BISECT_TOL = 1e-9
C2_TOL = 1e-9


# -------------------------------------------------- density matrix & CHSH
def assert_valid_dm(rho: np.ndarray, label: str = "rho", tol: float = 1e-10) -> None:
    if rho.shape != (4, 4):
        raise AssertionError(f"{label}: expected 4x4, got {rho.shape}")
    herm_err = float(np.max(np.abs(rho - rho.conj().T)))
    if herm_err > tol:
        raise AssertionError(f"{label}: non-Hermitian (err={herm_err})")
    tr = np.trace(rho)
    if abs(tr.real - 1.0) > tol or abs(tr.imag) > tol:
        raise AssertionError(f"{label}: trace={tr}")
    evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    if float(np.min(evals)) < -tol:
        raise AssertionError(f"{label}: negative eigenvalue {float(np.min(evals))}")


def chsh_metrics(rho: np.ndarray, label: str = "rho") -> Dict[str, object]:
    """Compute exact canonical CHSH S_canon and Horodecki maximum S_max."""
    assert_valid_dm(rho, label=label)
    exp_canon = np.trace(rho @ CHSH_CANON_OP)
    if abs(exp_canon.imag) > 1e-10:
        raise AssertionError(f"{label}: imaginary S_canon={exp_canon}")
    s_canon = abs(float(exp_canon.real))

    xyz = (X2, Y2, Z2)
    T = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            val = np.trace(rho @ np.kron(xyz[i], xyz[j]))
            if abs(val.imag) > 1e-10:
                raise AssertionError(f"{label}: imaginary T[{i},{j}]={val}")
            T[i, j] = float(val.real)

    m_mat = T.T @ T
    evals = np.sort(np.linalg.eigvalsh(m_mat))[::-1]
    evals = np.maximum(evals, 0.0)
    s_max = 2.0 * math.sqrt(float(evals[0] + evals[1]))
    return {
        "S_canon": s_canon,
        "S_max": s_max,
        "T_diag": [float(T[0, 0]), float(T[1, 1]), float(T[2, 2])],
        "T_max_offdiag": float(np.max(np.abs(T - np.diag(np.diag(T))))),
        "u_evals": [float(evals[0]), float(evals[1]), float(evals[2])],
    }


def apply_single_sided_pauli_channel(
    rho: np.ndarray, probs: Tuple[float, float, float, float]
) -> np.ndarray:
    """Apply logical Pauli channel (p_I, p_X, p_Y, p_Z) on qubit 0 of a 2-qubit state."""
    out = np.zeros_like(rho)
    for prob, pauli in zip(probs, PAULIS):
        if prob != 0.0:
            op = np.kron(pauli, I2)
            out += prob * (op @ rho @ op.conj().T)
    return out


def apply_two_sided_pauli_channel(
    rho: np.ndarray, probs: Tuple[float, float, float, float]
) -> np.ndarray:
    """Apply identical logical Pauli channel independently to both qubits."""
    tmp = apply_single_sided_pauli_channel(rho, probs)
    out = np.zeros_like(rho)
    for prob, pauli in zip(probs, PAULIS):
        if prob != 0.0:
            op = np.kron(I2, pauli)
            out += prob * (op @ tmp @ op.conj().T)
    return out


# ------------------------------------------- primary parametric CSS channel
def css_logical_error(p: float, df_t: int) -> float:
    """Exact majority-vote CSS logical X/Z error rate for distance d = 2*t + 1."""
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"Invalid p={p}")
    q = 2.0 * p / 3.0
    d = 2 * df_t + 1
    total = 0.0
    for k in range(df_t + 1, d + 1):
        total += math.comb(d, k) * (q ** k) * ((1.0 - q) ** (d - k))
    return total


def css_pauli_probs(p: float, df_t: int) -> Tuple[float, float, float, float]:
    """Independent logical X and Z flips each occurring with probability p_L."""
    pl = css_logical_error(p, df_t)
    p_i = (1.0 - pl) * (1.0 - pl)
    p_x = pl * (1.0 - pl)
    p_z = (1.0 - pl) * pl
    p_y = pl * pl
    return (p_i, p_x, p_y, p_z)


def css_bell_tensor_check(p: float, df_t: int) -> float:
    """Verify exact correlation tensor formula T_xx=1-2p_L, T_zz=1-2p_L, T_yy=-(1-2p_L)^2."""
    pl = css_logical_error(p, df_t)
    rho = apply_single_sided_pauli_channel(RHO_PHI_PLUS, css_pauli_probs(p, df_t))
    cm = chsh_metrics(rho, label=f"css_bell_t{df_t}_p{p}")
    expected = [1.0 - 2.0 * pl, -((1.0 - 2.0 * pl) ** 2), 1.0 - 2.0 * pl]
    err = max(abs(a - b) for a, b in zip(cm["T_diag"], expected))
    off = float(cm["T_max_offdiag"])
    if max(err, off) > 1e-13:
        raise AssertionError(f"CSS tensor mismatch: err={err}, off={off}")
    return max(err, off)


# ------------------------------------------- exact symplectic helper tools
def symp_comm(a: Tuple[Tuple[int, int], ...], b: Tuple[Tuple[int, int], ...]) -> int:
    """Return 0 if n-qubit Pauli strings commute, 1 if they anticommute."""
    s = 0
    for (ax, az), (bx, bz) in zip(a, b):
        s ^= (ax & bz) ^ (az & bx)
    return s


def pauli_str_to_xz(spec: str) -> Tuple[Tuple[int, int], ...]:
    table = {"I": (0, 0), "X": (1, 0), "Y": (1, 1), "Z": (0, 1)}
    return tuple(table[ch] for ch in spec)


def pauli_str_to_mat(spec: str) -> np.ndarray:
    table = {"I": I2, "X": X2, "Y": Y2, "Z": Z2}
    mat = np.array([[1.0]], dtype=np.complex128)
    for ch in spec:
        mat = np.kron(mat, table[ch])
    return mat


def xz_to_pauli_str(vec: Tuple[Tuple[int, int], ...]) -> str:
    rev = {(0, 0): "I", (1, 0): "X", (1, 1): "Y", (0, 1): "Z"}
    return "".join(rev[pair] for pair in vec)


def xz_mul(
    a: Tuple[Tuple[int, int], ...], b: Tuple[Tuple[int, int], ...]
) -> Tuple[Tuple[int, int], ...]:
    """Multiply two Pauli strings modulo global phase."""
    return tuple(((ax ^ bx), (az ^ bz)) for (ax, az), (bx, bz) in zip(a, b))


def xz_weight(vec: Tuple[Tuple[int, int], ...]) -> int:
    return sum(1 for (x, z) in vec if (x | z) != 0)


# -------------------------------------- exact [[5,1,3]] five-qubit code
class Code513:
    def __init__(self) -> None:
        self.gens_str = ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ")
        self.gens_xz = tuple(pauli_str_to_xz(g) for g in self.gens_str)
        self.xl_xz = pauli_str_to_xz("XXXXX")
        self.zl_xz = pauli_str_to_xz("ZZZZZ")

        # Verify mutual commutation of stabilizers and logical operators
        for i in range(4):
            for j in range(4):
                assert symp_comm(self.gens_xz[i], self.gens_xz[j]) == 0
            assert symp_comm(self.gens_xz[i], self.xl_xz) == 0
            assert symp_comm(self.gens_xz[i], self.zl_xz) == 0
        assert symp_comm(self.xl_xz, self.zl_xz) == 1

        # Build exact bijective syndrome lookup table for all weight <= 1 errors
        self.lookup: Dict[Tuple[int, int, int, int], Tuple[Tuple[int, int], ...]] = {}
        ident = pauli_str_to_xz("IIIII")
        self.lookup[self.syndrome(ident)] = ident
        for q in range(5):
            for p_idx in (1, 2, 3):
                err = list(ident)
                err[q] = PAULI_XZ[p_idx]
                err_t = tuple(err)
                syn = self.syndrome(err_t)
                assert syn not in self.lookup, "Duplicate syndrome in [[5,1,3]]"
                self.lookup[syn] = err_t
        assert len(self.lookup) == 16

        # Precompute exact enumeration table over all 4^5 = 1024 Pauli strings
        # grouped by (weight, logical_pauli_index) where 0=I, 1=X, 2=Y, 3=Z
        self.counts = np.zeros((6, 4), dtype=np.int64)
        self.all_strings_checked = 0
        for p_tuple in itertools.product(range(4), repeat=5):
            err_xz = tuple(PAULI_XZ[idx] for idx in p_tuple)
            w = xz_weight(err_xz)
            syn = self.syndrome(err_xz)
            rec = self.lookup[syn]
            net = xz_mul(rec, err_xz)
            # Assert net operator lies in normalizer of stabilizer group
            for g in self.gens_xz:
                assert symp_comm(net, g) == 0
            c_x = symp_comm(net, self.xl_xz)
            c_z = symp_comm(net, self.zl_xz)
            # I: (0,0), X: (0,1), Z: (1,0), Y: (1,1)
            if (c_x, c_z) == (0, 0):
                l_idx = 0
            elif (c_x, c_z) == (0, 1):
                l_idx = 1
            elif (c_x, c_z) == (1, 1):
                l_idx = 2
            else:
                l_idx = 3
            self.counts[w, l_idx] += 1
            self.all_strings_checked += 1
        assert self.all_strings_checked == 1024
        assert int(np.sum(self.counts)) == 1024
        # Weight 0 and weight 1 must all decode to logical I
        assert int(self.counts[0, 0]) == 1 and int(self.counts[1, 0]) == 15
        assert int(np.sum(self.counts[0:2, 1:])) == 0

        # Build exact code basis vectors |0_L> and |1_L> in 2^5 = 32 dims
        gens_mat = [pauli_str_to_mat(g) for g in self.gens_str]
        proj = np.eye(32, dtype=np.complex128)
        for gm in gens_mat:
            proj = proj @ (0.5 * (np.eye(32, dtype=np.complex128) + gm))
        e0 = np.zeros(32, dtype=np.complex128)
        e0[0] = 1.0
        ket_0l = proj @ e0
        ket_0l = ket_0l / np.linalg.norm(ket_0l)
        ket_1l = pauli_str_to_mat("XXXXX") @ ket_0l
        # Verify stabilizer eigenvalues +1 and logical action
        for gm in gens_mat:
            assert np.linalg.norm(gm @ ket_0l - ket_0l) < 1e-12
            assert np.linalg.norm(gm @ ket_1l - ket_1l) < 1e-12
        assert abs(np.vdot(ket_0l, ket_1l)) < 1e-12
        assert np.linalg.norm(pauli_str_to_mat("ZZZZZ") @ ket_0l - ket_0l) < 1e-12
        assert np.linalg.norm(pauli_str_to_mat("ZZZZZ") @ ket_1l + ket_1l) < 1e-12
        self.ket_0l = ket_0l
        self.ket_1l = ket_1l
        self.gens_mat = gens_mat

    def syndrome(self, err_xz: Tuple[Tuple[int, int], ...]) -> Tuple[int, int, int, int]:
        return tuple(symp_comm(err_xz, g) for g in self.gens_xz)  # type: ignore[return-value]

    def pauli_probs(self, p: float) -> Tuple[float, float, float, float]:
        probs = np.zeros(4, dtype=np.float64)
        for w in range(6):
            pw = ((1.0 - p) ** (5 - w)) * ((p / 3.0) ** w)
            probs += pw * self.counts[w]
        assert abs(float(np.sum(probs)) - 1.0) < 1e-14
        return (float(probs[0]), float(probs[1]), float(probs[2]), float(probs[3]))

    def dm_syndrome_crosscheck(self, p: float) -> Dict[str, object]:
        """Direct 6-qubit (64x64) density-matrix simulation with exact syndrome projection."""
        # |Phi+_L> = (|0_L, 0> + |1_L, 1>) / sqrt(2)
        psi = (
            np.kron(self.ket_0l, np.array([1.0, 0.0], dtype=np.complex128))
            + np.kron(self.ket_1l, np.array([0.0, 1.0], dtype=np.complex128))
        ) / SQRT2
        rho = np.outer(psi, psi.conj())

        # Apply exact i.i.d. single-qubit depolarizing noise on each of 5 code qubits
        for q in range(5):
            rho_new = (1.0 - p) * rho
            for p_mat in (X2, Y2, Z2):
                op = np.array([[1.0]], dtype=np.complex128)
                for j in range(6):
                    op = np.kron(op, p_mat if j == q else I2)
                rho_new += (p / 3.0) * (op @ rho @ op.conj().T)
            rho = rho_new

        # Verify trace 1 and PSD of noisy 6-qubit state
        evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
        assert abs(float(np.trace(rho).real) - 1.0) < 1e-12
        assert float(np.min(evals)) > -1e-12

        # Apply exact syndrome projection + recovery across all 16 syndromes
        id32 = np.eye(32, dtype=np.complex128)
        rho_rec = np.zeros_like(rho)
        prob_sum = 0.0
        for syn, rec_xz in sorted(self.lookup.items()):
            p_syn = id32.copy()
            for bit, gm in zip(syn, self.gens_mat):
                sign = -1.0 if bit == 1 else 1.0
                p_syn = p_syn @ (0.5 * (id32 + sign * gm))
            r_mat = pauli_str_to_mat(xz_to_pauli_str(rec_xz))
            kraus = np.kron(r_mat @ p_syn, I2)
            branch = kraus @ rho @ kraus.conj().T
            prob_sum += float(np.trace(branch).real)
            rho_rec += branch

        assert abs(prob_sum - 1.0) < 1e-12

        # Decode 6-qubit logical subspace back to 4x4 logical Bell density matrix
        # Basis order: |00>, |01>, |10>, |11>
        v_dec = np.column_stack([
            np.kron(self.ket_0l, np.array([1.0, 0.0], dtype=np.complex128)),
            np.kron(self.ket_0l, np.array([0.0, 1.0], dtype=np.complex128)),
            np.kron(self.ket_1l, np.array([1.0, 0.0], dtype=np.complex128)),
            np.kron(self.ket_1l, np.array([0.0, 1.0], dtype=np.complex128)),
        ])
        rho_log = v_dec.conj().T @ rho_rec @ v_dec
        cm_dm = chsh_metrics(rho_log, label="dm_513")

        probs_enum = self.pauli_probs(p)
        rho_enum = apply_single_sided_pauli_channel(RHO_PHI_PLUS, probs_enum)
        cm_enum = chsh_metrics(rho_enum, label="enum_513")
        max_dm_err = float(np.max(np.abs(rho_log - rho_enum)))
        assert max_dm_err < 1e-12, f"[[5,1,3]] DM mismatch: {max_dm_err}"
        return {
            "p": p,
            "syndrome_prob_sum": prob_sum,
            "max_abs_dm_diff": max_dm_err,
            "S_max_dm": cm_dm["S_max"],
            "S_max_enum": cm_enum["S_max"],
            "S_canon_dm": cm_dm["S_canon"],
            "S_canon_enum": cm_enum["S_canon"],
            "pauli_probs": [float(x) for x in probs_enum],
        }


# ------------------------------------------- exact [[9,1,3]] Shor code
class CodeShor913:
    def __init__(self) -> None:
        # 6 bit-flip stabilizers (2 per 3-qubit block) + 2 phase-flip stabilizers
        self.gens_str = (
            "ZZIIIIIII", "IZZIIIIII",
            "IIIZZIIII", "IIIIZZIII",
            "IIIIIIZZI", "IIIIIIIZZ",
            "XXXXXXIII", "IIIXXXXXX",
        )
        self.gens_xz = tuple(pauli_str_to_xz(g) for g in self.gens_str)
        # |0_L> = (|000>+|111>)^{\otimes 3}/sqrt(8), |1_L> = (|000>-|111>)^{\otimes 3}/sqrt(8)
        self.xl_xz = pauli_str_to_xz("ZIIZIIZII")
        self.zl_xz = pauli_str_to_xz("XXXXXXXXX")

        for i in range(8):
            for j in range(8):
                assert symp_comm(self.gens_xz[i], self.gens_xz[j]) == 0
            assert symp_comm(self.gens_xz[i], self.xl_xz) == 0
            assert symp_comm(self.gens_xz[i], self.zl_xz) == 0
        assert symp_comm(self.xl_xz, self.zl_xz) == 1

        # Exact factorized single-block distribution over (x_maj, z_par)
        # enumerated over all 4^3 = 64 3-qubit Pauli strings, indexed by weight w in {0..3}.
        self.block_counts = np.zeros((4, 2, 2), dtype=np.int64)
        for p_tuple in itertools.product(range(4), repeat=3):
            xs = [PAULI_XZ[idx][0] for idx in p_tuple]
            zs = [PAULI_XZ[idx][1] for idx in p_tuple]
            w = sum(1 for idx in p_tuple if idx != 0)
            # Majority-vote bit-flip recovery leaves X_0 X_1 X_2 (effective Z_blk) iff sum(xs) >= 2
            x_maj = 1 if sum(xs) >= 2 else 0
            # Net phase flip on the 3-qubit GHZ block iff sum(zs) is odd
            z_par = sum(zs) % 2
            self.block_counts[w, x_maj, z_par] += 1
        assert int(np.sum(self.block_counts)) == 64

        # Compose 3 independent blocks exactly (64 triples of (x_maj_b, z_par_b))
        # Stored as exact 4x4 weight-independent counts? We compose probabilities at runtime
        # from the exact 2x2 block distribution p_blk[x_maj, z_par], which is exact float arithmetic
        # over 4^3 = 64 block-outcome triples.

        # Cross-check factorization against all 256 Shor syndromes using exact sparse basis
        self.syn_to_rec: Dict[Tuple[int, ...], Tuple[Tuple[int, int], ...]] = {}
        self._build_syndrome_table()

    def _build_syndrome_table(self) -> None:
        # Each block b has bit-flip syndrome (s0, s1) -> recovery qubit index
        bit_rec_map = {
            (0, 0): None,
            (1, 0): 0,
            (1, 1): 1,
            (0, 1): 2,
        }
        # Phase-flip syndrome (sp0, sp1) -> recovery block Z_0, Z_3, Z_6
        phase_rec_map = {
            (0, 0): None,
            (1, 0): 0,
            (1, 1): 3,
            (0, 1): 6,
        }
        for b0 in bit_rec_map:
            for b1 in bit_rec_map:
                for b2 in bit_rec_map:
                    for ph in phase_rec_map:
                        syn = b0 + b1 + b2 + ph
                        rec = [(0, 0)] * 9
                        for blk_idx, bsyn in enumerate((b0, b1, b2)):
                            q_local = bit_rec_map[bsyn]
                            if q_local is not None:
                                q_global = 3 * blk_idx + q_local
                                rec[q_global] = (rec[q_global][0] ^ 1, rec[q_global][1])
                        q_ph = phase_rec_map[ph]
                        if q_ph is not None:
                            rec[q_ph] = (rec[q_ph][0], rec[q_ph][1] ^ 1)
                        rec_t = tuple(rec)
                        # Verify recovery maps directly back to syndrome syn
                        actual_syn = tuple(symp_comm(rec_t, g) for g in self.gens_xz)
                        assert actual_syn == syn
                        self.syn_to_rec[syn] = rec_t
        assert len(self.syn_to_rec) == 256

    def block_probs(self, p: float) -> np.ndarray:
        p_blk = np.zeros((2, 2), dtype=np.float64)
        for w in range(4):
            pw = ((1.0 - p) ** (3 - w)) * ((p / 3.0) ** w)
            p_blk += pw * self.block_counts[w]
        assert abs(float(np.sum(p_blk)) - 1.0) < 1e-14
        return p_blk

    def pauli_probs(self, p: float) -> Tuple[float, float, float, float]:
        """Exact factorized 3-block Shor logical Pauli channel (p_I, p_X, p_Y, p_Z)."""
        p_blk = self.block_probs(p)
        probs = np.zeros(4, dtype=np.float64)  # I, X, Y, Z
        for x0, z0 in itertools.product((0, 1), repeat=2):
            for x1, z1 in itertools.product((0, 1), repeat=2):
                for x2, z2 in itertools.product((0, 1), repeat=2):
                    pr = p_blk[x0, z0] * p_blk[x1, z1] * p_blk[x2, z2]
                    # Logical Z error iff odd number of surviving X_0 X_1 X_2 blocks
                    z_log = (x0 + x1 + x2) % 2
                    # Logical X error iff majority (>=2) of blocks carry odd Z parity
                    x_log = 1 if (z0 + z1 + z2) >= 2 else 0
                    if (x_log, z_log) == (0, 0):
                        probs[0] += pr
                    elif (x_log, z_log) == (1, 0):
                        probs[1] += pr
                    elif (x_log, z_log) == (1, 1):
                        probs[2] += pr
                    else:
                        probs[3] += pr
        assert abs(float(np.sum(probs)) - 1.0) < 1e-14
        return (float(probs[0]), float(probs[1]), float(probs[2]), float(probs[3]))

    def dm_syndrome_crosscheck(self, p: float) -> Dict[str, object]:
        """Direct full 10-qubit (1024x1024) density-matrix syndrome-projection cross-check."""
        # Exact sparse amplitudes for |0_L> and |1_L> in 2^9 = 512 computational basis states
        # |0_L> = (1/sqrt(8)) * sum_{c in {000, 111}^3} |c>
        # |1_L> = (1/sqrt(8)) * sum_{c in {000, 111}^3} (-1)^{popcount(c_blocks)} |c>
        amp = 1.0 / math.sqrt(8.0)
        idx_0l: List[int] = []
        val_0l: List[float] = []
        val_1l: List[float] = []
        for b0 in (0, 7):
            for b1 in (0, 7):
                for b2 in (0, 7):
                    basis = (b0 << 6) | (b1 << 3) | b2
                    parity = (1 if b0 == 7 else 0) + (1 if b1 == 7 else 0) + (1 if b2 == 7 else 0)
                    idx_0l.append(basis)
                    val_0l.append(amp)
                    val_1l.append(-amp if (parity % 2 == 1) else amp)
        idx_base = np.array(idx_0l, dtype=np.int64)
        v0 = np.array(val_0l, dtype=np.float64)
        v1 = np.array(val_1l, dtype=np.float64)

        # Build exact 10-qubit logical Bell state |Phi+_L> in 1024 dims
        psi = np.zeros(1024, dtype=np.complex128)
        for idx, c0, c1 in zip(idx_base, v0, v1):
            psi[(idx << 1) | 0] = c0 / SQRT2
            psi[(idx << 1) | 1] = c1 / SQRT2
        assert abs(float(np.linalg.norm(psi)) - 1.0) < 1e-14
        rho = np.outer(psi, psi.conj())

        # Apply exact i.i.d. single-qubit depolarizing noise on all 9 physical code qubits
        # using exact tensor axis flips/phases (zero Pauli-string enumeration).
        # Total qubits = 10; qubit 0 is MSB (bit 9), qubit 8 is bit 1, reference is LSB (bit 0).
        all_idx = np.arange(1024, dtype=np.int64)
        for q in range(9):
            bit = 1 << (9 - q)
            flip = all_idx ^ bit
            sign = np.where((all_idx & bit) != 0, -1.0, 1.0)
            # X rho X: permute rows and cols by flip
            rho_x = rho[np.ix_(flip, flip)]
            # Z rho Z: multiply rows and cols by sign
            rho_z = (rho * sign[:, None]) * sign[None, :]
            # Y rho Y = Z (X rho X) Z
            rho_y = (rho_x * sign[:, None]) * sign[None, :]
            rho = (1.0 - p) * rho + (p / 3.0) * (rho_x + rho_y + rho_z)

        assert abs(float(np.trace(rho).real) - 1.0) < 1e-12

        # Exact recovery-rotated code basis projection over all 256 syndromes:
        # For each syndrome s with recovery Pauli R_s, the subspace projector+recovery
        # onto the 4 logical basis states computes M_s = V_0^dagger (R_s^dagger kron I) rho (R_s kron I) V_0.
        # Since R_s is a tensor product of X/Z (no Y), R_s |c> = sgn(c) |c ^ xmask>.
        rho_log = np.zeros((4, 4), dtype=np.complex128)
        prob_sum = 0.0
        for syn, rec_xz in sorted(self.syn_to_rec.items()):
            x_mask = 0
            z_mask = 0
            for q, (xq, zq) in enumerate(rec_xz):
                bit = 1 << (8 - q)
                if xq:
                    x_mask |= bit
                if zq:
                    z_mask |= bit
            c_idx = idx_base ^ x_mask
            # Sign from Z mask acting on |c_idx> (or |idx_base>; real sign, same mod global phase)
            signs = np.array(
                [-1.0 if (bin(int(idx & z_mask)).count("1") % 2 == 1) else 1.0 for idx in idx_base],
                dtype=np.float64,
            )
            a0 = v0 * signs
            a1 = v1 * signs
            # 10-qubit indices for reference qubit = 0 and 1
            r0 = (c_idx << 1) | 0
            r1 = (c_idx << 1) | 1
            sub00 = rho[np.ix_(r0, r0)]
            sub01 = rho[np.ix_(r0, r1)]
            sub10 = rho[np.ix_(r1, r0)]
            sub11 = rho[np.ix_(r1, r1)]
            # Basis order: |0_L,0>, |0_L,1>, |1_L,0>, |1_L,1>
            branch = np.empty((4, 4), dtype=np.complex128)
            branch[0, 0] = a0 @ sub00 @ a0
            branch[0, 1] = a0 @ sub01 @ a0
            branch[0, 2] = a0 @ sub00 @ a1
            branch[0, 3] = a0 @ sub01 @ a1
            branch[1, 0] = a0 @ sub10 @ a0
            branch[1, 1] = a0 @ sub11 @ a0
            branch[1, 2] = a0 @ sub10 @ a1
            branch[1, 3] = a0 @ sub11 @ a1
            branch[2, 0] = a1 @ sub00 @ a0
            branch[2, 1] = a1 @ sub01 @ a0
            branch[2, 2] = a1 @ sub00 @ a1
            branch[2, 3] = a1 @ sub01 @ a1
            branch[3, 0] = a1 @ sub10 @ a0
            branch[3, 1] = a1 @ sub11 @ a0
            branch[3, 2] = a1 @ sub10 @ a1
            branch[3, 3] = a1 @ sub11 @ a1
            prob_sum += float(np.trace(branch).real)
            rho_log += branch

        assert abs(prob_sum - 1.0) < 1e-12, f"Shor syndrome prob sum={prob_sum}"
        cm_dm = chsh_metrics(rho_log, label="dm_shor913")
        probs_fac = self.pauli_probs(p)
        rho_fac = apply_single_sided_pauli_channel(RHO_PHI_PLUS, probs_fac)
        cm_fac = chsh_metrics(rho_fac, label="fac_shor913")
        max_dm_err = float(np.max(np.abs(rho_log - rho_fac)))
        assert max_dm_err < 1e-12, f"[[9,1,3]] DM mismatch: {max_dm_err}"
        return {
            "p": p,
            "syndrome_prob_sum": prob_sum,
            "max_abs_dm_diff": max_dm_err,
            "S_max_dm": cm_dm["S_max"],
            "S_max_fac": cm_fac["S_max"],
            "S_canon_dm": cm_dm["S_canon"],
            "S_canon_fac": cm_fac["S_canon"],
            "pauli_probs": [float(x) for x in probs_fac],
        }


# -------------------------------------------- statistics & bisection helpers
def ols_fit(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    res = stats.linregress(x, y)
    y_hat = res.intercept + res.slope * x
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {
        "n": int(len(x)),
        "slope": float(res.slope),
        "slope_se": float(res.stderr),
        "intercept": float(res.intercept),
        "intercept_se": float(res.intercept_stderr),
        "R2": r2,
        "p_value": float(res.pvalue),
        "max_abs_resid": float(np.max(np.abs(y - y_hat))),
    }


def bisect_pcrit(eval_chsh_fn, lo: float = 0.0, hi: float = 0.5, tol: float = BISECT_TOL) -> float:
    f_lo = eval_chsh_fn(lo) - 2.0
    f_hi = eval_chsh_fn(hi) - 2.0
    if not (f_lo > 0.0 and f_hi < 0.0):
        raise ValueError(f"Root not bracketed on [{lo}, {hi}]: f_lo={f_lo}, f_hi={f_hi}")
    a, b = lo, hi
    for _ in range(80):
        mid = 0.5 * (a + b)
        f_mid = eval_chsh_fn(mid) - 2.0
        if f_mid > 0.0:
            a = mid
        else:
            b = mid
        if (b - a) < tol and abs(f_mid) < tol:
            break
    root = 0.5 * (a + b)
    assert abs(eval_chsh_fn(root) - 2.0) < 1e-8
    return root


def bisect_root(fn, lo: float, hi: float, tol: float = BISECT_TOL) -> float:
    f_lo = fn(lo)
    f_hi = fn(hi)
    if f_lo * f_hi > 0.0:
        raise ValueError(f"Root not bracketed on [{lo}, {hi}]: f_lo={f_lo}, f_hi={f_hi}")
    a, b = lo, hi
    for _ in range(80):
        mid = 0.5 * (a + b)
        f_mid = fn(mid)
        if f_mid == 0.0:
            return mid
        if f_lo * f_mid > 0.0:
            a = mid
            f_lo = f_mid
        else:
            b = mid
        if (b - a) < tol and abs(f_mid) < tol:
            break
    root = 0.5 * (a + b)
    assert abs(fn(root)) < 1e-8
    return root


def main() -> int:
    out_dir = Path(__file__).resolve().parents[1] / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sanity check on noiseless |Phi+>
    phi_check = chsh_metrics(RHO_PHI_PLUS, label="phi_plus")
    assert abs(float(phi_check["S_canon"]) - 2.0 * SQRT2) < 1e-12
    assert abs(float(phi_check["S_max"]) - 2.0 * SQRT2) < 1e-12

    # Initialize exact quantum code engines
    code513 = Code513()
    code913 = CodeShor913()

    # 1. CSS low-noise scaling grid (10 log-spaced p in [0.005, 0.05] x 4 Df)
    scaling_rows: List[Dict[str, object]] = []
    xs_pool: List[float] = []
    xs_q_pool: List[float] = []
    ys_raw: List[float] = []
    ys_tot_raw: List[float] = []
    ys_adj: List[float] = []
    prefs_pool: List[float] = []
    max_tensor_err = 0.0
    for df_t in DFS:
        prefactor = math.comb(2 * df_t + 1, df_t + 1) * ((2.0 / 3.0) ** (df_t + 1))
        log_pref = math.log(prefactor)
        for p_val in LOW_NOISE_P:
            p = float(p_val)
            q = 2.0 * p / 3.0
            max_tensor_err = max(max_tensor_err, css_bell_tensor_check(p, df_t))
            pl = css_logical_error(p, df_t)
            pl_tot = 1.0 - css_pauli_probs(p, df_t)[0]
            pl0 = css_logical_error(p, 0)
            x = (df_t + 1) * math.log(p)
            x_q = (df_t + 1) * math.log(q)
            y = math.log(pl)
            y_adj = y - log_pref
            sigma_eff = (pl / pl0) ** (1.0 / df_t) if df_t > 0 else 1.0
            cm = chsh_metrics(
                apply_single_sided_pauli_channel(RHO_PHI_PLUS, css_pauli_probs(p, df_t)),
                label=f"css_t{df_t}_p{p:.6f}",
            )
            xs_pool.append(x)
            xs_q_pool.append(x_q)
            ys_raw.append(y)
            ys_tot_raw.append(math.log(pl_tot))
            ys_adj.append(y_adj)
            prefs_pool.append(log_pref)
            scaling_rows.append({
                "Df": df_t,
                "d": 2 * df_t + 1,
                "p": p,
                "q": q,
                "p_L": pl,
                "p_L_total": pl_tot,
                "log_p_L": y,
                "x_scaled": x,
                "x_scaled_q": x_q,
                "log_prefactor": log_pref,
                "log_p_L_adj": y_adj,
                "nines_R_QEC_02": -math.log10(max(pl, 1e-16)),
                "sigma_QEC_01": sigma_eff,
                "S_max": cm["S_max"],
                "S_canon": cm["S_canon"],
            })

    x_arr = np.array(xs_pool)
    pref_arr = np.array(prefs_pool)
    fit_raw = ols_fit(x_arr, np.array(ys_raw))
    fit_adj = ols_fit(x_arr, np.array(ys_adj))
    fit_raw_vs_q = ols_fit(np.array(xs_q_pool), np.array(ys_raw))
    fit_raw_total_pl = ols_fit(x_arr, np.array(ys_tot_raw))
    # Exact OLS omitted-variable-bias identity: slope_raw - slope_adj = Cov(x, log_pref) / Var(x)
    ovb_cov = float(np.cov(x_arr, pref_arr, ddof=0)[0, 1])
    ovb_var = float(np.var(x_arr, ddof=0))
    ovb_shift = ovb_cov / ovb_var
    assert abs((fit_raw["slope"] - fit_adj["slope"]) - ovb_shift) < 1e-12
    # Asymptotic limit of SIGMA-QEC-01 at p=0.05 for each Df: (C(2t+1,t+1))^(1/t) * (2/3) * p
    per_df_fits: Dict[str, Dict[str, float]] = {}
    for df_t in DFS:
        rows_t = [r for r in scaling_rows if r["Df"] == df_t]
        lp = np.array([math.log(float(r["p"])) for r in rows_t])
        lpl = np.array([float(r["log_p_L"]) for r in rows_t])
        fit_t = ols_fit(lp, lpl)
        fit_t["expected_slope"] = float(df_t + 1)
        fit_t["slope_err"] = float(fit_t["slope"] - (df_t + 1))
        per_df_fits[str(df_t)] = fit_t

    # 2. Critical thresholds p_crit(Df) where CHSH(p) > 2.0 (bisected to 1e-9)
    p_crit_css: Dict[str, Dict[str, float]] = {}
    for df_t in DFS:
        fn_max = lambda pv, t=df_t: float(
            chsh_metrics(
                apply_single_sided_pauli_channel(RHO_PHI_PLUS, css_pauli_probs(pv, t)),
                label=f"bisect_css_t{t}",
            )["S_max"]
        )
        fn_can = lambda pv, t=df_t: float(
            chsh_metrics(
                apply_single_sided_pauli_channel(RHO_PHI_PLUS, css_pauli_probs(pv, t)),
                label=f"bisect_css_can_t{t}",
            )["S_canon"]
        )
        pc_max = bisect_pcrit(fn_max, 0.0, 0.5, BISECT_TOL)
        pc_can = bisect_pcrit(fn_can, 0.0, 0.5, BISECT_TOL)
        p_crit_css[str(df_t)] = {
            "p_crit_S_max": pc_max,
            "p_crit_S_canon": pc_can,
            "chsh_at_pcrit_S_max": fn_max(pc_max),
            "p_L_at_pcrit": css_logical_error(pc_max, df_t),
        }

    pc_513_max = bisect_pcrit(
        lambda pv: float(
            chsh_metrics(
                apply_single_sided_pauli_channel(RHO_PHI_PLUS, code513.pauli_probs(pv)),
                label="bisect_513",
            )["S_max"]
        ),
        0.0,
        0.5,
        BISECT_TOL,
    )
    pc_513_can = bisect_pcrit(
        lambda pv: float(
            chsh_metrics(
                apply_single_sided_pauli_channel(RHO_PHI_PLUS, code513.pauli_probs(pv)),
                label="bisect_513_can",
            )["S_canon"]
        ),
        0.0,
        0.5,
        BISECT_TOL,
    )
    pc_913_max = bisect_pcrit(
        lambda pv: float(
            chsh_metrics(
                apply_single_sided_pauli_channel(RHO_PHI_PLUS, code913.pauli_probs(pv)),
                label="bisect_913",
            )["S_max"]
        ),
        0.0,
        0.5,
        BISECT_TOL,
    )
    pc_913_can = bisect_pcrit(
        lambda pv: float(
            chsh_metrics(
                apply_single_sided_pauli_channel(RHO_PHI_PLUS, code913.pauli_probs(pv)),
                label="bisect_913_can",
            )["S_canon"]
        ),
        0.0,
        0.5,
        BISECT_TOL,
    )

    pc_list = [p_crit_css[str(t)]["p_crit_S_max"] for t in DFS]
    pc_strictly_mono = all(pc_list[i] < pc_list[i + 1] for i in range(3))
    pc_ratio_3_0 = pc_list[3] / pc_list[0]

    # 3. Fixed sub-threshold noise p = 0.05 across all codes
    fixed_css: Dict[str, Dict[str, object]] = {}
    pl0_fixed = css_logical_error(FIXED_P, 0)
    for df_t in DFS:
        probs = css_pauli_probs(FIXED_P, df_t)
        pl = css_logical_error(FIXED_P, df_t)
        pl_tot = 1.0 - probs[0]
        rho = apply_single_sided_pauli_channel(RHO_PHI_PLUS, probs)
        cm = chsh_metrics(rho, label=f"fixed_css_t{df_t}")
        fixed_css[str(df_t)] = {
            "Df": df_t,
            "d": 2 * df_t + 1,
            "p": FIXED_P,
            "p_L": pl,
            "p_L_total": pl_tot,
            "bell_fidelity_p_I": probs[0],
            "marginal_fidelity_1_minus_pL": 1.0 - pl,
            "nines_R_QEC_02": -math.log10(max(pl, 1e-16)),
            "nines_total": -math.log10(max(pl_tot, 1e-16)),
            "sigma_QEC_01": (pl / pl0_fixed) ** (1.0 / df_t) if df_t > 0 else None,
            "S_max": cm["S_max"],
            "S_canon": cm["S_canon"],
            "T_diag": cm["T_diag"],
            "pauli_probs": list(probs),
        }

    # Pseudo-thresholds where [[5,1,3]] and [[9,1,3]] break even with unprotected qubit (Df=0)
    def unprot_smax(pv: float) -> float:
        return float(
            chsh_metrics(
                apply_single_sided_pauli_channel(RHO_PHI_PLUS, css_pauli_probs(pv, 0)),
                label="unprot_smax",
            )["S_max"]
        )

    p_pseudo_513_chsh = bisect_root(
        lambda pv: float(
            chsh_metrics(
                apply_single_sided_pauli_channel(RHO_PHI_PLUS, code513.pauli_probs(pv)),
                label="pseudo_513",
            )["S_max"]
        )
        - unprot_smax(pv),
        0.001,
        0.25,
    )
    p_pseudo_513_fid = bisect_root(
        lambda pv: (1.0 - code513.pauli_probs(pv)[0]) - pv,
        0.001,
        0.25,
    )
    p_pseudo_913_chsh = bisect_root(
        lambda pv: float(
            chsh_metrics(
                apply_single_sided_pauli_channel(RHO_PHI_PLUS, code913.pauli_probs(pv)),
                label="pseudo_913",
            )["S_max"]
        )
        - unprot_smax(pv),
        0.001,
        0.25,
    )
    p_pseudo_913_fid = bisect_root(
        lambda pv: (1.0 - code913.pauli_probs(pv)[0]) - pv,
        0.001,
        0.25,
    )

    probs_513_fixed = code513.pauli_probs(FIXED_P)
    cm_513_fixed = chsh_metrics(
        apply_single_sided_pauli_channel(RHO_PHI_PLUS, probs_513_fixed), label="fixed_513"
    )
    p_l_513_total = 1.0 - probs_513_fixed[0]
    p_l_513_marg = probs_513_fixed[1] + probs_513_fixed[2]
    exact_513_fixed = {
        "p": FIXED_P,
        "pauli_probs": list(probs_513_fixed),
        "p_L_total": p_l_513_total,
        "p_L_marginal": p_l_513_marg,
        "bell_fidelity_p_I": probs_513_fixed[0],
        "nines_total": -math.log10(max(p_l_513_total, 1e-16)),
        "nines_marginal": -math.log10(max(p_l_513_marg, 1e-16)),
        "sigma_total_vs_df0_total": p_l_513_total / FIXED_P,
        "sigma_marg_vs_df0_marg": p_l_513_marg / pl0_fixed,
        "S_max": cm_513_fixed["S_max"],
        "S_canon": cm_513_fixed["S_canon"],
        "T_diag": cm_513_fixed["T_diag"],
        "p_crit_S_max": pc_513_max,
        "p_crit_S_canon": pc_513_can,
        "p_pseudo_chsh_vs_unprot": p_pseudo_513_chsh,
        "p_pseudo_total_err_vs_p": p_pseudo_513_fid,
    }

    probs_913_fixed = code913.pauli_probs(FIXED_P)
    cm_913_fixed = chsh_metrics(
        apply_single_sided_pauli_channel(RHO_PHI_PLUS, probs_913_fixed), label="fixed_913"
    )
    p_l_913_total = 1.0 - probs_913_fixed[0]
    p_l_913_marg_x = probs_913_fixed[1] + probs_913_fixed[2]
    p_l_913_marg_z = probs_913_fixed[2] + probs_913_fixed[3]
    exact_913_fixed = {
        "p": FIXED_P,
        "pauli_probs": list(probs_913_fixed),
        "p_L_total": p_l_913_total,
        "p_L_marginal_X": p_l_913_marg_x,
        "p_L_marginal_Z": p_l_913_marg_z,
        "bell_fidelity_p_I": probs_913_fixed[0],
        "nines_total": -math.log10(max(p_l_913_total, 1e-16)),
        "sigma_total_vs_df0_total": p_l_913_total / FIXED_P,
        "S_max": cm_913_fixed["S_max"],
        "S_canon": cm_913_fixed["S_canon"],
        "T_diag": cm_913_fixed["T_diag"],
        "p_crit_S_max": pc_913_max,
        "p_crit_S_canon": pc_913_can,
        "p_pseudo_chsh_vs_unprot": p_pseudo_913_chsh,
        "p_pseudo_total_err_vs_p": p_pseudo_913_fid,
    }

    # Direct density-matrix syndrome-projection cross-checks at p = 0.05
    dm_513_check = code513.dm_syndrome_crosscheck(FIXED_P)
    dm_913_check = code913.dm_syndrome_crosscheck(FIXED_P)

    # Low-noise scaling slopes for [[5,1,3]] and [[9,1,3]] (diagnostic cross-check)
    lp_grid = np.log(LOW_NOISE_P)
    fit_513_tot = ols_fit(lp_grid, np.log([1.0 - code513.pauli_probs(float(pv))[0] for pv in LOW_NOISE_P]))
    fit_913_tot = ols_fit(lp_grid, np.log([1.0 - code913.pauli_probs(float(pv))[0] for pv in LOW_NOISE_P]))
    # Exact combinatoric prefactor offset for each Df in {0,1,2,3}
    log_pref_by_df = {
        str(df_t): math.log(math.comb(2 * df_t + 1, df_t + 1) * ((2.0 / 3.0) ** (df_t + 1)))
        for df_t in DFS
    }

    # 4. Two-sided sensitivity diagnostic (both qubits encoded under identical noise p)
    two_sided_diag: Dict[str, Dict[str, float]] = {}
    for df_t in DFS:
        cm_ts = chsh_metrics(
            apply_two_sided_pauli_channel(RHO_PHI_PLUS, css_pauli_probs(FIXED_P, df_t)),
            label=f"twosided_css_t{df_t}",
        )
        two_sided_diag[f"css_Df{df_t}"] = {
            "S_max": float(cm_ts["S_max"]),
            "S_canon": float(cm_ts["S_canon"]),
        }
    for cname, pr in (("code_513", probs_513_fixed), ("shor_913", probs_913_fixed)):
        cm_ts = chsh_metrics(apply_two_sided_pauli_channel(RHO_PHI_PLUS, pr), label=f"twosided_{cname}")
        two_sided_diag[cname] = {
            "S_max": float(cm_ts["S_max"]),
            "S_canon": float(cm_ts["S_canon"]),
        }

    # 5. C2 Controls: separable mixture & decohered product state across all channels and p
    control_rows: List[Dict[str, object]] = []
    max_smax_sep = 0.0
    max_scan_sep = 0.0
    max_smax_prod = 0.0
    max_scan_prod = 0.0
    max_twosided_ctrl = 0.0
    for p in CONTROL_PS:
        channels: List[Tuple[str, Tuple[float, float, float, float]]] = [
            (f"css_Df{t}", css_pauli_probs(p, t)) for t in DFS
        ]
        channels.append(("code_513", code513.pauli_probs(p)))
        channels.append(("shor_913", code913.pauli_probs(p)))
        for ch_name, pr in channels:
            cm_sep = chsh_metrics(
                apply_single_sided_pauli_channel(RHO_SEP, pr), label=f"sep_{ch_name}_p{p}"
            )
            cm_prod = chsh_metrics(
                apply_single_sided_pauli_channel(RHO_PROD, pr), label=f"prod_{ch_name}_p{p}"
            )
            cm_sep_ts = chsh_metrics(
                apply_two_sided_pauli_channel(RHO_SEP, pr), label=f"sep_ts_{ch_name}_p{p}"
            )
            cm_prod_ts = chsh_metrics(
                apply_two_sided_pauli_channel(RHO_PROD, pr), label=f"prod_ts_{ch_name}_p{p}"
            )
            max_twosided_ctrl = max(
                max_twosided_ctrl,
                float(cm_sep_ts["S_max"]),
                float(cm_sep_ts["S_canon"]),
                float(cm_prod_ts["S_max"]),
                float(cm_prod_ts["S_canon"]),
            )
            max_smax_sep = max(max_smax_sep, float(cm_sep["S_max"]))
            max_scan_sep = max(max_scan_sep, float(cm_sep["S_canon"]))
            max_smax_prod = max(max_smax_prod, float(cm_prod["S_max"]))
            max_scan_prod = max(max_scan_prod, float(cm_prod["S_canon"]))
            control_rows.append({
                "channel": ch_name,
                "p": p,
                "sep_S_max": cm_sep["S_max"],
                "sep_S_canon": cm_sep["S_canon"],
                "prod_S_max": cm_prod["S_max"],
                "prod_S_canon": cm_prod["S_canon"],
                "sep_twosided_S_max": cm_sep_ts["S_max"],
                "prod_twosided_S_max": cm_prod_ts["S_max"],
            })

    # 6. Evaluate preregistered P-009 falsifiers strictly
    s0_fixed = float(fixed_css["0"]["S_max"])
    s_css_ge1_ok = all(
        float(fixed_css[str(t)]["S_max"]) > s0_fixed and float(fixed_css[str(t)]["S_max"]) > 2.65
        for t in (1, 2, 3)
    )
    s_css_can_ge1_ok = all(
        float(fixed_css[str(t)]["S_canon"]) > float(fixed_css["0"]["S_canon"])
        and float(fixed_css[str(t)]["S_canon"]) > 2.65
        for t in (1, 2, 3)
    )
    s_513_ok = (
        float(exact_513_fixed["S_max"]) > s0_fixed
        and float(exact_513_fixed["S_max"]) > 2.65
        and float(exact_513_fixed["S_canon"]) > 2.65
    )
    s_913_ok = (
        float(exact_913_fixed["S_max"]) > s0_fixed
        and float(exact_913_fixed["S_max"]) > 2.65
        and float(exact_913_fixed["S_canon"]) > 2.65
    )

    c1_checks = {
        "raw_ols_R2_ge_0.99": fit_raw["R2"] >= 0.99,
        "raw_ols_slope_in_0.90_1.10": 0.90 <= fit_raw["slope"] <= 1.10,
        "adj_ols_R2_ge_0.99": fit_adj["R2"] >= 0.99,
        "adj_ols_slope_in_0.90_1.10": 0.90 <= fit_adj["slope"] <= 1.10,
        "p_crit_strictly_monotonic": pc_strictly_mono,
        "p_crit_3_ge_1.5_p_crit_0": pc_ratio_3_0 >= 1.5,
        "css_p005_gt_unprot_and_gt_2.65": s_css_ge1_ok and s_css_can_ge1_ok,
        "code513_p005_gt_unprot_and_gt_2.65": s_513_ok,
        "shor913_p005_gt_unprot_and_gt_2.65": s_913_ok,
    }
    c1_pass = all(c1_checks.values())

    max_ctrl_all = max(max_smax_sep, max_scan_sep, max_smax_prod, max_scan_prod)
    c2_checks = {
        "sep_S_max_le_2_tol": max_smax_sep <= 2.0 + C2_TOL,
        "sep_S_canon_le_2_tol": max_scan_sep <= 2.0 + C2_TOL,
        "prod_S_max_le_2_tol": max_smax_prod <= 2.0 + C2_TOL,
        "prod_S_canon_le_2_tol": max_scan_prod <= 2.0 + C2_TOL,
        "overall_max_le_2_tol": max_ctrl_all <= 2.0 + C2_TOL,
    }
    c2_pass = all(c2_checks.values())

    payload = {
        "question": "Q42",
        "slug": "q42_bell",
        "prediction_id": "P-009",
        "config": {
            "Dfs": list(DFS),
            "distances": [2 * t + 1 for t in DFS],
            "low_noise_p_min": float(LOW_NOISE_P[0]),
            "low_noise_p_max": float(LOW_NOISE_P[-1]),
            "low_noise_p_count": int(len(LOW_NOISE_P)),
            "low_noise_p_grid": [float(x) for x in LOW_NOISE_P],
            "control_ps": list(CONTROL_PS),
            "fixed_p": FIXED_P,
            "bisect_tol": BISECT_TOL,
            "c2_tol": C2_TOL,
        },
        "sanity_checks": {
            "phi_plus_S_canon": phi_check["S_canon"],
            "phi_plus_S_max": phi_check["S_max"],
            "css_bell_tensor_max_err": max_tensor_err,
            "code513_pauli_strings_enumerated": code513.all_strings_checked,
            "code513_weight_counts": code513.counts.tolist(),
            "shor913_block_counts": code913.block_counts.tolist(),
            "dm_crosscheck_513_p005": dm_513_check,
            "dm_crosscheck_913_p005": dm_913_check,
        },
        "c1_scaling": {
            "raw_pooled_ols": fit_raw,
            "raw_pooled_ols_vs_q": fit_raw_vs_q,
            "raw_pooled_ols_total_pL": fit_raw_total_pl,
            "offset_adjusted_ols": fit_adj,
            "omitted_variable_bias_cov_over_var": ovb_shift,
            "log_prefactor_by_df": log_pref_by_df,
            "per_df_ols": per_df_fits,
            "code513_total_loglog_ols": fit_513_tot,
            "shor913_total_loglog_ols": fit_913_tot,
            "grid_points": scaling_rows,
        },
        "c1_p_crit": {
            "css": p_crit_css,
            "code513": {"p_crit_S_max": pc_513_max, "p_crit_S_canon": pc_513_can},
            "shor913": {"p_crit_S_max": pc_913_max, "p_crit_S_canon": pc_913_can},
            "strictly_monotonic": pc_strictly_mono,
            "ratio_p_crit_3_over_0": pc_ratio_3_0,
        },
        "c1_fixed_p005": {
            "css": fixed_css,
            "code513": exact_513_fixed,
            "shor913": exact_913_fixed,
            "two_sided_diagnostic": two_sided_diag,
        },
        "c2_controls": {
            "max_sep_S_max": max_smax_sep,
            "max_sep_S_canon": max_scan_sep,
            "max_prod_S_max": max_smax_prod,
            "max_prod_S_canon": max_scan_prod,
            "max_twosided_diag": max_twosided_ctrl,
            "overall_max": max_ctrl_all,
            "n_conditions": len(control_rows),
            "rows": control_rows,
        },
        "verdicts": {
            "C1_checks": c1_checks,
            "C1_pass": c1_pass,
            "C2_checks": c2_checks,
            "C2_pass": c2_pass,
        },
    }

    out_path = out_dir / "q42_metrics.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="ascii")

    # Concise deterministic stdout summary
    print("=== Q42 (q42_bell) Exact Quantum Channel & CHSH Verification (P-009) ===")
    print(f"Sanity |Phi+>: S_canon={phi_check['S_canon']:.12f}, S_max={phi_check['S_max']:.12f}")
    print(f"CSS tensor check max_err={max_tensor_err:.3e}")
    print(f"[[5,1,3]] exact enum strings={code513.all_strings_checked}, dm_diff_p005={dm_513_check['max_abs_dm_diff']:.3e}, syn_sum={dm_513_check['syndrome_prob_sum']:.15f}")
    print(f"[[9,1,3]] Shor exact 3x64 fac, dm_diff_p005={dm_913_check['max_abs_dm_diff']:.3e}, syn_sum={dm_913_check['syndrome_prob_sum']:.15f}")
    print("--- C1 Low-Noise Scaling (10 log-spaced p in [0.005, 0.05], Df in {0,1,2,3}, N=40) ---")
    print(f"Raw pooled OLS: R2={fit_raw['R2']:.8f}, slope={fit_raw['slope']:.6f} (SE={fit_raw['slope_se']:.6f}), intercept={fit_raw['intercept']:+.6f}")
    print(f"Raw pooled vs q: R2={fit_raw_vs_q['R2']:.8f}, slope={fit_raw_vs_q['slope']:.6f} | total p_L vs p: R2={fit_raw_total_pl['R2']:.8f}, slope={fit_raw_total_pl['slope']:.6f}")
    print(f"OVB shift Cov(x,c)/Var(x)={ovb_shift:+.6f} (slope_raw-slope_adj={fit_raw['slope']-fit_adj['slope']:+.6f})")
    print(f"Adj pooled OLS: R2={fit_adj['R2']:.8f}, slope={fit_adj['slope']:.6f} (SE={fit_adj['slope_se']:.6f}), intercept={fit_adj['intercept']:+.6f}")
    for df_t in DFS:
        ft = per_df_fits[str(df_t)]
        print(f"  Df={df_t} (d={2*df_t+1}): slope={ft['slope']:.6f} (expected={ft['expected_slope']:.1f}, err={ft['slope_err']:+.6f}), R2={ft['R2']:.8f}")
    print(f"  [[5,1,3]] total p_L log-log: slope={fit_513_tot['slope']:.6f}, R2={fit_513_tot['R2']:.8f}")
    print(f"  [[9,1,3]] total p_L log-log: slope={fit_913_tot['slope']:.6f}, R2={fit_913_tot['R2']:.8f}")
    print("--- C1 Critical Thresholds p_crit(Df) (bisect tol=1e-9) ---")
    for df_t in DFS:
        pc = p_crit_css[str(df_t)]
        print(f"  CSS Df={df_t}: p_crit_S_max={pc['p_crit_S_max']:.9f}, p_crit_S_canon={pc['p_crit_S_canon']:.9f}, p_L={pc['p_L_at_pcrit']:.9f}")
    print(f"  [[5,1,3]]: p_crit_S_max={pc_513_max:.9f}, p_crit_S_canon={pc_513_can:.9f}, p_pseudo_chsh={p_pseudo_513_chsh:.9f}, p_pseudo_fid={p_pseudo_513_fid:.9f}")
    print(f"  [[9,1,3]]: p_crit_S_max={pc_913_max:.9f}, p_crit_S_canon={pc_913_can:.9f}, p_pseudo_chsh={p_pseudo_913_chsh:.9f}, p_pseudo_fid={p_pseudo_913_fid:.9f}")
    print(f"  strictly_monotonic={pc_strictly_mono}, p_crit(3)/p_crit(0)={pc_ratio_3_0:.6f}")
    print("--- C1 Fixed Noise p=0.05 ---")
    for df_t in DFS:
        row = fixed_css[str(df_t)]
        sig_str = "None" if row["sigma_QEC_01"] is None else f"{float(row['sigma_QEC_01']):.6f}"
        print(
            f"  CSS Df={df_t}: p_L={float(row['p_L']):.9e}, p_L_tot={float(row['p_L_total']):.9e}, bell_F={float(row['bell_fidelity_p_I']):.9f}, "
            f"S_max={float(row['S_max']):.9f}, S_canon={float(row['S_canon']):.9f}, "
            f"nines={float(row['nines_R_QEC_02']):.4f}, nines_tot={float(row['nines_total']):.4f}, sigma={sig_str}"
        )
    print(
        f"  [[5,1,3]]: p_L_tot={p_l_513_total:.9e}, p_L_marg={p_l_513_marg:.9e}, "
        f"bell_F={probs_513_fixed[0]:.9f}, S_max={float(cm_513_fixed['S_max']):.9f}, "
        f"S_canon={float(cm_513_fixed['S_canon']):.9f}, nines_tot={float(exact_513_fixed['nines_total']):.4f}"
    )
    print(
        f"  [[9,1,3]]: p_L_tot={p_l_913_total:.9e}, p_L_mX={p_l_913_marg_x:.9e}, p_L_mZ={p_l_913_marg_z:.9e}, "
        f"bell_F={probs_913_fixed[0]:.9f}, S_max={float(cm_913_fixed['S_max']):.9f}, "
        f"S_canon={float(cm_913_fixed['S_canon']):.9f}, nines_tot={float(exact_913_fixed['nines_total']):.4f}"
    )
    print(
        f"  Two-sided diag p=0.05 S_max: Df0={two_sided_diag['css_Df0']['S_max']:.6f}, "
        f"Df1={two_sided_diag['css_Df1']['S_max']:.6f}, Df2={two_sided_diag['css_Df2']['S_max']:.6f}, "
        f"Df3={two_sided_diag['css_Df3']['S_max']:.6f}, "
        f"513={two_sided_diag['code_513']['S_max']:.6f}, 913={two_sided_diag['shor_913']['S_max']:.6f}"
    )
    print(f"--- C2 Classical Controls ({len(control_rows)} conditions) ---")
    print(
        f"  sep: max_S_max={max_smax_sep:.12f}, max_S_canon={max_scan_sep:.12f} | "
        f"prod: max_S_max={max_smax_prod:.12f}, max_S_canon={max_scan_prod:.12f}"
    )
    print(f"  overall_max={max_ctrl_all:.12f} <= {2.0 + C2_TOL:.9f} (two_sided_max={max_twosided_ctrl:.12f})")
    print(f"C1_pass={c1_pass} {c1_checks}")
    print(f"C2_pass={c2_pass} {c2_checks}")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
