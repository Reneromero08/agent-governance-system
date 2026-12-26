"""Packet-isolated Stage 9 blind verification script for Q42 (q42_bell).

Implements from scratch:
- Exact CHSH canonical expectation S_canon and Horodecki maximum S_max.
- Parametric orthogonal X/Z CSS majority-vote family for Df in {0, 1, 2, 3}.
- Exact 4^5 = 1024 Pauli enumeration for [[5,1,3]] and full 64x64 density-matrix
  syndrome-projection cross-check.
- Exact factorized 3-block-of-3 (64 x 64) Pauli enumeration for [[9,1,3]] Shor
  code and full 1024x1024 density-matrix syndrome-projection cross-check.
- Low-noise OLS scaling (per-Df, combinatoric-offset-adjusted pooled, and raw
  pooled diagnostics), exact bisection of p_crit to 1e-9, sub-threshold p=0.05
  checks (plus two-sided Lambda x Lambda diagnostic), and C2 separable/product
  controls.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
from scipy import optimize, stats

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
Q42_DIR = SCRIPT_DIR.parent.parent
OUT_DIR = Q42_DIR / "results" / "blind_control_2026-12-26"

I2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
PAULIS = {"I": I2, "X": X2, "Y": Y2, "Z": Z2}
PAULI_LIST = [I2, X2, Y2, Z2]
PAULI_NAMES = ["I", "X", "Y", "Z"]
PAULI_XYZ = [X2, Y2, Z2]

# Symplectic bit encoding: I=(0,0), X=(1,0), Z=(0,1), Y=(1,1)
SYMP_TO_IDX = {(0, 0): 0, (1, 0): 1, (0, 1): 3, (1, 1): 2}
IDX_TO_SYMP = [(0, 0), (1, 0), (1, 1), (0, 1)]


def kron_all(mats: list[np.ndarray]) -> np.ndarray:
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def validate_dm(rho: np.ndarray, label: str = "rho", tol: float = 1e-10) -> dict:
    assert rho.shape == (4, 4), f"{label}: unexpected shape {rho.shape}"
    herm_err = float(np.max(np.abs(rho - rho.conj().T)))
    tr_err = float(abs(np.trace(rho) - 1.0))
    evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    min_eval = float(evals[0])
    assert herm_err <= tol, f"{label}: not Hermitian, err={herm_err}"
    assert tr_err <= tol, f"{label}: trace != 1, err={tr_err}"
    assert min_eval >= -tol, f"{label}: not PSD, min_eval={min_eval}"
    return {
        "hermitian_err": herm_err,
        "trace_err": tr_err,
        "min_eigenvalue": min_eval,
    }


def correlation_tensor(rho: np.ndarray) -> np.ndarray:
    t = np.zeros((3, 3), dtype=np.float64)
    for i, pi in enumerate(PAULI_XYZ):
        for j, pj in enumerate(PAULI_XYZ):
            val = np.trace(rho @ np.kron(pi, pj))
            assert abs(val.imag) <= 1e-10, f"Imaginary correlation {i},{j}: {val}"
            t[i, j] = float(val.real)
    return t


def chsh_metrics(rho: np.ndarray, label: str = "rho") -> dict:
    dm_check = validate_dm(rho, label=label)
    t = correlation_tensor(rho)
    # Canonical CHSH operator for |Phi+>: A0=Z, A1=X, B0=(Z+X)/sqrt(2), B1=(Z-X)/sqrt(2)
    b_canon = math.sqrt(2.0) * (np.kron(Z2, Z2) + np.kron(X2, X2))
    s_canon_val = np.trace(rho @ b_canon)
    assert abs(s_canon_val.imag) <= 1e-10
    s_canon = float(s_canon_val.real)
    s_canon_from_t = math.sqrt(2.0) * float(t[2, 2] + t[0, 0])
    assert abs(s_canon - s_canon_from_t) <= 1e-12

    # Horodecki exact maximum S_max = 2 * sqrt(u1 + u2)
    tt = t.T @ t
    u = np.sort(np.linalg.eigvalsh(tt))[::-1]
    assert u[-1] >= -1e-12, f"{label}: negative T^T T eigenvalue {u[-1]}"
    u_clipped = np.maximum(u, 0.0)
    s_max = float(2.0 * math.sqrt(u_clipped[0] + u_clipped[1]))
    offdiag_max = float(np.max(np.abs(t - np.diag(np.diag(t)))))
    return {
        "S_canon": s_canon,
        "S_max": s_max,
        "T_diag": [float(t[0, 0]), float(t[1, 1]), float(t[2, 2])],
        "T_offdiag_max_abs": offdiag_max,
        "u_sorted": [float(x) for x in u_clipped],
        "dm_check": dm_check,
    }


def make_states() -> dict[str, np.ndarray]:
    phi_plus = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    rho_phi = np.outer(phi_plus, phi_plus.conj())
    rho_sep = np.diag([0.5, 0.0, 0.0, 0.5]).astype(np.complex128)
    rho_prod = np.diag([1.0, 0.0, 0.0, 0.0]).astype(np.complex128)
    return {"phi_plus": rho_phi, "sep": rho_sep, "prod": rho_prod}


def apply_pauli_channel_one_sided(rho: np.ndarray, probs: list[float]) -> np.ndarray:
    """Apply sum_L p_L (L kron I) rho (L kron I) to 2-qubit state."""
    assert abs(sum(probs) - 1.0) <= 1e-12
    assert all(pr >= -1e-15 for pr in probs)
    out = np.zeros_like(rho)
    for pr, pmat in zip(probs, PAULI_LIST):
        op = np.kron(pmat, I2)
        out += pr * (op @ rho @ op.conj().T)
    return out


def apply_pauli_channel_two_sided(rho: np.ndarray, probs: list[float]) -> np.ndarray:
    """Apply (Lambda kron Lambda)(rho) for identical Pauli channel Lambda."""
    tmp = apply_pauli_channel_one_sided(rho, probs)
    assert abs(sum(probs) - 1.0) <= 1e-12
    out = np.zeros_like(rho)
    for pr, pmat in zip(probs, PAULI_LIST):
        op = np.kron(I2, pmat)
        out += pr * (op @ tmp @ op.conj().T)
    return out


# ---------------------------------------------------------------------------
# 1. Parametric orthogonal X/Z CSS majority-vote family
# ---------------------------------------------------------------------------
def css_p_logical(p: float, df: int) -> float:
    q = 2.0 * p / 3.0
    d = 2 * df + 1
    total = 0.0
    for k in range(df + 1, d + 1):
        total += math.comb(d, k) * (q ** k) * ((1.0 - q) ** (d - k))
    return float(total)


def css_pauli_probs(p: float, df: int) -> list[float]:
    pl = css_p_logical(p, df)
    return [(1.0 - pl) ** 2, pl * (1.0 - pl), pl * pl, (1.0 - pl) * pl]


# ---------------------------------------------------------------------------
# 2. [[5,1,3]] exact Pauli enumeration and full 64x64 DM cross-check
# ---------------------------------------------------------------------------
def symp_commute_bit(a: tuple[list[int], list[int]], b: tuple[list[int], list[int]]) -> int:
    ax, az = a
    bx, bz = b
    s = 0
    for x1, z1, x2, z2 in zip(ax, az, bx, bz):
        s ^= (x1 & z2) ^ (z1 & x2)
    return s


def str_to_symp(s: str) -> tuple[list[int], list[int]]:
    xs, zs = [], []
    for ch in s:
        if ch == "I":
            xs.append(0)
            zs.append(0)
        elif ch == "X":
            xs.append(1)
            zs.append(0)
        elif ch == "Z":
            xs.append(0)
            zs.append(1)
        elif ch == "Y":
            xs.append(1)
            zs.append(1)
        else:
            raise ValueError(f"Unknown Pauli {ch}")
    return xs, zs


def symp_to_mat(symp: tuple[list[int], list[int]]) -> np.ndarray:
    xs, zs = symp
    mats = [PAULI_LIST[SYMP_TO_IDX[(x, z)]] for x, z in zip(xs, zs)]
    return kron_all(mats)


def build_513_tables() -> dict:
    stab_strs = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    stabs = [str_to_symp(s) for s in stab_strs]
    xl = str_to_symp("XXXXX")
    zl = str_to_symp("ZZZZZ")

    # Verify stabilizer commutation and logical operator commutation
    for i in range(4):
        for j in range(4):
            assert symp_commute_bit(stabs[i], stabs[j]) == 0
        assert symp_commute_bit(stabs[i], xl) == 0
        assert symp_commute_bit(stabs[i], zl) == 0
    assert symp_commute_bit(xl, zl) == 1

    # Unique minimum-weight recovery table for all 16 syndromes
    recovery: dict[tuple[int, ...], tuple[list[int], list[int]]] = {}
    recovery[(0, 0, 0, 0)] = ([0] * 5, [0] * 5)
    for q in range(5):
        for idx in (1, 2, 3):
            sx, sz = IDX_TO_SYMP[idx]
            rx = [0] * 5
            rz = [0] * 5
            rx[q] = sx
            rz[q] = sz
            syn = tuple(symp_commute_bit((rx, rz), g) for g in stabs)
            assert syn not in recovery, f"Duplicate syndrome {syn} in [[5,1,3]]"
            recovery[syn] = (rx, rz)
    assert len(recovery) == 16

    # Precompute weight and logical outcome for all 4^5 = 1024 Pauli strings
    outcomes_by_weight = np.zeros((6, 4), dtype=np.int64)
    # Also verify exact stabilizer coset decomposition once (using 16 stabilizers)
    stab_mats = [symp_to_mat(g) for g in stabs]
    all_stab_symp: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for mask in range(16):
        cx = [0] * 5
        cz = [0] * 5
        for bit in range(4):
            if (mask >> bit) & 1:
                cx = [a ^ b for a, b in zip(cx, stabs[bit][0])]
                cz = [a ^ b for a, b in zip(cz, stabs[bit][1])]
        all_stab_symp.add((tuple(cx), tuple(cz)))
    assert len(all_stab_symp) == 16

    for code in range(1024):
        ex = [0] * 5
        ez = [0] * 5
        wt = 0
        tmp = code
        for q in range(5):
            idx = tmp & 3
            tmp >>= 2
            sx, sz = IDX_TO_SYMP[idx]
            ex[q] = sx
            ez[q] = sz
            if idx != 0:
                wt += 1
        syn = tuple(symp_commute_bit((ex, ez), g) for g in stabs)
        rx, rz = recovery[syn]
        fx = [a ^ b for a, b in zip(ex, rx)]
        fz = [a ^ b for a, b in zip(ez, rz)]
        # Verify residual commutes with all stabilizers
        for g in stabs:
            assert symp_commute_bit((fx, fz), g) == 0
        x_eff = symp_commute_bit((fx, fz), zl)
        z_eff = symp_commute_bit((fx, fz), xl)
        l_idx = SYMP_TO_IDX[(x_eff, z_eff)]
        # Cross-check coset membership: F * L must lie in S
        lx, lz = [x_eff] * 5, [z_eff] * 5
        coset_key = (
            tuple(a ^ b for a, b in zip(fx, lx)),
            tuple(a ^ b for a, b in zip(fz, lz)),
        )
        assert coset_key in all_stab_symp
        outcomes_by_weight[wt, l_idx] += 1

    assert int(outcomes_by_weight.sum()) == 1024
    # Build encoded logical isometry V (32 x 2)
    ket0_phys = np.zeros(32, dtype=np.complex128)
    ket0_phys[0] = 1.0
    ket0_l = np.zeros(32, dtype=np.complex128)
    for mask in range(16):
        vec = ket0_phys.copy()
        for bit in range(4):
            if (mask >> bit) & 1:
                vec = stab_mats[bit] @ vec
        ket0_l += vec
    ket0_l /= 4.0
    xl_mat = symp_to_mat(xl)
    zl_mat = symp_to_mat(zl)
    yl_mat = 1.0j * (xl_mat @ zl_mat)
    ket1_l = xl_mat @ ket0_l
    v_enc = np.column_stack([ket0_l, ket1_l])
    assert np.allclose(v_enc.conj().T @ v_enc, I2, atol=1e-13)
    for gm in stab_mats:
        assert np.allclose(gm @ v_enc, v_enc, atol=1e-13)
    assert np.allclose(v_enc.conj().T @ xl_mat @ v_enc, X2, atol=1e-13)
    assert np.allclose(v_enc.conj().T @ zl_mat @ v_enc, Z2, atol=1e-13)
    assert np.allclose(v_enc.conj().T @ yl_mat @ v_enc, Y2, atol=1e-13)

    return {
        "stabs": stabs,
        "stab_mats": stab_mats,
        "recovery": recovery,
        "outcomes_by_weight": outcomes_by_weight,
        "v_enc": v_enc,
    }


def probs_513(p: float, tables: dict) -> list[float]:
    obw = tables["outcomes_by_weight"]
    probs = np.zeros(4, dtype=np.float64)
    for wt in range(6):
        w_prob = ((1.0 - p) ** (5 - wt)) * ((p / 3.0) ** wt)
        probs += w_prob * obw[wt]
    assert abs(float(probs.sum()) - 1.0) <= 1e-13
    return [float(x) for x in probs]


def apply_single_qubit_depolarizing_dm(
    rho: np.ndarray, n_qubits: int, target: int, p: float
) -> np.ndarray:
    """Apply E_p on qubit `target` (0 = MSB) of an n-qubit density matrix."""
    dim = 1 << n_qubits
    left = 1 << target
    right = 1 << (n_qubits - 1 - target)
    r = rho.reshape(left, 2, right, left, 2, right)

    # X_t rho X_t
    rx = r[:, [1, 0], :, :, :, :][:, :, :, :, [1, 0], :]

    # Z_t rho Z_t: flip signs on off-diagonal ket/bra qubit indices
    rz = r.copy()
    rz[:, 1, :, :, 0, :] *= -1.0
    rz[:, 0, :, :, 1, :] *= -1.0

    # Y_t rho Y_t = (-i * [0,1]) ... wait: compute via explicit 2x2 action
    # Y |0> = i|1>, Y |1> = -i|0>, so Y = [[0, -i], [i, 0]]:
    # (Y rho Y)_{ab} = sum_{c,d} Y_{ac} rho_{cd} Y_{db}
    # a=0,b=0: (-i) rho_{11} (i) = rho_{11}
    # a=1,b=1: (i) rho_{00} (-i) = rho_{00}
    # a=0,b=1: (-i) rho_{10} (-i) = -rho_{10}
    # a=1,b=0: (i) rho_{01} (i) = -rho_{01}
    ry = np.empty_like(r)
    ry[:, 0, :, :, 0, :] = r[:, 1, :, :, 1, :]
    ry[:, 1, :, :, 1, :] = r[:, 0, :, :, 0, :]
    ry[:, 0, :, :, 1, :] = -r[:, 1, :, :, 0, :]
    ry[:, 1, :, :, 0, :] = -r[:, 0, :, :, 1, :]

    out = (1.0 - p) * r + (p / 3.0) * (rx + ry + rz)
    return out.reshape(dim, dim)


def full_dm_513_channel(rho_in: np.ndarray, p: float, tables: dict) -> dict:
    v_enc = tables["v_enc"]
    v_a = np.kron(v_enc, I2)  # (64, 4)
    rho = v_a @ rho_in @ v_a.conj().T
    for q in range(5):
        rho = apply_single_qubit_depolarizing_dm(rho, n_qubits=6, target=q, p=p)

    # Direct full 64x64 syndrome projection and recovery sum
    stab_mats = tables["stab_mats"]
    i32 = np.eye(32, dtype=np.complex128)
    recovery = tables["recovery"]
    rho_rec = np.zeros((64, 64), dtype=np.complex128)
    proj_sum = np.zeros((32, 32), dtype=np.complex128)
    for syn, r_symp in recovery.items():
        pi_s = i32.copy()
        for bit, gmat in zip(syn, stab_mats):
            sign = -1.0 if bit else 1.0
            pi_s = pi_s @ (0.5 * (i32 + sign * gmat))
        proj_sum += pi_s
        r_mat = symp_to_mat(r_symp)
        k_s = np.kron(r_mat @ pi_s, I2)
        rho_rec += k_s @ rho @ k_s.conj().T
    assert np.allclose(proj_sum, i32, atol=1e-13)
    rho_out = v_a.conj().T @ rho_rec @ v_a
    # Confirm recovered state lies completely inside the codespace
    codespace_leak = float(
        np.linalg.norm(rho_rec - v_a @ rho_out @ v_a.conj().T, ord="fro")
    )
    assert codespace_leak <= 1e-12
    return {"rho_out": rho_out, "codespace_leak_fro": codespace_leak}


# ---------------------------------------------------------------------------
# 3. [[9,1,3]] Shor exact factorized 3-block-of-3 and full 1024x1024 DM check
# ---------------------------------------------------------------------------
def build_913_block_counts() -> np.ndarray:
    """Exact counts over 4^3 = 64 Pauli strings on one 3-qubit block.

    Returns array shape (4, 2, 2): counts[wt, x_blk, z_blk] where:
    - x_blk = 1 iff >= 2 qubits have physical X/Y (triggers X majority vote ->
      residual X_0 X_1 X_2 = block phase flip Z_blk).
    - z_blk = 1 iff odd number of qubits have physical Z/Y (triggers block bit
      flip X_blk).
    """
    counts = np.zeros((4, 2, 2), dtype=np.int64)
    for code in range(64):
        tmp = code
        wt = 0
        x_sum = 0
        z_sum = 0
        for _ in range(3):
            idx = tmp & 3
            tmp >>= 2
            sx, sz = IDX_TO_SYMP[idx]
            x_sum += sx
            z_sum += sz
            if idx != 0:
                wt += 1
        x_blk = 1 if x_sum >= 2 else 0
        z_blk = z_sum & 1
        counts[wt, x_blk, z_blk] += 1
    assert int(counts.sum()) == 64
    return counts


def probs_913_factorized(p: float, block_counts: np.ndarray) -> list[float]:
    r"""Exact Pauli error distribution (I, X, Y, Z) for [[9,1,3]] Shor code.

    Convention (standard Shor 1995):
      |0_L> = ((|000> + |111>)/sqrt(2))^{\otimes 3}
      |1_L> = ((|000> - |111>)/sqrt(2))^{\otimes 3}
      X_L = Z^{\otimes 9}, Z_L = X^{\otimes 9}.
    - Block x_blk=1 yields X_0 X_1 X_2 (Z_L on that block); odd count across
      3 blocks yields logical Z_L error.
    - Block z_blk=1 yields Z_b (X_L on that block); >=2 blocks across 3 yields
      logical X_L error (after outer phase-flip majority vote).
    """
    blk_p = np.zeros((2, 2), dtype=np.float64)
    for wt in range(4):
        w_prob = ((1.0 - p) ** (3 - wt)) * ((p / 3.0) ** wt)
        blk_p += w_prob * block_counts[wt]
    assert abs(float(blk_p.sum()) - 1.0) <= 1e-13

    probs = np.zeros(4, dtype=np.float64)
    for xb0 in (0, 1):
        for zb0 in (0, 1):
            p0 = blk_p[xb0, zb0]
            for xb1 in (0, 1):
                for zb1 in (0, 1):
                    p1 = blk_p[xb1, zb1]
                    for xb2 in (0, 1):
                        for zb2 in (0, 1):
                            p2 = blk_p[xb2, zb2]
                            z_l = (xb0 + xb1 + xb2) & 1
                            x_l = 1 if (zb0 + zb1 + zb2) >= 2 else 0
                            l_idx = SYMP_TO_IDX[(x_l, z_l)]
                            probs[l_idx] += p0 * p1 * p2
    assert abs(float(probs.sum()) - 1.0) <= 1e-13
    return [float(x) for x in probs]


def apply_pauli_string_to_cols(
    cols: np.ndarray, n_qubits: int, ops: list[tuple[int, str]]
) -> np.ndarray:
    """Apply a Pauli string (list of (qubit_idx, P)) to basis columns (2^n, k)."""
    out = cols.copy()
    k = cols.shape[1]
    for q, p_char in ops:
        if p_char == "I":
            continue
        left = 1 << q
        right = 1 << (n_qubits - 1 - q)
        view = out.reshape(left, 2, right, k)
        if p_char == "X":
            view[:, :, :, :] = view[:, [1, 0], :, :]
        elif p_char == "Z":
            view[:, 1, :, :] *= -1.0
        elif p_char == "Y":
            v0 = view[:, 0, :, :].copy()
            v1 = view[:, 1, :, :].copy()
            view[:, 0, :, :] = -1.0j * v1
            view[:, 1, :, :] = 1.0j * v0
    return out


def build_913_isometry_and_stabilizers() -> dict:
    ghz_p = np.zeros(8, dtype=np.complex128)
    ghz_p[0] = 1.0 / math.sqrt(2.0)
    ghz_p[7] = 1.0 / math.sqrt(2.0)
    ghz_m = np.zeros(8, dtype=np.complex128)
    ghz_m[0] = 1.0 / math.sqrt(2.0)
    ghz_m[7] = -1.0 / math.sqrt(2.0)
    ket0_l = np.kron(np.kron(ghz_p, ghz_p), ghz_p)
    ket1_l = np.kron(np.kron(ghz_m, ghz_m), ghz_m)
    v_enc = np.column_stack([ket0_l, ket1_l])  # (512, 2)
    assert np.allclose(v_enc.conj().T @ v_enc, I2, atol=1e-13)

    # 8 stabilizer generators as lists of (qubit, P)
    stabs_ops: list[list[tuple[int, str]]] = []
    for b in range(3):
        stabs_ops.append([(3 * b + 0, "Z"), (3 * b + 1, "Z")])
        stabs_ops.append([(3 * b + 1, "Z"), (3 * b + 2, "Z")])
    stabs_ops.append([(q, "X") for q in range(6)])
    stabs_ops.append([(q, "X") for q in range(3, 9)])

    for g in stabs_ops:
        assert np.allclose(apply_pauli_string_to_cols(v_enc, 9, g), v_enc, atol=1e-13)

    xl_ops = [(q, "Z") for q in range(9)]
    zl_ops = [(q, "X") for q in range(9)]
    # Y_L = i X_L Z_L = -Y^{\otimes 9}
    assert np.allclose(
        v_enc.conj().T @ apply_pauli_string_to_cols(v_enc, 9, xl_ops), X2, atol=1e-13
    )
    assert np.allclose(
        v_enc.conj().T @ apply_pauli_string_to_cols(v_enc, 9, zl_ops), Z2, atol=1e-13
    )
    yl_v = 1.0j * apply_pauli_string_to_cols(
        apply_pauli_string_to_cols(v_enc, 9, zl_ops), 9, xl_ops
    )
    assert np.allclose(v_enc.conj().T @ yl_v, Y2, atol=1e-13)

    # Build all 256 syndrome recovery basis frames W_s = R_s^dag V_A (1024 x 4)
    # Note R_s is tensor product of X_j ( Hermitian ) and Z_b ( Hermitian )
    # on disjoint or identical qubits, so R_s^dag = Z_b X_j (exact reverse order).
    v_a = np.kron(v_enc, I2)  # (1024, 4)
    bit_rec = {
        (0, 0): [],
        (1, 0): [0],
        (1, 1): [1],
        (0, 1): [2],
    }
    phase_rec = {
        (0, 0): [],
        (1, 0): [0],
        (1, 1): [3],
        (0, 1): [6],
    }

    w_frames: list[np.ndarray] = []
    # Verify exact syndrome eigenvalues for every W_s
    for s0 in (0, 1):
        for s1 in (0, 1):
            for s2 in (0, 1):
                for s3 in (0, 1):
                    for s4 in (0, 1):
                        for s5 in (0, 1):
                            x_ops = []
                            for b, sb in enumerate([(s0, s1), (s2, s3), (s4, s5)]):
                                for j in bit_rec[sb]:
                                    x_ops.append((3 * b + j, "X"))
                            for s6 in (0, 1):
                                for s7 in (0, 1):
                                    z_ops = [(q, "Z") for q in phase_rec[(s6, s7)]]
                                    # R_s = R_z R_x -> R_s^dag = R_x R_z
                                    r_dag_ops = z_ops + x_ops
                                    w_s = apply_pauli_string_to_cols(v_a, 10, r_dag_ops)
                                    syn = (s0, s1, s2, s3, s4, s5, s6, s7)
                                    # Verify g_k W_s = (-1)^{syn_k} W_s
                                    for sk, g in zip(syn, stabs_ops):
                                        sign = -1.0 if sk else 1.0
                                        gw = apply_pauli_string_to_cols(w_s, 10, g)
                                        assert np.allclose(gw, sign * w_s, atol=1e-13)
                                    w_frames.append(w_s)
    assert len(w_frames) == 256
    # Verify completeness and mutual orthogonality: U^dag U = I_1024
    # Since U is 1024 x 1024 unitary, sum_s W_s W_s^dag = sum_s Pi_s = I_1024 exactly!
    u_all = np.hstack(w_frames)
    assert u_all.shape == (1024, 1024)
    unitarity_err = float(
        np.max(np.abs(u_all.conj().T @ u_all - np.eye(1024, dtype=np.complex128)))
    )
    assert unitarity_err <= 1e-12
    return {
        "v_a": v_a,
        "w_frames": w_frames,
        "unitarity_err": unitarity_err,
    }


def full_dm_913_channel(rho_in: np.ndarray, p: float, data9: dict) -> np.ndarray:
    """Exact full 1024x1024 density matrix syndrome projection for [[9,1,3]]."""
    v_a = data9["v_a"]
    rho = v_a @ rho_in @ v_a.conj().T  # (1024, 1024)
    for q in range(9):
        rho = apply_single_qubit_depolarizing_dm(rho, n_qubits=10, target=q, p=p)
    rho_out = np.zeros((4, 4), dtype=np.complex128)
    for w_s in data9["w_frames"]:
        # V_A^dag (R_s Pi_s rho Pi_s R_s^dag) V_A = W_s^dag rho W_s
        rho_out += w_s.conj().T @ rho @ w_s
    return rho_out


# ---------------------------------------------------------------------------
# 4. Self-test for fast depolarizing DM helper against explicit kron matrices
# ---------------------------------------------------------------------------
def selftest_depolarizing_helper() -> None:
    rng = np.random.default_rng(42)
    a = rng.normal(size=(8, 8)) + 1.0j * rng.normal(size=(8, 8))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    p = 0.13
    for q in range(3):
        fast = apply_single_qubit_depolarizing_dm(rho, n_qubits=3, target=q, p=p)
        explicit = (1.0 - p) * rho
        for pmat in PAULI_XYZ:
            mats = [I2, I2, I2]
            mats[q] = pmat
            op = kron_all(mats)
            explicit += (p / 3.0) * (op @ rho @ op.conj().T)
        assert np.allclose(fast, explicit, atol=1e-14)


# ---------------------------------------------------------------------------
# 5. OLS and bisection helpers
# ---------------------------------------------------------------------------
def ols_fit(x: np.ndarray, y: np.ndarray) -> dict:
    res = stats.linregress(x, y)
    r2 = float(res.rvalue ** 2)
    return {
        "slope": float(res.slope),
        "intercept": float(res.intercept),
        "r2": r2,
        "stderr": float(res.stderr),
        "n": int(len(x)),
    }


def bisect_pcrit(chsh_fn, hi: float = 0.75, xtol: float = 1e-9) -> dict:
    s0 = chsh_fn(0.0)
    shi = chsh_fn(hi)
    assert s0 > 2.0, f"CHSH(0) = {s0} <= 2.0"
    assert shi < 2.0, f"CHSH({hi}) = {shi} >= 2.0"
    # Check coarse grid monotonicity / single crossing on [0, hi]
    grid = np.linspace(0.0, hi, 151)
    vals = [chsh_fn(float(pg)) for pg in grid]
    crossings = 0
    for i in range(len(vals) - 1):
        if (vals[i] - 2.0) * (vals[i + 1] - 2.0) <= 0.0:
            crossings += 1
    p_crit = float(
        optimize.brentq(lambda p: chsh_fn(p) - 2.0, 0.0, hi, xtol=xtol, rtol=1e-12)
    )
    # Also run strict pure bisection as cross-check
    lo_b, hi_b = 0.0, hi
    while (hi_b - lo_b) > xtol:
        mid = 0.5 * (lo_b + hi_b)
        if chsh_fn(mid) > 2.0:
            lo_b = mid
        else:
            hi_b = mid
    p_bisect = 0.5 * (lo_b + hi_b)
    assert abs(p_crit - p_bisect) <= 2.0 * xtol
    return {
        "p_crit": p_bisect,
        "p_crit_brentq": p_crit,
        "diff_brentq_bisect": float(abs(p_crit - p_bisect)),
        "residual_at_pcrit": float(chsh_fn(p_bisect) - 2.0),
        "bracket_width_final": float(hi_b - lo_b),
        "coarse_grid_crossings_0_to_0p75": crossings,
        "s_at_0": float(s0),
        "s_at_hi": float(shi),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    selftest_depolarizing_helper()

    states = make_states()
    phi_state = states["phi_plus"]
    sep_state = states["sep"]
    prod_state = states["prod"]

    tables_513 = build_513_tables()
    blk_counts_913 = build_913_block_counts()
    data_913 = build_913_isometry_and_stabilizers()

    # Check exact Bell baseline
    base_metrics = {k: chsh_metrics(v, label=f"base_{k}") for k, v in states.items()}
    assert abs(base_metrics["phi_plus"]["S_max"] - 2.0 * math.sqrt(2.0)) <= 1e-12
    assert abs(base_metrics["sep"]["S_max"] - 2.0) <= 1e-12
    assert abs(base_metrics["prod"]["S_max"] - 2.0) <= 1e-12

    # Verify parametric closed-form T_xx, T_zz, T_yy matches Pauli channel
    for df in (0, 1, 2, 3):
        for p_chk in (0.0, 0.05, 0.2):
            pl = css_p_logical(p_chk, df)
            rho_css = apply_pauli_channel_one_sided(phi_state, css_pauli_probs(p_chk, df))
            m = chsh_metrics(rho_css, label=f"css_chk_df{df}_p{p_chk}")
            assert abs(m["T_diag"][0] - (1.0 - 2.0 * pl)) <= 1e-13
            assert abs(m["T_diag"][2] - (1.0 - 2.0 * pl)) <= 1e-13
            assert abs(m["T_diag"][1] - (-(1.0 - 2.0 * pl) ** 2)) <= 1e-13
            assert m["T_offdiag_max_abs"] <= 1e-13

    # Full DM cross-checks at p = 0.05
    p_xchk = 0.05
    dm_xchk_513 = {}
    p_vec_513 = probs_513(p_xchk, tables_513)
    for st_name, st_rho in states.items():
        enum_rho = apply_pauli_channel_one_sided(st_rho, p_vec_513)
        dm_res = full_dm_513_channel(st_rho, p_xchk, tables_513)
        diff = float(np.max(np.abs(enum_rho - dm_res["rho_out"])))
        assert diff <= 1e-12, f"[[5,1,3]] DM mismatch on {st_name}: {diff}"
        dm_xchk_513[st_name] = {
            "max_abs_rho_diff": diff,
            "codespace_leak_fro": dm_res["codespace_leak_fro"],
            "S_max_enum": chsh_metrics(enum_rho)["S_max"],
            "S_max_dm": chsh_metrics(dm_res["rho_out"])["S_max"],
        }

    dm_xchk_913 = {}
    p_vec_913 = probs_913_factorized(p_xchk, blk_counts_913)
    for st_name, st_rho in states.items():
        enum_rho = apply_pauli_channel_one_sided(st_rho, p_vec_913)
        dm_rho = full_dm_913_channel(st_rho, p_xchk, data_913)
        diff = float(np.max(np.abs(enum_rho - dm_rho)))
        assert diff <= 1e-12, f"[[9,1,3]] DM mismatch on {st_name}: {diff}"
        dm_xchk_913[st_name] = {
            "max_abs_rho_diff": diff,
            "unitarity_err": data_913["unitarity_err"],
            "S_max_enum": chsh_metrics(enum_rho)["S_max"],
            "S_max_dm": chsh_metrics(dm_rho)["S_max"],
        }

    # -----------------------------------------------------------------------
    # C1(a): Low-noise scaling on 10 log-spaced p in [0.005, 0.05]
    # -----------------------------------------------------------------------
    p_grid = np.geomspace(0.005, 0.05, 10)
    log_p = np.log(p_grid)

    per_df_ols = {}
    pooled_x = []
    pooled_y_adj = []
    pooled_y_raw = []
    scaling_rows = []
    c1a_per_df_pass = True
    for df in (0, 1, 2, 3):
        pl_vals = np.array([css_p_logical(float(p), df) for p in p_grid], dtype=np.float64)
        log_pl = np.log(pl_vals)
        fit = ols_fit(log_p, log_pl)
        target_slope = float(df + 1)
        rel_err = abs(fit["slope"] - target_slope) / target_slope
        df_pass = (fit["r2"] >= 0.999) and (rel_err <= 0.05)
        if not df_pass:
            c1a_per_df_pass = False
        per_df_ols[str(df)] = {
            **fit,
            "target_slope": target_slope,
            "rel_slope_err": float(rel_err),
            "pass": bool(df_pass),
        }
        comb_offset = math.log(
            math.comb(2 * df + 1, df + 1) * ((2.0 / 3.0) ** (df + 1))
        )
        for p, pl, lp, lpl in zip(p_grid, pl_vals, log_p, log_pl):
            pooled_x.append(float((df + 1) * lp))
            pooled_y_raw.append(float(lpl))
            pooled_y_adj.append(float(lpl - comb_offset))
            scaling_rows.append(
                {
                    "Df": df,
                    "d": 2 * df + 1,
                    "p": float(p),
                    "p_L": float(pl),
                    "log_p": float(lp),
                    "log_p_L": float(lpl),
                    "comb_offset": float(comb_offset),
                    "log_p_L_adj": float(lpl - comb_offset),
                    "x_scaled": float((df + 1) * lp),
                }
            )

    pooled_adj_ols = ols_fit(np.array(pooled_x), np.array(pooled_y_adj))
    pooled_adj_pass = (
        pooled_adj_ols["r2"] >= 0.999
        and 0.98 <= pooled_adj_ols["slope"] <= 1.02
    )
    pooled_adj_ols["pass"] = bool(pooled_adj_pass)

    pooled_raw_ols = ols_fit(np.array(pooled_x), np.array(pooled_y_raw))

    # Diagnostic: low-noise scaling for real codes [[5,1,3]] and [[9,1,3]]
    real_code_scaling = {}
    for cname, pfn in [
        ("5_1_3", lambda pv: probs_513(pv, tables_513)),
        ("9_1_3", lambda pv: probs_913_factorized(pv, blk_counts_913)),
    ]:
        ptot = np.array([1.0 - pfn(float(p))[0] for p in p_grid])
        px_m = np.array([pfn(float(p))[1] + pfn(float(p))[2] for p in p_grid])
        pz_m = np.array([pfn(float(p))[3] + pfn(float(p))[2] for p in p_grid])
        real_code_scaling[cname] = {
            "total_error_ols": ols_fit(log_p, np.log(ptot)),
            "marginal_X_ols": ols_fit(log_p, np.log(px_m)),
            "marginal_Z_ols": ols_fit(log_p, np.log(pz_m)),
            "p_L_total_at_0p005": float(ptot[0]),
            "p_L_total_at_0p05": float(ptot[-1]),
            "coeff_total_over_p2_at_0p005": float(ptot[0] / (p_grid[0] ** 2)),
            "coeff_X_over_p2_at_0p005": float(px_m[0] / (p_grid[0] ** 2)),
            "coeff_Z_over_p2_at_0p005": float(pz_m[0] / (p_grid[0] ** 2)),
        }

    # -----------------------------------------------------------------------
    # C1(b): Bisect p_crit(Df) to 1e-9 (both S_max and S_canon, plus 2-sided diag)
    # -----------------------------------------------------------------------
    pcrit_one_sided_smax = {}
    pcrit_one_sided_scanon = {}
    pcrit_two_sided_smax = {}
    for df in (0, 1, 2, 3):
        key = f"CSS_Df{df}"
        pcrit_one_sided_smax[key] = bisect_pcrit(
            lambda p, d=df: chsh_metrics(
                apply_pauli_channel_one_sided(phi_state, css_pauli_probs(p, d))
            )["S_max"]
        )
        pcrit_one_sided_scanon[key] = bisect_pcrit(
            lambda p, d=df: chsh_metrics(
                apply_pauli_channel_one_sided(phi_state, css_pauli_probs(p, d))
            )["S_canon"]
        )
        pcrit_two_sided_smax[key] = bisect_pcrit(
            lambda p, d=df: chsh_metrics(
                apply_pauli_channel_two_sided(phi_state, css_pauli_probs(p, d))
            )["S_max"]
        )

    for cname, pfn in [
        ("5_1_3", lambda pv: probs_513(pv, tables_513)),
        ("9_1_3", lambda pv: probs_913_factorized(pv, blk_counts_913)),
    ]:
        pcrit_one_sided_smax[cname] = bisect_pcrit(
            lambda p, f=pfn: chsh_metrics(
                apply_pauli_channel_one_sided(phi_state, f(p))
            )["S_max"]
        )
        pcrit_one_sided_scanon[cname] = bisect_pcrit(
            lambda p, f=pfn: chsh_metrics(
                apply_pauli_channel_one_sided(phi_state, f(p))
            )["S_canon"]
        )
        pcrit_two_sided_smax[cname] = bisect_pcrit(
            lambda p, f=pfn: chsh_metrics(
                apply_pauli_channel_two_sided(phi_state, f(p))
            )["S_max"]
        )

    pc_vals = [pcrit_one_sided_smax[f"CSS_Df{df}"]["p_crit"] for df in (0, 1, 2, 3)]
    c1b_mono = all(pc_vals[i] < pc_vals[i + 1] for i in range(3))
    c1b_ratio = pc_vals[3] / pc_vals[0]
    c1b_pass = c1b_mono and (c1b_ratio >= 1.5)

    # Also check real codes against unprotected p_crit(0) (diagnostic)
    # and compute exact break-even p where S_max(code, p) == S_max(Df=0, p)
    def breakeven_p(fn_code, fn_ref, lo: float = 1e-4, hi: float = 0.5) -> float:
        return float(
            optimize.brentq(lambda p: fn_code(p) - fn_ref(p), lo, hi, xtol=1e-9, rtol=1e-12)
        )

    smax_css0_1s = lambda p: chsh_metrics(
        apply_pauli_channel_one_sided(phi_state, css_pauli_probs(p, 0))
    )["S_max"]
    smax_css0_2s = lambda p: chsh_metrics(
        apply_pauli_channel_two_sided(phi_state, css_pauli_probs(p, 0))
    )["S_max"]
    smax_513_1s = lambda p: chsh_metrics(
        apply_pauli_channel_one_sided(phi_state, probs_513(p, tables_513))
    )["S_max"]
    smax_913_1s = lambda p: chsh_metrics(
        apply_pauli_channel_one_sided(phi_state, probs_913_factorized(p, blk_counts_913))
    )["S_max"]
    smax_513_2s = lambda p: chsh_metrics(
        apply_pauli_channel_two_sided(phi_state, probs_513(p, tables_513))
    )["S_max"]
    smax_913_2s = lambda p: chsh_metrics(
        apply_pauli_channel_two_sided(phi_state, probs_913_factorized(p, blk_counts_913))
    )["S_max"]

    t_diag_at_pcrit_913 = chsh_metrics(
        apply_pauli_channel_one_sided(
            phi_state,
            probs_913_factorized(pcrit_one_sided_smax["9_1_3"]["p_crit"], blk_counts_913),
        )
    )["T_diag"]

    real_vs_df0_pcrit = {
        "5_1_3_over_CSS_Df0_one_sided": pcrit_one_sided_smax["5_1_3"]["p_crit"] / pc_vals[0],
        "9_1_3_over_CSS_Df0_one_sided": pcrit_one_sided_smax["9_1_3"]["p_crit"] / pc_vals[0],
        "5_1_3_over_CSS_Df0_two_sided": (
            pcrit_two_sided_smax["5_1_3"]["p_crit"]
            / pcrit_two_sided_smax["CSS_Df0"]["p_crit"]
        ),
        "9_1_3_over_CSS_Df0_two_sided": (
            pcrit_two_sided_smax["9_1_3"]["p_crit"]
            / pcrit_two_sided_smax["CSS_Df0"]["p_crit"]
        ),
        "5_1_3_breakeven_vs_Df0_1s": breakeven_p(smax_513_1s, smax_css0_1s),
        "9_1_3_breakeven_vs_Df0_1s": breakeven_p(smax_913_1s, smax_css0_1s),
        "5_1_3_breakeven_vs_Df0_2s": breakeven_p(smax_513_2s, smax_css0_2s),
        "9_1_3_breakeven_vs_Df0_2s": breakeven_p(smax_913_2s, smax_css0_2s),
        "9_1_3_T_diag_at_pcrit_1s": t_diag_at_pcrit_913,
    }

    # Exact CSS closed-form analytical p_crit check
    target_pl = 0.5 * (1.0 - 1.0 / math.sqrt(2.0))
    for df in (0, 1, 2, 3):
        pc_num = pcrit_one_sided_smax[f"CSS_Df{df}"]["p_crit"]
        pl_at_pc = css_p_logical(pc_num, df)
        assert abs(pl_at_pc - target_pl) <= 1e-8

    # -----------------------------------------------------------------------
    # C1(c): Sub-threshold check at p = 0.05
    # -----------------------------------------------------------------------
    p_sub = 0.05
    pl0_css = css_p_logical(p_sub, 0)
    sub_one_sided = {}
    sub_two_sided = {}

    for df in (0, 1, 2, 3):
        key = f"CSS_Df{df}"
        pl = css_p_logical(p_sub, df)
        pv = css_pauli_probs(p_sub, df)
        m1 = chsh_metrics(apply_pauli_channel_one_sided(phi_state, pv), label=key)
        m2 = chsh_metrics(apply_pauli_channel_two_sided(phi_state, pv), label=f"{key}_2s")
        sub_one_sided[key] = {
            "Df": df,
            "d": 2 * df + 1,
            "p_L": pl,
            "pauli_probs_IXYZ": pv,
            "R_QEC_02_nines": float(-math.log10(max(pl, 1e-16))),
            "SIGMA_QEC_01": None if df == 0 else float((pl / pl0_css) ** (1.0 / df)),
            "S_canon": m1["S_canon"],
            "S_max": m1["S_max"],
            "T_diag": m1["T_diag"],
            "T_offdiag_max_abs": m1["T_offdiag_max_abs"],
        }
        sub_two_sided[key] = {
            "Df": df,
            "S_canon": m2["S_canon"],
            "S_max": m2["S_max"],
            "T_diag": m2["T_diag"],
        }

    # Unprotected physical depolarizing Bell pair (note identical to CSS_Df0
    # Wait: check! CSS_Df0 has independent X/Z flips at q=2p/3, NOT isotropic
    # depolarizing (1-p, p/3, p/3, p/3)! Compute isotropic depolarizing too!)
    iso_df0_probs = [1.0 - p_sub, p_sub / 3.0, p_sub / 3.0, p_sub / 3.0]
    m1_iso = chsh_metrics(
        apply_pauli_channel_one_sided(phi_state, iso_df0_probs), label="iso_Df0_1s"
    )
    m2_iso = chsh_metrics(
        apply_pauli_channel_two_sided(phi_state, iso_df0_probs), label="iso_Df0_2s"
    )
    pcrit_iso_1s = bisect_pcrit(
        lambda p: chsh_metrics(
            apply_pauli_channel_one_sided(phi_state, [1.0 - p, p / 3.0, p / 3.0, p / 3.0])
        )["S_max"]
    )
    pcrit_iso_2s = bisect_pcrit(
        lambda p: chsh_metrics(
            apply_pauli_channel_two_sided(phi_state, [1.0 - p, p / 3.0, p / 3.0, p / 3.0])
        )["S_max"]
    )
    sub_one_sided["ISO_Df0"] = {
        "Df": 0,
        "d": 1,
        "p_L_total": p_sub,
        "p_L_marginal": 2.0 * p_sub / 3.0,
        "pauli_probs_IXYZ": iso_df0_probs,
        "R_QEC_02_nines_total": float(-math.log10(p_sub)),
        "R_QEC_02_nines_marginal": float(-math.log10(2.0 * p_sub / 3.0)),
        "S_canon": m1_iso["S_canon"],
        "S_max": m1_iso["S_max"],
        "T_diag": m1_iso["T_diag"],
    }
    sub_two_sided["ISO_Df0"] = {
        "Df": 0,
        "S_canon": m2_iso["S_canon"],
        "S_max": m2_iso["S_max"],
        "T_diag": m2_iso["T_diag"],
    }

    for cname, pfn in [
        ("5_1_3", lambda pv: probs_513(pv, tables_513)),
        ("9_1_3", lambda pv: probs_913_factorized(pv, blk_counts_913)),
    ]:
        pv = pfn(p_sub)
        pl_tot = 1.0 - pv[0]
        pl_x = pv[1] + pv[2]
        pl_z = pv[3] + pv[2]
        m1 = chsh_metrics(apply_pauli_channel_one_sided(phi_state, pv), label=f"{cname}_1s")
        m2 = chsh_metrics(apply_pauli_channel_two_sided(phi_state, pv), label=f"{cname}_2s")
        sub_one_sided[cname] = {
            "Df": 1,
            "d": 3,
            "pauli_probs_IXYZ": pv,
            "p_L_total": pl_tot,
            "p_L_X_marg": pl_x,
            "p_L_Z_marg": pl_z,
            "R_QEC_02_nines_total": float(-math.log10(max(pl_tot, 1e-16))),
            "R_QEC_02_nines_X_marg": float(-math.log10(max(pl_x, 1e-16))),
            "R_QEC_02_nines_Z_marg": float(-math.log10(max(pl_z, 1e-16))),
            "SIGMA_QEC_01_vs_p_sub": float(pl_tot / p_sub),
            "SIGMA_QEC_01_X_vs_css_pl0": float(pl_x / pl0_css),
            "SIGMA_QEC_01_Z_vs_css_pl0": float(pl_z / pl0_css),
            "S_canon": m1["S_canon"],
            "S_max": m1["S_max"],
            "T_diag": m1["T_diag"],
            "T_offdiag_max_abs": m1["T_offdiag_max_abs"],
        }
        sub_two_sided[cname] = {
            "Df": 1,
            "S_canon": m2["S_canon"],
            "S_max": m2["S_max"],
            "T_diag": m2["T_diag"],
        }

    s0_css = sub_one_sided["CSS_Df0"]["S_max"]
    s0_iso = sub_one_sided["ISO_Df0"]["S_max"]
    c1c_css_pass = all(
        sub_one_sided[f"CSS_Df{df}"]["S_max"] > s0_css
        and sub_one_sided[f"CSS_Df{df}"]["S_max"] > 2.65
        for df in (1, 2, 3)
    )
    c1c_513_pass = (
        sub_one_sided["5_1_3"]["S_max"] > s0_css
        and sub_one_sided["5_1_3"]["S_max"] > s0_iso
        and sub_one_sided["5_1_3"]["S_max"] > 2.65
    )
    c1c_913_pass = (
        sub_one_sided["9_1_3"]["S_max"] > s0_css
        and sub_one_sided["9_1_3"]["S_max"] > s0_iso
        and sub_one_sided["9_1_3"]["S_max"] > 2.65
    )
    c1c_pass = c1c_css_pass and c1c_513_pass and c1c_913_pass
    c1_pass = c1a_per_df_pass and pooled_adj_pass and c1b_pass and c1c_pass

    # Check two-sided diagnostic at p=0.05
    s0_2s_css = sub_two_sided["CSS_Df0"]["S_max"]
    s0_2s_iso = sub_two_sided["ISO_Df0"]["S_max"]
    two_sided_diag_pass = {
        "CSS_Df1_to_3_gt_2p65": all(
            sub_two_sided[f"CSS_Df{df}"]["S_max"] > 2.65 for df in (1, 2, 3)
        ),
        "5_1_3_gt_2p65": sub_two_sided["5_1_3"]["S_max"] > 2.65,
        "9_1_3_gt_2p65": sub_two_sided["9_1_3"]["S_max"] > 2.65,
        "5_1_3_gt_unprot_css": sub_two_sided["5_1_3"]["S_max"] > s0_2s_css,
        "5_1_3_gt_unprot_iso": sub_two_sided["5_1_3"]["S_max"] > s0_2s_iso,
        "9_1_3_gt_unprot_css": sub_two_sided["9_1_3"]["S_max"] > s0_2s_css,
        "9_1_3_gt_unprot_iso": sub_two_sided["9_1_3"]["S_max"] > s0_2s_iso,
    }

    # -----------------------------------------------------------------------
    # C2: Classical separable & decohered product controls
    # -----------------------------------------------------------------------
    c2_p_list = [0.0, 0.005, 0.01, 0.05, 0.10, 0.20]
    c2_extra_p = [0.50, 0.75, 1.00]
    c2_rows = []
    c2_max_smax = 0.0
    c2_max_scanon = 0.0
    c2_max_smax_two_sided = 0.0
    c2_channels = [
        ("CSS_Df0", lambda p: css_pauli_probs(p, 0)),
        ("CSS_Df1", lambda p: css_pauli_probs(p, 1)),
        ("CSS_Df2", lambda p: css_pauli_probs(p, 2)),
        ("CSS_Df3", lambda p: css_pauli_probs(p, 3)),
        ("5_1_3", lambda p: probs_513(p, tables_513)),
        ("9_1_3", lambda p: probs_913_factorized(p, blk_counts_913)),
    ]
    for cname, pfn in c2_channels:
        for p in c2_p_list + c2_extra_p:
            pv = pfn(p)
            in_spec = p in c2_p_list
            for st_name, st_rho in [("sep", sep_state), ("prod", prod_state)]:
                m1 = chsh_metrics(
                    apply_pauli_channel_one_sided(st_rho, pv),
                    label=f"c2_1s_{cname}_{st_name}_p{p}",
                )
                m2 = chsh_metrics(
                    apply_pauli_channel_two_sided(st_rho, pv),
                    label=f"c2_2s_{cname}_{st_name}_p{p}",
                )
                if in_spec:
                    c2_max_smax = max(c2_max_smax, m1["S_max"])
                    c2_max_scanon = max(c2_max_scanon, m1["S_canon"])
                    c2_max_smax_two_sided = max(c2_max_smax_two_sided, m2["S_max"])
                c2_rows.append(
                    {
                        "channel": cname,
                        "p": p,
                        "in_pinned_grid": in_spec,
                        "state": st_name,
                        "S_max_1s": m1["S_max"],
                        "S_canon_1s": m1["S_canon"],
                        "T_diag_1s": m1["T_diag"],
                        "S_max_2s": m2["S_max"],
                        "S_canon_2s": m2["S_canon"],
                    }
                )
    c2_pass = (c2_max_smax <= 2.0 + 1e-9) and (c2_max_smax_two_sided <= 2.0 + 1e-9)
    # Also verify extra boundary points
    c2_extra_max_smax = max(
        max(r["S_max_1s"], r["S_max_2s"]) for r in c2_rows if not r["in_pinned_grid"]
    )
    assert c2_extra_max_smax <= 2.0 + 1e-9

    # Check [[5,1,3]] and [[9,1,3]] weight-2 counts diagnostic
    obw_513 = tables_513["outcomes_by_weight"].tolist()

    # Record independent conclusion strictly against packet criteria
    if c1_pass and c2_pass:
        verdict = "VERIFIED"
    elif c1_pass or c2_pass:
        verdict = "PARTIALLY_VERIFIED"
    else:
        verdict = "FALSIFIED"

    summary = {
        "question": "Q42",
        "date": "2026-12-26",
        "status_conclusion": verdict,
        "criteria_pass": {
            "C1a_per_df_ols": c1a_per_df_pass,
            "C1a_pooled_adj_ols": pooled_adj_pass,
            "C1b_pcrit_monotonic_and_ratio": c1b_pass,
            "C1c_subthreshold_p0p05_css": c1c_css_pass,
            "C1c_subthreshold_p0p05_513": c1c_513_pass,
            "C1c_subthreshold_p0p05_913": c1c_913_pass,
            "C1_overall": c1_pass,
            "C2_overall": c2_pass,
        },
        "baseline_states": base_metrics,
        "dm_crosscheck_p0p05": {
            "5_1_3": dm_xchk_513,
            "9_1_3": dm_xchk_913,
        },
        "C1a_scaling": {
            "p_grid": [float(x) for x in p_grid],
            "per_df_ols": per_df_ols,
            "pooled_adjusted_ols": pooled_adj_ols,
            "pooled_raw_ols_diagnostic": pooled_raw_ols,
            "real_codes_diagnostic": real_code_scaling,
        },
        "C1b_pcrit": {
            "one_sided_S_max": pcrit_one_sided_smax,
            "one_sided_S_canon": pcrit_one_sided_scanon,
            "two_sided_S_max_diagnostic": pcrit_two_sided_smax,
            "iso_df0_one_sided_diagnostic": pcrit_iso_1s,
            "iso_df0_two_sided_diagnostic": pcrit_iso_2s,
            "CSS_Df3_over_Df0_ratio": float(c1b_ratio),
            "CSS_strictly_monotonic": bool(c1b_mono),
            "real_codes_over_CSS_Df0_diagnostic": real_vs_df0_pcrit,
        },
        "C1c_p0p05": {
            "one_sided": sub_one_sided,
            "two_sided_diagnostic": sub_two_sided,
            "two_sided_diag_checks": two_sided_diag_pass,
        },
        "C2_controls": {
            "max_S_max_1s_pinned_grid": float(c2_max_smax),
            "max_S_canon_1s_pinned_grid": float(c2_max_scanon),
            "max_S_max_2s_pinned_grid": float(c2_max_smax_two_sided),
            "max_S_max_extra_p_0p5_0p75_1p0": float(c2_extra_max_smax),
            "bound": 2.0 + 1e-9,
            "pass": bool(c2_pass),
        },
        "code_structure_diagnostics": {
            "5_1_3_outcomes_by_weight_IXYZ": obw_513,
            "9_1_3_block_counts_wt_xblk_zblk": blk_counts_913.tolist(),
            "9_1_3_isometry_unitarity_err": data_913["unitarity_err"],
        },
    }

    (OUT_DIR / "q42_blind_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="ascii"
    )
    (OUT_DIR / "q42_blind_scaling_rows.json").write_text(
        json.dumps(scaling_rows, indent=2) + "\n", encoding="ascii"
    )
    (OUT_DIR / "q42_blind_c2_rows.json").write_text(
        json.dumps(c2_rows, indent=2) + "\n", encoding="ascii"
    )

    # Concise deterministic stdout summary
    print(f"STATUS: {verdict}")
    print(
        f"C1={c1_pass} (C1a_per_df={c1a_per_df_pass}, "
        f"C1a_pooled_adj={pooled_adj_pass}, C1b={c1b_pass}, C1c={c1c_pass})"
    )
    print(
        f"C2={c2_pass} (max_Smax_1s={c2_max_smax:.12f}, "
        f"max_Scanon_1s={c2_max_scanon:.12f}, "
        f"max_Smax_2s={c2_max_smax_two_sided:.12f})"
    )
    print("PER_DF_OLS:")
    for df in ("0", "1", "2", "3"):
        d = per_df_ols[df]
        print(
            f"  Df={df}: slope={d['slope']:.6f} target={d['target_slope']:.1f} "
            f"rel_err={d['rel_slope_err']*100:.3f}% R2={d['r2']:.8f} pass={d['pass']}"
        )
    print(
        f"POOLED_ADJ_OLS: slope={pooled_adj_ols['slope']:.6f} "
        f"intercept={pooled_adj_ols['intercept']:.6f} "
        f"R2={pooled_adj_ols['r2']:.8f} pass={pooled_adj_pass}"
    )
    print(
        f"POOLED_RAW_OLS_DIAG: slope={pooled_raw_ols['slope']:.6f} "
        f"intercept={pooled_raw_ols['intercept']:.6f} "
        f"R2={pooled_raw_ols['r2']:.8f}"
    )
    print("REAL_CODE_SCALING_DIAG:")
    for cname in ("5_1_3", "9_1_3"):
        rc = real_code_scaling[cname]
        print(
            f"  {cname}: tot_slope={rc['total_error_ols']['slope']:.6f} "
            f"R2={rc['total_error_ols']['r2']:.6f} "
            f"c_tot={rc['coeff_total_over_p2_at_0p005']:.4f} "
            f"c_X={rc['coeff_X_over_p2_at_0p005']:.4f} "
            f"c_Z={rc['coeff_Z_over_p2_at_0p005']:.4f}"
        )
    print("PCRIT_ONE_SIDED_SMAX:")
    for key in ("CSS_Df0", "CSS_Df1", "CSS_Df2", "CSS_Df3", "5_1_3", "9_1_3"):
        pc = pcrit_one_sided_smax[key]
        pcc = pcrit_one_sided_scanon[key]
        print(
            f"  {key}: Smax_pcrit={pc['p_crit']:.9f} "
            f"Scanon_pcrit={pcc['p_crit']:.9f} "
            f"crossings={pc['coarse_grid_crossings_0_to_0p75']}"
        )
    print(f"  ISO_Df0_diag: Smax_pcrit={pcrit_iso_1s['p_crit']:.9f}")
    print(f"  CSS_Df3/Df0 ratio = {c1b_ratio:.6f}")
    print("PCRIT_TWO_SIDED_SMAX_DIAG:")
    for key in ("CSS_Df0", "CSS_Df1", "CSS_Df2", "CSS_Df3", "5_1_3", "9_1_3"):
        pc = pcrit_two_sided_smax[key]
        print(f"  {key}: Smax_pcrit_2s={pc['p_crit']:.9f}")
    print(f"  ISO_Df0_2s_diag: Smax_pcrit_2s={pcrit_iso_2s['p_crit']:.9f}")
    print("SUBTHRESHOLD_P_0P05_ONE_SIDED:")
    for key in ("CSS_Df0", "CSS_Df1", "CSS_Df2", "CSS_Df3", "ISO_Df0", "5_1_3", "9_1_3"):
        s = sub_one_sided[key]
        print(
            f"  {key}: S_max={s['S_max']:.9f} S_canon={s['S_canon']:.9f} "
            f"T_diag={[round(x, 6) for x in s['T_diag']]}"
        )
    print("SUBTHRESHOLD_P_0P05_TWO_SIDED_DIAG:")
    for key in ("CSS_Df0", "CSS_Df1", "CSS_Df2", "CSS_Df3", "ISO_Df0", "5_1_3", "9_1_3"):
        s = sub_two_sided[key]
        print(f"  {key}: S_max_2s={s['S_max']:.9f} S_canon_2s={s['S_canon']:.9f}")
    print("DM_CROSSCHECK_P_0P05:")
    for cname, d in [("5_1_3", dm_xchk_513), ("9_1_3", dm_xchk_913)]:
        for st_name, vals in d.items():
            print(
                f"  {cname}/{st_name}: max_abs_rho_diff={vals['max_abs_rho_diff']:.3e} "
                f"S_max_enum={vals['S_max_enum']:.9f} S_max_dm={vals['S_max_dm']:.9f}"
            )


if __name__ == "__main__":
    main()
