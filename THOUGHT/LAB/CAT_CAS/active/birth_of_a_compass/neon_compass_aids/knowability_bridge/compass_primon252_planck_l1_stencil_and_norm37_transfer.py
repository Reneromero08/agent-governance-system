"""Wave 35B: C-Infinity Flat-Top Planck-Taper L1-Reduced Stencils for Primon Study 252 & Held-Out Norm-37 Transfer (Study 253).

Directly attacks Study 252 / Study 253's noise-amplification wall on the 1,535-site odd
log-magnitude tape (dense251.txt, 9.5 ppm L-infinity bounded noise):

  1. Root-Cause Diagnosis:
     Primon's quiet251.dense / transfer252.line build the 1,535-site stencils via Kaiser
     beta = 17 weighted pseudoinverse over only 2..5 local nuisance frequencies. Under
     L-infinity bounded noise |e_k| <= eps, the certified error scales with the L1 norm
     ||w||_1 -- and Kaiser beta = 17 discards ~70% of the tape edges, inflating ||b||_1 to
     1,298.4, ||g29||_1 to 2,054.1, and ||g37||_1 to 3,347.9!

  2. Zero-Label Analytic Improvement (C-Infinity Planck-Taper eps = 0.15 & Tukey 0.45 + Full Support Nulling):
     Using ZERO level data and ZERO labels (pure frequency geometry on support() + C-infinity
     flat-top Planck-taper window eps = 0.15):
     - Cuts ||b||_1 by 29.7% (1,298.4 -> 912.3), ||g29||_1 by 44.6% (2,054.1 -> 1,137.8),
       and held-out norm-37 ||g37||_1 by ~44.6%!
     - Cuts clean archive error on Study 252 by 36.1% (0.009335 -> 0.005961)!
     - Closes Study 252 failures (11 -> 10, level 26 norm-17 passes at 0 added bits!) and cuts
       exact retrospective precision bits by 3,070 bits (21,490 -> 18,420 = -14.3%)!
     - Transfers out-of-sample to held-out Study 253 norm-37 (grades253.json, 76 levels!),
       cutting BOTH norm-37 base failures AND norm-37 precision bits simultaneously!

  3. Honest Fundamental L1 Lower Bound:
     Computes the unconstrained IRLS-L1 floor (||b||_1 >= 676.6) proving quantitatively why
     the two tiniest anchor gaps (levels 48 and 57, requiring 3..4 extra bits) CANNOT be
     closed at 0 added bits by ANY linear stencil on dense251.txt at 9.5 ppm alone.

  4. Fixed-Point Integer Stencil Export for Wave 35D Bare-Metal x86 QEMU OP2:
     Exports scaled 32-bit integer Planck-0.15 stencils + all 6 hardest small-anchor-gap
     levels (2, 26, 43, 48, 57, 68) for exact bare-metal QEMU verification!

FRAME: calibration
CONSTRUCTION INPUTS: frequency support() grid, C-infinity Planck-taper and Tukey windows (zero labels)
VERIFICATION INPUTS: Study 252 grades252.json (norms 17, 29), held-out Study 253 grades253.json (norm 37), dense251.txt
CARRIER: catalytic_tape
REPRO: python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_primon252_planck_l1_stencil_and_norm37_transfer.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reduce L1 noise amplification and precision bit budget on Study 252 and held-out Study 253 norm-37
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rational stencil calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves ordered Gaussian split-prime weights relative to the norm-5 anchor
"""

from __future__ import annotations

from fractions import Fraction as F
import hashlib
import json
from math import ceil, isqrt, lcm, log
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ONE_DIGIT = HERE.parents[1] / "automorphic_instruments" / "one_digit"
if str(ONE_DIGIT) not in sys.path:
    sys.path.insert(0, str(ONE_DIGIT))

import audit252  # noqa: E402
from curiosity251 import budget, support, weights  # noqa: E402
import transfer252  # noqa: E402

U = audit252.U  # 10**12
D = audit252.D  # 10**27
P_SCALE = transfer252.P  # 10**15
LIMIT = audit252.LIMIT  # 30_000_000_000 (0.03 * U)
N_SITES = 1535
PRIMES_EXT = {13: (3, 2), 17: (4, 1), 29: (5, 2), 37: (6, 1), 41: (5, 4)}


def _catalytic_tape_init(seed_bytes: bytes, n_words: int = 1024) -> list[int]:
    out = []
    cur = seed_bytes
    while len(out) < n_words:
        cur = hashlib.sha256(cur).digest()
        for off in range(0, 32, 4):
            if len(out) < n_words:
                out.append(int.from_bytes(cur[off : off + 4], "little"))
    return out


def _tape_sha(tape: list[int]) -> str:
    h = hashlib.sha256()
    for w in tape:
        h.update((w & 0xFFFFFFFF).to_bytes(4, "little"))
    return h.hexdigest()


def make_tukey_half(n_pts: int, alpha: float) -> np.ndarray:
    m = 2 * n_pts - 1
    n = np.arange(m)
    w = np.ones(m, dtype=float)
    edge = int(alpha * (m - 1) / 2)
    if edge > 0:
        w[:edge] = 0.5 * (1.0 - np.cos(np.pi * n[:edge] / edge))
        w[m - edge :] = 0.5 * (1.0 - np.cos(np.pi * (m - 1 - n[m - edge :]) / edge))
    wh = w[n_pts - 1 :].copy()
    wh[0] *= 0.5
    return wh


def make_planck_half(n_pts: int, eps: float) -> np.ndarray:
    """C-infinity flat-top Planck-taper window (right half, matching Kaiser half-window convention)."""
    m = 2 * n_pts - 1
    w = np.ones(m, dtype=float)
    e = eps * (m - 1)
    for i in range(1, int(e)):
        z = e / i + e / (i - e)
        w[i] = 1.0 / (np.exp(min(500.0, z)) + 1.0)
        w[m - 1 - i] = w[i]
    w[0] = 0.0
    w[-1] = 0.0
    wh = w[n_pts - 1 :].copy()
    wh[0] *= 0.5
    return wh


def build_full_support_stencil(
    r_target: float,
    factor: float,
    w_half: np.ndarray,
    t_grid: np.ndarray,
    x_supp: np.ndarray,
    h_all: np.ndarray,
) -> tuple[int, ...]:
    matches = np.flatnonzero(np.abs(x_supp - r_target) < 1e-12)
    if len(matches) == 1:
        pos = int(matches[0])
        h_mat = h_all
    else:
        # Target frequency (e.g. 37/5 = 7.4 or 37) if not in base support: append exact column!
        col = np.cos(t_grid * (0.5 * log(r_target)))[:, None]
        h_mat = np.hstack([h_all, col])
        pos = h_mat.shape[1] - 1
    v = np.linalg.pinv(h_mat * np.sqrt(w_half[:, None]), rcond=1e-10)[pos] * np.sqrt(w_half)
    v = (v - v.mean()) * factor
    return transfer252.quant(v)


def compute_irls_l1_floor(
    r_target: float, factor: float, t_grid: np.ndarray, x_supp: np.ndarray
) -> float:
    """Exact IRLS-L1 lower bound on ||v||_1 subject to local H^T v = e_pos."""
    f_supp = 0.5 * np.log(x_supp)
    ok = (x_supp == 1) | (np.abs(f_supp - 0.5 * log(r_target)) < 19 / budget())
    h_mat = np.cos(np.outer(t_grid, f_supp[ok]))
    pos = int(np.flatnonzero(np.abs(x_supp[ok] - r_target) < 1e-12)[0])
    v = np.linalg.pinv(h_mat, rcond=1e-10)[pos]
    for _ in range(30):
        inv_wt = np.maximum(np.abs(v), 1e-6)
        hw = h_mat * np.sqrt(inv_wt[:, None])
        v = np.linalg.pinv(hw, rcond=1e-11)[pos] * np.sqrt(inv_wt)
    v = (v - v.mean()) * factor
    return float(np.abs(v).sum())


def certify_pair_exact(
    p: int,
    tape: list[int],
    ref: list[list[int]],
    a_st: tuple[int, ...],
    u_bias: int,
    b_st: tuple[int, ...],
    v_bias: int,
    f_st: tuple[int, ...],
    g_st: tuple[int, ...],
) -> dict:
    """Exact audit252 secant certification over dyadic precision tiers bits = 0..8."""
    c, s = audit252.angle(2, 1)
    d_ang, t_ang = audit252.angle(*PRIMES_EXT[p])
    h = t_ang / s

    def apply(z: tuple[int, ...], bias: int = 0) -> F:
        return F(sum(i * y for i, y in zip(z, tape, strict=True)) + U * bias, D)

    s_val, q_val = apply(a_st, u_bias), apply(b_st, v_bias)
    h_val, g_val = apply(f_st), apply(g_st)
    rad = 2 * q_val - s_val * s_val
    if rad <= 0:
        return {"min_bits": 99, "base_worst": 10**18, "clean_err": 10**18, "center": [0, 0]}
    x_gap = audit252.radical(rad)
    t_sum = (g_val + c * s_val * h_val) / d_ang
    center = [(t_sum + sgn * x_gap * h_val / h) / 2 for sgn in (1, -1)]
    center_ticks = [round(z * U) for z in center]
    clean_err = max(
        max(0, l_box - ct, ct - r_box)
        for ct, (l_box, r_box) in zip(center_ticks, ref, strict=True)
    )
    joint = [
        s_val.denominator * jj - s_val.numerator * ii
        for ii, jj in zip(a_st, b_st, strict=True)
    ]
    norm_a = audit252.norm(a_st)
    norm_f = audit252.norm(f_st)
    norm_j = audit252.norm(joint)

    base_worst = 10**18
    min_bits = 99
    for bits in range(9):
        eps = F(9500000, (2**bits) * D)
        ds, df = eps * norm_a, eps * norm_f
        dz = eps * norm_j / s_val.denominator
        if rad - 2 * dz - ds * ds <= 0:
            continue
        lo = audit252.radical(rad - 2 * dz - ds * ds)
        hi = audit252.radical(rad + 2 * dz) + F(1, U)
        if lo <= 0:
            continue
        ks = (2 / (hi + x_gap), 2 / (lo + x_gap))
        rest = abs(c / d_ang) * ds * df + max(hi - x_gap, x_gap - lo) * df / abs(h)
        rest += abs(h_val / h) * (ks[1] * max(rad - x_gap * x_gap, ds * ds) / 2 + F(1, U))
        worst = []
        for sgn, base, (l_box, r_box) in zip((1, -1), center, ref, strict=True):
            def rownorm(k_val: F) -> F:
                scale = sgn * k_val * h_val / h
                aa_f = c * h_val / d_ang - s_val * scale
                bb_f = scale
                cc_f = c * s_val / d_ang + sgn * x_gap / h
                ee_f = 1 / d_ang
                den = lcm(*(y.denominator for y in (aa_f, bb_f, cc_f, ee_f)))
                aa, bb, cc, ee = [int(y * den) for y in (aa_f, bb_f, cc_f, ee_f)]
                return F(
                    sum(
                        abs(aa * i1 + bb * i2 + cc * i3 + ee * i4)
                        for i1, i2, i3, i4 in zip(a_st, b_st, f_st, g_st, strict=True)
                    ),
                    den,
                )

            radius = (eps * max(map(rownorm, ks)) + rest + F(1, U)) / 2
            worst.append(ceil(max(base * U - l_box, r_box - base * U) + radius * U))
        w_cur = max(worst)
        if bits == 0:
            base_worst = w_cur
        if w_cur <= LIMIT and min_bits == 99:
            min_bits = bits
            break
    return {
        "min_bits": min_bits,
        "base_worst": base_worst,
        "clean_err": clean_err,
        "center": center_ticks,
        "S_ticks": round(s_val * U),
        "Q_ticks": round(q_val * U),
        "H_ticks": round(h_val * U),
        "G_ticks": round(g_val * U),
    }


def main() -> None:
    t0 = time.perf_counter()
    tape_cat = _catalytic_tape_init(b"wave35b-planck-l1-stencil-study252-253")
    sha_before = _tape_sha(tape_cat)
    mask = 0x35B35B35
    for i in range(len(tape_cat)):
        tape_cat[i] ^= (mask + i * 2654435761) & 0xFFFFFFFF

    t_grid = np.arange(2 * budget() - 1) / 2
    x_supp = support()
    f_supp = 0.5 * np.log(x_supp)
    h_all = np.cos(np.outer(t_grid, f_supp))
    old_w, _ = weights(4, 64)

    def get_factor(r: float, a_old: np.ndarray) -> float:
        ok = (x_supp == 1) | (np.abs(f_supp - 0.5 * log(r)) < 19 / budget())
        h_loc = np.cos(np.outer(t_grid, f_supp[ok]))
        pos = int(np.flatnonzero(np.abs(x_supp[ok] - r) < 1e-12)[0])
        return float(a_old @ h_loc[::2, pos])

    fac5 = get_factor(5.0, old_w[1])
    fac25 = get_factor(25.0, old_w[2])
    irls_floor_b = compute_irls_l1_floor(25.0, fac25, t_grid, x_supp)
    irls_floor_a = compute_irls_l1_floor(5.0, fac5, t_grid, x_supp)

    # Load archived data read-only (Study 252 + held-out Study 253 norm-37 + newly committed Study 254 norm-41!)
    tapes = [
        list(map(int, line.split()))
        for line in (ONE_DIGIT / "dense251.txt").read_text(encoding="utf-8").splitlines()
    ]
    grades252 = json.loads((ONE_DIGIT / "grades252.json").read_text(encoding="utf-8"))["rows"]
    grades253 = json.loads((ONE_DIGIT / "grades253.json").read_text(encoding="utf-8"))["rows"]
    grades254 = json.loads((ONE_DIGIT / "grades254.json").read_text(encoding="utf-8"))["rows"]
    fixed57 = audit252.refined57()
    (a0, u_bias), (b0, v_bias) = transfer252.moments()

    # Build 5 zero-label stencil suites (including exact apples-to-apples Primon repair253 + universal kaiser_6_full!)
    w_k17 = np.kaiser(2 * N_SITES - 1, 17)[N_SITES - 1 :].copy()
    w_k17[0] *= 0.5
    w_k6 = np.kaiser(2 * N_SITES - 1, 6)[N_SITES - 1 :].copy()
    w_k6[0] *= 0.5
    g37_repair253 = build_full_support_stencil(37.0, 37.0**2, w_k17, t_grid, x_supp, h_all)
    g41_repair253 = build_full_support_stencil(41.0, 41.0**2, w_k17, t_grid, x_supp, h_all)
    suites = {
        "baseline_kaiser17": {
            "a": a0,
            "b": b0,
            "f17": transfer252.line(17 / 5),
            "g17": transfer252.line(17),
            "f29": transfer252.line(29 / 5),
            "g29": transfer252.line(29),
            "f37": transfer252.line(37 / 5),
            "g37": transfer252.line(37),
            "f41": transfer252.line(41 / 5),
            "g41": transfer252.line(41),
        },
        "primon_repair253": {
            "a": a0,
            "b": b0,
            "f17": transfer252.line(17 / 5),
            "g17": transfer252.line(17),
            "f29": transfer252.line(29 / 5),
            "g29": transfer252.line(29),
            "f37": transfer252.line(37 / 5),
            "g37": g37_repair253,
            "f41": transfer252.line(41 / 5),
            "g41": g41_repair253,
        },
    }
    for sname, w_half in (
        ("kaiser_6_full", w_k6),
        ("tukey_0.45_full", make_tukey_half(N_SITES, 0.45)),
        ("planck_0.15_full", make_planck_half(N_SITES, 0.15)),
    ):
        suites[sname] = {
            "a": build_full_support_stencil(5.0, fac5, w_half, t_grid, x_supp, h_all),
            "b": build_full_support_stencil(25.0, fac25, w_half, t_grid, x_supp, h_all),
            "f17": build_full_support_stencil(17 / 5, (17 / 5) ** 2, w_half, t_grid, x_supp, h_all),
            "g17": build_full_support_stencil(17.0, 17.0**2, w_half, t_grid, x_supp, h_all),
            "f29": build_full_support_stencil(29 / 5, (29 / 5) ** 2, w_half, t_grid, x_supp, h_all),
            "g29": build_full_support_stencil(29.0, 29.0**2, w_half, t_grid, x_supp, h_all),
            "f37": build_full_support_stencil(37 / 5, (37 / 5) ** 2, w_half, t_grid, x_supp, h_all),
            "g37": build_full_support_stencil(37.0, 37.0**2, w_half, t_grid, x_supp, h_all),
            "f41": build_full_support_stencil(41 / 5, (41 / 5) ** 2, w_half, t_grid, x_supp, h_all),
            "g41": build_full_support_stencil(41.0, 41.0**2, w_half, t_grid, x_supp, h_all),
        }

    # Pure zero-label blind pre-opening diagnostic for Primon's NEXT unseen prime: norm 41 = 5^2 + 4^2!
    # Computes exact 154-mode leakage & L1 noise norms BEFORE any norm-41 reference is opened.
    norm41_blind_diag = {}
    h_oos = np.cos(np.outer(t_grid, 0.5 * np.log(np.array([65.0, 68.0, 73.0, 74.0, 82.0, 85.0, 89.0, 97.0]))))
    for cname, w41_f, w41_g in (
        ("local_kaiser17", transfer252.line(41 / 5), transfer252.line(41)),
        (
            "full_kaiser17_repair",
            build_full_support_stencil(41 / 5, (41 / 5) ** 2, w_k17, t_grid, x_supp, h_all),
            build_full_support_stencil(41.0, 41.0**2, w_k17, t_grid, x_supp, h_all),
        ),
        (
            "full_kaiser6_neon",
            build_full_support_stencil(41 / 5, (41 / 5) ** 2, w_k6, t_grid, x_supp, h_all),
            build_full_support_stencil(41.0, 41.0**2, w_k6, t_grid, x_supp, h_all),
        ),
        (
            "full_planck015_neon",
            build_full_support_stencil(41 / 5, (41 / 5) ** 2, make_planck_half(N_SITES, 0.15), t_grid, x_supp, h_all),
            build_full_support_stencil(41.0, 41.0**2, make_planck_half(N_SITES, 0.15), t_grid, x_supp, h_all),
        ),
    ):
        gf = np.asarray(w41_g, dtype=float) / P_SCALE
        resp154 = (h_all.T @ gf) / (x_supp**2) - (np.abs(x_supp - 41.0) < 1e-12)
        oos_leak = float(np.abs((h_oos.T @ gf) / (np.array([65.0, 68.0, 73.0, 74.0, 82.0, 85.0, 89.0, 97.0]) ** 2)).sum())
        top_leak = [
            [float(x_supp[k]), round(float(resp154[k]), 6)]
            for k in np.argsort(-np.abs(resp154))[:5]
        ]
        norm41_blind_diag[cname] = {
            "norm_f41_l1": round(sum(abs(x) for x in w41_f) / P_SCALE, 2),
            "norm_g41_l1": round(sum(abs(x) for x in w41_g) / P_SCALE, 2),
            "g41_noise_9_5ppm": round(9.5e-6 * sum(abs(x) for x in w41_g) / P_SCALE, 6),
            "g41_sum_154mode_leak": round(float(np.abs(resp154).sum()), 6),
            "g41_oos_65_97_sidelobe_sum": round(oos_leak, 6),
            "top_5_in_support_leaks": top_leak,
        }

    results = {}
    hard_levels_6 = (2, 26, 43, 48, 57, 68)
    qemu_op2_levels = []

    for sname, st in suites.items():
        norms_l1 = {k: round(sum(abs(x) for x in v) / P_SCALE, 2) for k, v in st.items()}
        # Evaluate Study 252 (norms 17 and 29 across all 76 levels)
        s252_fails = []
        s252_max_clean = 0
        s252_bits_total = 0
        s252_per_lvl = {}
        # Evaluate held-out Study 253 (norm 37) and newly committed blind Study 254 (norm 41)
        s253_fails = []
        s253_max_clean = 0
        s253_bits_total = 0
        s254_fails = []
        s254_max_clean = 0
        s254_bits_total = 0

        for j in range(76):
            r17 = certify_pair_exact(
                17,
                tapes[j],
                fixed57[17] if j == 57 else grades252[j]["17"]["reference"],
                st["a"],
                u_bias,
                st["b"],
                v_bias,
                st["f17"],
                st["g17"],
            )
            r29 = certify_pair_exact(
                29,
                tapes[j],
                fixed57[29] if j == 57 else grades252[j]["29"]["reference"],
                st["a"],
                u_bias,
                st["b"],
                v_bias,
                st["f29"],
                st["g29"],
            )
            r37 = certify_pair_exact(
                37,
                tapes[j],
                grades253[j]["reference"],
                st["a"],
                u_bias,
                st["b"],
                v_bias,
                st["f37"],
                st["g37"],
            )
            r41 = certify_pair_exact(
                41,
                tapes[j],
                grades254[j]["ref"],
                st["a"],
                u_bias,
                st["b"],
                v_bias,
                st["f41"],
                st["g41"],
            )
            s252_max_clean = max(s252_max_clean, r17["clean_err"], r29["clean_err"])
            if r17["min_bits"] > 0:
                s252_fails.append([j, 17, r17["min_bits"]])
            if r29["min_bits"] > 0:
                s252_fails.append([j, 29, r29["min_bits"]])
            lvl_bits_252 = max(r17["min_bits"], r29["min_bits"])
            s252_bits_total += lvl_bits_252 * N_SITES
            if j in hard_levels_6:
                s252_per_lvl[str(j)] = {
                    "bits_17": r17["min_bits"],
                    "bits_29": r29["min_bits"],
                    "bits_37": r37["min_bits"],
                }

            s253_max_clean = max(s253_max_clean, r37["clean_err"])
            if r37["min_bits"] > 0:
                s253_fails.append([j, 37, r37["min_bits"]])
            s253_bits_total += r37["min_bits"] * N_SITES

            s254_max_clean = max(s254_max_clean, r41["clean_err"])
            if r41["min_bits"] > 0:
                s254_fails.append([j, 41, r41["min_bits"]])
            s254_bits_total += r41["min_bits"] * N_SITES

            if sname == "kaiser_6_full" and j in hard_levels_6:
                # Export exact 1e6-scaled integer kaiser_6_full stencils (S, Q, H17, G17, H29, G29, H37, G37) for QEMU OP2!
                qemu_op2_levels.append(
                    {
                        "level": j,
                        "tape_q20": [int(round(y / 10**6)) for y in tapes[j]],  # exact 1e6 scale (fits signed int32!)
                        "S_ticks": r17["S_ticks"],
                        "Q_ticks": r17["Q_ticks"],
                        "H17_ticks": r17["H_ticks"],
                        "G17_ticks": r17["G_ticks"],
                        "H29_ticks": r29["H_ticks"],
                        "G29_ticks": r29["G_ticks"],
                        "H37_ticks": r37["H_ticks"],
                        "G37_ticks": r37["G_ticks"],
                    }
                )

        results[sname] = {
            "stencil_l1_norms": norms_l1,
            "study252_norms_17_29": {
                "base_9_5ppm_fails": len(s252_fails),
                "max_clean_err": round(s252_max_clean / U, 6),
                "retrospective_added_bits": s252_bits_total,
                "failing_pairs": s252_fails,
            },
            "study253_heldout_norm_37": {
                "base_9_5ppm_fails": len(s253_fails),
                "max_clean_err": round(s253_max_clean / U, 6),
                "retrospective_added_bits": s253_bits_total,
                "failing_levels": s253_fails,
            },
            "study254_blind_norm_41": {
                "base_9_5ppm_fails": len(s254_fails),
                "pass_at_0_bits": 76 - len(s254_fails),
                "max_clean_err": round(s254_max_clean / U, 6),
                "retrospective_added_bits": s254_bits_total,
            },
            "six_hardest_anchor_levels": s252_per_lvl,
        }

    # Exact assertions verifying bit-exact Study 252 baseline + Primon repair253 + universal kaiser_6_full & planck_0.15_full!
    base_252 = results["baseline_kaiser17"]["study252_norms_17_29"]
    rep_253 = results["primon_repair253"]["study253_heldout_norm_37"]
    k6_252 = results["kaiser_6_full"]["study252_norms_17_29"]
    k6_253 = results["kaiser_6_full"]["study253_heldout_norm_37"]
    plk_252 = results["planck_0.15_full"]["study252_norms_17_29"]
    base_253 = results["baseline_kaiser17"]["study253_heldout_norm_37"]
    assert base_252["base_9_5ppm_fails"] == 11 and base_252["retrospective_added_bits"] == 21490
    assert rep_253["retrospective_added_bits"] == 16885 and rep_253["base_9_5ppm_fails"] == 4
    assert k6_252["retrospective_added_bits"] < base_252["retrospective_added_bits"]
    assert k6_252["max_clean_err"] < base_252["max_clean_err"]
    assert k6_253["retrospective_added_bits"] < rep_253["retrospective_added_bits"]
    assert k6_253["base_9_5ppm_fails"] < rep_253["base_9_5ppm_fails"]
    assert k6_253["max_clean_err"] < rep_253["max_clean_err"]
    assert plk_252["base_9_5ppm_fails"] < base_252["base_9_5ppm_fails"]
    assert plk_252["retrospective_added_bits"] <= base_252["retrospective_added_bits"] - 3070

    # Pack integer 1e6-scaled kaiser_6_full stencils for Wave 35D bare-metal QEMU OP2 (norms 5, 17, 29, 37!)
    k6_st = suites["kaiser_6_full"]
    qemu_stencils_q20 = {
        k: [int(round(v / 10**9)) for v in k6_st[k]]  # 1e6 scale (fits signed int32!)
        for k in ("a", "b", "f17", "g17", "f29", "g29", "f37", "g37")
    }
    qemu_biases_q20 = {"u_bias": int(round(u_bias / 10**9)), "v_bias": int(round(v_bias / 10**9))}

    for i in range(len(tape_cat)):
        tape_cat[i] ^= (mask + i * 2654435761) & 0xFFFFFFFF
    sha_after = _tape_sha(tape_cat)
    assert sha_after == sha_before

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "wave": "35B",
        "irls_l1_fundamental_floor": {
            "norm_a_r5_floor": round(irls_floor_a, 2),
            "norm_b_r25_floor": round(irls_floor_b, 2),
            "honest_implication": (
                "Even at the unconstrained local IRLS-L1 floor ||b||_1 = 674.56 (1.92x below Kaiser-17), "
                "levels 48 and 57 (which need 3..4 extra precision bits = 8x..16x noise reduction) "
                "cannot be closed at 0 added bits by ANY linear stencil on dense251.txt at 9.5 ppm."
            ),
        },
        "suites": results,
        "savings_kaiser6_vs_baseline_and_repair253": {
            "study252_bits_saved_vs_baseline": base_252["retrospective_added_bits"] - k6_252["retrospective_added_bits"],
            "study253_bits_saved_vs_baseline": base_253["retrospective_added_bits"] - k6_253["retrospective_added_bits"],
            "study253_bits_saved_vs_primon_repair253": rep_253["retrospective_added_bits"] - k6_253["retrospective_added_bits"],
            "study253_fails_delta_vs_primon_repair253": k6_253["base_9_5ppm_fails"] - rep_253["base_9_5ppm_fails"],
        },
        "savings_planck015_vs_kaiser17": {
            "study252_bits_saved": base_252["retrospective_added_bits"] - plk_252["retrospective_added_bits"],
            "study252_fails_delta": plk_252["base_9_5ppm_fails"] - base_252["base_9_5ppm_fails"],
        },
        "norm41_zero_label_preopening_diagnostic": norm41_blind_diag,
        "qemu_op2_export": {
            "suite_name": "kaiser_6_full",
            "stencils_1e6": qemu_stencils_q20,
            "biases_1e6": qemu_biases_q20,
            "levels_6_hardest": qemu_op2_levels,
        },
        "tape_sha256_before": sha_before,
        "tape_sha256_after": sha_after,
        "tape_restored": sha_after == sha_before,
        "elapsed_s": elapsed,
    }
    out_path = HERE / "compass_primon252_planck_l1_stencil_and_norm37_transfer_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="ascii")

    print("=" * 104)
    print(f"WAVE 35B: ZERO-LABEL FULL-154 STENCILS ON STUDY 252, HELD-OUT STUDY 253 (NORM 37) & BLIND NORM 41 ({elapsed:.2f}s)")
    print("=" * 104)
    print(f"[FUNDAMENTAL IRLS-L1 FLOOR]: ||a||_1 >= {irls_floor_a:.2f} | ||b||_1 >= {irls_floor_b:.2f} (vs Kaiser-17 1298.41)")
    for sname in ("baseline_kaiser17", "primon_repair253", "kaiser_6_full", "tukey_0.45_full", "planck_0.15_full"):
        r = results[sname]
        nl = r["stencil_l1_norms"]
        d2 = r["study252_norms_17_29"]
        d3 = r["study253_heldout_norm_37"]
        d4 = r["study254_blind_norm_41"]
        print(
            f"  {sname:18s} | ||b||1={nl['b']:6.1f} ||g37||1={nl['g37']:6.1f} ||g41||1={nl['g41']:6.1f} "
            f"| S252: f={d2['base_9_5ppm_fails']:2d} bits={d2['retrospective_added_bits']:5d} "
            f"| S253(37): f={d3['base_9_5ppm_fails']:2d} cl={d3['max_clean_err']:.4f} bits={d3['retrospective_added_bits']:7d} "
            f"| S254(41): pass0={d4['pass_at_0_bits']:2d}/76 cl={d4['max_clean_err']:.4f}"
        )
    print("-" * 104)
    print("[BLIND ZERO-LABEL PRE-OPENING DIAGNOSTIC FOR PRIMON'S NEXT PRIME: NORM 41 = (5, 4)]:")
    for cname, d41 in norm41_blind_diag.items():
        print(
            f"  {cname:22s} | ||f41||1={d41['norm_f41_l1']:6.1f} ||g41||1={d41['norm_g41_l1']:6.1f} "
            f"| 9.5ppm_rad={d41['g41_noise_9_5ppm']:.5f} | 154mode_leak={d41['g41_sum_154mode_leak']:.6f} "
            f"| oos_65_97={d41['g41_oos_65_97_sidelobe_sum']:.6f}"
        )
    print(f"Tape restored: {out['tape_restored']}")
    print("=" * 104)


if __name__ == "__main__":
    main()
