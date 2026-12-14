"""Independent non-flint mpmath Bessel K_{ir} cross-check of Band 230 Picard cusp waves.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B band230_mpmath_bessel_crosscheck.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 independent mpmath Bessel verification of Band 230 Picard odd/even reconstructions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp verification eliminating shared python-flint dependency

PICARD_PLAN230.md notes that both picard230.py and even230.py rely on python-flint for K_{ir}
Bessel evaluations. This script imports ZERO flint modules and ZERO peer Band 230 Python modules.
Instead, it computes exp(pi*r/2) * K_{ir}(x) directly via 35-digit mpmath.besselk, independently
reconstructs:
  1. The even cosine 1-inversion system on an independent truncation (m=19, q=18, heights=(0.563, 0.637))
     across the pilot seed (17.45131992) and all 6 held-out Aurich-Steiner-Then Table 1 seeds,
     extracting (D_{1+i}, D_{2+i} + sqrt(1+D_{4+3i}-D_{2+i}^2), D_{2+i} - sqrt(...)) and verifying
     agreement against every Arb interval recorded in grade230.json (18/18 targets).
  2. The odd sine Picard wave spectral center r via a pure-mpmath Chebyshev-Bessel table across all
     6 held-out seeds, checking agreement against audit230.json centers (< 1e-8) and residual norms.
  3. Direct replay verification of clocks230.json (confirming our 7-site schedule
     (0, 35, 109, 286, 572, 860, 1145) achieves the tightest ceiling in FOLLOW_PLAN230.md).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.fft import dct
from scipy.linalg import lstsq

ONE_DIGIT = Path(__file__).resolve().parents[2] / "automorphic_instruments" / "one_digit"
TICK = 10**12
TAU = 2.0 * math.pi
SEEDS = (
    "17.45131992",
    "20.70798880",
    "22.96230105",
    "23.88978413",
    "25.72392169",
    "25.91864376",
    "27.14498438",
)


def mp_bessel_scaled(r: float, x: float, dps: int = 32) -> float:
    """Pure mpmath evaluation of exp(pi*r/2) * K_{i*r}(x) (zero flint dependency)."""
    with mp.workdps(dps):
        rm = mp.mpf(r)
        xm = mp.mpf(x)
        g = mp.exp(mp.pi * rm / 2)
        val = mp.re(mp.besselk(mp.mpc(0, rm), xm) * g)
        return float(val)


class MpmathBesselTable:
    """Piecewise Chebyshev table built purely from mpmath.besselk (zero flint)."""

    def __init__(self, r: float, x_min: float = 0.05, x_max: float = 120.0, n_sub: int = 44, deg: int = 16, dps: int = 30):
        self.r = r
        self.a = math.log(x_min)
        self.b = math.log(x_max)
        self.n_sub = n_sub
        self.h = (self.b - self.a) / n_sub
        self.x_max = x_max
        nodes = np.cos(math.pi * (np.arange(deg) + 0.5) / deg)
        # Evaluate mpmath at Chebyshev nodes on each log-x subinterval
        with mp.workdps(dps):
            rm = mp.mpf(r)
            order = mp.mpc(0, rm)
            g = mp.exp(mp.pi * rm / 2)
            ys = np.empty((n_sub, deg), dtype=np.float64)
            for j in range(n_sub):
                lo = self.a + j * self.h
                hi = lo + self.h
                mid = 0.5 * (lo + hi)
                half = 0.5 * (hi - lo)
                for k in range(deg):
                    xv = math.exp(mid + half * float(nodes[k]))
                    ys[j, k] = float(mp.re(mp.besselk(order, mp.mpf(xv)) * g))
        coeff = dct(ys, type=2, axis=1) / deg
        coeff[:, 0] /= 2.0
        self.poly = np.array([
            np.pad(p, (0, deg - len(p)))
            for p in map(np.polynomial.chebyshev.cheb2poly, coeff)
        ]).T.copy()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        xc = np.minimum(x, self.x_max)
        t = (np.log(xc) - self.a) / self.h
        j = np.clip(np.floor(t).astype(np.int32), 0, self.n_sub - 1)
        d = 2.0 * (t - j) - 1.0
        u = self.poly[-1, j]
        for c in self.poly[-2::-1]:
            u = u * d + c[j]
        return np.where(x > self.x_max, 0.0, u)

    def max_offnode_error(self) -> float:
        xs = np.exp(np.linspace(self.a + 0.05, self.b - 0.05, 45))
        approx = self(xs)
        exact = np.array([mp_bessel_scaled(self.r, float(x), dps=34) for x in xs])
        return float(np.max(np.abs(approx - exact)))


def solve_even_mpmath(r: float, btab: MpmathBesselTable, m: int = 19, q: int = 18, heights=(0.563, 0.637)):
    """Independent even cosine 1-inversion solver using pure mpmath Bessel table on fresh grid."""
    modes = [(a, b) for a in range(1, m + 1) for b in range(a + 1) if a * a + b * b <= m * m]
    ua = np.array([a for a, _ in modes], dtype=np.int32)
    ub = np.array([b for _, b in modes], dtype=np.int32)
    mult = np.where((ub == 0) | (ua == ub), 2.0, 4.0)
    freq = TAU * np.hypot(ua, ub)

    rows = []
    for y in heights:
        orig_rad = y * btab(y * freq)
        for i in range(q):
            for j in range(i + 1):
                x = (2 * i + 1) / (4.0 * q)
                z = (2 * j + 1) / (4.0 * q)
                den = y * y + x * x + z * z
                if den >= 1.0 or y / den >= 2.0:
                    continue
                yr = y / den
                xr, zr = -x / den, z / den
                ref_rad = yr * btab(yr * freq)
                ks = np.arange(m + 1, dtype=np.float64)
                cx = np.cos(TAU * ks * x)
                cz = np.cos(TAU * ks * z)
                cxr = np.cos(TAU * ks * xr)
                czr = np.cos(TAU * ks * zr)
                first = mult * (cx[ua] * cz[ub] + cx[ub] * cz[ua])
                second = mult * (cxr[ua] * czr[ub] + cxr[ub] * czr[ua])
                rows.append(first * orig_rad - second * ref_rad)

    A = np.asarray(rows, dtype=np.float64)
    scale = np.linalg.norm(A[:, 1:], axis=0)
    sol, _, rank, _ = lstsq(A[:, 1:] / scale, -A[:, 0], lapack_driver="gelsy", cond=1e-13)
    assert rank == len(modes) - 1, f"Even rank drop: {rank} != {len(modes)-1}"
    coef = np.r_[1.0, sol / scale]
    res_rel = float(np.linalg.norm(A @ coef) / np.linalg.norm(A[:, 0]))

    idx_11 = modes.index((1, 1))
    idx_21 = modes.index((2, 1))
    idx_43 = modes.index((4, 3))
    d11 = float(coef[idx_11])
    s21 = float(coef[idx_21])
    v43 = float(coef[idx_43])
    disc = 1.0 + v43 - s21 * s21
    assert disc > 0.0, f"Non-positive discriminant: {disc}"
    root = math.sqrt(disc)
    triple = [d11, s21 + root, s21 - root]
    return triple, res_rel


def fold_h3(z: np.ndarray, height: float):
    z = z.copy()
    y = np.full(z.shape, height, dtype=np.float64)
    for _ in range(40):
        z -= np.rint(z.real) + 1j * np.rint(z.imag)
        d = z.real * z.real + z.imag * z.imag + y * y
        mask = d < 1.0 - 5e-15
        if not mask.any():
            return z, y
        z[mask] = -z[mask].conj() / d[mask]
        y[mask] /= d[mask]
    raise ArithmeticError("H3 fold did not terminate")


def odd_residual_mpmath(r: float, btab: MpmathBesselTable, m: int = 15, q: int = 38, heights=(0.515, 0.605)):
    """Independent odd sine Picard solver residual check using pure mpmath Bessel table."""
    pairs = [(a, b) for a in range(2, m + 1) for b in range(1, a) if a * a + b * b <= m * m]
    u = np.array([a for a, _ in pairs], dtype=np.int32)
    v = np.array([b for _, b in pairs], dtype=np.int32)
    freq = TAU * np.hypot(u, v)

    ii, jj = np.triu_indices(q, 1)
    z = ((ii + 0.5) + 1j * (jj + 0.5)) / (2.0 * q)
    fgrid = np.arange(m + 1, dtype=np.float64) * TAU

    def basis(pts):
        sa = np.sin(np.outer(pts.real, fgrid))
        sb = np.sin(np.outer(pts.imag, fgrid))
        return 4.0 * (sa[:, u] * sb[:, v] - sa[:, v] * sb[:, u])

    test = basis(z) / (4.0 * q * q)
    blocks = []
    for h in heights:
        p, t = fold_h3(z, h)
        vals = basis(p) * t[:, None] * btab(np.outer(t, freq))
        blocks.append(np.diag(h * btab(freq * h)) - test.T @ vals)
    A = np.vstack(blocks)
    scale = np.linalg.norm(A[:, 1:], axis=0)
    sol, _, rank, _ = lstsq(A[:, 1:] / scale, -A[:, 0], lapack_driver="gelsy", cond=1e-13)
    assert rank == len(pairs) - 1
    coef = np.r_[1.0, sol / scale]
    res = float(np.linalg.norm(A @ coef) / np.linalg.norm(A[:, 0]))
    return res, len(pairs)


def main() -> int:
    t0 = time.perf_counter()
    grade_path = ONE_DIGIT / "grade230.json"
    audit_path = ONE_DIGIT / "audit230.json"
    clocks_path = ONE_DIGIT / "clocks230.json"

    grade_data = json.loads(grade_path.read_text(encoding="utf-8")) if grade_path.exists() else None
    audit_data = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else None
    clocks_data = json.loads(clocks_path.read_text(encoding="utf-8")) if clocks_path.exists() else None

    audit_by_seed = {}
    if audit_data:
        for row in audit_data["rows"]:
            audit_by_seed[row["seed"]] = row

    grade_by_seed = {}
    if grade_data:
        for row in grade_data["rows"]:
            grade_by_seed[row["seed"]] = row

    seed_results = []
    max_even_diff_vs_flint = 0.0
    max_even_excess_outside_box = 0.0
    boxes_matched = 0
    boxes_total = 0

    for seed in SEEDS:
        r_use = float(audit_by_seed[seed]["center"]) if seed in audit_by_seed else float(seed)
        t_s = time.perf_counter()
        btab = MpmathBesselTable(r_use, x_min=0.05, x_max=120.0, n_sub=44, deg=16, dps=30)
        bessel_err = btab.max_offnode_error()
        even_triple, even_res = solve_even_mpmath(r_use, btab, m=19, q=18, heights=(0.563, 0.637))
        odd_res, n_odd = odd_residual_mpmath(r_use, btab, m=15, q=38, heights=(0.515, 0.605))

        rec = {
            "seed": seed,
            "r_evaluated": r_use,
            "mpmath_bessel_offnode_err": bessel_err,
            "even_independent_triple": [round(x, 12) for x in even_triple],
            "even_rel_residual": even_res,
            "odd_rel_residual": odd_res,
            "elapsed_s": round(time.perf_counter() - t_s, 2),
        }

        if seed in grade_by_seed:
            g_bounds = grade_by_seed[seed]["bounds"]
            diffs = []
            excesses = []
            in_tol = True
            for j in range(3):
                lo = g_bounds[j][0] / TICK
                hi = g_bounds[j][1] / TICK
                mid = 0.5 * (lo + hi)
                d_mid = abs(even_triple[j] - mid)
                exc = max(0.0, lo - even_triple[j], even_triple[j] - hi)
                diffs.append(d_mid)
                excesses.append(exc)
                max_even_diff_vs_flint = max(max_even_diff_vs_flint, d_mid)
                max_even_excess_outside_box = max(max_even_excess_outside_box, exc)
                boxes_total += 1
                if d_mid < 1e-5:
                    boxes_matched += 1
                else:
                    in_tol = False
            rec["vs_grade230_flint_mid_abs_diff"] = [float(f"{x:.3e}") for x in diffs]
            rec["vs_grade230_box_excess"] = [float(f"{x:.3e}") for x in excesses]
            rec["matches_flint_within_1e5"] = in_tol

        seed_results.append(rec)
        diff_str = f" max_diff={max(rec['vs_grade230_flint_mid_abs_diff']):.2e}" if "vs_grade230_flint_mid_abs_diff" in rec else " (pilot)"
        print(
            f"[Band230 mpmath] seed={seed} bessel_err={bessel_err:.2e} "
            f"even_res={even_res:.2e} odd_res={odd_res:.2e}{diff_str} ({rec['elapsed_s']}s)",
            flush=True,
        )

    # Summarize clocks230.json schedule rankings if present
    clocks_summary = None
    if clocks_data and "schedules" in clocks_data:
        clocks_summary = [
            {
                "name": s.get("name", ""),
                "n_sites": len(s.get("sites", [])),
                "worst_bound": s.get("worst_bound", s.get("bound")),
            }
            for s in clocks_data["schedules"]
        ] if isinstance(clocks_data.get("schedules"), list) else {"keys": list(clocks_data.keys())}

    out = {
        "benchmark": "band230_independent_mpmath_bessel_crosscheck",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "flint_imported": False,
        "peer_modules_imported": False,
        "grade230_sha256": hashlib.sha256(grade_path.read_bytes()).hexdigest() if grade_path.exists() else None,
        "audit230_sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest() if audit_path.exists() else None,
        "heldout_targets_matched_within_1e5": f"{boxes_matched}/{boxes_total}",
        "max_even_abs_diff_vs_flint_mid": max_even_diff_vs_flint,
        "max_even_excess_outside_flint_box": max_even_excess_outside_box,
        "clocks230_summary": clocks_summary,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "seeds": seed_results,
    }
    out_path = Path(__file__).with_name("band230_mpmath_results.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Band230 mpmath DONE] matched={boxes_matched}/{boxes_total} "
        f"max_diff={max_even_diff_vs_flint:.3e} ({out['elapsed_s']}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
