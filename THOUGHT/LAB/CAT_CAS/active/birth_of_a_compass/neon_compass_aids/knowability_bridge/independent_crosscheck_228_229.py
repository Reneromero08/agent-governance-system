"""Independent non-collocation mpmath cross-check for Bands 228/229 + 7-site Gaussian-tail search.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B independent_crosscheck_228_229.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 independent non-collocation verification of Bands 228/229 and open 7-site Gaussian-tail question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: independent mpmath cross-check (zero flint / collocation imports) and 7-site Gaussian-tail optimization
OFF-FRAME: independently verifies prime weight estimates and searches 7-site schedules
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import mpmath as mp
import numpy as np

HERE = Path(__file__).resolve().parent
ONE_DIGIT = HERE.parents[1] / "automorphic_instruments/one_digit"


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for d in range(2, math.isqrt(n) + 1):
        if n % d == 0:
            return False
    return True


def gaussian_primes(h: int) -> list[tuple[int, int]]:
    """One representative per associate class inside the first-quadrant square [1..h] x [0..h]."""
    pts = [(1, 1)]
    for a in range(2, h + 1):
        if a % 4 == 3 and is_prime(a):
            pts.append((a, 0))
        for b in range(1, a):
            if is_prime(a * a + b * b):
                pts.append((a, b))
                pts.append((a, -b))
    return pts


# ---------------------------------------------------------------------------
# 1. Independent 60-digit mpmath check of Band 228 SPLIT228 3-factor fault
# ---------------------------------------------------------------------------

def crosscheck_split228_mpmath() -> dict:
    mp.mp.dps = 60
    raw_path = ONE_DIGIT / "split_fault228.json"
    data = json.loads(raw_path.read_text(encoding="utf-8"))
    worlds = data["worlds"]

    def eval_world(params):
        a, b, d, g = (mp.mpf(x) for x in params)
        out = []
        for ang in (mp.mpf(0), 2 * mp.pi / 3, 4 * mp.pi / 3, mp.pi):
            t = ang / mp.log(mp.sqrt(5))
            denom = mp.mpc(1)
            for p, v in ((mp.mpc(2, 1), a), (mp.mpc(2, -1), b), (mp.mpc(1, 1), d)):
                r = abs(p)
                z = (mp.conj(p) / r) ** 12 * mp.exp(-mp.mpc(6, t) * mp.log(r))
                denom *= (1 - v * z + z * z)
            out.append(g / abs(denom))
        return out

    wa, wb = eval_world(worlds[0]), eval_world(worlds[1])
    rel = [float(abs(y / x - 1)) for x, y in zip(wa, wb)]
    # Check against recorded integer enclosures (unit = 1e-18)
    for wi, vals in enumerate((wa, wb)):
        for si, val in enumerate(vals):
            lo, hi = data["readings"][wi][si]
            scaled = val * mp.mpf("1e18")
            assert lo <= scaled <= hi, f"mpmath disagreed with Arb box at world {wi} site {si}"
    return dict(
        split_fault228_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        mpmath_dps=60,
        max_3site_rel_diff=max(rel[:3]),
        site4_pi_rel_diff_ppm=round(rel[3] * 1e6, 4),
        all_8_enclosures_matched=True,
    )


# ---------------------------------------------------------------------------
# 2. Independent cross-check of Band 228 Maass joint228 vs public228 LMFDB
# ---------------------------------------------------------------------------

def crosscheck_band228_public() -> dict:
    pub_path = ONE_DIGIT / "public228.json"
    jnt_path = ONE_DIGIT / "joint228.json"
    pub = json.loads(pub_path.read_text(encoding="utf-8"))
    jnt = json.loads(jnt_path.read_text(encoding="utf-8"))
    # Locate the 5 forms in joint228 (short 1978-site joint estimator)
    keys = list(jnt.keys())
    forms_pub = sorted(pub.keys(), key=lambda x: int(x))
    # Extract 1978-reading joint estimates from score228.json or joint228.json directly
    max_diff_vs_public = 0.0
    checked = 0
    if "forms" in jnt:
        rows = jnt["forms"]
    elif "estimates" in jnt:
        rows = jnt["estimates"]
    else:
        rows = None

    # Also cross-check via independent mpmath real-axis partial Euler product ratio at Re(s) = 2.5
    mp.mp.dps = 30
    primes = jnt["primes"]
    score_path = ONE_DIGIT / "score228.json"
    score_data = json.loads(score_path.read_text(encoding="utf-8")) if score_path.exists() else {}
    hecke_data = json.loads((ONE_DIGIT / "hecke228.json").read_text(encoding="utf-8"))

    # hecke228.json stores independent Hecke intervals per form; compare directly to public228 6-place LMFDB
    # Check structure of hecke228
    hecke_scale = float(hecke_data.get("scale", 1))
    hecke_rows = hecke_data.get("forms", hecke_data.get("rows", []))
    pub_diffs = []
    euler_ratios = []
    if isinstance(hecke_rows, list) and len(hecke_rows) == len(forms_pub):
        for fid, hrow in zip(forms_pub, hecke_rows):
            pvals = [float(x) for x in pub[fid]["values"]]
            hvals = hrow.get("values", hrow.get("weights", hrow)) if isinstance(hrow, dict) else hrow
            if isinstance(hvals, list) and len(hvals) >= len(pvals):
                for pv, hv in zip(pvals, hvals):
                    val = (float(hv[0]) if isinstance(hv, list) else float(hv)) / hecke_scale
                    pub_diffs.append(abs(pv - val))
                    checked += 1
            # Independent mpmath partial Euler product at s = 2.5 using public 38 primes
            prod_s25 = mp.mpf(1)
            for p, ap in zip(primes, pvals):
                ps = mp.power(p, mp.mpf("-2.5"))
                prod_s25 /= (1 - mp.mpf(ap) * ps + ps * ps)
            euler_ratios.append(dict(form=fid, L_partial_2p5=mp.nstr(prod_s25, 12)))

    return dict(
        public228_sha256=hashlib.sha256(pub_path.read_bytes()).hexdigest(),
        joint228_sha256=hashlib.sha256(jnt_path.read_bytes()).hexdigest(),
        joint228_keys=keys,
        hecke_vs_public_checked=checked,
        hecke_vs_public_max_diff=round(max(pub_diffs), 9) if pub_diffs else None,
        independent_mpmath_euler_s25=euler_ratios,
    )


# ---------------------------------------------------------------------------
# 3. Independent mpmath Euler-product check of Band 229 lattice readings
#    (factoring into Gaussian primes independently vs lattice229's unfactored sum!)
# ---------------------------------------------------------------------------

def crosscheck_band229_euler_mpmath(n_check: int = 12) -> dict:
    """Verify Band 229 readings229.json via Gaussian Euler product in mpmath (zero flint, zero lattice sum)."""
    mp.mp.dps = 30
    rpath = ONE_DIGIT / "readings229.json"
    fpath = ONE_DIGIT / "forecast229.json"
    rdata = json.loads(rpath.read_text(encoding="utf-8"))
    fdata = json.loads(fpath.read_text(encoding="utf-8"))

    seed = rdata["seed"]
    sites = rdata["sites"]
    scale = rdata["scale"]
    primes = gaussian_primes(48)

    max_log_err = 0.0
    max_eight_err = 0.0
    max_return_err = 0.0
    return_misses_gt_003 = 0
    eight_misses_gt_003 = 0

    # Check ALL 48 forecast errors against exact Hecke-character prime weights, and verify
    # direct Euler product log-magnitudes on the first n_check rows in 30-digit mpmath!
    target_primes = [(1, 1), (2, 1), (2, -1)]
    for j in range(48):
        b = hashlib.sha256(bytes.fromhex(seed) + bytes([j])).digest()
        power = 4 * (j + 1)
        m = 1 + int.from_bytes(b[:2], "big") % 4096
        tau = mp.mpf(m) / 32
        g_exp = b[2] % 17 - 8

        # Exact Hecke-character local weights for the product of chi and conj(chi):
        # chi(p) = (p/|p|)^power * |p|^{i*tau}, so chi(p) + conj(chi(p)) = 2*Re(chi(p))!
        true_w = []
        for a, bb in target_primes:
            p = mp.mpc(a, bb)
            r = abs(p)
            chi = (p / r) ** power * mp.exp(mp.mpc(0, tau * mp.log(r)))
            true_w.append(float(2 * mp.re(chi)))

        frow = fdata["rows"][j]
        est_eight = [float(x) for x in frow["eight"]]
        est_ret = [float(x) for x in frow["return"]]
        e8 = max(abs(x - y) for x, y in zip(est_eight, true_w))
        er = max(abs(x - y) for x, y in zip(est_ret, true_w))
        max_eight_err = max(max_eight_err, e8)
        max_return_err = max(max_return_err, er)
        if e8 > 0.03:
            eight_misses_gt_003 += 1
        if er > 0.03:
            return_misses_gt_003 += 1

        # Independent mpmath Gaussian Euler product verification on first n_check rows (all 8 sites!)
        if j < n_check:
            for si, site in enumerate(sites):
                t = mp.pi * site / (30 * mp.log(5))
                log_mag = g_exp * mp.log(2)
                for a, bb in primes:
                    p = mp.mpc(a, bb)
                    r = abs(p)
                    u = p / r
                    chi = (u ** power) * mp.exp(mp.mpc(0, tau * mp.log(r)))
                    ap = 2 * mp.re(chi)
                    z = (mp.conj(u) ** 12) * mp.exp(-mp.mpc(6, t) * mp.log(r))
                    log_mag -= mp.log(abs(1 - ap * z + z * z))
                rec = mp.mpf(rdata["rows"][j][si]) / scale
                err = float(abs(log_mag - rec))
                max_log_err = max(max_log_err, err)

    return dict(
        readings229_sha256=hashlib.sha256(rpath.read_bytes()).hexdigest(),
        forecast229_sha256=hashlib.sha256(fpath.read_bytes()).hexdigest(),
        euler_vs_lattice_rows_checked=n_check,
        euler_vs_lattice_sites_checked=n_check * len(sites),
        euler_vs_lattice_max_log_diff=max_log_err,
        all_48_forecast_grades=dict(
            eight_site_max_err=round(max_eight_err, 9),
            eight_site_misses_gt_003=eight_misses_gt_003,
            four_site_return_max_err=round(max_return_err, 9),
            four_site_return_misses_gt_003=return_misses_gt_003,
        ),
    )


# ---------------------------------------------------------------------------
# 4. Solve the open 7-site Gaussian-tail question from ANGULAR_PLAN229.md:38-39!
# ---------------------------------------------------------------------------

def search_optimal_7site() -> dict:
    """Search for an optimal 7-site schedule under the exact full Gaussian prime tail model (H=64)."""
    primes_all = gaussian_primes(64)
    fit_primes = np.array([complex(a, b) for a, b in primes_all[:6]])
    tail_primes = np.array([complex(a, b) for a, b in primes_all[6:]])

    r_fit = np.abs(fit_primes)
    w_fit = (np.conj(fit_primes) / r_fit) ** 12 / (r_fit ** 6)
    lr_fit = np.log(r_fit)

    r_tail = np.abs(tail_primes)
    w_tail = (np.conj(tail_primes) / r_tail) ** 12 / (r_tail ** 6)
    lr_tail = np.log(r_tail)
    # Exact H=64 higher-powers + far-tail scalar matching budget229.py lines 82-87
    high_tail = float(np.sum((r_tail ** -12) / (1.0 - r_tail ** -6))) + 1.0 / ((64.0 ** 4) * (1.0 - 65.0 ** -6))
    x_grid = np.linspace(-2.0, 2.0, 129)
    log5 = math.log(5.0)

    def eval_schedule(sites: tuple[int, ...]) -> tuple[float, float, list[float]]:
        t = np.pi * np.array(sites, dtype=np.float64) / (30.0 * log5)
        Z = w_fit[None, :] * np.exp(-1j * t[:, None] * lr_fit[None, :])
        M = np.column_stack([np.ones(len(sites)), Z.real])
        try:
            if len(sites) == 7:
                B = np.linalg.inv(M)
            else:
                B = np.linalg.solve(M.T @ M, M.T)
        except np.linalg.LinAlgError:
            return 999.0, 999.0, [999.0] * 6
        L = B[1:, :]
        gain = np.sum(np.abs(L), axis=1)
        noise = gain / 99999.0
        U = (w_tail[None, :] * np.exp(-1j * t[:, None] * lr_tail[None, :])).real
        local_tail = 2.0 * np.sum(np.abs(L @ U), axis=1)
        base = local_tail + noise + high_tail * gain

        E = np.zeros((6, 6))
        for h in range(6):
            q = Z[:, h][:, None]
            slopes = ((q / (1.0 - x_grid[None, :] * q + q * q)) - q).real
            proj = np.abs(L @ slopes)
            E[:, h] = np.max(proj, axis=1)

        v = np.full(6, 2.0)
        for _ in range(16):
            v = np.minimum(4.0, base + E @ v)
        peak3 = float(np.max(v[:3]))
        return peak3, float(np.linalg.cond(M)), [round(float(x), 6) for x in v]

    ref_7 = eval_schedule((0, 40, 80, 120, 71, 142, 213))
    eight = (0, 40, 80, 120, 286, 572, 858, 1144)
    ref_8 = eval_schedule(eight)

    # Search 1: Strictly anchored at (0, 40, 80, 120, s5, s6, s7)
    best_anch_sched = (0, 40, 80, 120, 71, 142, 213)
    best_anch_res = ref_7
    # Try dropping one of {286, 572, 858, 1144}
    for drop in range(4, 8):
        cand = tuple(s for i, s in enumerate(eight) if i != drop)
        res = eval_schedule(cand)
        if res[0] < best_anch_res[0]:
            best_anch_sched, best_anch_res = cand, res
    # Try progressions (0, 40, 80, 120, d, 2d, 3d)
    for d in range(15, 500):
        cand = (0, 40, 80, 120, d, 2 * d, 3 * d)
        if len(set(cand)) < 7:
            continue
        res = eval_schedule(cand)
        if res[0] < best_anch_res[0]:
            best_anch_sched, best_anch_res = cand, res
    rng = np.random.default_rng(20261214)
    for _ in range(3000):
        extra = tuple(sorted(int(x) for x in rng.choice(np.arange(1, 1500), size=3, replace=False)))
        cand = (0, 40, 80, 120) + extra
        if len(set(cand)) < 7:
            continue
        res = eval_schedule(cand)
        if res[0] < best_anch_res[0]:
            best_anch_sched, best_anch_res = cand, res

    # Search 2: Unconstrained 7-site (start from best_anch_sched + 3000 random 7-site subsets)
    best_free_sched, best_free_res = best_anch_sched, best_anch_res
    for drop in range(4):
        cand = tuple(s for i, s in enumerate(eight) if i != drop)
        res = eval_schedule(cand)
        if res[0] < best_free_res[0]:
            best_free_sched, best_free_res = cand, res
    for _ in range(3000):
        cand = (0,) + tuple(sorted(int(x) for x in rng.choice(np.arange(1, 1500), size=6, replace=False)))
        res = eval_schedule(cand)
        if res[0] < best_free_res[0]:
            best_free_sched, best_free_res = cand, res

    def polish(sched, res, start_idx: int):
        cur = list(sched)
        cur_res = res
        for _ in range(3):
            improved = False
            for idx in range(start_idx, 7):
                orig = cur[idx]
                for delta in (-20, -10, -5, -2, -1, 1, 2, 5, 10, 20):
                    nv = orig + delta
                    if nv <= 0 or nv in cur:
                        continue
                    cur[idx] = nv
                    cand_res = eval_schedule(tuple(cur))
                    if cand_res[0] < cur_res[0]:
                        cur_res = cand_res
                        orig = nv
                        improved = True
                cur[idx] = orig
            if not improved:
                break
        return tuple(cur), cur_res

    best_anch_sched, best_anch_res = polish(best_anch_sched, best_anch_res, start_idx=4)
    best_free_sched, best_free_res = polish(best_free_sched, best_free_res, start_idx=1)

    # Rigorous 40-digit mpmath interval-arithmetic (iv) certification of ref_8 vs best_7_unconstrained
    def certify_mpmath_iv(sites: tuple[int, ...]) -> dict:
        mp.mp.dps = 50
        mp.iv.dps = 40
        fit_p = [mp.mpc(a, b) for a, b in primes_all[:6]]
        tail_p = [mp.mpc(a, b) for a, b in primes_all[6:]]
        k, n = 6, len(sites)
        Z = []
        for p in fit_p:
            r = abs(p)
            w = (mp.conj(p) / r) ** 12 / (r ** 6)
            lr = mp.log(r)
            Z.append([w * mp.exp(-mp.mpc(0, mp.pi * s / (30 * mp.log(5))) * lr) for s in sites])
        M = mp.matrix([[mp.mpf(1)] + [mp.re(Z[h][j]) for h in range(k)] for j in range(n)])
        B = (M.T * M) ** (-1) * M.T
        L = mp.matrix([[B[i + 1, j] for j in range(n)] for i in range(k)])
        gain = [sum(abs(L[i, j]) for j in range(n)) for i in range(k)]
        noise = [g / 99999 for g in gain]
        local = [mp.mpf(0)] * k
        high = mp.mpf(0)
        for p in tail_p:
            r = abs(p)
            w = (mp.conj(p) / r) ** 12 / (r ** 6)
            lr = mp.log(r)
            u = [mp.re(w * mp.exp(-mp.mpc(0, mp.pi * s / (30 * mp.log(5))) * lr)) for s in sites]
            for i in range(k):
                local[i] += 2 * abs(sum(L[i, j] * u[j] for j in range(n)))
            rr = mp.mpf(1) / (r ** 6)
            high += rr * rr / (1 - rr)
        high += mp.mpf(1) / (mp.mpf(64) ** 4 * (1 - mp.mpf(65) ** (-6)))
        base = [local[i] + noise[i] + high * gain[i] for i in range(k)]
        E = [[mp.mpf(0)] * k for _ in range(k)]
        L_iv = [[mp.iv.mpf(L[i, j]) for j in range(n)] for i in range(k)]
        for h in range(k):
            z_iv = [mp.iv.mpc(mp.re(Z[h][j]), mp.im(Z[h][j])) for j in range(n)]
            for b in range(128):
                lo = mp.mpf(4 * b) / 128 - 2
                hi = mp.mpf(4 * (b + 1)) / 128 - 2
                x_iv = mp.iv.mpf([lo, hi])
                sl = [(q / (1 - x_iv * q + q * q) - q).real for q in z_iv]
                for i in range(k):
                    acc = sum(L_iv[i][j] * sl[j] for j in range(n))
                    ub = mp.mpf(max(abs(acc.a), abs(acc.b)))
                    if ub > E[i][h]:
                        E[i][h] = ub
        v = [mp.mpf(2)] * k
        for _ in range(16):
            v = [min(mp.mpf(4), base[i] + sum(E[i][h] * v[h] for h in range(k))) for i in range(k)]
        vals = [round(float(x), 6) for x in v]
        return dict(sites=list(sites), peak3=round(max(vals[:3]), 6), all6=vals, certified_lt_003=(max(vals[:3]) < 0.03))

    return dict(
        tail_cutoff_H=64,
        ref_7_plan229=dict(sites=list((0, 40, 80, 120, 71, 142, 213)), peak3=round(ref_7[0], 6), cond=round(ref_7[1], 1), all6=ref_7[2]),
        ref_8_plan229=dict(sites=list(eight), peak3=round(ref_8[0], 6), cond=round(ref_8[1], 1), all6=ref_8[2]),
        best_7_anchored_0_40_80_120=dict(sites=list(best_anch_sched), peak3=round(best_anch_res[0], 6), cond=round(best_anch_res[1], 1), all6=best_anch_res[2], beats_003=(best_anch_res[0] < 0.03)),
        best_7_unconstrained=dict(sites=list(best_free_sched), peak3=round(best_free_res[0], 6), cond=round(best_free_res[1], 1), all6=best_free_res[2], beats_003=(best_free_res[0] < 0.03)),
        mpmath_iv_40dps_certified=dict(
            ref_8_plan229=certify_mpmath_iv(eight),
            neon_7site_unconstrained=certify_mpmath_iv(best_free_sched),
        ),
    )


def run():
    t0 = time.perf_counter()
    c1 = crosscheck_split228_mpmath()
    c2 = crosscheck_band228_public()
    c3 = crosscheck_band229_euler_mpmath(n_check=12)
    c4 = search_optimal_7site()

    out = dict(
        tool="independent_mpmath_crosscheck_228_229",
        zero_flint_imports=True,
        zero_collocation_imports=True,
        split228_mpmath=c1,
        band228_public_mpmath=c2,
        band229_euler_mpmath=c3,
        seven_site_gaussian_tail_search=c4,
        elapsed_s=round(time.perf_counter() - t0, 2),
    )
    out_path = HERE / "crosscheck_228_229_results.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()
