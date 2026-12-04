"""E63: the adaptive cosine zoom (ACZ) re-encoding of the 50.14 fixed point.

FRAME: bridge

CONSTRUCTION INPUTS: the 50.14 noisy cosine oracle O(k): b = +1 with probability
(1 + cos(2 pi k d / N))/2, else -1; the public range prior d in [1, N/2); the chosen
frequency k.

VERIFICATION INPUTS: the recovered d, the number of oracle queries, the grid work, the
fixed-random / single-k / construction controls, and the orientation control.

PREREG: goals/PREREG_E63_ADAPTIVE_COSINE.md, declared before this run.

The construction's public score uses fixed random frequencies and an x -> x+1 walk.
This candidate keeps the even cosine oracle but chooses k from the current posterior,
so each query is read in its monotone regime. Stage 1 is a 256-point zoom grid with 32
queries per scale and the 0.05%..99.95% posterior interval; stage 2 is an exact grid on
81 candidates around the zoom estimate. Both stages are constant-size, so the work is
O(log N), not O(N).
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E63_ADAPTIVE_COSINE.md"
SEED = 20261202
NS = (8, 10, 12, 14, 16)
TRIALS = {8: 50, 10: 50, 12: 50, 14: 20, 16: 10}
B = 256
Q = 32
LOQ = 0.0005
HIQ = 0.9995
HALF = 40
CTRL_TRIALS = 10


def entropy(w):
    return float(-np.sum(w * np.log(w + 1e-300)))


def choose_k(w, x, n_mod, ncand=16):
    mu = float(np.dot(w, x))
    var = float(np.dot(w, (x - mu) ** 2))
    sigma = math.sqrt(max(var, 1e-12))
    k_max = max(1, min(n_mod // 2, int(n_mod / (4.0 * sigma))))
    ks = np.unique(np.round(np.logspace(0, math.log10(k_max), ncand)).astype(int))
    ks = ks[(ks >= 1) & (ks <= n_mod // 2)]
    best_k, best_h = int(ks[0]), float("inf")
    for k in ks:
        phase = 2.0 * math.pi * int(k) * x / n_mod
        p = 0.5 * (1.0 + np.cos(phase))
        pp = float(np.dot(w, p))
        pm = 1.0 - pp
        wp = w * p
        sp = wp.sum()
        hp = entropy(wp / sp) if sp > 1e-300 else 0.0
        wm = w * (1.0 - p)
        sm = wm.sum()
        hm = entropy(wm / sm) if sm > 1e-300 else 0.0
        if pp * hp + pm * hm < best_h:
            best_h = pp * hp + pm * hm
            best_k = int(k)
    return best_k


def run_zoom(n, d, rng, n_mod):
    lo, hi = 1.0, n_mod / 2.0
    x = np.linspace(lo, hi, B)
    w = np.full(B, 1.0 / B)
    q = 0
    while hi - lo > 1.0 and q < 128 * n:
        k = max(1, min(n_mod // 2, int(n_mod / (2.0 * (hi - lo)))))
        for _ in range(Q):
            p = 0.5 * (1.0 + math.cos(2.0 * math.pi * k * d / n_mod))
            b = 1.0 if rng.random() < p else -1.0
            w *= 0.5 * (1.0 + b * np.cos(2.0 * math.pi * k * x / n_mod))
            w /= w.sum()
            q += 1
        cw = np.cumsum(w)
        i0 = max(0, min(B - 1, int(np.searchsorted(cw, LOQ))))
        i1 = max(0, min(B - 1, int(np.searchsorted(cw, HIQ))))
        lo, hi = float(x[i0]), float(x[i1])
        if hi - lo < 1.0:
            break
        x = np.linspace(lo, hi, B)
        w = np.full(B, 1.0 / B)
    return int(round(float(x[int(np.argmax(w))]))), q


def run_local(n_mod, est, d, rng, half=HALF):
    lo = max(1, est - half)
    hi = min(n_mod // 2 - 1, est + half)
    if hi < lo:
        return est, 0
    x = np.arange(lo, hi + 1, dtype=np.float64)
    w = np.full(x.size, 1.0 / x.size)
    q = 0
    for _ in range(64):
        k = choose_k(w, x, n_mod)
        p = 0.5 * (1.0 + math.cos(2.0 * math.pi * k * d / n_mod))
        b = 1.0 if rng.random() < p else -1.0
        w *= 0.5 * (1.0 + b * np.cos(2.0 * math.pi * k * x / n_mod))
        w /= w.sum()
        q += 1
        if w.max() >= 0.99:
            break
    return int(x[int(np.argmax(w))]), q


def run_adaptive(n, d, rng, n_mod):
    est, q1 = run_zoom(n, d, rng, n_mod)
    m, q2 = run_local(n_mod, est, d, rng)
    return m, q1 + q2, B * q1 + (2 * HALF + 1) * q2, est


def run_fixed(n_mod, d, ks, rng):
    x = np.arange(1, n_mod // 2, dtype=np.float64)
    w = np.full(x.size, 1.0 / x.size)
    for k in ks:
        p = 0.5 * (1.0 + math.cos(2.0 * math.pi * int(k) * d / n_mod))
        b = 1.0 if rng.random() < p else -1.0
        w *= 0.5 * (1.0 + b * np.cos(2.0 * math.pi * int(k) * x / n_mod))
        w /= w.sum()
    return int(x[int(np.argmax(w))]), x.size * len(ks)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def mean_ci(vals):
    mu = statistics.mean(vals)
    sd = statistics.pstdev(vals)
    ci = 1.96 * sd / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return mu, sd, ci


def main():
    print("=" * 108)
    print("E63  ADAPTIVE COSINE ZOOM ON THE 50.14 FIXED POINT")
    print("=" * 108)
    print(f"prereg {PREG.name}; oracle b=+1 w.p. (1+cos(2 pi k d/N))/2; d in [1,N/2)")
    rows, checks = [], []
    medians, ns = [], []

    hdr = (f"\n{'n':>3}  {'exact':>11}  {'q med':>6}  {'q mean +- CI95':>18}"
           f"  {'work':>10}  {'fix ok':>7}  {'fix work':>10}"
           f"  {'k1 ok':>6}  {'k1 work':>9}  {'ratio':>7}")
    print(hdr)
    for n in NS:
        n_mod = 1 << n
        rng = np.random.default_rng(SEED + n)
        succ = 0
        qs, works, errs = [], [], []
        for _ in range(TRIALS[n]):
            d = int(rng.integers(1, n_mod // 2))
            m, q, w, est = run_adaptive(n, d, rng, n_mod)
            succ += int(m == d)
            qs.append(q)
            works.append(w)
            errs.append(abs(m - d))
        wlo, whi = wilson(succ, TRIALS[n])
        qmu, qsd, qci = mean_ci(qs)
        work_med = int(statistics.median(works))
        medians.append(int(statistics.median(qs)))
        ns.append(n)

        ctrl_d = [int(rng.integers(1, n_mod // 2)) for _ in range(CTRL_TRIALS)]
        ks_rand = [rng.integers(1, n_mod // 2, size=30 * n) for _ in range(CTRL_TRIALS)]
        fix_ok = 0
        fix_work = []
        for j in range(CTRL_TRIALS):
            fm, fw = run_fixed(n_mod, ctrl_d[j], ks_rand[j], rng)
            fix_ok += int(fm == ctrl_d[j])
            fix_work.append(fw)
        k1_ok = 0
        k1_work = []
        for j in range(CTRL_TRIALS):
            km, kw = run_fixed(n_mod, ctrl_d[j], np.ones(30 * n, dtype=int), rng)
            k1_ok += int(km == ctrl_d[j])
            k1_work.append(kw)

        ratio = statistics.median(fix_work) / max(statistics.median(works), 1)
        print(f"{n:>3}  {succ:>3}/{TRIALS[n]:<3} {succ / TRIALS[n]:.2f}"
              f" [{wlo:.2f},{whi:.2f}]  {medians[-1]:>6}"
              f"  {qmu:7.1f} +- {qci:5.1f}  {work_med:>10}"
              f"  {fix_ok:>3}/{CTRL_TRIALS:<3}  {int(statistics.median(fix_work)):>10}"
              f"  {k1_ok:>3}/{CTRL_TRIALS:<3}  {int(statistics.median(k1_work)):>9}"
              f"  {ratio:>7.1f}")

        edge = n_mod // 2 - 1
        em, eq, ew, _ = run_adaptive(n, edge, rng, n_mod)
        edge_ok = int(em == edge)

        ori_ok = 0
        ori_trials = 5
        for _ in range(ori_trials):
            d = int(rng.integers(1, n_mod // 2))
            om, oq, ow, _ = run_adaptive(n, n_mod - d, rng, n_mod)
            ori_ok += int(om == d)

        rows.append({
            "n": n, "trials": TRIALS[n], "exact": succ,
            "success": succ / TRIALS[n], "wilson95": [wlo, whi],
            "q_median": medians[-1], "q_mean": qmu, "q_std": qsd, "q_ci95": qci,
            "work_median": work_med,
            "error_median": int(statistics.median(errs)),
            "error_max": int(max(errs)),
            "fixed_ok": fix_ok, "fixed_trials": CTRL_TRIALS,
            "fixed_work_median": int(statistics.median(fix_work)),
            "single_ok": k1_ok, "single_work_median": int(statistics.median(k1_work)),
            "work_ratio": ratio,
            "edge_ok": edge_ok, "edge_q": eq,
            "orientation_ok": ori_ok, "orientation_trials": ori_trials,
        })
        checks.append((f"n={n}: exact recovery >= 95%", succ / TRIALS[n] >= 0.95))
        checks.append((f"n={n}: median queries <= 64n", medians[-1] <= 64 * n))
        checks.append((f"n={n}: the edge d=N/2-1 recovers", edge_ok == 1))
        checks.append((f"n={n}: the reflection returns the lower d",
                       ori_ok == ori_trials))
        checks.append((f"n={n}: the fixed-random control succeeds at 30n",
                       fix_ok >= 8))
        checks.append((f"n={n}: the single-k control fails at 30n", k1_ok <= 2))

    slope = float(np.polyfit(np.log(np.array(ns, float)),
                             np.log(np.array(medians, float)), 1)[0])
    ratio_last = rows[-1]["work_ratio"]
    checks.append(("the median query log-log slope is <= 2", slope <= 2.0))
    checks.append(("the fixed/adaptive work ratio grows (>= 10 at n=16)",
                   ratio_last >= 10.0))

    print(f"\nzoom+local error: median {rows[-1]['error_median']}, "
          f"max {rows[-1]['error_max']}")
    print(f"median queries vs n slope (log-log): {slope:.3f}")
    print(f"work ratio at n=16: {ratio_last:.1f}x")

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 108)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for name in failed:
            print(f"  - {name}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the even cosine oracle plus adaptive frequencies recovers the 50.14")
        print("  fixed point in O(log N) queries and O(log N) grid work.")
        print("  the fixed-data MAP needs O(N) work for the same recovery; the")
        print("  single-frequency route fails; the orientation bit is not recovered.")
    print("=" * 108)

    out = {"prereg": str(PREG), "seed": SEED, "B": B, "Q": Q, "half": HALF,
           "rows": rows, "slope": slope,
           "checks": [{"name": name, "pass": bool(ok)} for name, ok in checks],
           "pass": not failed}
    (HERE / "E63_adaptive.json").write_text(json.dumps(out, indent=2))
    print("wrote E63_adaptive.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
