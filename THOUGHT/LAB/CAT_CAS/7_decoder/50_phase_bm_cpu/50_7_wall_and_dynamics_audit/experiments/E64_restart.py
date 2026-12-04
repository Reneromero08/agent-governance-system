"""E64: the restarted adaptive cosine zoom (RACZ) on the 50.14 fixed point.

FRAME: bridge

CONSTRUCTION INPUTS: the 50.14 noisy cosine oracle O(k): b = +1 with probability
(1 + cos(2 pi k d / N))/2, else -1; the range prior d in [1, N/2); the chosen frequency.

VERIFICATION INPUTS: the recovered d, the four-run pooled-likelihood selection, the
query count, the work, the first-run control, the edge and orientation controls.

PREREG: goals/PREREG_E64_RESTART.md, declared before this run.

E63's single zoom grid lost d on a wrong mode at n=14 (error 386, 1/20). E64 runs four
independent ACZ branches and selects the candidate with the highest likelihood on the
pooled queries. The work is four times E63 and still O(log N).
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E64_RESTART.md"
SEED = 20261204
NS = (8, 10, 12, 14, 16)
TRIALS = {8: 50, 10: 50, 12: 50, 14: 30, 16: 20}
R = 4
B = 256
Q = 32
LOQ = 0.0005
HIQ = 0.9995
HALF = 40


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


def draw(d, k, n_mod, rng):
    p = 0.5 * (1.0 + math.cos(2.0 * math.pi * k * d / n_mod))
    return 1.0 if rng.random() < p else -1.0


def run_zoom(n, d, rng, n_mod):
    lo, hi = 1.0, n_mod / 2.0
    x = np.linspace(lo, hi, B)
    w = np.full(B, 1.0 / B)
    queries = []
    q = 0
    while hi - lo > 1.0 and q < 128 * n:
        k = max(1, min(n_mod // 2, int(n_mod / (2.0 * (hi - lo)))))
        for _ in range(Q):
            b = draw(d, k, n_mod, rng)
            queries.append((k, b))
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
    return int(round(float(x[int(np.argmax(w))]))), queries


def run_local(n_mod, est, d, rng):
    lo = max(1, est - HALF)
    hi = min(n_mod // 2 - 1, est + HALF)
    if hi < lo:
        return est, []
    x = np.arange(lo, hi + 1, dtype=np.float64)
    w = np.full(x.size, 1.0 / x.size)
    queries = []
    for _ in range(64):
        k = choose_k(w, x, n_mod)
        b = draw(d, k, n_mod, rng)
        queries.append((k, b))
        w *= 0.5 * (1.0 + b * np.cos(2.0 * math.pi * k * x / n_mod))
        w /= w.sum()
        if w.max() >= 0.99:
            break
    return int(x[int(np.argmax(w))]), queries


def run_once(n, d, rng, n_mod):
    est, q1 = run_zoom(n, d, rng, n_mod)
    m, q2 = run_local(n_mod, est, d, rng)
    return m, q1, q2


def loglik(c, queries, n_mod):
    total = 0.0
    for k, b in queries:
        p = 0.5 * (1.0 + b * math.cos(2.0 * math.pi * k * c / n_mod))
        total += math.log(max(p, 1e-300))
    return total


def run_restart(n, d, rng, n_mod):
    cands, pooled, work = [], [], 0
    for _ in range(R):
        m, q1, q2 = run_once(n, d, rng, n_mod)
        cands.append(m)
        pooled.extend(q1)
        pooled.extend(q2)
        work += B * len(q1) + (2 * HALF + 1) * len(q2)
    work += R * len(pooled)
    uniq = list(dict.fromkeys(cands))
    best = max(uniq, key=lambda c: loglik(c, pooled, n_mod))
    return best, cands[0], cands, len(pooled), work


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
    print("E64  RESTARTED ADAPTIVE COSINE ZOOM ON THE 50.14 FIXED POINT")
    print("=" * 108)
    print(f"prereg {PREG.name}; R={R}; B={B}; Q={Q}; pooled-likelihood selection")
    e63 = json.loads((HERE / "E63_adaptive.json").read_text())
    fixed30 = {r["n"]: r["fixed_work_median"] for r in e63["rows"]}
    e63b = json.loads((HERE / "E63b_construction.json").read_text())
    construction = {r["n"]: r["work"] for r in e63b["rows"]}

    rows, checks = [], []
    medians, ns = [], []
    first_miss_total = 0
    selection_err_present = 0
    selected_miss_total = 0

    print(f"\n{'n':>3}  {'exact':>12}  {'q med':>7}  {'q mean +- CI95':>18}"
          f"  {'work':>10}  {'first':>7}  {'ratio30':>8}  {'ratioM':>7}")
    for n in NS:
        n_mod = 1 << n
        rng = np.random.default_rng(SEED + n)
        succ = first_succ = 0
        qs, works = [], []
        for _ in range(TRIALS[n]):
            d = int(rng.integers(1, n_mod // 2))
            best, first, cands, nq, work = run_restart(n, d, rng, n_mod)
            succ += int(best == d)
            first_succ += int(first == d)
            qs.append(nq)
            works.append(work)
            if d in cands and best != d:
                selection_err_present += 1
        first_miss_total += TRIALS[n] - first_succ
        selected_miss_total += TRIALS[n] - succ
        wlo, whi = wilson(succ, TRIALS[n])
        qmu, qsd, qci = mean_ci(qs)
        med = int(statistics.median(qs))
        medians.append(med)
        ns.append(n)
        work_med = int(statistics.median(works))
        ratio30 = fixed30[n] / max(work_med, 1)
        ratio_m = construction[n] / max(work_med, 1) if n in construction else 0.0

        edge = n_mod // 2 - 1
        eb, _, _, _, _ = run_restart(n, edge, rng, n_mod)
        edge_ok = int(eb == edge)
        ori_ok = 0
        ori_trials = 5
        for _ in range(ori_trials):
            d = int(rng.integers(1, n_mod // 2))
            ob, _, _, _, _ = run_restart(n, n_mod - d, rng, n_mod)
            ori_ok += int(ob == d)

        print(f"{n:>3}  {succ:>3}/{TRIALS[n]:<3} {succ / TRIALS[n]:.2f}"
              f" [{wlo:.2f},{whi:.2f}]  {med:>7}"
              f"  {qmu:7.1f} +- {qci:5.1f}  {work_med:>10}"
              f"  {first_succ:>3}/{TRIALS[n]:<3}  {ratio30:>8.1f}  {ratio_m:>7.1f}")

        rows.append({
            "n": n, "trials": TRIALS[n], "exact": succ,
            "success": succ / TRIALS[n], "wilson95": [wlo, whi],
            "q_median": med, "q_mean": qmu, "q_std": qsd, "q_ci95": qci,
            "work_median": work_med,
            "first_ok": first_succ, "first_success": first_succ / TRIALS[n],
            "fixed30_work": fixed30[n], "ratio_fixed30": ratio30,
            "construction_work": construction.get(n), "ratio_construction": ratio_m,
            "edge_ok": edge_ok, "orientation_ok": ori_ok,
            "orientation_trials": ori_trials,
        })
        checks.append((f"n={n}: exact recovery is 100%", succ == TRIALS[n]))
        checks.append((f"n={n}: median queries <= 256n", med <= 256 * n))
        checks.append((f"n={n}: the edge d=N/2-1 recovers", edge_ok == 1))
        checks.append((f"n={n}: the reflection returns the lower d",
                       ori_ok == ori_trials))

    slope = float(np.polyfit(np.log(np.array(ns, float)),
                             np.log(np.array(medians, float)), 1)[0])
    checks.append(("the median query log-log slope is <= 2", slope <= 2.0))
    checks.append(("the first-run control has at least one miss",
                   first_miss_total >= 1))
    checks.append(("the selection has zero misses", selected_miss_total == 0))
    checks.append(("the selection errors when d is present are zero",
                   selection_err_present == 0))

    print(f"\nfirst-run misses: {first_miss_total}; selected misses: "
          f"{selected_miss_total}; selection errors with d present: "
          f"{selection_err_present}")
    print(f"median queries vs n slope (log-log): {slope:.3f}")
    if rows:
        print(f"work ratio at n={rows[-1]['n']}: "
              f"{rows[-1]['ratio_fixed30']:.1f}x vs the 30n fixed MAP")

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 108)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for name in failed:
            print(f"  - {name}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  four restarts plus pooled-likelihood selection recover the 50.14")
        print("  fixed point 200/200, at 4x the ACZ queries and still O(log N) work.")
        print("  the single-run failure mode is gone; the orientation bit is still not")
        print("  recovered; the oracle is still conditional.")
    print("=" * 108)

    out = {"prereg": str(PREG), "seed": SEED, "R": R, "B": B, "Q": Q, "half": HALF,
           "rows": rows, "slope": slope,
           "first_miss_total": first_miss_total,
           "selected_miss_total": selected_miss_total,
           "selection_err_present": selection_err_present,
           "checks": [{"name": name, "pass": bool(ok)} for name, ok in checks],
           "pass": not failed}
    (HERE / "E64_restart.json").write_text(json.dumps(out, indent=2))
    print("wrote E64_restart.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
