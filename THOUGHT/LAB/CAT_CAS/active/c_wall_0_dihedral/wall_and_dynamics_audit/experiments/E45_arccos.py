"""E45: the arccos construction. Does the even data contain d, and at what precision?

FRAME: bridge

CONSTRUCTION INPUTS: N, d in [1, N/2], the public cosine c = cos(2 pi d / N).

VERIFICATION INPUTS: the inversion d_hat = round(arccos(c) * N / (2 pi)), the success
rate vs noise sigma, and the sigma needed for 90 per cent success.

THE CLAIM UNDER TEST. 50.14 says the selecting bit is information-absent: the even data
fixes {d, N-d} and nothing more. That is true for the SIGN at fixed precision. But the
public range [1, N/2) is a prior that picks one of the two preimages. So the even data
plus the prior may contain d, at a precision cost. This experiment measures that cost.

THE INVERSION. c = cos(2 pi d / N), so d = arccos(c) * N / (2 pi) for d in [0, N/2].
Near d = N/2 the derivative vanishes and the inversion is quadratic in the error, so the
worst case dominates: sigma ~ (2 pi / N)^2, samples m ~ 1/sigma^2 ~ N^4.

If m ~ N^4, the arccos route is worse than the 20.x scanner (O(sqrt N)) and far worse
than poly(log N). The even data contains d, but not cheaply.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NS = (15, 21, 33, 35, 65, 77)
SIGMAS = np.logspace(-1, -7, 25)
TRIALS = 200


def wilson(k, n, z=1.96):
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def success_rate(n_mod, sigma, rng):
    ds = np.arange(1, n_mod // 2 + 1)
    ok = 0
    total = 0
    for d in ds:
        c = math.cos(2 * math.pi * d / n_mod)
        noisy = np.clip(c + sigma * rng.standard_normal(TRIALS), -1.0, 1.0)
        est = np.round(np.arccos(noisy) * n_mod / (2 * math.pi))
        ok += int(np.sum(est == d))
        total += TRIALS
    return ok / total, ok, total


def main():
    print("=" * 78)
    print("E45  THE ARCCOS CONSTRUCTION: PRECISION COST OF THE EVEN DATA")
    print("=" * 78)
    rng = np.random.default_rng(20261201)
    rows, checks = [], []
    print(f"\n{'N':>4} {'sigma_90':>10} {'samples m':>12} {'m/N^4':>8}"
          f" {'scanner sqrtN':>14}")
    for n_mod in NS:
        sigma_90 = None
        rate_90 = None
        ci_90 = None
        for sigma in SIGMAS:
            rate, ok, total = success_rate(n_mod, sigma, rng)
            if rate >= 0.9:
                sigma_90 = sigma
                rate_90 = rate
                ci_90 = wilson(ok, total)
                break
        m = 1.0 / (sigma_90 ** 2) if sigma_90 else float("inf")
        print(f"{n_mod:>4} {sigma_90:>10.2e} {m:>12.1f}"
              f" {m / n_mod**4:>8.3f} {math.sqrt(n_mod):>14.1f}")
        rows.append({"N": n_mod, "sigma_90": sigma_90, "samples": m,
                     "m_over_N4": m / n_mod**4, "scanner": math.sqrt(n_mod),
                     "rate_90": rate_90, "rate_ci": ci_90})
        checks.append((f"N={n_mod}: sigma_90 is finite", sigma_90 is not None))

    x = np.log([r["N"] for r in rows])
    y = np.log([r["samples"] for r in rows])
    coef, cov = np.polyfit(x, y, 1, cov=True)
    slope = float(coef[0])
    se = float(np.sqrt(cov[0, 0]))
    print(f"\n[2] scaling")
    print(f"    log(samples) vs log(N)   slope {slope:.2f} +- {se:.2f}"
          f"   95% CI [{slope - 1.96 * se:.2f}, {slope + 1.96 * se:.2f}]")
    print(f"    worst-case bound (d=N/2) N^4; measured average N^{slope:.1f}")
    effect = [r["samples"] / r["scanner"] for r in rows]
    print(f"    effect size, samples/scanner  {min(effect):.0f}x to {max(effect):.0f}x")
    print(f"    success-rate CI at sigma_90   {rows[-1]['rate_ci']}")
    print(f"    scanner at the same N    ~sqrt(N)")
    checks.append(("the precision cost grows faster than sqrt(N)", slope > 1.0))
    checks.append(("the arccos route is worse than the scanner at N=77",
                   rows[-1]["samples"] > rows[-1]["scanner"]))

    print(f"\n[3] what this says")
    print("    the even data does contain d, given the public range prior. the")
    print("    50.14 'information-absent' claim is a statement about the sign at")
    print("    fixed precision, not an absolute absence. but the precision cost is")
    print(f"    N^{slope:.1f} samples, worse than the 20.x scanner's sqrt(N). so")
    print("    the wall is a precision wall for this route, and it does not give")
    print("    poly(log N).")

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print(f"  even data + range prior recovers d, at N^{slope:.1f} samples.")
        print("  scanner: sqrt(N). quantum QPE: poly(log N), consumptive.")
    print("=" * 78)

    out = {"rows": rows, "slope": slope, "slope_se": se,
           "slope_ci": [slope - 1.96 * se, slope + 1.96 * se],
           "slope_std": se, "effect": effect,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E45_arccos.json").write_text(json.dumps(out, indent=2))
    print("wrote E45_arccos.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
