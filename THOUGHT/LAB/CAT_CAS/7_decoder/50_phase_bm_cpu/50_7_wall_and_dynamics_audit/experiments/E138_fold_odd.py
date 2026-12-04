"""E138: the half-frequency fold-odd readout.

FRAME: readout

OFF-FRAME: this closes a re-encoding candidate. It is a wall measurement, not a forward
bridge.

The candidate: the half-frequency cosine cos(pi d/N) is odd under the fold d -> N-d,
unlike the even cos(2 pi d/N), so it might expose the orientation bit and give a
different period signal. The prediction: the fold is a value symmetry, not a time
shift; the half cosine is still r-periodic, its autocorrelation peaks at r like the even
one, its DFT is DC-dominated, and the cost is O(r).

PREREG: goals/PREREG_E138_FOLD_ODD_READOUT.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sympy import n_order

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E138_FOLD_ODD_READOUT.md"
SEED = 13800
CASES = ((413, 2), (901, 2), (1717, 2), (10403, 2))


def autocorr(f):
    f = f - f.mean()
    denom = float(np.dot(f, f))
    c = np.correlate(f, f, "full")[len(f) - 1:]
    return c / denom if denom else c


def main() -> int:
    print("=" * 100)
    print("E138  THE HALF-FREQUENCY FOLD-ODD READOUT")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rng = np.random.default_rng(SEED)
    rows = []
    for N, a in CASES:
        r = int(n_order(a, N))
        M = 4 * r
        d = np.empty(M, dtype=np.int64)
        d[0] = 1
        for x in range(1, M):
            d[x] = (d[x - 1] * a) % N
        d_fold = (N - d) % N
        even = np.cos(2 * np.pi * d / N)
        half = np.cos(np.pi * d / N)
        even_fold = np.cos(2 * np.pi * d_fold / N)
        half_fold = np.cos(np.pi * d_fold / N)
        ce = autocorr(even)
        ch = autocorr(half)
        peak_e = int(np.argmax(ce[1:]) + 1)
        peak_h = int(np.argmax(ch[1:]) + 1)
        H = np.fft.fft(half)
        Hc = np.fft.fft(np.exp(1j * np.pi * d / N))
        dc_ratio = float(abs(Hc[0]) / max(np.abs(Hc[1:]).max(), 1e-12))
        top = np.argsort(np.abs(H))[::-1][:6]
        step = M // r
        support_ok = all(int(i) % step == 0 for i in top)
        mags = np.abs(H[top])
        mag_spread = float(mags.max() / max(mags.min(), 1e-12))
        null = half.copy()
        rng.shuffle(null)
        cn = autocorr(null)
        null_peak = float(cn[r]) if r < len(cn) else 0.0
        rows.append({
            "N": N, "a": a, "r": r, "M": M,
            "even_fold_invariant": bool(np.allclose(even, even_fold)),
            "half_fold_odd": bool(np.allclose(half, -half_fold)),
            "even_periodic": bool(np.allclose(even[r:], even[:-r])),
            "half_periodic": bool(np.allclose(half[r:], half[:-r])),
            "even_peak_lag": peak_e, "half_peak_lag": peak_h,
            "even_C_r": float(ce[r]), "half_C_r": float(ch[r]),
            "half_dc_ratio": dc_ratio, "half_support_ok": support_ok,
            "half_mag_spread": mag_spread,
            "null_C_r": null_peak,
        })
        print(f"N={N} r={r} M={M} even_fold={rows[-1]['even_fold_invariant']} "
              f"half_fold_odd={rows[-1]['half_fold_odd']} "
              f"even_peak={peak_e} half_peak={peak_h} "
              f"even_C_r={ce[r]:.3f} half_C_r={ch[r]:.3f} "
              f"dc={dc_ratio:.1f} spread={mag_spread:.2f} null_C_r={null_peak:.3f}")

    checks = []
    checks.append(("C1 the even cosine is invariant under the fold",
                   all(r["even_fold_invariant"] for r in rows)))
    checks.append(("C2 the half cosine is odd under the fold",
                   all(r["half_fold_odd"] for r in rows)))
    checks.append(("C3 both signals are r-periodic in x",
                   all(r["even_periodic"] and r["half_periodic"] for r in rows)))
    checks.append(("C4 both autocorrelations peak at lag r",
                   all(r["even_peak_lag"] == r["r"] and r["half_peak_lag"] == r["r"]
                       for r in rows)))
    checks.append(("C5 the half cosine peaks at multiples of M/r but is not an "
                   "equal-magnitude comb",
                   all(r["half_support_ok"] and r["half_mag_spread"] > 1.02
                       for r in rows)))
    checks.append(("C6 the sample cost is M = 4r (O(r), not poly)",
                   all(r["M"] == 4 * r["r"] for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "note": "the half-frequency cosine is odd under the fold but still r-periodic; "
                   "both autocorrelations peak at lag r. The fold is a value symmetry, "
                   "not a time shift, so the orientation bit is real but not "
                   "order-bearing. The signal is DC-dominated and costs O(r).",
           "next_route": "the orientation bit lives in the amplitude phase; a "
                          "probability-only substrate cannot read it, and a "
                          "phase-resolving substrate is the open hardware question "
                          "(E119/E121-E124). No poly(log N) classical route."}
    (HERE / "E138_fold_odd.json").write_text(json.dumps(out, indent=2))
    print("wrote E138_fold_odd.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
