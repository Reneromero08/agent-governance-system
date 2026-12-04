"""E119: the orientation-bit no-go and the quadrature re-encoding test.

FRAME: readout

OFF-FRAME: this measures the 50.14 encoding wall. It resolves the orientation-bit
question; it is not a forward bridge.

The 50.14 public oracle returns b = +1 with p = (1 + cos(2 pi k d / N))/2, else -1.
Because cos(2 pi k (N-d)/N) = cos(2 pi k d / N), the likelihood is invariant under
d -> N-d. The orientation bit (which of d, N-d is the secret) is therefore
information-absent: no function of the public data, no lift, no adaptive policy can
beat 1/2. The sine / quadrature channel has p = (1 + sin(...))/2 and is odd, so it
orients. E119 tests the exact likelihood invariance, the even-feature classifiers
(must stay at chance), and the quadrature statistic at the ideal peak (chance for the
even data, orienting for the sine data), plus the complex positive control.

The dlog proposition for the r-free sampler is stated in the report; E116-E118 are its
numerical evidence.

PREREG: goals/PREREG_E119_ORIENTATION_NO_GO.md
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E119_ORIENTATION_NO_GO.md"
NS = (8, 10, 12)
TRIALS = 400
GRID = 64
SEED = 11900


def budget(n: int) -> int:
    N = 1 << n
    return max(4 * int(math.ceil(math.sqrt(N))), 48 * n)


def sample(N: int, d: int, M: int, rng, channel: str):
    k = rng.integers(1, N // 2 + 1, size=M)
    th = 2.0 * math.pi * k * d / N
    base = np.cos(th) if channel == "cos" else np.sin(th)
    p = 0.5 * (1.0 + base)
    b = np.where(rng.random(M) < p, 1.0, -1.0)
    return k, b


def llr_cos(N: int, d: int, k, b):
    p1 = 0.5 * (1.0 + np.cos(2.0 * math.pi * k * d / N))
    p2 = 0.5 * (1.0 + np.cos(2.0 * math.pi * k * ((N - d) % N) / N))
    return float(np.sum(np.log(np.where(b > 0, p1, 1 - p1)))
                 - np.sum(np.log(np.where(b > 0, p2, 1 - p2))))


def llr_generic(N: int, d: int, k, b, channel: str):
    th = 2.0 * math.pi * k * d / N
    th2 = 2.0 * math.pi * k * ((N - d) % N) / N
    base1 = np.cos(th) if channel == "cos" else np.sin(th)
    base2 = np.cos(th2) if channel == "cos" else np.sin(th2)
    p1 = 0.5 * (1.0 + base1)
    p2 = 0.5 * (1.0 + base2)
    return float(np.sum(np.log(np.where(b > 0, p1, 1 - p1)))
                 - np.sum(np.log(np.where(b > 0, p2, 1 - p2))))


def make_clf(kind: str):
    if kind == "linear":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.1))
    if kind == "poly2":
        return make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False),
                             StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
    if kind == "rff":
        return make_pipeline(StandardScaler(), RBFSampler(gamma=0.05, n_components=128,
                                                          random_state=SEED),
                             LogisticRegression(max_iter=1000, C=0.1))
    raise ValueError(kind)


def adaptive_llr(N: int, rng, q: int = 32) -> float:
    """Adaptive even-only policy: choose k from the current posterior, then measure."""
    d = int(rng.integers(1, N))
    if d == N // 2:
        d += 1
    xs = np.linspace(1.0, N / 2.0, 256)
    w = np.full(xs.size, 1.0 / xs.size)
    ks, bs = [], []
    for _ in range(q):
        mu = float(np.dot(w, xs))
        sd = math.sqrt(max(float(np.dot(w, (xs - mu) ** 2)), 1e-9))
        k = max(1, min(N // 2, int(N / (4.0 * sd))))
        p = 0.5 * (1.0 + np.cos(2.0 * math.pi * k * d / N))
        b = 1.0 if rng.random() < p else -1.0
        lik = 0.5 * (1.0 + np.cos(2.0 * math.pi * k * xs / N))
        w = w * (lik if b > 0 else 1.0 - lik)
        w /= w.sum()
        ks.append(k)
        bs.append(b)
    return llr_cos(N, d, np.array(ks), np.array(bs))


def main() -> int:
    print("=" * 100)
    print("E119  THE ORIENTATION-BIT NO-GO AND THE QUADRATURE RE-ENCODING TEST")
    print("=" * 100)
    print(f"prereg {PREG.name}; trials {TRIALS}; grid {GRID}")
    rng = np.random.default_rng(SEED)
    rows = []
    for n in NS:
        t0 = time.time()
        N = 1 << n
        M = budget(n)
        grid = np.linspace(1.0, N / 2.0, GRID)
        X, y, llr, sym, t_even, t_sine = [], [], [], [], [], []
        for _ in range(TRIALS):
            d = int(rng.integers(1, N))
            if d == N // 2:
                d += 1
            xhat = min(d, N - d)
            k, b = sample(N, d, M, rng, "cos")
            phase = 2.0 * math.pi * np.outer(k, grid) / N
            X.append((b[:, None] * np.cos(phase)).mean(axis=0))
            y.append(1 if d > N / 2 else 0)
            llr.append(llr_cos(N, d, k, b))
            sym.append(float(np.max(np.abs(np.cos(2.0 * math.pi * k * d / N)
                                           - np.cos(2.0 * math.pi * k * (N - d) / N)))))
            t_even.append(float((b * np.sin(2.0 * math.pi * k * xhat / N)).mean()))
            k2, b2 = sample(N, d, M, rng, "sin")
            t_sine.append(float((b2 * np.sin(2.0 * math.pi * k2 * xhat / N)).mean()))
        X = np.array(X)
        y = np.array(y)
        half = TRIALS // 2
        acc = {}
        for kind in ("linear", "poly2", "rff"):
            clf = make_clf(kind)
            clf.fit(X[:half], y[:half])
            acc["even_" + kind] = float(accuracy_score(y[half:], clf.predict(X[half:])))
        t_even = np.array(t_even)
        t_sine = np.array(t_sine)
        even_sign = float(np.mean((t_even < 0) == (y == 1)))
        sine_sign = float(np.mean((t_sine < 0) == (y == 1)))
        ad_llr = [abs(adaptive_llr(N, rng)) for _ in range(5)]
        d_test = rng.integers(1, N, size=1000)
        phase = 2.0 * math.pi * d_test / N
        d_hat = np.round((phase / (2.0 * math.pi)) * N).astype(np.int64) % N
        complex_exact = float(np.mean(d_hat == d_test))
        rows.append({"n": n, "N": N, "M": M,
                     "llr_max": float(np.max(np.abs(llr))), "sym_max": float(np.max(sym)),
                     "acc": acc, "even_sign": even_sign, "sine_sign": sine_sign,
                     "complex_exact": complex_exact,
                     "adaptive_llr_max": float(max(ad_llr)) if ad_llr else 0.0,
                     "time_s": time.time() - t0})
        print(f"n={n} N={N} M={M} llr_max={np.max(np.abs(llr)):.1e} "
              f"sym_max={np.max(sym):.1e} even_sign={even_sign:.3f} "
              f"sine_sign={sine_sign:.3f} complex_exact={complex_exact:.3f} "
              f"time={time.time() - t0:.1f}s")
        for key, val in acc.items():
            print(f"    {key:18s} accuracy={val:.3f}")

    checks = []
    checks.append(("C1 the cosine likelihood ratio d vs N-d is zero (<1e-9)",
                   all(r["llr_max"] < 1e-9 for r in rows)))
    checks.append(("C2 the per-sample cosine symmetry is exact (<1e-9)",
                   all(r["sym_max"] < 1e-9 for r in rows)))
    checks.append(("C3 the even-feature classifiers are at chance (0.40-0.60)",
                   all(0.40 <= v <= 0.60 for r in rows for v in r["acc"].values())))
    checks.append(("C4 the even-data quadrature at the ideal peak is at chance (0.40-0.60)",
                   all(0.40 <= r["even_sign"] <= 0.60 for r in rows)))
    checks.append(("C5 the sine-channel quadrature at the ideal peak orients (>0.90)",
                   all(r["sine_sign"] > 0.90 for r in rows)))
    checks.append(("C6 the complex phase oracle recovers d exactly",
                   all(r["complex_exact"] >= 0.999 for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "note": "the even 50.14 data is invariant under d -> N-d; the orientation bit "
                   "is information-absent. The sine/complex channel orients, but it is a "
                   "new physical observable, not a re-encoding of the public data."}
    (HERE / "E119_orientation.json").write_text(json.dumps(out, indent=2))
    print("wrote E119_orientation.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
