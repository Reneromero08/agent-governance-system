"""Numeric check for the readout-boundary visibility model.

FRAME: calibration

N = 101, d = 25, k = 0, k' = 1. The observable A has outcomes +1, -1, 0 with
P(+1) = (1+s)/N, P(-1) = (1-s)/N, P(0) = 1 - 2/N, so E[A] = 2s/N and
Var(A) = 2/N - 4s^2/N^2.

Two noise models:
  matched variance   B has mean 0 and Var(B) = Var(A) = Theta(1/N)
  unit variance      B has mean 0 and Var(B) = 1

The predicted m is z^2 Var / bias^2 with bias = eta * 2s/N. The script also simulates the
matched-variance mixture at eta = 0.5 to confirm the variance formula.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N, D, K, KP = 101, 25, 0, 1
Z = 1.96
ETAS = (1.0, 0.5, 0.1, 0.01)
TRIALS = 2000
M = 20000


def main():
    s = math.sin(2 * math.pi * (K - KP) * D / N)
    var_a = 2 / N - 4 * s * s / (N * N)
    bias_unit = 2 * s / N
    print(f"N={N} d={D} s={s:.6f} Var(A)={var_a:.6e} E[A]={bias_unit:.6e}")
    print(f"\n{'eta':>5} {'m matched':>14} {'m unit':>14} {'ratio':>8}")
    rows = []
    for eta in ETAS:
        bias = eta * bias_unit
        var_matched = eta * var_a + (1 - eta) * var_a
        var_unit = eta * eta * var_a + (1 - eta) ** 2 * 1.0
        m_matched = Z * Z * var_matched / (bias * bias) if bias else float("inf")
        m_unit = Z * Z * var_unit / (bias * bias) if bias else float("inf")
        ratio = m_unit / m_matched if m_matched else float("inf")
        rows.append({"eta": eta, "m_matched": m_matched, "m_unit": m_unit,
                     "ratio": ratio})
        print(f"{eta:>5.2f} {m_matched:>14.3e} {m_unit:>14.3e} {ratio:>8.2f}")

    # simulate the matched-variance mixture at eta = 0.5
    rng = np.random.default_rng(20261201)
    eta = 0.5
    p_plus, p_minus = (1 + s) / N, (1 - s) / N
    means = []
    for _ in range(TRIALS):
        comp = rng.random(M) < eta
        a = rng.choice([1.0, -1.0, 0.0], size=M, p=[p_plus, p_minus, 1 - 2 / N])
        b = rng.choice([1.0, -1.0, 0.0], size=M,
                       p=[1 / N, 1 / N, 1 - 2 / N])
        x = np.where(comp, a, b)
        means.append(x.mean())
    empirical_se = float(np.std(means, ddof=1))
    predicted_var = eta * var_a + (1 - eta) * var_a + eta * (1 - eta) * bias_unit ** 2
    predicted_se = math.sqrt(predicted_var / M)
    ok = abs(empirical_se - predicted_se) / predicted_se < 0.05
    print(f"\nmixture at eta=0.5: empirical SE {empirical_se:.6e}, "
          f"predicted {predicted_se:.6e}, {'OK' if ok else 'MISMATCH'}")

    out = {"N": N, "d": D, "s": s, "var_a": var_a, "rows": rows,
           "sim_eta": eta, "empirical_se": empirical_se,
           "predicted_se": predicted_se, "pass": bool(ok)}
    (HERE / "READOUT_BOUNDARY_check.json").write_text(json.dumps(out, indent=2))
    print("wrote READOUT_BOUNDARY_check.json")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
