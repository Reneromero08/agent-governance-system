"""E117: the eigenbasis product form and the r-sum observable.

FRAME: readout

OFF-FRAME: this measures the compression wall. It resolves the size of the exact
representation and the cost of the observable; it is not a forward bridge.

The E116 work state after q measurements is exactly a product of q factors in the
eigenbasis |u_c>:

    alpha(c) = prod_{j<q} (1 + (-1)^b_j exp(i theta_j) exp(2 pi i 2^(t-1-j) c / r))

so the state has an O(q) description. Every measurement probability is the r-point
Fourier sum

    p0 = (1 + Re(exp(i theta_q) sum_c |alpha(c)|^2 exp(2 pi i 2^(t-1-q) c / r))) / 2,

whose character expansion has M_q = r / gcd(2^(t-q), r) reachable residues. E117 measures
both: the product form against the dense state, and the observable against the dense p0.

PREREG: goals/PREREG_E117_PRODUCT_FORM.md
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from sympy import n_order

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E117_PRODUCT_FORM.md"

CASES = [(21, 2), (33, 2), (100003, 2)]


def run_case(N: int, a: int, seed: int) -> dict:
    r = int(n_order(a, N))
    w = N.bit_length()
    t = 2 * w
    dw = 1 << w
    orb = np.empty(r, dtype=np.int64)
    v = 1
    for j in range(r):
        orb[j] = v
        v = (v * a) % N
    idx = np.arange(dw, dtype=np.int64)
    rng = np.random.default_rng(seed)
    psi = np.zeros(2 * dw, dtype=np.complex128)
    psi[1 % dw] = 1.0
    bits: list[int] = []
    thetas: list[float] = []
    alpha = np.ones(r, dtype=complex) / math.sqrt(r)
    rows = []
    for q in range(t):
        pk = t - 1 - q
        power = pow(a, 1 << pk, N)
        perm = (power * idx) % N
        perm[N:] = idx[N:]
        th = -math.pi * sum(bits[qp] * (2.0 ** (-(q - qp))) for qp in range(q))
        # p0 from the eigenbasis product state, before the step
        if q > 0:
            freq = (pow(2, pk, r) * np.arange(r)) % r
            overlap = np.sum((np.abs(alpha) ** 2) * np.exp(2j * np.pi * freq / r))
            p0_pred = 0.5 * (1.0 + float(np.real(np.exp(1j * th) * overlap)))
        else:
            p0_pred = float("nan")
        low = psi[:dw]
        high = psi[dw:]
        psi = np.concatenate([low + high, low - high]) / math.sqrt(2.0)
        low = psi[:dw]
        high = psi[dw:]
        out = low.copy()
        out[perm] = high
        psi = np.concatenate([low, out])
        psi[dw:] *= np.exp(1j * th)
        low = psi[:dw]
        high = psi[dw:]
        psi = np.concatenate([low + high, low - high]) / math.sqrt(2.0)
        p0 = float(np.sum(np.abs(psi[:dw]) ** 2))
        bit = 0 if rng.random() < p0 else 1
        kept = psi[:dw] if bit == 0 else psi[dw:]
        kept = kept / math.sqrt(p0 if bit == 0 else 1.0 - p0)
        psi = np.concatenate([kept, np.zeros(dw, dtype=complex)])
        bits.append(bit)
        thetas.append(th)
        # eigenbasis of the collapsed state
        alpha = np.fft.ifft(psi[orb]) * math.sqrt(r)
        alpha /= np.linalg.norm(alpha)
        prod = np.ones(r, dtype=complex)
        for j in range(q + 1):
            ph = np.exp(2j * np.pi * ((pow(2, t - 1 - j, r) * np.arange(r)) % r) / r)
            prod *= 1.0 + ((-1) ** bits[j]) * np.exp(1j * thetas[j]) * ph
        prod /= np.linalg.norm(prod)
        err = float(np.max(np.abs(alpha - prod)))
        support = int(np.count_nonzero(np.abs(psi[:dw]) > 1e-14))
        sig = int(np.count_nonzero(np.abs(alpha) ** 2 > 1e-6))
        gg = math.gcd(1 << (t - q), r) if q < t else r
        mq = r // gg
        rows.append({"q": q, "bit": bit, "p0": p0, "p0_pred": p0_pred,
                     "p0_err": abs(p0 - p0_pred) if q else 0.0,
                     "support": support, "sig": sig, "prod_err": err,
                     "min_basis": min(support, sig), "M": mq})
    return {"N": N, "a": a, "r": r, "w": w, "t": t, "rows": rows}


def main() -> int:
    print("=" * 100)
    print("E117  THE EIGENBASIS PRODUCT FORM AND THE r-SUM OBSERVABLE")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    out_rows = []
    for N, a in CASES:
        t0 = time.time()
        res = run_case(N, a, 11700 + N)
        dt = time.time() - t0
        rows = res["rows"]
        max_err = max(r["prod_err"] for r in rows)
        max_p0 = max(r["p0_err"] for r in rows)
        peak = max(r["min_basis"] for r in rows)
        final = rows[-1]
        out_rows.append({"N": N, "a": a, "r": res["r"], "w": res["w"],
                         "t": res["t"], "max_prod_err": max_err,
                         "max_p0_err": max_p0, "peak_min_basis": peak,
                         "sqrt_r": math.sqrt(res["r"]),
                         "final_support": final["support"],
                         "final_sig": final["sig"],
                         "final_M": final["M"], "time_s": dt})
        print(f"N={N} a={a} r={res['r']} w={res['w']} t={res['t']} "
              f"prod_err={max_err:.2e} p0_err={max_p0:.2e} "
              f"peak_min_basis={peak} sqrt_r={math.sqrt(res['r']):.1f} "
              f"final_support={final['support']} final_sig={final['sig']} "
              f"final_M={final['M']} time={dt:.1f}s")
        for r in rows[:: max(1, len(rows) // 6)]:
            print(f"    q={r['q']:2d} support={r['support']:6d} sig={r['sig']:6d} "
                  f"min={r['min_basis']:6d} M={r['M']:6d} prod_err={r['prod_err']:.1e}")

    checks = []
    checks.append(("C1 the eigenbasis product form is exact (max err < 1e-9)",
                   all(r["max_prod_err"] < 1e-9 for r in out_rows)))
    checks.append(("C2 the r-sum p0 matches the dense p0 (max err < 1e-9)",
                   all(r["max_p0_err"] < 1e-9 for r in out_rows)))
    checks.append(("C3 the orbit support reaches r",
                   all(r["final_support"] >= r["r"] for r in out_rows)))
    checks.append(("C4 the r-sum has M > r/4 at the final step",
                   all(r["final_M"] > r["r"] // 4 for r in out_rows)))
    checks.append(("C5 the large case M exceeds w^2 (no poly(w) observable)",
                   all(r["final_M"] > r["w"] ** 2 for r in out_rows if r["N"] == 100003)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "rows": out_rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E117_product_form.json").write_text(json.dumps(out, indent=2))
    print("wrote E117_product_form.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
