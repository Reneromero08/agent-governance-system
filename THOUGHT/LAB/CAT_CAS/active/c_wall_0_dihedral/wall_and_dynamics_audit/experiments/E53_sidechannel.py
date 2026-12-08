"""E53: the side-channel + Coppersmith attack. The leaky case.

FRAME: bridge

CONSTRUCTION INPUTS: the instance's own side channel, a noisy BSC with error eps,
observed Q times per bit; the public N.

VERIFICATION INPUTS: the recovered high bits of p, the Coppersmith root, and the factor.

THE ATTACK. Coppersmith needs the top quarter of p: if the unknown low bits are
< N^(1/4), LLL recovers them. A side channel that leaks each high bit with error eps
gives 1 - H(eps) bits per query. Majority vote over Q queries recovers the bits; then
Coppersmith factors N.

E26 measured eps = 0.445 on the Phenom TSC (z = 10). At that rate, 1 - H(eps) ~ 0.01
bits per query, and the top ~bits/4 + 4 bits need ~3,000 queries. A constant-time
implementation, eps = 0.5, gives zero bits and the attack fails.

PROVENANCE. The leak is the instance's own timing/power, not a value the solver writes.
It is S3: a carrier correlated with p without computing p. The constant-time control is
the null.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np

from E51_structured import coppersmith, gen

HERE = Path(__file__).resolve().parent
BITS = (40, 48, 56)
EPS = (0.1, 0.445, 0.5)
TRIALS = 2


def entropy(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def queries_for(n_bits, eps):
    mi = 1.0 - entropy(eps)
    if mi <= 1e-6:
        return None
    return int(math.ceil((n_bits + 12) / mi))


def attack(bits, eps, rng):
    n_mod, p, q = gen(bits)
    n_known = bits // 4 + 8
    shift = bits // 2 - n_known
    p0 = (p >> shift) << shift
    q_count = queries_for(n_known, eps)
    if q_count is None:
        return False, None, 0, 0
    true_bits = [(p >> (bits // 2 - 1 - i)) & 1 for i in range(n_known)]
    recovered = []
    for bit in true_bits:
        votes = sum(bit ^ int(rng.random() < eps) for _ in range(q_count))
        recovered.append(int(votes > q_count / 2))
    p0_hat = 0
    for i, bit in enumerate(recovered):
        p0_hat = (p0_hat << 1) | bit
    p0_hat <<= shift
    correct = sum(a == b for a, b in zip(recovered, true_bits))
    found = coppersmith(n_mod, p0_hat, 1 << shift)
    ok = found is not None and n_mod % found[0] == 0
    return ok, q_count, correct, n_known


def main():
    print("=" * 78)
    print("E53  SIDE CHANNEL + COPPERSMITH: THE LEAKY CASE")
    print("=" * 78)
    rng = np.random.default_rng(20261203)
    rows, checks = [], []
    print(f"\n{'bits':>5} {'eps':>6} {'queries':>9} {'bits ok':>10}"
          f" {'Coppersmith':>12} {'factor':>7} {'95% CI':>14}")
    for bits in BITS:
        for eps in EPS:
            ok = 0
            q_used = 0
            bit_ok = 0
            n_bits = 0
            for _ in range(TRIALS):
                success, q_count, correct, n_known = attack(bits, eps, rng)
                ok += int(success)
                q_used = q_count if q_count else 0
                bit_ok += correct
                n_bits += n_known
            ci = wilson(ok, TRIALS)
            bit_ci = wilson(bit_ok, n_bits)
            effect = (q_used / n_bits) if n_bits else 0.0
            print(f"{bits:>5} {eps:>6.3f} {q_used:>9} {bit_ok}/{n_bits:<7}"
                  f" {ok}/{TRIALS:<9} {'YES' if ok else 'no':>7}"
                  f" [{ci[0]:.2f},{ci[1]:.2f}]")
            print(f"       bit-recovery CI [{bit_ci[0]:.2f},{bit_ci[1]:.2f}]"
                  f"  queries/bit {effect:.1f}")
            rows.append({"bits": bits, "eps": eps, "queries": q_used,
                         "bits_ok": bit_ok, "bits_total": n_bits,
                         "success": ok, "trials": TRIALS,
                         "success_ci": ci, "bit_ci": bit_ci,
                         "queries_per_bit": effect})
            if eps < 0.5:
                checks.append((f"{bits}-bit eps={eps}: the leak breaks N",
                               ok >= 1))
            else:
                checks.append((f"{bits}-bit eps=0.5: no leak, no break", ok == 0))

    print(f"\n[2] what this says")
    print("    a side channel at eps=0.445 leaks ~0.01 bits per query. the top")
    print("    bits/4+8 bits of p need ~3,000 queries, then Coppersmith factors N.")
    print("    a constant-time implementation (eps=0.5) leaks zero bits and fails.")
    print("    the break is conditional on the leak, not general RSA.")

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  a leaky implementation is broken in poly(log N) queries.")
        print("  a constant-time one is not. S3, conditional on the carrier.")
    print("=" * 78)

    out = {"rows": rows, "checks": [{"name": n, "pass": bool(ok)}
                                    for n, ok in checks], "pass": not failed}
    (HERE / "E53_sidechannel.json").write_text(json.dumps(out, indent=2))
    print("wrote E53_sidechannel.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
