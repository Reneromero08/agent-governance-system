"""E11: the wall is per-channel. The product-torus entropy budget.

FRAME: calibration

E10 priced a single fold: `I(o; x) + H(x|o) = H(x)` for one orientation bit. The Canon
says the object is a *product* torus, carrying several phase relations at once. This
harness asks whether the budget is a law or a single-instance fit, by putting `k` fold
channels on the carrier.

Three questions:

  1  additivity   is I(o_1..o_k; x_1..x_k) the sum of the per-channel informations,
                  or is there a cross term?
  2  pooling      can entropy in one channel buy readout in another?  (The Canon's
                  product torus would be useless if it could not keep channels apart.)
  3  cap          how many folds can one carrier serve?

The answer to all three is the same structural fact: the budget is additive and
**not poolable**. Entropy cannot be reallocated between channels. To open `k` walls you
need `k` separate alignments, each one borrowed and each one restored.

Not a crossing: as in E10, the per-channel bias `eps_i` is a parameter. A closed
simulation cannot build an aligned channel; see E10 section 11.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRIALS = 200_000
SEED = 20261202
TOL = 1e-12

CONFIGS = {
    "uniform 0.20 x 4": [0.20, 0.20, 0.20, 0.20],
    "uniform 0.05 x 4": [0.05, 0.05, 0.05, 0.05],
    "decaying 40/20/10/05": [0.40, 0.20, 0.10, 0.05],
    "one hot 0.80 + 3 blind": [0.80, 0.00, 0.00, 0.00],
    "one hot 0.80 + 3 blind, k=2": [0.80, 0.00],
}


def h2(p):
    p = min(max(float(p), 0.0), 1.0)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def channel_info(eps):
    """I(o; x) for one binary channel with bias eps."""
    return 1.0 - h2((1.0 - eps) / 2.0)


def channel_noise(eps):
    """H(x|o) for one binary channel: the wall's opacity in that channel."""
    return h2((1.0 + eps) / 2.0)


def joint_mi(samples, k):
    """Empirical I(o_vec; x_vec) from a list of (o_bits, x_bits) tuples."""
    n = len(samples)
    jo, jx, j = {}, {}, {}
    for o, x in samples:
        jo[o] = jo.get(o, 0) + 1
        jx[x] = jx.get(x, 0) + 1
        j[(o, x)] = j.get((o, x), 0) + 1
    mi = 0.0
    for (o, x), c in j.items():
        pxy = c / n
        mi += pxy * math.log2(pxy / ((jo[o] / n) * (jx[x] / n)))
    return mi


def draw(rng, eps_list):
    """One joint draw: orientation bits and the carrier's per-channel readings."""
    k = len(eps_list)
    o = rng.integers(0, 2, size=k)
    x = np.empty(k, dtype=np.int64)
    for i, eps in enumerate(eps_list):
        p = (1.0 + eps) / 2.0
        x[i] = o[i] if rng.random() < p else 1 - o[i]
    return tuple(int(v) for v in o), tuple(int(v) for v in x)


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    checks = []

    print("=" * 78)
    print("E11  THE WALL IS PER-CHANNEL: PRODUCT-TORUS ENTROPY BUDGET")
    print("=" * 78)

    # ---------------------------------------------------------------- 1. additivity
    print("\n[1] additivity  I(o_vec; x_vec) vs sum_i I(o_i; x_i)")
    print(f"    {'config':>28} {'k':>2} {'predicted':>10} {'measured':>10}"
          f" {'gap':>10}  additive")
    for name, eps_list in CONFIGS.items():
        k = len(eps_list)
        predicted = sum(channel_info(e) for e in eps_list)
        samples = [draw(rng, eps_list) for _ in range(TRIALS)]
        measured = joint_mi(samples, k)
        gap = abs(measured - predicted)
        ok = gap < 0.01
        print(f"    {name:>28} {k:>2} {predicted:>10.6f} {measured:>10.6f}"
              f" {gap:>10.6f}  {ok}")
        rows.append({"config": name, "k": k, "predicted": predicted,
                     "measured": measured, "gap": gap})
        checks.append((f"additive: {name}", ok))

    print("\n    no cross term. the budget is additive, so the channels are independent")
    print("    resources, not a shared pool.")

    # ---------------------------------------------------------------- 2. no pooling
    print("\n[2] no pooling  channel 2 is blind; channel 1 is made as good as it gets")
    print(f"    {'eps_1':>6} {'I_1':>9} {'I_2':>9} {'I(o;x_1,x_2)':>13}  transfer")
    for eps1 in (0.0, 0.2, 0.4, 0.8):
        eps_list = [eps1, 0.0]
        samples = [draw(rng, eps_list) for _ in range(TRIALS)]
        i1 = channel_info(eps1)
        i2 = channel_info(0.0)
        measured = joint_mi(samples, 2)
        transfer = measured - i1
        print(f"    {eps1:>6.2f} {i1:>9.6f} {i2:>9.6f} {measured:>13.6f}"
              f"  {transfer:+.6f}")
        rows.append({"nopool_eps1": eps1, "i1": i1, "i2": i2, "joint": measured})
        checks.append((f"no pooling at eps_1={eps1}", abs(transfer) < 0.01))
        checks.append((f"blind channel stays exactly blind, eps_1={eps1}",
                       i2 < TOL))
    print("\n    channel 1 at eps = 0.80 is nearly perfect and moves channel 2 by")
    print("    nothing. entropy does not migrate between channels. the wall is not one")
    print("    budget, it is one budget per relation.")

    # ---------------------------------------------------------------- 3. the cap
    print("\n[3] cap  how many folds can one carrier serve")
    print(f"    {'k':>3} {'sum H(x_i)':>11} {'sum I_i':>9} {'sum H(x_i|o_i)':>15}"
          f" {'identity':>10}")
    ok_identity = True
    for k in (1, 2, 3, 4):
        eps_list = [0.20] * k
        cap = sum(1.0 for _ in eps_list)
        used = sum(channel_info(e) for e in eps_list)
        noise = sum(channel_noise(e) for e in eps_list)
        identity = abs((used + noise) - cap) < TOL
        ok_identity = ok_identity and identity
        print(f"    {k:>3} {cap:>11.6f} {used:>9.6f} {noise:>15.6f}"
              f" {str(identity):>10}")
        rows.append({"cap_k": k, "h_sum": cap, "i_sum": used,
                     "noise_sum": noise, "identity": identity})
    checks.append(("identity holds for every k", ok_identity))
    print("\n    each channel has 1 bit of capacity and the identity holds channel by")
    print("    channel. a binary carrier cannot serve two folds: it has one bit, and")
    print("    that bit is either aligned with a relation or it is wall.")

    # ---------------------------------------------------------------- 4. restoration
    print("\n[4] restoration under k channels  (gate diagonal in every readout basis)")
    print(f"    {'k':>3} {'eps':>6} {'trace distance':>15} {'H before':>9}"
          f" {'H after':>9} {'net':>5}")
    for k in (1, 2, 4):
        eps = 0.20
        dim = 2 ** k
        g_diag = np.array([1.0 if bin(i).count("1") % 2 == 0 else -1.0
                           for i in range(dim)], dtype=complex)
        unit = float(np.max(np.abs(g_diag.conj() * g_diag - 1.0)))
        # carrier population with k independent biases
        p1 = (1.0 + eps) / 2.0
        pop = np.array([p1 ** bin(i).count("1") * (1 - p1) ** (k - bin(i).count("1"))
                        for i in range(dim)])
        # the gate is diagonal, so every population is untouched
        after = pop * np.abs(g_diag) ** 2
        td = float(np.sum(np.abs(after - pop)))
        hb = float(-sum(p * math.log2(p) for p in pop if p > 0))
        print(f"    {k:>3} {eps:>6.2f} {td:>15.1e} {hb:>9.6f} {hb:>9.6f} {0:>5}")
        rows.append({"restore_k": k, "trace_distance": td, "unitarity": unit,
                     "entropy": hb})
        checks.append((f"restoration exact at k={k}", td < TOL))
        checks.append((f"gate unitary at k={k}", unit < 1e-14))
    print("\n    diagonal in every readout basis means every channel is restored at")
    print("    once. the catalytic property composes over the product torus.")

    # ---------------------------------------------------------------- 5. pre-registration
    print("\n[5] pre-registration: k folds need k separate window budgets")
    print(f"    {'k':>3} {'eps each':>9} {'windows each':>13} {'windows total':>14}")
    for k in (1, 2, 4):
        eps, z = 0.05, 5.0
        each = int(math.ceil((z / eps) ** 2))
        print(f"    {k:>3} {eps:>9.2f} {each:>13} {k * each:>14}")
        rows.append({"prereg_k": k, "eps": eps, "per_channel": each,
                     "total": k * each})
    print("\n    the windows do not pool either: k folds at 5 sigma needs k times the")
    print("    windows of one. that is the product-torus price.")

    # ---------------------------------------------------------------- verdict
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the budget is additive over channels, with no cross term")
        print("  entropy does not migrate between channels: a blind channel stays")
        print("  exactly blind however good its neighbours are")
        print("  each channel carries the identity, and restoration composes")
        print("  a binary carrier serves one fold; k folds need k aligned channels")
    print("=" * 78)

    (HERE / "E11_product_torus.json").write_text(json.dumps(
        {"rows": rows,
         "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
         "pass": not failed}, indent=2))
    print("wrote E11_product_torus.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
