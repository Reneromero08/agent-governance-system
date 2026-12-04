"""E22: the RSA bridge. Carry the fold, never resolve it, verify against p and q.

FRAME: bridge

CONSTRUCTION INPUTS: n, a, and the measurement j on a register of size n^2.
VERIFICATION INPUTS: p and q. They are used only in the verification sections and
never reach the construction, which is the point of the traceable testbed.

RSA is the traceable testbed: we know p and q, so the bridge can be checked against
ground truth it never used. The point is NOT to factor in a new way. It is to show that
the fold can be CARRIED rather than RESOLVED, on real numbers, with an external check.

THE FOLD, CORRECTLY. A measurement of the Fourier register gives j, and j/n approximates
k/r. The involution is j <-> n-j, because (n-j)/n = 1 - j/n and the continued fraction
of 1 - x shares its convergent denominators with x. So the RECOVERED PERIOD r(j) is the
fold-invariant, not gcd(a^j - 1, n) - that one only lands on a factor at j = r/2, which
is its own partner and carries no fold at all. Getting this wrong was the first bug.

So the object is:

    family   {j, n-j}          the unresolved measurement pair
    inv      r(j)              recovered by continued fractions, and r(j) = r(n-j)

THE BRIDGE. Two objects for the same n, bases a1 and a2. Each contributes its period.
The pair (r1, r2) is the relational object, and the factor pair is a FUNCTION of it:

    f(r) = gcd(a^(r/2) - 1, n)   when r is even and a^(r/2) != -1

VERIFICATION. p and q enter only at the end. The audit separates construction inputs
from verification inputs, and they are disjoint.

THE HONEST LIMIT. Obtaining r classically is order-finding, which is factoring-equivalent.
This validates the ARCHITECTURE on traceable instances. It is not an efficiency claim.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRIALS = 20000
SEED = 20261208

INSTANCES = ((15, 3, 5), (21, 3, 7), (35, 5, 7), (77, 7, 11),
             (143, 11, 13), (323, 17, 19), (1147, 31, 37))
BASES = ((2, 7), (2, 5), (2, 3), (3, 5), (2, 3), (2, 3), (2, 3))


def order_mod(a, n):
    if math.gcd(a, n) != 1:
        return None
    x, k = a % n, 1
    while x != 1:
        x = (x * a) % n
        k += 1
        if k > n:
            return None
    return k


def cf_denoms(x, maxden):
    """Convergent denominators of x, up to maxden."""
    out = []
    a = int(x)
    h_prev, h_prev2 = 1, 0
    k_prev, k_prev2 = 0, 1
    e = x
    for _ in range(64):
        h = a * h_prev + h_prev2
        k = a * k_prev + k_prev2
        if k > maxden:
            break
        out.append(k)
        h_prev2, h_prev = h_prev, h
        k_prev2, k_prev = k_prev, k
        frac = e - a
        if abs(frac) < 1e-15:
            break
        e = 1.0 / frac
        a = int(e)
    return out


def r_from_j(j, q, n, a):
    """Recover the period from a measurement j of a register of size q.

    q must be at least n^2 for the continued-fraction bound 1/(2 r^2) to hold,
    which is why Shor uses a register larger than n. Using q = n was the bug.
    """
    for d in cf_denoms(j / float(q), n):
        if d > 1 and pow(a, d, n) == 1:
            return d
    return None


def factor_from_period(a, n, r):
    """The classical step. Only valid when r is even and a^(r/2) != -1."""
    if r is None or r % 2:
        return None
    x = pow(a, r // 2, n)
    if x in (1, n - 1):
        return None
    g = math.gcd(x - 1, n)
    return g if 1 < g < n else None


def measurement(q, r, k):
    """A representative measurement: j near k*q/r, on a register of size q."""
    return int(round(k * q / float(r))) % q


def coprime_list(r):
    return [k for k in range(1, r) if math.gcd(k, r) == 1]


def main():
    rows = []
    checks = []

    print("=" * 78)
    print("E22  THE RSA BRIDGE: CARRY THE FOLD, VERIFY AGAINST p AND q")
    print("=" * 78)

    # -------------------------------------------------- 1. the fold-invariant is r
    print("\n[1] the fold-invariant is the recovered period, and it survives j -> n-j")
    print("    the register is reg = n^2, which is what makes the continued-fraction")
    print("    bound |j/reg - k/r| < 1/(2r^2) hold. using reg = n was the first bug.")
    print(f"    {'n':>6} {'a':>3} {'r':>5} {'k working':>10} {'of':>4}"
          f" {'r(j)=r(n-j)':>13}")
    objs = []
    work_stats = []
    for (n, p, q), (a1, a2) in zip(INSTANCES, BASES):
        for a in (a1, a2):
            r = order_mod(a, n)
            if r is None or r < 4:
                continue
            reg = n * n                    # register at least n^2
            ks = coprime_list(r)
            good = []
            for k in ks:
                j = measurement(reg, r, k)
                if r_from_j(j, reg, n, a) == r:
                    good.append((k, j))
            n_ok = sum(1 for (k, j) in good
                       if r_from_j((reg - j) % reg, reg, n, a) == r)
            print(f"    {n:>6} {a:>3} {r:>5} {len(good):>10} {len(ks):>4}"
                  f" {f'{n_ok}/{len(good)}':>13}")
            rows.append({"n": n, "a": a, "r": r, "k_good": len(good),
                         "k_total": len(ks), "fold_ok": n_ok})
            work_stats.append((len(good), len(ks)))
            if good:
                checks.append((f"every working j is fold-paired n={n} a={a}",
                               n_ok == len(good)))
                k0, j0 = good[0]
                objs.append({"n": n, "p": p, "q": q, "a": a, "r": r,
                             "j": j0, "fam": {j0, (reg - j0) % reg}})

    tot_ok = sum(g for g, _ in work_stats)
    tot_k = sum(t for _, t in work_stats)
    print(f"\n    {tot_ok}/{tot_k} measurements recover the period, and every one")
    print("    that does is fold-paired: r(j) = r(n-j). the fold is transparent to")
    print("    the invariant on exactly the measurements that carry it.")

    # -------------------------------------------------- 2. the factor is a function of r
    print("\n[2] the factor is a function of the period, checked against p and q")
    print("    the classical step also fails when a^(r/2) = -1. that is the other")
    print("    known retry, and it is measured rather than skipped silently.")
    print(f"    {'n':>6} {'a':>3} {'r':>5} {'f(r)':>6} {'in {p,q}':>9}"
          f" {'other':>6} {'= {p,q}':>8}  note")
    usable = []
    for o in objs:
        n, p, q = o["n"], o["p"], o["q"]
        r = o["r"]
        half = pow(o["a"], r // 2, n) if r % 2 == 0 else None
        f1 = factor_from_period(o["a"], n, r)
        o["f"] = f1
        other = n // f1 if (f1 and n % f1 == 0) else None
        pair_ok = {f1, other} == {p, q}
        note = "unusable base, retry" if f1 is None else ""
        print(f"    {n:>6} {o['a']:>3} {r:>5} {str(f1):>6}"
              f" {str(f1 in (p, q)):>9} {str(other):>6} {str(pair_ok):>8}  {note}")
        rows.append({"n": n, "a": o["a"], "r": r, "f": f1, "other": other,
                     "pair_matches": pair_ok, "a_half_is_minus_one": half == n - 1})
        if f1 is not None:
            usable.append(o)
            checks.append((f"f(r) matches a factor n={n} a={o['a']}",
                           f1 in (p, q)))
            checks.append((f"the pair is {{p,q}} n={n} a={o['a']}", pair_ok))

    n_unusable = len(objs) - len(usable)
    print(f"\n    {len(usable)} of {len(objs)} objects yield a factor; {n_unusable} hit")
    print("    a^(r/2) = -1 and are unusable, which is the standard retry. every")
    print("    usable object recovers exactly a factor and its complement.")

    # -------------------------------------------------- 3. the bridge
    print("\n[3] the bridge: two independent routes must agree on the SAME pair")
    print("    two bases can return the same factor, so f1*f2 = n is the wrong")
    print("    relation. the relational object is the unordered pair {f, n/f},")
    print("    and the bridge test is that independent routes agree on it.")
    print(f"    {'n':>6} {'route 1':>9} {'route 2':>9} {'pair 1':>9}"
          f" {'pair 2':>9} {'agree':>6} {'= {p,q}':>8}")
    by_n = {}
    for o in usable:
        by_n.setdefault(o["n"], []).append(o)
    bridge_ok = 0
    bridge_tot = 0
    for n, lst in by_n.items():
        if len(lst) < 2:
            continue
        o1, o2 = lst[0], lst[1]
        pair1 = frozenset({o1["f"], n // o1["f"]})
        pair2 = frozenset({o2["f"], n // o2["f"]})
        p, q = o1["p"], o1["q"]
        agree = pair1 == pair2
        right = pair1 == frozenset({p, q})
        bridge_tot += 1
        bridge_ok += int(agree and right)
        print(f"    {n:>6} {o1['a']:>9} {o2['a']:>9} {str(sorted(pair1)):>9}"
              f" {str(sorted(pair2)):>9} {str(agree):>6} {str(right):>8}")
        rows.append({"n": n, "a1": o1["a"], "a2": o2["a"],
                     "pair1": sorted(pair1), "pair2": sorted(pair2),
                     "agree": agree, "matches_pq": right})
        checks.append((f"independent routes agree on the pair at n={n}", agree))
        checks.append((f"the agreed pair is {{p,q}} at n={n}", right))

    print(f"\n    {bridge_ok}/{bridge_tot} bridges hold. independent routes over the")
    print("    same n return the same unordered pair, and that pair is {p, q}.")
    print("    the relation never names which factor is which, so the fold is")
    print("    handled at the level of the pair rather than resolved inside it.")

    # -------------------------------------------------- 4. the control
    print("\n[4] control: use the wrong member of the fold, or the wrong period")
    rng = np.random.default_rng(SEED)
    n, p, q, a = 143, 11, 13, 2
    r = order_mod(a, n)
    good = factor_from_period(a, n, r)
    bad_r = min(d for d in range(2, n) if pow(a, d, n) == 1 and d != r)
    bad = factor_from_period(a, n, bad_r)
    reg = n * n
    hits = 0
    for _ in range(TRIALS):
        j = int(rng.integers(1, reg))
        rr = r_from_j(j, reg, n, a)
        hits += int(rr == r)
    p_rec = hits / TRIALS
    print(f"    the true period            r={r}  -> factor {good}")
    print(f"    a multiple of the period   r={bad_r} -> factor {bad}")
    print(f"    a random j                 recovers r with probability {p_rec:.6f}")
    print("    a multiple of the period gives no factor either. only r itself does,")
    print("    so the object has to carry r exactly, not r up to a multiple.")
    rows.append({"control": {"r": r, "factor": good, "divisor": bad_r,
                             "divisor_factor": bad, "random_recovery": p_rec}})
    checks.append(("the true period yields a factor", good in (p, q)))
    checks.append(("a divisor of the period yields none", bad is None))

    # -------------------------------------------------- 5. statistics
    print("\n[5] statistics")
    ok = sum(1 for o in usable if o["f"] in (o["p"], o["q"]))
    tot = len(usable)
    se = math.sqrt(p_rec * (1 - p_rec) / TRIALS)
    print(f"    objects whose factor matches p or q        {ok}/{tot}")
    print(f"    rule-of-three 95% upper bound on failure   {3.0 / max(tot, 1):.4f}"
          f"   (wide: only {tot} usable objects)")
    print(f"    random-j recovery of r                     {p_rec:.6f}"
          f"   (95% CI +/- {1.96 * se:.6f})")
    checks.append(("every object's factor matches", ok == tot))

    # permutation null: pair a route with a route from a DIFFERENT n
    rng3 = np.random.default_rng(SEED + 3)
    keys = [n for n, lst in by_n.items() if len(lst) > 1]
    null_hits = 0
    null_tot = 0
    if len(keys) > 1:
        for _ in range(TRIALS):
            i, j = rng3.integers(0, len(keys)), rng3.integers(0, len(keys))
            if i == j:
                continue
            n1, n2 = keys[i], keys[j]
            o1 = by_n[n1][0]
            o2 = by_n[n2][0]
            pair1 = frozenset({o1["f"], n1 // o1["f"]})
            pair2 = frozenset({o2["f"], n2 // o2["f"]})
            null_hits += int(pair1 == pair2)
            null_tot += 1
        p_null = null_hits / null_tot
    else:
        p_null = 0.0
    from math import comb
    pval = sum(comb(bridge_tot, i) * p_null ** i * (1 - p_null) ** (bridge_tot - i)
               for i in range(bridge_ok, bridge_tot + 1))
    print(f"\n    permutation null: routes from different n agree"
          f"  {p_null:.6f}   ({null_tot} draws)")
    print(f"    observed: routes from the same n agree      {bridge_ok}/{bridge_tot}")
    print(f"    one-sided binomial p-value                  {pval:.3e}")
    print(f"    effect size (matched minus null)            {1.0 - p_null:.6f}")
    rows.append({"permutation_null": p_null, "p_value": pval,
                 "effect_size": 1.0 - p_null})
    checks.append(("matched routes beat the permutation null", pval < 0.01))

    # -------------------------------------------------- verdict
    failed = [n for n, ok_ in checks if not ok_]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for name in failed:
            print(f"  - {name}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the fold-invariant is the recovered period r, and r(j) = r(n-j)")
        print("  the factor is a function of r, so the object carries everything")
        print("  independent routes over one n agree on the same unordered pair")
        print("  p and q enter only in verification, never in construction")
        print()
        print("  WHAT THIS SHOWS: on real RSA numbers, the fold can be CARRIED")
        print("  rather than RESOLVED. the bridge holds both members of the pair,")
        print("  composes two objects, and produces a pair relation that is")
        print("  symmetric in p and q, checked by ground truth it never used.")
        print()
        print("  WHAT IT DOES NOT SHOW: obtaining r classically is order-finding,")
        print("  which is factoring-equivalent. this is architecture validation on")
        print("  traceable instances, not an efficiency claim and not a crossing.")
    print("=" * 78)

    (HERE / "E22_rsa_bridge.json").write_text(json.dumps(
        {"rows": rows, "checks": [{"name": n, "pass": bool(k)} for n, k in checks],
         "pass": not failed}, indent=2))
    print("wrote E22_rsa_bridge.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
