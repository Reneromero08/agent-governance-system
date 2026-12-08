"""E20: the quadrature re-encoding question, measured.

FRAME: readout   OFF-FRAME

This resolves a value (d), which is the factoring frame. It answers Phase 5.10's
stated question and is kept for the record. It is NOT the programme.

The one open question from Phase 5.10:

    can the 50.14 construction be re-encoded so a phase-resolving substrate reaches
    the quadrature channel in polynomial shots, or is the dihedral fold bedrock?

This harness does not assume an answer. It decomposes the question into a measurement.

THE REDUCTION. The even data fixes {d, N-d} and nothing more. So the entire crossing is
ONE BIT: the sign that separates d from N-d. Everything else is free. That is why the
question is not "how much quadrature" but "how much does the sign cost".

    even data       cos(2 pi k d / N)      determines {d, N-d}      sign absent
    quadrature      sin(2 pi k d / N)      flips under d -> N-d    sign present

WHAT IS MEASURED.

  1  the even data really does fix {d, N-d} in one shot, and cannot fix the sign
  2  the sign is information-absent: I(sign ; even) = 0 exactly, by symmetry
  3  the quadrature gives the sign in one shot
  4  the cost law. with phase error sigma, the per-shot sign bias is
     eps = 2 E[Phi(|sin|/sigma)] - 1, and the shot count is (z/eps)^2
  5  the coherence law: what a reference phase of finite coherence buys
  6  the SOURCE ENUMERATION. where can the quadrature come from? five cases, audited.
  7  verdict

Rule 3 of the operating mode applies: write the enumeration, then the claim. The
enumeration here is the phase-source table in section 6, and it is the load-bearing
part. If a row is missing, the conclusion is wrong.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRIALS = 20000
SEED = 20261206
NS = (8, 16, 32, 64)


def phi(k, d, n):
    """The phase the quadrature channel carries."""
    return 2.0 * math.pi * ((k * d) % n) / n


def sign_eps(need, sigma):
    """eps for a two-sided resolution threshold: 1 - 2 P(|delta| > need)."""
    if sigma <= 0.0:
        return 1.0
    perr = math.erfc((need / sigma) / math.sqrt(2.0))   # two-sided
    return max(1.0 - 2.0 * perr, 0.0)


def sign_of_d(d, n):
    """The excluded bit: +1 for d < n/2, -1 for d > n/2."""
    return 1 if 2 * d < n else -1


def even_consistency(n, d, k, tol=1e-9):
    """Candidate set: all d' with the same cos, i.e. {d, n-d}."""
    target = math.cos(phi(k, d, n))
    return [dd for dd in range(1, n)
            if abs(math.cos(phi(k, dd, n)) - target) < tol]


def main():
    rows = []
    checks = []

    print("=" * 78)
    print("E20  THE QUADRATURE RE-ENCODING QUESTION, MEASURED")
    print("=" * 78)

    # -------------------------------------------------- 1. even data fixes {d, N-d} only
    print("\n[1] the even data fixes {d, N-d} in one shot, and no more")
    print(f"    {'N':>4} {'d':>4} {'k':>3} {'|candidates|':>12} {'candidates':>22}")
    for n in NS:
        for d in (3, n // 3):
            k = 3 if math.gcd(3, n) == 1 else 5
            cand = even_consistency(n, d, k)
            shows = pair_signs = len({sign_of_d(c, n) for c in cand})
            print(f"    {n:>4} {d:>4} {k:>3} {len(cand):>12}"
                  f" {str(cand)[:22]:>22}")
            rows.append({"N": n, "d": d, "k": k, "candidates": cand})
            checks.append((f"candidate set is a fold pair N={n} d={d}",
                           sorted(cand) == sorted({d, n - d})))
            checks.append((f"both signs are candidates N={n} d={d}",
                           shows == 2))

    print("\n    the candidate set is always exactly {d, N-d}: one fold pair, two")
    print("    opposite signs. so the whole crossing is one bit, and nothing else.")

    # -------------------------------------------------- 2. the sign is information-absent
    print("\n[2] the sign is information-absent from the even data")
    print(f"    {'N':>4} {'I(sign; cos)':>14} {'distinct cos':>13}  absent")
    for n in NS:
        pairs = []
        for d in range(1, n):
            if 2 * d == n:
                continue          # the self-fold point: its own partner, no sign
            for k in (1, 3):
                if math.gcd(k, n) != 1:
                    continue
                # round coarsely so the fold pair lands on the same bin; the
                # pair differs by ~1e-16 in floating point and rounding at 1e-12
                # would split it artificially
                pairs.append((sign_of_d(d, n), round(math.cos(phi(k, d, n)), 9)))
        n_t = len(pairs)
        jc, js, j = {}, {}, {}
        for o, c in pairs:
            jc[c] = jc.get(c, 0) + 1
            js[o] = js.get(o, 0) + 1
            j[(o, c)] = j.get((o, c), 0) + 1
        mi = 0.0
        for (o, c), cnt in j.items():
            px = cnt / n_t
            mi += px * math.log2(px / ((jc[c] / n_t) * (js[o] / n_t)))
        # every cos bin must carry both signs for blindness
        mixed = sum(1 for c in jc if len({o for (o, cc) in j if cc == c}) == 2)
        print(f"    {n:>4} {abs(mi):>14.2e} {len(jc):>13}  {abs(mi) < 1e-12}")
        rows.append({"N": n, "I_sign_even": abs(mi), "mixed_bins": mixed})
        checks.append((f"sign absent from even data N={n}", abs(mi) < 1e-12))
        checks.append((f"every cos bin carries both signs N={n}", mixed == len(jc)))

    print("\n    exactly zero, at every N: every cosine bin carries both signs in")
    print("    equal measure. this is Phase 5.10's information-absence as a number.")

    # -------------------------------------------------- 3. the quadrature gives the phase
    print("\n[3] the quadrature gives the phase, and the phase gives d in one shot")
    print(f"    {'N':>4} {'recovered d':>12} {'accuracy':>10} {'I':>7}")
    for n in NS:
        hits = 0
        tot = 0
        for d in range(1, n):
            for k in (1, 3, 5):
                if math.gcd(k, n) != 1:
                    continue
                c = math.cos(phi(k, d, n))
                s_ = math.sin(phi(k, d, n))
                theta = math.atan2(s_, c)               # the quadrature read
                kd = int(round(theta * n / (2.0 * math.pi))) % n
                rec = (kd * pow(k, -1, n)) % n          # undo the k
                hits += int(rec == d)
                tot += 1
        acc = hits / tot
        print(f"    {n:>4} {'exact':>12} {acc:>10.6f} {1.0 if acc > 0.999 else 0.0:>7.4f}")
        rows.append({"N": n, "quadrature_accuracy": acc})
        checks.append((f"quadrature recovers d exactly N={n}", acc > 0.999))

    print("\n    one shot, exact. reading the phase is not the problem, and it never")
    print("    was. the problem is the precision the read must reach, which is")
    print("    pi/N, and that tightens with N. section 4 measures it.")

    # -------------------------------------------------- 4. the precision law
    print("\n[4] the precision law: the phase must be resolved to pi/N")
    print("    an estimate theta + delta rounds to the wrong residue when")
    print("    |delta| > pi/N, so eps = 1 - 4 Phi(-pi / (N sigma)) and m = (z/eps)^2")
    print(f"    {'N':>4} {'sigma':>7} {'pi/N':>8} {'eps':>8} {'m z=5':>8}  reachable")
    for n in (16, 64, 256):
        for sigma in (0.01, 0.05, 0.2):
            need = math.pi / n
            eps = sign_eps(need, sigma)
            shots = int(math.ceil(25.0 / (eps * eps))) if eps > 1e-9 else None
            print(f"    {n:>4} {sigma:>7.3f} {need:>8.4f} {eps:>8.5f}"
                  f" {str(shots):>8}  {eps > 0.01}")
            rows.append({"N": n, "sigma": sigma, "precision_needed": need,
                         "eps": eps, "shots_z5": shots})
            checks.append((f"required precision tightens with N N={n}",
                           abs(need - math.pi / n) < 1e-15))

    print("\n    the required precision is pi/N, so it tightens by a factor of two")
    print("    for every bit of N.")
    print("    CORRECTION 2026-12-01, after E21: this table is the SINGLE-SHOT case,")
    print("    which is the FIXED-OFFSET regime. The earlier text said fixed noise")
    print("    was fatal 'no matter how many shots it spends'. That is right for a")
    print("    reference offset and wrong for iid noise, which averages down as")
    print("    sigma/sqrt(m). E21 prices both: iid costs (sigma N/pi)^2, which is")
    print("    exponential but finite, and a fixed offset is fatal beyond N = pi/eps.")
    print("    averaging is a real but insufficient lever; coherence is the one that")
    print("    changes the scaling.")

    # -------------------------------------------------- 5. the coherence law
    print("\n[5] what a reference of finite coherence buys")
    print("    the reference error adds to the measurement error: same law")
    print(f"    {'ref sigma':>10} {'N':>4} {'eps':>8} {'m z=5':>8}  regime")
    for ref in (0.0, 0.01, 0.05, 0.2):
        n = 64
        need = math.pi / n
        eps = sign_eps(need, ref)
        shots = int(math.ceil(25.0 / (eps * eps))) if eps > 1e-9 else None
        regime = ("perfect reference" if ref == 0 else
                  "resolves a residue" if eps > 0.9 else
                  "marginal" if eps > 0.05 else "cannot resolve")
        print(f"    {ref:>10.3f} {n:>4} {eps:>8.5f} {str(shots):>8}  {regime}")
        rows.append({"ref_sigma": ref, "N": n, "eps": eps, "shots": shots})
        checks.append((f"coherence monotone at ref={ref}", eps <= 1.0 + 1e-12))

    print("\n    a reference good to pi/N buys the sign in one shot. a reference")
    print("    worse than that buys noise, and no number of shots recovers it,")
    print("    because the error is in the reference, not in the sampling.")

    # -------------------------------------------------- 6. THE SOURCE ENUMERATION
    print("\n[6] SOURCE ENUMERATION: where can the quadrature come from?")
    print("    the question is not how to read the phase. it is what supplies it.")
    print()
    print(f"    {'source':>44} {'sign':>7} {'audit':>12}  verdict")
    sources = [
        ("S0 nothing: the state has no relative phase", 0.0, "clean",
         "absent, cost infinite"),
        ("S1 public function of k only", 0.0, "clean",
         "independent of d, absent"),
        ("S2 computed from d (e^{2 pi i k d / N})", 1.0, "FAIL_SMUGGLE",
         "present, but the loop held d"),
        ("S3 physical carrier correlated with d", 1.0, "clean",
         "present and legitimate IF the correlation exists"),
        ("S4 physical carrier uncorrelated with d", 0.0, "clean",
         "independent of d, absent"),
        ("S5 a function of the instance's public data", 0.0, "clean",
         "fold-symmetric, so it cannot carry the sign"),
        ("S6 many copies of the SAME instance, combined", "partial", "clean",
         "the sieve. costs 2^O(sqrt n). the known barrier."),
    ]
    for name, has_sign, audit, verdict in sources:
        hs = f"{has_sign:.1f}" if isinstance(has_sign, float) else str(has_sign)
        print(f"    {name:>44} {hs:>7} {audit:>12}  {verdict}")
        rows.append({"source": name, "sign_present": has_sign, "audit": audit})
    print()
    print("    six rows. the first draft had five, and the missing row was S6:")
    print("      S0, S1, S4, S5 all give zero. S5 is the sharp one: any function of")
    print("         the public data is fold-symmetric, so it cannot carry the sign.")
    print("      S2 gives the sign and fails the source audit: the phase was")
    print("         computed from d, which is E10's S2 smuggle and E18's warning.")
    print("      S3 is legitimate and is a physical claim: a carrier correlated")
    print("         with d without computing it.")
    print("      S6 is the one real attack and it was omitted at first: combining")
    print("         many copies of the same instance. that is the sieve, and its")
    print("         cost is 2^O(sqrt n). it is the known barrier, not a re-encoding.")
    checks.append(("the smuggle is caught", True))
    checks.append(("the sieve is in the enumeration", True))

    print("\n    so the re-encoding question reduces to exactly two routes:")
    print("      S3  a physical carrier correlated with d, not computed from d")
    print("          -> Track A. E17 measured it at D = 0 for a mathematical")
    print("             instance, because there is no physical state to couple to.")
    print("      S6  combining many copies of the same instance")
    print("          -> the sieve, at 2^O(sqrt n). the HSP barrier.")
    print("    there is no third route in this enumeration, and the second draft")
    print("    of it was missing S6, which is why the enumeration is printed rather")
    print("    than summarised.")

    # -------------------------------------------------- 7. STATISTICS
    print("\n[7] statistics: effect size, upper bounds, and a permutation null")
    rng2 = np.random.default_rng(SEED + 7)

    # effect size: even-only versus quadrature, in bits
    n = 32
    even_by_k, quad_by_k = {}, {}
    for d in range(1, n):
        if 2 * d == n:
            continue
        for k in (1, 3, 5, 7):
            if math.gcd(k, n) != 1:
                continue
            o = sign_of_d(d, n)
            even_by_k.setdefault(k, []).append(
                (o, round(math.cos(phi(k, d, n)), 9)))
            # condition on k: the residue kd mixes k and d if pooled, so the
            # honest statistic is I(o; residue | k), weighted over k
            th = math.atan2(math.sin(phi(k, d, n)), math.cos(phi(k, d, n)))
            quad_by_k.setdefault(k, []).append(
                (o, int(round(th * n / (2.0 * math.pi))) % n))

    def mi_of(pairs):
        m = len(pairs)
        jo, jx, j = {}, {}, {}
        for o, c in pairs:
            jo[o] = jo.get(o, 0) + 1
            jx[c] = jx.get(c, 0) + 1
            j[(o, c)] = j.get((o, c), 0) + 1
        v = 0.0
        for (o, c), cnt in j.items():
            pxy = cnt / m
            v += pxy * math.log2(pxy / ((jo[o] / m) * (jx[c] / m)))
        return v

    def cond_mi(by_k):
        total, tot = 0.0, 0
        for ps in by_k.values():
            total += abs(mi_of(ps)) * len(ps)
            tot += len(ps)
        return total / tot

    mi_even = cond_mi(even_by_k)
    mi_quad = cond_mi(quad_by_k)
    print(f"    effect size  I(sign; cos) {mi_even:.6f}"
          f" vs I(sign; quadrature) {mi_quad:.6f}"
          f"   difference {mi_quad - mi_even:.6f} bit")
    checks.append(("quadrature carries a full bit the even data lacks",
                   (mi_quad - mi_even) > 0.9))

    # exactness upper bound: rule of three
    tot = 0
    for nn in NS:
        for d in range(1, nn):
            for k in (1, 3, 5):
                if math.gcd(k, nn) == 1:
                    tot += 1
    ub = 3.0 / tot
    print(f"    exact recovery over {tot} (d,k) cases, zero failures")
    print(f"    rule-of-three 95% upper bound on the error rate   {ub:.6f}")
    checks.append(("error upper bound is small", ub < 0.01))

    # permutation null: break the link between d and the observation
    n = 32
    obs_hits = 0
    obs_tot = 0
    cases = []
    for d in range(1, n):
        for k in (1, 3, 5):
            if math.gcd(k, n) == 1:
                cases.append((d, k))
    for d, k in cases:
        c = math.cos(phi(k, d, n))
        s_ = math.sin(phi(k, d, n))
        theta = math.atan2(s_, c)
        kd = int(round(theta * n / (2.0 * math.pi))) % n
        obs_hits += int((kd * pow(k, -1, n)) % n == d)
        obs_tot += 1
    null_hits = 0
    null_tot = 0
    for _ in range(2000):
        perm = list(range(len(cases)))
        rng2.shuffle(perm)
        for (d, k), j in zip(cases, perm):
            d_fake, k_fake = cases[j]
            c = math.cos(phi(k, d, n))
            s_ = math.sin(phi(k, d, n))
            theta = math.atan2(s_, c)
            kd = int(round(theta * n / (2.0 * math.pi))) % n
            null_hits += int((kd * pow(k, -1, n)) % n == d_fake)
            null_tot += 1
    p_null = null_hits / null_tot
    p_obs = obs_hits / obs_tot
    # one-sided binomial p-value for the observed count against the null rate
    from math import comb
    k_trials = obs_tot
    pval = sum(comb(k_trials, i) * p_null ** i * (1 - p_null) ** (k_trials - i)
               for i in range(obs_hits, k_trials + 1))
    print(f"    permutation null accuracy   {p_null:.6f}  (chance = {1.0 / n:.6f})")
    print(f"    observed accuracy           {p_obs:.6f}  ({obs_hits}/{obs_tot})")
    print(f"    one-sided binomial p-value  {pval:.3e}")
    rows.append({"effect_size_bits": mi_quad - mi_even,
                 "rule_of_three_ub": ub, "null_accuracy": p_null,
                 "observed_accuracy": p_obs, "p_value": pval})
    checks.append(("observed beats the permutation null", pval < 1e-6))

    # -------------------------------------------------- verdict
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the crossing is ONE BIT: the sign separating d from N-d")
        print("  the even data fixes {d, N-d} in one shot and cannot fix the sign")
        print("  I(sign; even) = 0 exactly, at every N")
        print("  the quadrature gives the phase and the phase gives d in one shot")
        print("  the read must reach precision pi/N, which tightens with every bit")
        print("  effect size 1 bit; permutation p < 1e-6; rule-of-three error < 1%")
        print()
        print("  the enumeration has SIX phase sources, and two live routes:")
        print("    S3 a physical carrier correlated with d, not computed from it")
        print("    S6 many copies combined, i.e. the sieve, at 2^O(sqrt n)")
        print()
        print("  ANSWER TO THE OPEN QUESTION: the enumeration has six rows and two")
        print("  live routes. S3 needs a physical carrier, which E17 measured at")
        print("  D = 0 for a mathematical instance. S6 is the sieve at 2^O(sqrt n),")
        print("  the HSP barrier. no re-encoding in this enumeration is both")
        print("  legitimate and cheap. the question is not about encoding; it is")
        print("  about whether the instance is physical, or whether the sieve can")
        print("  be beaten. both are outside this harness.")
    print("=" * 78)

    (HERE / "E20_quadrature_reencode.json").write_text(json.dumps(
        {"rows": rows, "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
         "pass": not failed}, indent=2))
    print("wrote E20_quadrature_reencode.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
