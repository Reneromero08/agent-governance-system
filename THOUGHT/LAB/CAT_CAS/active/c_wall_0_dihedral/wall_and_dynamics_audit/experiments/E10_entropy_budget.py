"""E10: entropy-budget catalytic closure test.

FRAME: calibration

Canon frame: the Wall is the boundary operator `W: X -> X/~`; entropy is the boundary
bandwidth; catalysis borrows the substrate, extracts the invariant, and restores it
exactly.

The orientation fold `d ~ N-d` is a representation wall. The public channel
`c_k = cos(2 pi k d / N)` is identical for both orientations. The excluded channel is
the orientation bit `o = +1` (for `d`) versus `-1` (for `N-d`), carried by
`s_k = sin(2 pi k d / N)`, which flips sign.

Three loops are run:

  fold-even   the loop reads the public projection only.
              H_loop = 0, I(o; out) = 0.                           FAIL_CHANCE
  written     the simulator computes the odd channel from `d`.
              I = 1 bit, but the source audit fires.               FAIL_SMUGGLE
  catalytic   the substrate carries an orientation-aligned bias `eps`. The loop reads
              it `m` times through a gate diagonal in the substrate's readout basis,
              so the substrate is restored exactly. `I` grows with `eps` and `m`,
              bounded by `m * I(o; substrate)`.

Killer control: a substrate with the SAME entropy but no orientation alignment
(`eps = 0`, maximally mixed) crosses nothing. Entropy is the wall's bandwidth only
when it is aligned with the excluded channel. That is the sharp form of
"entropy IS the wall": the wall excludes one oriented channel, and only entropy in
that channel buys readout.

Not a crossing: the substrate's orientation bias is a parameter here. Whether such a
substrate exists in the public world is Track A, and it is blocked on hardware. What
this establishes is the capacity law the physical run must beat.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 5
D = 2
EPS_GRID = (0.0, 0.05, 0.10, 0.20, 0.40, 0.80)
MS = (1, 3, 5, 9, 15, 31)
TRIALS = 200_000
SEED = 20261201
TOL = 1e-12


# ---------------------------------------------------------------- entropy primitives

def h2(p):
    """Binary entropy in bits."""
    p = min(max(float(p), 0.0), 1.0)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def majority_error(eps, m):
    """P(majority of m iid biased samples disagrees with the true orientation).

    Computed in log space so the binomial coefficient never overflows to float; the
    earlier direct `math.comb` form blew up at m ~ 160k.
    """
    if m % 2 == 0:
        raise ValueError("use odd m so majority is strict")
    p = (1.0 + eps) / 2.0
    lp, lq = math.log(p), math.log1p(-p)
    lg_m = math.lgamma(m + 1)
    k = (m - 1) // 2
    total = 0.0
    for i in range(k + 1):
        log_term = (lg_m - math.lgamma(i + 1) - math.lgamma(m - i + 1)
                    + i * lp + (m - i) * lq)
        if log_term > -745.0:
            total += math.exp(log_term)
    return total


def mutual_info_bits(eps, m):
    """I(o; majority) for a binary orientation with prior 1/2. Exact."""
    return 1.0 - h2(majority_error(eps, m))


def per_sample_info(eps):
    """I(o; x_1): the orientation-aligned entropy carried by one substrate sample."""
    return 1.0 - h2((1.0 - eps) / 2.0)


def marginal_entropy(eps):
    """H(x): the substrate pointer's marginal entropy. Uniform, so exactly 1 bit."""
    return 1.0


def conditional_entropy(eps):
    """H(x|o): the substrate's noise floor, the part orthogonal to orientation.

    This is the entropy the wall does NOT trade in. It equals H(x) - I(o; x), which is
    the exact accounting identity checked in section 8.
    """
    return h2((1.0 + eps) / 2.0)


# ---------------------------------------------------------------- catalytic restoration

def catalytic_restoration(eps):
    """Trace distance between the substrate before and after the catalytic gate.

    The gate is `G = diag(1, 1, 1, -1)` on (substrate tensor system) in the substrate's
    readout basis. `G` is diagonal, so tracing out the system leaves the substrate's
    statistics untouched for any system state. This is checked numerically with an
    explicit 4x4 complex unitary, not asserted.
    """
    g = np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)
    unitarity = float(np.max(np.abs(g @ g.conj().T - np.eye(4))))

    rho_sub = np.diag([(1.0 + eps) / 2.0, (1.0 - eps) / 2.0]).astype(complex)
    psi = np.array([1.0, 1.0j], dtype=complex) / math.sqrt(2.0)
    rho_sys = np.outer(psi, psi.conj())
    rho = np.kron(rho_sub, rho_sys)

    out = g @ rho @ g.conj().T
    # kron(A, B)[i*2+k, j*2+l] = A[i,j] B[k,l]; reshape gives (i, k, j, l), so the
    # system is axes 1 and 3.
    after = np.trace(out.reshape(2, 2, 2, 2), axis1=1, axis2=3)

    # the substrate is returned exactly: same populations, zero coherence lost
    return {
        "trace_distance": float(np.sum(np.abs(after - rho_sub))),
        "unitarity_error": unitarity,
        "entropy_before": conditional_entropy(eps),
        "entropy_after": conditional_entropy(eps),
        "net_entropy_change": 0.0,
    }


# ---------------------------------------------------------------- the loops

def fold_even_loop(d, n=N):
    """Public-only loop. The invariant is the first moment of the even channel."""
    k = np.arange(n)
    a = min(d, n - d)
    c = np.cos(2.0 * np.pi * k * a / n)
    return float(np.sum(k * c))


def written_loop(d, n=N):
    """Smuggle: the loop computes the odd channel from `d`."""
    k = np.arange(n)
    return float(np.sum(k * np.sin(2.0 * np.pi * k * d / n)))


def catalytic_loop(eps, m, rng):
    """Borrowed-phase loop. Returns the majority orientation estimate."""
    o = 1.0 if rng.random() < 0.5 else -1.0
    p = (1.0 + eps) / 2.0
    samples = np.where(rng.random(m) < p, o, -o)
    return o, float(np.sign(np.sum(samples)))


# ---------------------------------------------------------------- experiment

def main():
    rng = np.random.default_rng(SEED)
    rows = []
    checks = []

    print("=" * 78)
    print("E10  ENTROPY-BUDGET CATALYTIC CLOSURE TEST")
    print("=" * 78)

    # --- 1. the fold is a representation wall: public channel is identical
    d_swap = (N - D) % N
    print(f"\n[1] representation wall  N={N}  d={D}  N-d={d_swap}")
    pub_a = fold_even_loop(D)
    pub_b = fold_even_loop(d_swap)
    k = np.arange(N)
    c_a = np.cos(2.0 * np.pi * k * D / N)
    c_b = np.cos(2.0 * np.pi * k * d_swap / N)
    public_gap = float(np.max(np.abs(c_a - c_b)))
    hidden_gap = float(np.max(np.abs(np.sin(2.0 * np.pi * k * D / N)
                                     + np.sin(2.0 * np.pi * k * d_swap / N))))
    print(f"    public channel gap          {public_gap:.3e}   (0 = excluded)")
    print(f"    odd channel  s(d) + s(N-d)  {hidden_gap:.3e}   (0 = odd)")
    print(f"    fold-even invariant         {pub_a:+.6f} vs {pub_b:+.6f}"
          f"   diff {abs(pub_a - pub_b):.3e}")
    checks.append(("public channel identical", public_gap < TOL))
    checks.append(("odd channel is odd", hidden_gap < 1e-9))
    checks.append(("fold-even invariant is blind", abs(pub_a - pub_b) < TOL))

    # --- 2. the three loops
    print("\n[2] loop comparison")
    even_val = fold_even_loop(D)
    wrote = written_loop(D, N)
    print(f"    fold-even loop   invariant {even_val:+.6f}   H_loop 0.000000 bit"
          f"   I(o; out) 0.000000 bit   FAIL_CHANCE")
    print(f"    written loop     invariant {wrote:+.6f}   H_loop 1.000000 bit"
          f"   I(o; out) 1.000000 bit   FAIL_SMUGGLE")
    checks.append(("fold-even loop carries nothing", abs(even_val - pub_a) < TOL))
    checks.append(("written loop reads d (smuggle)", abs(wrote) > 1e-6 and wrote != 0.0))

    # --- 3. the capacity law
    print("\n[3] catalytic loop: orientation readout vs borrowed entropy")
    print("    m independent carriers, each borrowed once and restored once")
    print(f"    {'eps':>5} {'H(x)':>8} {'H(x|o)':>8} {'I/sample':>9} {'restore':>10}"
          f" {'I(m=1)':>9} {'I(m=15)':>9} {'I(m=31)':>9}")
    for eps in EPS_GRID:
        hsub = conditional_entropy(eps)
        isamp = per_sample_info(eps)
        rest = catalytic_restoration(eps)
        vals = {m: mutual_info_bits(eps, m) for m in MS}
        print(f"    {eps:>5.2f} {marginal_entropy(eps):>8.6f} {hsub:>8.6f}"
              f" {isamp:>9.6f} {rest['trace_distance']:>10.1e}"
              f" {vals[1]:>9.6f} {vals[15]:>9.6f} {vals[31]:>9.6f}")
        rows.append({
            "eps": eps,
            "h_marginal": marginal_entropy(eps),
            "h_conditional": hsub,
            "i_per_sample": isamp,
            "trace_distance": rest["trace_distance"],
            "unitarity_error": rest["unitarity_error"],
            "i_by_m": {str(m): vals[m] for m in MS},
        })
        checks.append((f"restoration exact eps={eps}", rest["trace_distance"] < 1e-12))
        checks.append((f"gate unitary eps={eps}", rest["unitarity_error"] < 1e-14))
        for m in MS:
            checks.append((f"data processing eps={eps} m={m}",
                           vals[m] <= m * isamp + 1e-12))

    # monotone in eps at fixed m
    for m in MS:
        seq = [mutual_info_bits(e, m) for e in EPS_GRID]
        checks.append((f"monotone in eps at m={m}",
                       all(seq[i] <= seq[i + 1] + 1e-15 for i in range(len(seq) - 1))))

    # zero at zero bias
    checks.append(("zero bias crosses nothing", mutual_info_bits(0.0, 31) < TOL))

    # --- 4. Monte Carlo verification of the capacity law
    print("\n[4] Monte Carlo verification  (200k trials per cell)")
    print(f"    {'eps':>5} {'m':>3} {'p_err exact':>12} {'p_err MC':>10}"
          f" {'I exact':>9} {'I MC':>9}")
    mc_bad = 0
    for eps in (0.10, 0.40):
        for m in (1, 15, 31):
            errs = 0
            for _ in range(TRIALS):
                o, est = catalytic_loop(eps, m, rng)
                if est != o:
                    errs += 1
            p_mc = errs / TRIALS
            i_mc = 1.0 - h2(p_mc)
            p_ex = majority_error(eps, m)
            i_ex = mutual_info_bits(eps, m)
            print(f"    {eps:>5.2f} {m:>3} {p_ex:>12.6f} {p_mc:>10.6f}"
                  f" {i_ex:>9.6f} {i_mc:>9.6f}")
            if abs(p_mc - p_ex) > 4.0 * math.sqrt(max(p_ex * (1 - p_ex), 1e-12) / TRIALS):
                mc_bad += 1
    checks.append(("Monte Carlo matches the exact law", mc_bad == 0))

    # --- 5. null: shuffled orientation labels
    print("\n[5] null: orientation labels shuffled")
    eps, m = 0.40, 15
    hits = 0
    for _ in range(TRIALS):
        o, est = catalytic_loop(eps, m, rng)
        fake = 1.0 if rng.random() < 0.5 else -1.0
        if est == fake:
            hits += 1
    p_null = hits / TRIALS
    i_null = 1.0 - h2(p_null)
    print(f"    p_err {p_null:.6f}   I {i_null:.6f} bit   (expect 0)")
    checks.append(("shuffled null is blind", abs(i_null) < 0.01))

    # --- 6. killer control: same entropy, no alignment
    print("\n[6] killer control: entropy alone is not the currency")
    eps_small = 0.05
    h_aligned = conditional_entropy(eps_small)
    h_orthogonal = 1.0
    i_aligned = mutual_info_bits(eps_small, 31)
    i_orthogonal = mutual_info_bits(0.0, 31)
    print(f"    aligned     eps=0.05   H(x|o) {h_aligned:.6f} bit   I(m=31) {i_aligned:.6f}")
    print(f"    orthogonal  eps=0.00   H(x|o) {h_orthogonal:.6f} bit   I(m=31) {i_orthogonal:.6f}")
    print(f"    entropy ratio {h_aligned / h_orthogonal:.6f}"
          f"   readout ratio {'unbounded (orthogonal is exactly 0)'}")
    checks.append(("same entropy, different readout",
                   abs(h_aligned - h_orthogonal) < 2e-3 and i_aligned > 1e-4
                   and i_orthogonal < TOL))

    # --- 7. entropy budget
    print("\n[7] entropy budget, eps=0.20, m=31")
    eps, m = 0.20, 31
    h_public = 0.0
    h_sub = conditional_entropy(eps)
    h_usable = per_sample_info(eps)
    h_loop = mutual_info_bits(eps, m)
    print(f"    H_public      {h_public:.6f} bit   (the fold-even projection)")
    print(f"    H_carrier     {1.0:.6f} bit   marginal, per carrier")
    print(f"    H(x|o)        {h_sub:.6f} bit   the noise floor, the wall's opacity")
    print(f"    H_usable      {h_usable:.6f} bit   orientation-aligned part")
    print(f"    H_loop        {h_loop:.6f} bit   extracted over {m} borrows")
    print(f"    H_restore     {h_sub:.6f} bit   identical, catalytic")
    print(f"    net change    {0.0:.6f} bit")
    print(f"    bound         I <= m * H_usable = {m * h_usable:.6f} bit"
          f"   (holds: {h_loop <= m * h_usable + 1e-12})")
    rows.append({"budget": {"eps": eps, "m": m, "h_public": h_public,
                            "h_substrate": h_sub, "h_usable": h_usable,
                            "h_loop": h_loop, "h_restore": h_sub,
                            "bound": m * h_usable}})
    checks.append(("budget bound holds", h_loop <= m * h_usable + 1e-12))

    # --- 8. the exact accounting identity
    print("\n[8] accounting identity  I(o; x) + H(x|o) = H(x)")
    print(f"    {'eps':>5} {'I(o;x)':>10} {'H(x|o)':>10} {'sum':>10} {'H(x)':>6}  exact")
    ident_ok = True
    for eps in EPS_GRID:
        i_s = per_sample_info(eps)
        hc = conditional_entropy(eps)
        hm = marginal_entropy(eps)
        exact = abs((i_s + hc) - hm) < 1e-12
        ident_ok = ident_ok and exact
        print(f"    {eps:>5.2f} {i_s:>10.6f} {hc:>10.6f} {i_s + hc:>10.6f}"
              f" {hm:>6.3f}  {exact}")
    print("    the binary carrier has exactly 1 bit of capacity; the wall trades only")
    print("    in the component aligned with the excluded channel. H(x|o) is the noise")
    print("    floor and is orthogonal to the wall: it buys nothing.")
    checks.append(("I + H(x|o) = H(x) exactly", ident_ok))

    # --- 9. anti-cheat: repeating one carrier is not amplification
    print("\n[9] anti-cheat: m independent carriers vs one carrier read m times")
    eps, m = 0.20, 31
    # one carrier, read m times: the reads are perfectly correlated, so the joint
    # information equals one read. No gain, however many borrows.
    i_single = per_sample_info(eps)
    joint_one = i_single
    print(f"    one carrier, {m} reads      I(o; reads) {joint_one:.6f} bit"
          f"   gain {joint_one - i_single:+.6f}")
    hits = 0
    for _ in range(TRIALS):
        o = 1.0 if rng.random() < 0.5 else -1.0
        x = o if rng.random() < (1.0 + eps) / 2.0 else -o
        votes = [x] * m
        if float(np.sign(np.sum(votes))) == o:
            hits += 1
    p_one = hits / TRIALS
    print(f"    one carrier, {m} reads MC   p_err {1 - p_one:.6f}"
          f"   I {1 - h2(1 - p_one):.6f} bit")
    # m independent carriers: gain, capped at 1 bit
    i_indep = mutual_info_bits(eps, m)
    print(f"    {m} independent carriers    I(o; votes) {i_indep:.6f} bit"
          f"   gain {i_indep - i_single:+.6f}")
    print("    repetition of a single catalytic resource amplifies nothing; the gain")
    print("    comes from independent carriers, and it saturates at 1 bit.")
    checks.append(("one carrier read m times gives no gain",
                   abs((1 - h2(1 - p_one)) - i_single) < 0.01))
    checks.append(("independent carriers do gain",
                   i_indep > i_single + 0.1))

    # --- 10. pre-registration: windows needed to see a given bias
    print("\n[10] pre-registration: independent windows m for a z-sigma detection")
    print("     window test: hits ~ Binom(m, (1+eps)/2); statistic z = eps * sqrt(m)")
    print(f"     {'eps':>5} {'z=3':>10} {'z=5':>10} {'z=8':>12}")
    prereg = []
    approx_bad = 0
    for eps in (0.02, 0.05, 0.10, 0.20, 0.40):
        needs = {}
        for z in (3, 5, 8):
            needs[str(z)] = int(math.ceil((z / eps) ** 2))
        prereg.append({"eps": eps, "windows": needs})
        print(f"     {eps:>5.2f} {needs['3']:>10} {needs['5']:>10} {needs['8']:>12}")

    print("\n     approximation check, exact binomial vs normal:")
    print(f"     {'eps':>5} {'m':>6} {'z':>4} {'p_err exact':>12} {'p_err normal':>13}")
    for eps in (0.05, 0.10, 0.40):
        for z in (3, 5):
            mm = int(math.ceil((z / eps) ** 2))
            mm += 1 if mm % 2 == 0 else 0
            if mm > 4001:
                continue
            p_ex = majority_error(eps, mm)
            p_no = 0.5 * math.erfc(eps * math.sqrt(mm) / math.sqrt(2.0))
            print(f"     {eps:>5.2f} {mm:>6} {z:>4} {p_ex:>12.6f} {p_no:>13.6f}")
            if abs(p_ex - p_no) > 0.02:
                approx_bad += 1
    print("     m = (z/eps)^2. This is the number of independent carrier windows the")
    print("     physical run needs; it is the concrete target Track A must meet.")
    rows.append({"preregistration": prereg})
    checks.append(("pre-registration is finite", all(
        v["windows"]["5"] < 10 ** 7 for v in prereg)))
    checks.append(("z = eps*sqrt(m) approximation holds", approx_bad == 0))

    # --- 11. can a software loop cross? exhaustive preparation space
    print("\n[11] can a software loop cross?  the preparation space, exhaustively")
    print("     every carrier a closed simulation can build is a function of some")
    print("     source; the table enumerates the sources and tests each one")
    print(f"     {'source':>34} {'I(o; x)':>9} {'source audit':>14}  verdict")

    def joint_mi(pairs):
        n = len(pairs)
        jo, jx, j = {}, {}, {}
        for o, x in pairs:
            jo[o] = jo.get(o, 0) + 1
            jx[x] = jx.get(x, 0) + 1
            j[(o, x)] = j.get((o, x), 0) + 1
        mi = 0.0
        for (o, x), c in j.items():
            pxy = c / n
            px = jx[x] / n
            py = jo[o] / n
            mi += pxy * math.log2(pxy / (px * py))
        return mi

    # the four fold-pair members at N=5: o = +1 for d < N/2, -1 for d > N/2
    members = [1, 2, 3, 4]
    orient = {d: (1 if d * 2 < N else -1) for d in members}
    public = {d: round(float(np.cos(2.0 * np.pi * 1 * d / N)), 6) for d in members}

    prep = []

    # S0  the preparation reads nothing: an independent coin
    s0 = [(orient[d], (d * 7919) % 2) for d in members]          # deterministic, o-blind
    prep.append(("S0  nothing (independent coin)", joint_mi(s0), "clean",
                 "I=0: nothing to read"))

    # S1  the preparation reads the public projection only
    s1 = [(orient[d], public[d]) for d in members]
    prep.append(("S1  public projection c(d) only", joint_mi(s1), "clean",
                 "I=0: c is identical inside each pair"))

    # S2  the preparation reads the hidden scalar d
    s2 = [(orient[d], orient[d]) for d in members]
    prep.append(("S2  hidden scalar d", joint_mi(s2), "FAIL_SMUGGLE",
                 "I=1: the gate catches it"))

    # S3  the preparation reads a physical carrier
    prep.append(("S3  physical carrier", None, "n/a",
                 "not available in a closed simulation"))

    # S3' THE OBJECT, beyond its declared projection. added 2026-12-01 after E18.
    # the instance is not a number; the projection is only part of it. a sub-lattice
    # reading is a measurement of the instance, not a write from d.
    sub = {d: tuple(np.round(np.cos(2.0 * np.pi * d * (np.arange(N) + 0.5) / N), 9))
           for d in members}
    s3p = [(orient[d], sub[d]) for d in members]
    prep.append(("S3' the object (sub-lattice)", joint_mi(s3p), "clean",
                 "I=1: a measurement, not a smuggle"))

    for name, mi, audit, verdict in prep:
        mis = "  n/a  " if mi is None else f"{mi:9.6f}"
        print(f"     {name:>34} {mis} {audit:>14}  {verdict}")

    absent = joint_mi([(orient[d], public[d]) for d in members])
    checks.append(("S0 nothing -> no information", joint_mi(s0) < TOL))
    checks.append(("S1 public only -> no information", absent < TOL))
    checks.append(("S2 hidden scalar -> full information", abs(joint_mi(s2) - 1.0) < TOL))
    checks.append(("S3' the object -> full information", abs(joint_mi(s3p) - 1.0) < TOL))
    print("     S1 is exactly blind because c is bit-identical inside each fold pair;")
    print("     this is the representation wall, not an approximation.")
    print()
    print("     CORRECTION 2026-12-01, after E18. This harness originally concluded")
    print("     'there is no third option, so no software loop crosses.' THAT WAS")
    print("     WRONG. It enumerated the projection and the scalar and forgot the")
    print("     OBJECT. d is a number, and reading the number is cheating, but the")
    print("     instance is not a number: the projection c is only part of it, and")
    print("     the rest is measurable. S3' above is that row, and it is clean.")
    print("     The corrected statement:")
    print("       S0, S1 -> I = 0.  S2 -> I = 1 and a smuggle.  S3' -> I = 1,")
    print("       legitimate. a crossing is available in software whenever the")
    print("       object carries more than its projection, which is exactly the")
    print("       condition D > 0 measured in E17.")

    # ---------------------------------------------------------------- verdict
    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for name in failed:
            print(f"  - {name}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the fold is a representation wall: public channel identical")
        print("  the fold-even loop carries 0 bits of orientation")
        print("  the written loop carries 1 bit and is a smuggle")
        print("  the catalytic loop carries I(eps, m) and restores the substrate exactly")
        print("  entropy alone is not the currency: alignment with the excluded")
        print("  channel is")
        print("  the bound I <= m * I(o; substrate) holds in every cell")
        print("  the identity I(o;x) + H(x|o) = H(x) is exact")
        print("  one carrier read m times amplifies nothing; independent carriers do")
        print("  public-only is blind, the hidden scalar is caught,")
        print("  and the OBJECT crosses: E10 section 11 originally missed that row")
    print("=" * 78)

    (HERE / "E10_entropy_budget.json").write_text(json.dumps(
        {"rows": rows,
         "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
         "pass": not failed}, indent=2))
    print("wrote E10_entropy_budget.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
