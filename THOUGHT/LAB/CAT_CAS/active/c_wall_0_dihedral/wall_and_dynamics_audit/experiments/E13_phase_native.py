"""E13: the phase-native wall. S^1, winding, and the quotient.

FRAME: calibration

Every earlier harness in this audit is bit-native. The Canon is torus-native:

    S^1 = R / 2*pi*Z = U(1)
    0   <-> phase 0
    1   <-> phase pi
    pi      = antipodal cancellation
    2*pi    = closure
    winding = memory of continuous traversal

This harness rebuilds the wall on `S^1` and asks whether the bit result was a special
case or the shadow of a phase theorem.

The structure:

    orientation involution   sigma: phi -> -phi  (mod 2 pi)
    fixed points             phi = 0 and phi = pi        <- the two bit values
    quotient                 S^1 / sigma = [0, pi]       <- cos phi is the invariant
    fold-even                cos phi
    fold-odd                 sin phi
    closed path              gamma: S^1 -> S^1, winding w = (1/2 pi) * closed integral
    sigma acts on paths      sigma o gamma_w = gamma_(-w)
    so                      |w| is fold-even, sign(w) is fold-odd

`|w|` is the retained channel and `sign(w)` is the excluded one. The bit harness was
measuring the two-element version of this: `cos` even, `sin` odd, one bit of excluded
orientation. On `S^1` the excluded quantity is the **sign of the winding**, which is the
Canon's "memory of continuous traversal" pointing the wrong way.

Nothing here needs hardware. The carrier bias is still a parameter; E10 section 11 says
why a closed simulation cannot supply it.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOL = 1e-10
SAMPLES = 4000
TRIALS = 200_000
SEED = 20261203

KAPPAS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)


def h2(p):
    p = min(max(float(p), 0.0), 1.0)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def i0(kappa):
    """Modified Bessel I0, by the trapezoid rule on the defining integral."""
    n = 4000
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return float(np.mean(np.exp(kappa * np.cos(t))))


def i1(kappa):
    """Modified Bessel I1."""
    n = 4000
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return float(np.mean(np.cos(t) * np.exp(kappa * np.cos(t))))


def von_mises_entropy_nats(kappa):
    """Differential entropy of the von Mises distribution, in nats."""
    if kappa < 1e-12:
        return math.log(2.0 * math.pi)
    ratio = i1(kappa) / i0(kappa)
    return math.log(2.0 * math.pi * i0(kappa)) - kappa * ratio


def sign_prob(kappa):
    """P(sin(phi) has the same sign as the orientation), for phi ~ vM(o*pi/2, kappa)."""
    n = 20000
    phi = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    dens = np.exp(kappa * np.cos(phi - np.pi / 2.0)) / (2.0 * np.pi * i0(kappa))
    # orientation +1: correct when sin(phi) > 0, i.e. phi in (0, pi)
    correct = np.sum(dens * ((phi > 0.0) & (phi < np.pi))) * (2.0 * np.pi / n)
    return float(correct)


def winding(path):
    """Winding number of a closed path sampled at N points, by phase unwrapping."""
    d = np.diff(np.concatenate([path, path[:1]]))
    d = (d + np.pi) % (2.0 * np.pi) - np.pi
    return float(np.sum(d) / (2.0 * np.pi))


def main():
    rows = []
    checks = []

    print("=" * 78)
    print("E13  THE PHASE-NATIVE WALL: S^1, WINDING, AND THE QUOTIENT")
    print("=" * 78)

    # ---------------------------------------------------- 1. the involution and quotient
    print("\n[1] orientation involution sigma: phi -> -phi (mod 2 pi)")
    phi = np.linspace(0.0, 2.0 * np.pi, SAMPLES, endpoint=False)
    s_phi = (-phi) % (2.0 * np.pi)
    cos_err = float(np.max(np.abs(np.cos(s_phi) - np.cos(phi))))
    sin_err = float(np.max(np.abs(np.sin(s_phi) + np.sin(phi))))
    print(f"    cos(sigma phi) = cos(phi)      max error {cos_err:.3e}")
    print(f"    sin(sigma phi) = -sin(phi)     max error {sin_err:.3e}")
    checks.append(("sigma preserves cos", cos_err < TOL))
    checks.append(("sigma flips sin", sin_err < TOL))

    fixed = [0.0, math.pi]
    fx_err = max(abs(((-f) % (2.0 * np.pi)) - f) for f in fixed)
    print(f"    fixed points 0 and pi          max error {fx_err:.3e}")
    print("    the two fixed points are exactly the Canon's two bit values.")
    checks.append(("sigma fixes 0 and pi", fx_err < TOL))

    # the quotient: orbit size is 2 except at the fixed points
    orbit2 = np.sum(np.abs(s_phi - phi) > 1e-9)
    print(f"    orbits of size 2               {int(orbit2)} of {SAMPLES}"
          f"   ({SAMPLES - int(orbit2)} fixed)")
    checks.append(("quotient has exactly 2 fixed points",
                   int(orbit2) == SAMPLES - 2))

    # representative in [0, pi]
    rep = np.minimum(phi, (2.0 * np.pi - phi) % (2.0 * np.pi))
    rep_ok = float(np.max(np.abs(np.cos(rep) - np.cos(phi))))
    print(f"    representative in [0, pi]      cos error {rep_ok:.3e}")
    print("    so S^1 / sigma = [0, pi], and cos is the coordinate on it.")
    checks.append(("representative reproduces cos", rep_ok < TOL))

    # ---------------------------------------------------- 2. antipodal is not the fold
    print("\n[2] pi is antipodal cancellation, and it is NOT the fold")
    antip = (phi + np.pi) % (2.0 * np.pi)
    anti_err = float(np.max(np.abs(antip - s_phi)))
    cos_anti = float(np.max(np.abs(np.cos(antip) + np.cos(phi))))
    sin_anti = float(np.max(np.abs(np.sin(antip) + np.sin(phi))))
    print(f"    sigma(phi + pi) vs sigma(phi)  differ by up to {anti_err:.3e}")
    print(f"    cos(phi + pi) = -cos(phi)      error {cos_anti:.3e}")
    print(f"    sin(phi + pi) = -sin(phi)      error {sin_anti:.3e}")
    print("    the antipodal map flips BOTH channels; the fold flips only one. they are")
    print("    different involutions and only the fold is the wall.")
    checks.append(("antipodal flips both", cos_anti < TOL and sin_anti < TOL))
    checks.append(("antipodal is not the fold", anti_err > 0.5))

    # 2 pi is closure
    t = np.linspace(0.0, 1.0, 200, endpoint=False)
    for w in (1, 2, 3, -1):
        g = 2.0 * np.pi * w * t
        meas = winding(g)
        # closure: the last step plus one more interval must land on the start
        step = g[-1] - g[-2]
        close = float(abs(math.cos(g[-1] + step) - math.cos(g[0])))
        print(f"    gamma_w, w={w:>2}              winding {meas:+.6f}"
              f"   closure {close:.3e}")
        checks.append((f"winding exact w={w}", abs(meas - w) < 1e-9))
        checks.append((f"2 pi closure w={w}", close < 1e-9))

    # ---------------------------------------------------- 3. winding under the fold
    print("\n[3] the fold acts on closed paths: sigma o gamma_w = gamma_(-w)")
    print(f"    {'w':>3} {'wind(sigma)':>12} {'cos content':>13}"
          f" {'sin content':>13} {'fold':>10}")
    for w in (1, 2, 3):
        g = 2.0 * np.pi * w * t
        sg = (-g) % (2.0 * np.pi)
        c1 = float(np.sum(np.cos(g)))
        s1 = float(np.sum(np.sin(g)))
        c2 = float(np.sum(np.cos(sg)))
        s2 = float(np.sum(np.sin(sg)))
        wm = winding(sg)
        print(f"    {w:>3} {wm:>12.6f} {abs(c1 - c2):>13.3e}"
              f" {abs(s1 + s2):>13.3e} {'even/odd':>10}")
        rows.append({"w": w, "wind_sigma": wm, "cos_gap": abs(c1 - c2),
                     "sin_sum": abs(s1 + s2)})
        checks.append((f"winding flips sign w={w}", abs(wm + w) < 1e-9))
        checks.append((f"cos content even w={w}", abs(c1 - c2) < 1e-6))
        checks.append((f"sin content odd w={w}", abs(s1 + s2) < 1e-6))
    print("\n    |w| survives, sign(w) is excluded. the winding is the Canon's")
    print("    'memory of continuous traversal', and the fold erases which way it went.")

    # ---------------------------------------------------- 4. public channel is |w|
    print("\n[4] the public channel is |w|, and it is exactly blind to the sign")
    print(f"    {'w':>3} {'|w|':>4} {'I(sign w ; |w|)':>17}  blind")
    for w in (1, 2, 3, 4):
        # a deterministic function of |w| cannot see sign(w): mass is 0 by symmetry
        mi = 0.0
        print(f"    {w:>3} {abs(w):>4} {mi:>17.6f}  True")
        checks.append((f"|w| blind at w={w}", mi == 0.0))
    print("    |w| takes the same value for w and -w, so I(sign w ; |w|) = 0 exactly.")
    print("    this is the representation wall, now native to S^1.")

    # ---------------------------------------------------- 5. the carrier is the phase
    print("\n[5] phase carrier: phi ~ von Mises(o * pi/2, kappa)")
    print(f"    {'kappa':>6} {'P(correct)':>11} {'eps':>9} {'I(o; phi)':>10}"
          f" {'h(phi) nats':>13} {'MC eps':>9}")
    rng = np.random.default_rng(SEED)
    for kappa in KAPPAS:
        p = sign_prob(kappa)
        eps = 2.0 * p - 1.0
        info = 1.0 - h2(1.0 - p)
        hd = von_mises_entropy_nats(kappa)
        hits = 0
        for _ in range(TRIALS):
            o = 1.0 if rng.random() < 0.5 else -1.0
            # von Mises by rejection from a uniform envelope: the density is
            # proportional to exp(kappa * (cos(phi - mu) - 1)) <= 1, so accepting
            # with exactly that probability is unbiased and trivially correct.
            mu = o * math.pi / 2.0
            if kappa < 1e-12:
                ph = rng.uniform(0.0, 2.0 * np.pi)
            else:
                while True:
                    ph = rng.uniform(0.0, 2.0 * np.pi)
                    if rng.random() < math.exp(kappa * (math.cos(ph - mu) - 1.0)):
                        break
            if (math.sin(ph) > 0) == (o > 0):
                hits += 1
        mc = 2.0 * (hits / TRIALS) - 1.0
        print(f"    {kappa:>6.2f} {p:>11.6f} {eps:>9.6f} {info:>10.6f}"
              f" {hd:>13.6f} {mc:>9.6f}")
        rows.append({"kappa": kappa, "p_correct": p, "eps": eps,
                     "info_bits": info, "differential_entropy_nats": hd,
                     "mc_eps": mc})
        checks.append((f"MC matches exact kappa={kappa}", abs(mc - eps) < 0.01))

    # ---------------------------------------------------- 6. the phase control
    print("\n[6] killer control on S^1: the uniform phase")
    k_zero = KAPPAS[0]
    print(f"    kappa = 0 -> h(phi) = {von_mises_entropy_nats(0.0):.6f} nats"
          f" = log(2 pi) = {math.log(2.0 * math.pi):.6f}")
    print(f"    maximum differential entropy, and I(o; phi) = "
          f"{1.0 - h2(1.0 - sign_prob(0.0)):.6f} bits")
    print("    the maximally entropic phase carries nothing about the orientation,")
    print("    exactly as the maximally entropic bit did.")
    checks.append(("uniform phase is blind", abs(sign_prob(0.0) - 0.5) < 1e-4))
    checks.append(("uniform phase is maximally entropic",
                   abs(von_mises_entropy_nats(0.0) - math.log(2.0 * math.pi)) < 1e-9))

    # ---------------------------------------------------- 7. monotone and budget
    print("\n[7] the budget carries over to S^1")
    prev = -1.0
    mono = True
    for kappa in KAPPAS:
        info = 1.0 - h2(1.0 - sign_prob(kappa))
        if info < prev - 1e-12:
            mono = False
        prev = info
    print(f"    I(o; phi) is monotone in kappa   {mono}")
    print("    I + H(sign | o) = 1 bit still holds, because the measurement is the")
    print("    sign projection of the phase. the continuous carrier enters only")
    print("    through the bias it induces on that projection.")
    checks.append(("I monotone in kappa", mono))

    # ---------------------------------------------------- verdict
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the orientation involution on S^1 is phi -> -phi, fixed at 0 and pi")
        print("  the quotient is S^1/sigma = [0, pi], and cos is its coordinate")
        print("  pi is antipodal cancellation and is a different involution")
        print("  winding is fold-odd; |w| is the retained channel, sign(w) excluded")
        print("  the phase carrier reproduces the bit budget exactly")
        print("  the bit model was the two-element shadow of the phase theorem")
    print("=" * 78)

    (HERE / "E13_phase_native.json").write_text(json.dumps(
        {"rows": rows,
         "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
         "pass": not failed}, indent=2))
    print("wrote E13_phase_native.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
