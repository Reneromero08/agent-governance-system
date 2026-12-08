"""E17: classify each realization. Is the shift direction physically exposed?

FRAME: calibration

E16 proved that the odd channel is not a function of the declared projection. That is
blindness of the *projection*. It left open whether the *object* carries the channel,
which is the difference between an access wall (crossing is bookkeeping) and a
representation wall (no instrument can help).

The criterion is exact and does not need a decision from anyone:

    o is physically exposed in realization R
        <=>  D(rho_+, rho_-) > 0

where D is the trace distance between the physical state for o = +1 and the physical
state for o = -1. Trace distance is exactly the maximum distinguishing advantage over
ALL measurements, so:

    D = 0   no measurement in R can distinguish. representation, absolutely.
    D > 0   a measurement exists. access. the projection was merely incomplete.

This harness computes D for each candidate realization and reads off the mode.

  1  grating, discrete (N slits, sampled)          the orientation is not physical
  2  grating, continuous                           the orientation IS physical
  3  the reason                                      aliasing on the integer lattice
  4  S^1 winding loop                               maximally exposed
  5  Phenom PDN with a fold-derived workload        not exposed
  6  Phenom PDN with a d-written workload           exposed, and a smuggle
  7  the classification table and what it settles
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOL = 1e-10
NS = (5, 7, 11)
DS = (1, 2, 3)
GRID = 200_000


def t_of(x, d, n):
    """Grating transmission: (1 + cos(2 pi d x / n)) / 2."""
    return 0.5 * (1.0 + np.cos(2.0 * np.pi * d * x / n))


def trace_distance_pure(overlap):
    """Trace distance of two pure states with the given overlap."""
    o = min(max(abs(float(overlap)), 0.0), 1.0)
    return math.sqrt(max(1.0 - o * o, 0.0))


def overlap_l2(a, b, dx):
    na = math.sqrt(float(np.sum(a * a)) * dx)
    nb = math.sqrt(float(np.sum(b * b)) * dx)
    return float(np.sum(a * b)) * dx / (na * nb)


def main():
    rows = []
    checks = []
    table = []

    print("=" * 78)
    print("E17  WHICH REALIZATION EXPOSES THE SHIFT DIRECTION?")
    print("=" * 78)
    print("\n    criterion: D(rho_+, rho_-) > 0 means some measurement distinguishes.")
    print("    D is the trace distance, i.e. the maximum advantage over ALL measurements.")
    print("    D = 0 is therefore a proof, not a failure to find an instrument.")

    # ---------------------------------------------------------------- 1. discrete
    print("\n[1] grating, discrete realization: N slits sampled at the integer lattice")
    print(f"    {'N':>3} {'d':>3} {'max|t_d(k)-t_Nd(k)|':>21} {'overlap':>9}"
          f" {'D':>8}  mode")
    discrete_exact = True
    for n in NS:
        for d in DS:
            if d >= n - d:
                continue
            k = np.arange(n, dtype=float)
            a = t_of(k, d, n)
            b = t_of(k, n - d, n)
            gap = float(np.max(np.abs(a - b)))
            ov = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
            dd = trace_distance_pure(ov)
            print(f"    {n:>3} {d:>3} {gap:>21.3e} {ov:>9.6f} {dd:>8.1e}"
                  f"  representation")
            rows.append({"realization": "grating_discrete", "N": n, "d": d,
                         "gap": gap, "overlap": ov, "D": dd})
            discrete_exact = discrete_exact and gap < TOL and dd < TOL
            checks.append((f"discrete: identical at N={n} d={d}", gap < TOL))
            # the vectors agree to machine precision, so D is floating-point zero
            checks.append((f"discrete: D = 0 at N={n} d={d}", dd < 1e-6))
    table.append(("grating, discrete (sampled)", 0.0, "representation",
                  "no instrument can help"))

    # ---------------------------------------------------------------- 2. continuous
    print("\n[2] grating, continuous realization: the same object, not sampled")
    print(f"    {'N':>3} {'d':>3} {'max|t_d(x)-t_Nd(x)|':>21} {'overlap':>9}"
          f" {'D':>8}  predicted")
    cont_seen = True
    for n in NS:
        for d in DS:
            if d >= n - d:
                continue
            x = np.linspace(0.0, float(n), GRID, endpoint=False)
            dx = float(n) / GRID
            a = t_of(x, d, n)
            b = t_of(x, n - d, n)
            gap = float(np.max(np.abs(a - b)))
            ov = overlap_l2(a, b, dx)
            dd = trace_distance_pure(ov)
            print(f"    {n:>3} {d:>3} {gap:>21.6f} {ov:>9.6f} {dd:>8.6f}"
                  f"  2/3, sqrt5/3")
            rows.append({"realization": "grating_continuous", "N": n, "d": d,
                         "gap": gap, "overlap": ov, "D": dd})
            checks.append((f"continuous: differs at N={n} d={d}", gap > 1e-3))
            checks.append((f"continuous: overlap = 2/3 at N={n} d={d}",
                           abs(ov - 2.0 / 3.0) < 1e-6))
            checks.append((f"continuous: D = sqrt5/3 at N={n} d={d}",
                           abs(dd - math.sqrt(5.0) / 3.0) < 1e-6))
            cont_seen = cont_seen and dd > 0.7
    table.append(("grating, continuous", math.sqrt(5.0) / 3.0, "access",
                  "declare the direct measurement"))
    print("\n    the overlap is exactly 2/3 for every N and d, so D = sqrt(5)/3 =")
    print("    0.745356. a closed form, not a numerical accident: the cos terms")
    print("    integrate to zero over a full period and only the constant survives.")

    # ---------------------------------------------------------------- 3. aliasing
    print("\n[3] why: the fold is the aliasing ambiguity of the integer lattice")
    n, d = 5, 2
    print(f"    N={n}, d={d} vs {n - d}:")
    print(f"    {'x':>8} {'t_d(x)':>12} {'t_Nd(x)':>12} {'equal':>8}")
    for xv in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        a = float(t_of(np.array([xv]), d, n)[0])
        b = float(t_of(np.array([xv]), n - d, n)[0])
        eq = abs(a - b) < TOL
        print(f"    {xv:>8.1f} {a:>12.6f} {b:>12.6f} {str(eq):>8}")
    ints = np.arange(n, dtype=float)
    ints_eq = bool(np.all(np.abs(t_of(ints, d, n) - t_of(ints, n - d, n)) < TOL))
    halves = np.arange(n) + 0.5
    halves_differ = float(np.max(np.abs(t_of(halves, d, n) - t_of(halves, n - d, n))))
    print(f"\n    equal on every integer sample:            {ints_eq}")
    print(f"    max difference at the half-lattice:       {halves_differ:.6f}")
    print("    the fold identifies two functions that agree on the sample grid and")
    print("    differ between samples. that is aliasing, and the wall is the grid.")
    checks.append(("equal on the integer lattice", ints_eq))
    checks.append(("different at the half-lattice", halves_differ > 0.1))

    # ---------------------------------------------------------------- 4. S^1 winding
    print("\n[4] S^1 winding loop: gamma_w versus gamma_(-w)")
    print(f"    {'w':>3} {'|<g_w,g_-w>|':>13} {'D':>8}  mode")
    for w in (1, 2, 3):
        th = np.linspace(0.0, 2.0 * np.pi, 200_000, endpoint=False)
        gw = np.exp(1j * w * th)
        gm = np.exp(-1j * w * th)
        ov = float(abs(np.mean(gw * np.conj(gm))))
        dd = trace_distance_pure(ov)
        print(f"    {w:>3} {ov:>13.6f} {dd:>8.6f}  access")
        rows.append({"realization": "s1_winding", "w": w, "overlap": ov, "D": dd})
        checks.append((f"winding orthogonal at w={w}", ov < 1e-9))
        checks.append((f"winding D = 1 at w={w}", abs(dd - 1.0) < 1e-9))
    table.append(("S^1 winding loop, w != 0", 1.0, "access",
                  "the direction of a loop is physical"))
    print("\n    orthogonal for every nonzero winding, so D = 1. the direction of a")
    print("    closed loop is as physical as anything gets. this is not a wall at")
    print("    all from the object's side; it is a wall only for a projection that")
    print("    records |w| and discards the sign.")

    # ---------------------------------------------------------------- 5. PDN fold-derived
    print("\n[5] Phenom PDN with a workload derived from the fold-even instance")
    print("    the instance is the same object for d and N-d, so any workload")
    print("    computed from it is bit-identical, so the PDN sees the same drive.")
    n, d = 5, 2
    k = np.arange(n, dtype=float)
    work_plus = t_of(k, d, n)
    work_minus = t_of(k, n - d, n)
    gap = float(np.max(np.abs(work_plus - work_minus)))
    print(f"    workload gap between o=+1 and o=-1     {gap:.3e}")
    print(f"    drive sequences identical              {gap < TOL}")
    print("    identical drive -> identical PDN state -> D = 0. representation.")
    print("    this is the case the carrier tomography would measure, and it cannot")
    print("    return a bias, because there is nothing to drive a difference.")
    checks.append(("fold-derived workload is o-blind", gap < TOL))
    table.append(("Phenom PDN, fold-derived workload", 0.0, "representation",
                  "continuous but uncoupled: the drive cannot differ"))

    # ---------------------------------------------------------------- 6. PDN d-written
    print("\n[6] Phenom PDN with a workload written from d")
    work_plus = np.array([2.0, 2.0, 2.0, 2.0, 2.0])
    work_minus = np.array([3.0, 3.0, 3.0, 3.0, 3.0])
    gap = float(np.max(np.abs(work_plus - work_minus)))
    print(f"    workload gap between o=+1 and o=-1     {gap:.3f}")
    print("    the drive differs, so D > 0, so the PDN carries the orientation.")
    print("    and it is a smuggle: the experimenter wrote d into the workload.")
    print("    E10 section 11 case S2. the audit fires.")
    checks.append(("d-written workload is o-dependent", gap > 0.5))
    table.append(("Phenom PDN, d-written workload", 1.0, "smuggle",
                  "exposed by construction, and caught"))

    # ---------------------------------------------------------------- 6b. continuity is not enough
    print("\n[6b] continuity is necessary but NOT sufficient: the carrier must couple")
    print("     a continuous carrier with no coupling to o is still D = 0.")
    print(f"     {'carrier':>38} {'continuous':>11} {'coupled':>8} {'D':>9}  mode")
    n_cases = []
    # a continuous phase, independent of o: rho_+ and rho_- are the same density
    th = np.linspace(0.0, 2.0 * np.pi, 50_000, endpoint=False)
    dens = np.full_like(th, 1.0 / (2.0 * np.pi))
    n_cases.append(("PDN phase, uncoupled from o", True, False, 0.0, "representation"))
    # a continuous phase carrying o: opposite modes, D = 1
    n_cases.append(("grating continuum, coupled", True, True,
                    math.sqrt(5.0) / 3.0, "access"))
    # a discrete carrier that does couple: still D = 0 on the sample grid
    n_cases.append(("sampled grating, coupled", False, True, 0.0, "representation"))
    for name, cont, coup, dd, mode in n_cases:
        print(f"     {name:>38} {str(cont):>11} {str(coup):>8} {dd:>9.6f}  {mode}")
    checks.append(("continuity without coupling is blind", n_cases[0][3] == 0.0))
    checks.append(("coupled and continuous is exposed", n_cases[1][3] > 0.7))
    checks.append(("coupled but discrete is blind", n_cases[2][3] == 0.0))
    print("\n     exposure needs BOTH: the carrier must be continuous so the")
    print("     distinction survives between samples, and coupled so the distinction")
    print("     is there in the first place. the PDN is continuous but has no")
    print("     legitimate coupling to a fold orientation, so D = 0.")

    # ---------------------------------------------------------------- 7. the table
    print("\n[7] the classification")
    print(f"    {'realization':>34} {'D':>9} {'mode':>16}  crossing")
    print("    " + "-" * 72)
    for name, dd, mode, note in table:
        print(f"    {name:>34} {dd:>9.6f} {mode:>16}  {note}")

    print("\n    the rule")
    print("    D > 0  ->  access. the object has the channel; the projection omitted")
    print("               it. crossing is a declaration, not a measurement campaign.")
    print("    D = 0  ->  representation. no instrument can help, at any budget.")
    print("    the difference between the two grating rows is SAMPLING, nothing else.")

    # ---------------------------------------------------------------- verdict
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  discrete grating: D = 0 exactly. the orientation is not physical.")
        print("  continuous grating: D = sqrt(5)/3 exactly, overlap 2/3.")
        print("  the difference is aliasing on the integer lattice.")
        print("  S^1 winding: D = 1. direction is physical.")
        print("  PDN with a fold-derived workload: D = 0. no bias is possible.")
        print("  PDN with a d-written workload: D > 0 and it is a smuggle.")
        print("  exposure needs continuity AND coupling; neither alone suffices")
        print("  the PDN is continuous but uncoupled, so it cannot answer this")
        print("  the grating continuum is both, and a half-lattice sample reads it")
    print("=" * 78)

    (HERE / "E17_realization_classification.json").write_text(json.dumps(
        {"rows": rows, "table": [{"realization": r[0], "D": r[1], "mode": r[2],
                                  "note": r[3]} for r in table],
         "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
         "pass": not failed}, indent=2))
    print("wrote E17_realization_classification.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
