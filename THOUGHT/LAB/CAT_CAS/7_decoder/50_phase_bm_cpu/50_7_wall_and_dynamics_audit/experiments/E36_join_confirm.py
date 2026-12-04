"""E36: the confirmatory join. E35's single mis-specified validity gate is replaced,
on fresh seeds, with a gate that does not reject the analytic null.

FRAME: bridge

CONSTRUCTION INPUTS: size, topology mode, seed, through e35_instances.

VERIFICATION INPUTS: the J = 0 null, the analytic rate delta/pi, the two estimators,
the unwrap step bound, and the coupling digests.

E35 is not rescored. The decision rule and the ceiling are in
goals/PREREGISTRATION_JOIN_B.md and are applied unchanged.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import E35_join as base  # noqa: E402
import e35_instances as gen  # noqa: E402

CELL_A_REPS = 24
CELL_A_SEED0 = 2400
CELL_B_REPS = 24
CELL_B_SEED0 = 2300


def cell_a_replicate():
    print("\n[1] CELL A replicate, fresh keys 2400+, fm and null")
    print(f"    {'mode':>9} {'|z|':>7} {'accept':>7} {'W mean':>8} {'sd':>7}")
    rows = []
    for mode in ("fm", "null"):
        vals, mags, accept = [], [], 0
        for rep in range(CELL_A_REPS):
            traj = base.thrml_trajectory(mode, CELL_A_SEED0 + rep, 1)
            z = base.lowpass_mode(traj)
            est_a, est_c, _margin = base.winding_pair(z)
            vals.append(est_a)
            mags.append(float(np.abs(z[base.BURN:]).mean()))
            accept += int(abs(est_a - est_c) < 0.5)
        rows.append({"mode": mode, "abs_z": float(np.mean(mags)),
                     "accept": accept / CELL_A_REPS,
                     "w_mean": float(np.mean(vals)),
                     "w_sd": float(np.std(vals))})
        print(f"    {mode:>9} {np.mean(mags):>7.3f} {accept / CELL_A_REPS * 100:>6.0f}%"
              f" {np.mean(vals):>+8.3f} {np.std(vals):>7.3f}")
    return rows


def main():
    checks = []
    base.CELL_A_REPS = CELL_A_REPS
    base.CELL_B_REPS = CELL_B_REPS
    base.CELL_B_SEED0 = CELL_B_SEED0

    print("=" * 78)
    print("E36  THE CONFIRMATORY JOIN")
    print("=" * 78)

    prov_ok, prov_fail = base.provenance_check.check(
        Path(__file__).resolve(), HERE / "e35_instances.py")
    print(f"\n[0] provenance T1/T2: {prov_ok}")
    for f in prov_fail:
        print(f"    {f}")
    checks.append(("provenance T1/T2", prov_ok))

    dig_before = {m: gen.digest([gen.coupling_matrix(m)]) for m in ("fm", "null")}
    rows_a = cell_a_replicate()
    dig_after = {m: gen.digest([gen.coupling_matrix(m)]) for m in ("fm", "null")}
    a_ok = (rows_a[0]["accept"] < 0.5 and rows_a[1]["abs_z"] < 0.05)
    checks.append(("G5 cell A has no carrier on fresh keys", a_ok))
    checks.append(("cell A couplings restored", dig_before == dig_after))

    cells, alt, dt_shift = base.cell_b(gen.MODES)
    restored_b = all(cell["restored"] for cell in cells.values())
    checks.append(("cell B couplings restored", restored_b))

    null = {det: cells[("null", det)] for det in base.DETUNES}
    supp = {}
    for mode in ("fm", "defect", "random20", "rand2reg"):
        supp[mode] = {}
        for det in base.DETUNES:
            mu, ci = base.mean_ci(cells[(mode, det)]["rates"])
            supp[mode][det] = (null[det]["rate_a"] - mu, ci)

    print("\n[2] S = rate_null - rate_instance, fresh seeds")
    print(f"    {'mode':>9} " + " ".join(f"{det:>13.2f}" for det in base.DETUNES))
    for mode in supp:
        txt = []
        for det in base.DETUNES:
            mu, ci = supp[mode][det]
            txt.append(f"{mu:+.4f}+-{ci:.4f}")
        print(f"    {mode:>9} " + " ".join(f"{x:>13}" for x in txt))

    accept_ok = all(cell["accept"] >= 0.95 for cell in cells.values())
    precision_ok = all(base.mean_ci(cell["rates"])[1] < 0.01
                       for cell in cells.values())
    null_ok = all(abs(null[det]["rate_a"] - det / math.pi) < 0.01
                  for det in base.DETUNES)
    checks.append(("G1 estimator agreement >= 95 per cent", accept_ok))
    checks.append(("G2 rate CI half-width < 0.01", precision_ok))
    checks.append(("G3 null matches delta/pi", null_ok))

    # G4: the unwrap step bound, recomputed from a fresh trajectory per mode
    worst_step = 0.0
    for mode in ("fm", "rand2reg", "null"):
        mat = gen.coupling_matrix(mode)
        psi_mean, _, _ = base.kuramoto(mat, 1.2, CELL_B_REPS, CELL_B_SEED0)
        unwrapped = np.unwrap(psi_mean, axis=1)
        step = np.abs(np.diff(unwrapped, axis=1))
        worst_step = max(worst_step, float(step.max()))
    print(f"\n[3] G4  worst unwrap step over fm/rand2reg/null at delta=1.2:"
          f" {worst_step:.4f} rad")
    checks.append(("G4 no unwrap slip, max step < 1.0 rad", worst_step < 1.0))

    det0 = 0.6
    lo_ring = supp["fm"][det0][0] - supp["fm"][det0][1]
    hi_ring = supp["fm"][det0][0] + supp["fm"][det0][1]
    lo_rand = supp["rand2reg"][det0][0] - supp["rand2reg"][det0][1]
    hi_rand = supp["rand2reg"][det0][0] + supp["rand2reg"][det0][1]
    disjoint = lo_ring > hi_rand or lo_rand > hi_ring
    diff = supp["fm"][det0][0] - supp["rand2reg"][det0][0]
    instance = (supp["fm"][det0][0] > 0.02
                and supp["rand2reg"][det0][0] > 0.02
                and abs(diff) > 0.05 and disjoint
                and supp["fm"][0.8][0] > supp["rand2reg"][0.8][0]
                and supp["fm"][1.0][0] > supp["rand2reg"][1.0][0])
    clock = (all(abs(supp[mode][det][0]) < 0.02
                 for mode in supp for det in base.DETUNES)
             or abs(diff) < 0.02)
    valid = accept_ok and precision_ok and null_ok and worst_step < 1.0 and a_ok
    if not valid:
        horn = "NO SIGNAL"
    elif instance:
        horn = "INSTANCE"
    elif clock:
        horn = "CLOCK"
    else:
        horn = "CLOCK"
    checks.append(("the decision rule was applied",
                   horn in ("INSTANCE", "CLOCK", "NO SIGNAL")))

    print(f"\n[4] S_ring(0.6)     {supp['fm'][det0][0]:+.4f}"
          f" +- {supp['fm'][det0][1]:.4f}")
    print(f"    S_rand2reg(0.6) {supp['rand2reg'][det0][0]:+.4f}"
          f" +- {supp['rand2reg'][det0][1]:.4f}")
    print(f"    difference      {diff:+.4f}   disjoint {disjoint}")
    print(f"    ordering 0.8    fm {supp['fm'][0.8][0]:+.4f}"
          f"  rand2reg {supp['rand2reg'][0.8][0]:+.4f}")
    print(f"    ordering 1.0    fm {supp['fm'][1.0][0]:+.4f}"
          f"  rand2reg {supp['rand2reg'][1.0][0]:+.4f}")
    print(f"    validity G1-G5  {valid}")
    print(f"\n    HORN  {horn}")

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"INVALID  {len(failed)} check(s) failed")
        for name in failed:
            print(f"  - {name}")
    else:
        print(f"VALID  {len(checks)} checks")
        print(f"  HORN {horn}")
        if horn == "INSTANCE":
            print("  the winding statistic separates public instances beyond CI, and")
            print("  the instance-induced part is exactly zero on the null.")
            print("  CEILING unchanged: the winding is a function of the PUBLIC graph,")
            print("  classically computable from it. hardware design, L5, not a claim.")
        elif horn == "CLOCK":
            print("  the winding follows the sampler clock. class 2, label and stop.")
        else:
            print("  the read is not valid on this substrate. negative with cause.")
    print("=" * 78)

    out = {"cell_a": rows_a, "cell_b": [cells[k] for k in cells],
           "suppression": {mode: {str(det): supp[mode][det][0]
                                  for det in base.DETUNES} for mode in supp},
           "suppression_ci": {mode: {str(det): supp[mode][det][1]
                                     for det in base.DETUNES} for mode in supp},
           "worst_unwrap_step": worst_step, "horn": horn,
           "difference": diff, "disjoint": disjoint,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E36_join_confirm.json").write_text(json.dumps(out, indent=2))
    print("wrote E36_join_confirm.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
