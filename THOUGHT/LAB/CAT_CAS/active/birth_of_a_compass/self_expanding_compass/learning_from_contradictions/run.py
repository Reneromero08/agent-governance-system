"""Reproduce the Wall 3 reduction with the learned probe and its controls.

FRAME: calibration
CONSTRUCTION INPUTS: pinned 11-bit columns and inherited probe
VERIFICATION INPUTS: exact solver, compiled gates, two enumerators and Lean
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate register maps from parity obstructions on C-Wall 3
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-call binary linear shifts and arbitrary binary readouts
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from classify import classify
from cycles import require
from generator import solve_plane
from kernel import verify, anf
from machine import test_machine
from wall_loop import source_data, feedback, recover, compare, complete, solve, oracle, blocks
from witness import apply, reference, replay, sums

ROOT = Path(__file__).resolve().parent


def standalone():
    scratch = Path(os.environ["TMPDIR"]).resolve(strict=True)
    fs = subprocess.check_output(["findmnt", "-T", str(scratch), "-n", "-o", "FSTYPE"],
                                 text=True).strip()
    require(fs and fs not in ("tmpfs", "ramfs"), "use managed disk Scratch")
    exe = scratch / ("exclude-wall3-" + str(os.getpid()))
    require(not exe.exists(), "existing executable")
    subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
                    "-pedantic", str(ROOT/"exclude.cpp"), "-o", str(exe)], check=True)
    return json.loads(subprocess.check_output([str(exe)]))


def find():
    # Fast reproduction requires only the standard library and the pinned
    # sibling solver. No answer file, learned model, or compiler needed.
    early = source_data()
    late = feedback(early)
    pool, _ = solve_plane(tuple(late["plane"]), recover(late), limit=1)
    cols, tables = solve(pool[0])
    print("Ten-bit columns", cols)
    print("Executions", test_machine(cols, tables))


def run(mode):
    from retain import retained, probe, digest
    from cycles import compile_edges
    start = monotonic()

    def mark(title):
        print(title, "%.2fs" % (monotonic()-start), flush=True)

    lower = standalone()
    require(lower["seven_spaces"] == 0 and lower["six_space_extensions"] > 0, "lower bound")
    print("Independent search", lower, flush=True)
    early, first = retained("folds", mode, source_data())
    require(oracle().exact_f2_solve_readouts(blocks(early["cols"]), 4, 11) is not None,
            "failed reference control")
    late, second = retained("feedback", mode, feedback(early))
    # Falsification. Damage the address quotient, the matching and RHS.
    inputs, edges = replay(reference(), early["folds"][0], 1)
    for mutation in (lambda: replay(reference(), early["folds"][0], 2),
                     lambda: compile_edges(inputs, [edges[0][1:]]+edges[1:]),
                     lambda: compile_edges([0]*16, edges)):
        try:
            mutation()
        except ValueError:
            continue
        raise ValueError("accepted damaged proof")
    mark("Compiled and reopened")
    control = compare(early, late)
    mark("Compared with same start and candidate budget")
    reader, report = probe()
    mark("Restored EIGEN_BUDDY")
    search = complete(late, reader)
    counts = report()
    print("Probe totals", counts["probes"], flush=True)
    mark("Exhausted seven planes")
    require(search["bases"][:len(control["feedback"]["bases"])] ==
            control["feedback"]["bases"], "changed prefix")
    summary = classify(search["bases"], recover(late))
    require(lower["allowed"] + len(recover(late)) == 65535, "mismatched word count")
    print("Classification", summary, flush=True)
    mark("Classified")
    cols, tables = solve(search["bases"][0])
    require(any(apply(early["cols"], x) == 0 and apply(cols, x) != 0
                for x in range(1, 65536)),
            "linear fold of the reference")
    execution = test_machine(cols, tables)
    print("Ten-bit columns", cols, "executions", execution["executions"], flush=True)
    mark("Restored")
    kernel = verify(mode, cols, tables)
    mark("Verified in Lean")
    sources = {p.name:digest(p.read_bytes()) for p in sorted(ROOT.iterdir())
               if p.suffix in (".py", ".cpp", ".lean")}
    retained("ten", mode, dict(sources=sources, prior=first, corrected=second,
             arms=control, reader=counts, search=search, classification=summary,
             crosscheck=lower, columns=cols, polynomials=list(map(anf, tables)),
             machine=execution, lean=kernel, rejected_mutations=3))
    mark("Complete")


if __name__ == "__main__":
    if sys.flags.optimize or len(sys.argv) != 2 or sys.argv[1] not in ("find", "record", "check"):
        raise SystemExit("Use python -B run.py find, record or check")
    if sys.argv[1] == "find":
        find()
    else:
        run(sys.argv[1])
