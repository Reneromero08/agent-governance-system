"""Replay the finite degree-four classification, coordinate tests and independent solver.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, finite four-bit classification and coordinate sensitivity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: binary linear shifts and arbitrary Boolean readouts only
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Permit both direct script execution and python -m d4_audit.<module>.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = Path(__file__).resolve().parent.name

from . import basis, census, cover as lattice, plane_test as planes

require = census.require
ref = census.ref


def digest(obj):
    return census.sha(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def build(root, component):
    if component == "exact":
        args = ["gcc", "-std=c99", "-O2", census.PARENT / "i6_exact_solver.c"]
    else:
        args = ["g++", "-std=c++17", "-O3", census.HOME / (component + ".cpp")]
    subprocess.run(args + ["-Wall", "-Wextra", "-Werror", "-o", root / component],
                   check=True)


def sequence(root, program, width, matrices):
    inp = "".join(" ".join(map(str, [width] + sum(a, []))) + "\n" for a in matrices)
    proc = subprocess.run([root / program], input=inp, capture_output=True, text=True)
    require(proc.returncode == 0, f"{program}: {proc.stderr[:400]}")
    out = list(map(int, proc.stdout.split()))
    require(len(out) == len(matrices), "truncated solver output")
    return out


def compare(rows, labels):
    require(len(rows) == len(labels) == 1195, "eleven-bit coverage")
    fresh = [not k for _, _, _, k in rows]
    return dict(classes=len(labels), sat=sum(labels), unsat=labels.count(False),
                fresh=sum(fresh), fresh_sat=sum(x and y for x, y in zip(labels, fresh)),
                sat_mass=sum(m for (m, _, _, _), y in zip(rows, labels) if y),
                unsat_mass=sum(m for (m, _, _, _), y in zip(rows, labels) if not y),
                labels_sha256=census.sha(bytes(labels)))


def classify(root, workers):
    """No original labels, plane catalog or restricted tests enter the two solvers."""
    kernels = {(): 1}
    kernels.update({b: m for _, m, b in census.spaces(root)})
    require(len(kernels) == 54600, "orbit count")
    verdict, widths = {}, {}
    for s in range(10, 17):
        level = [b for b in kernels if len(b) == 16-s]
        maps = [ref.tuple_from_kernel(b, s) for b in level]
        for b, a in zip(level, maps):
            require(ref.i5_free_tuple(a, s=s), "inadmissible output")
            require(len(b) == ref.rank_vecs(b), "dependent representative")
            for w in b:
                z = 0
                for i, c in enumerate(a):
                    z ^= ref.apply_cols(c, (w >> (4*i)) & 15)
                require(z == 0, "quotient does not realize kernel")
        with ThreadPoolExecutor(workers) as pool:
            def batch(program, items, n):
                return list(itertools.chain.from_iterable(pool.map(
                    lambda group: sequence(root, program, s, group), itertools.batched(items, n))))
            grades = batch("graded", maps, 256)
            # A return of 1 is a genuine lower-degree lifting failure.
            require(set(grades) <= {0, 2}, f"inspect lower-degree residual at width {s}")
            rejections = [a for a, g in zip(maps, grades) if g == 0]
            sizes = batch("lift", rejections, 48)
        for a, size in zip(rejections, sizes, strict=True):
            require(size > 0, f"unresolved lift at degree {-size}: {a}")
        verdict.update({b: g == 2 for b, g in zip(level, grades, strict=True)})
        widths[str(s)] = dict(classes=len(level), sat=grades.count(2), unsat=len(sizes),
                              mass=sum(kernels[b] for b in level),
                              sat_mass=sum(kernels[b] for b in level if verdict[b]),
                              states_checked=grades.count(2) * (16 << s),
                              proof_rows=[min(sizes), max(sizes)] if sizes else [],
                              certificate_sizes_sha256=digest(sizes),
                              grades_sha256=census.sha(bytes(grades)))
        print("checked rank", s, "classes", len(level), "parity proofs", len(sizes),
              file=sys.stderr, flush=True)
    cover = lattice.check_cover(root, kernels, verdict)
    minimal = [b for v in cover.values() for b in v["minimal"]]
    require(tuple(minimal) == planes.PLANES, "minimal obstruction catalog changed")
    require(len(planes.CATALOG) == 10620, "unexpected catalog cardinality")
    for w in range(65536):
        require(planes.circuit(planes.slots(w)) == bool(ref.FORBIDDEN[w]), "local predicate")
    for b, label in verdict.items():
        a = ref.tuple_from_kernel(b, 16-len(b))
        require((planes.obstruction(a) is None) == label, f"plane test disagrees for {b}")
    require(planes.obstruction(ref.A10_QUAD30_FLOOR) == (7994,), "single word control")
    return dict(widths=widths, classes=len(kernels), labeled=sum(kernels.values()),
                sat=sum(verdict.values()), unsat=sum(not v for v in verdict.values()),
                checked_planes=len(planes.CATALOG), minimal=[list(b) for b in minimal],
                incidences=[v["incidence"] for v in cover.values()])


def unrestricted_result(rows, records):
    labels = [z[0] for z in records]
    require(labels == [planes.obstruction(a) is None for _, _, a, _ in rows],
            "unrestricted solver disagrees with the plane test")
    return dict(**compare(rows, labels), certificates_sha256=digest(records),
                checked_sat_states=sum(n for y, n, _ in records if y),
                checked_unsat_rows=sum(n for y, n, _ in records if not y))


def coordinate_result(rows, hits, published):
    require(len(hits) == 766+3*len(rows) and len(published) == 3*len(census.reference()),
            "wrong number of basis results")
    sweep, pairs = hits[:766], list(itertools.batched(hits[766:], 3))
    require(sweep[0] == 5 and sweep[3] == 4 and set(sweep[1:]) <= {0, 3, 4},
            "published case did not reproduce")
    misses = [[0] + [i for i in range(1, 256) if not sweep[255*j+i]] for j in range(3)]
    # Compose shears only on the same control bit. This is post-hoc.
    cover = [k for k in range(1, 256) if all(not any(v ^ k in m for v in m) for m in misses)]
    cover.sort(key=lambda k: (k.bit_count(), k))
    require(cover and cover[0] == 19, "sensitivity result changed")

    def describe(data, labels):
        require(len(data) == len(labels) and all(h in (0, 3, 4) for t in data for h in t),
                "bad coordinate codes")
        require(not any(ok and any(t) for t, ok in zip(data, labels)), "false positive")
        return dict(cases=len(labels), rejected=labels.count(False),
                    r3=[col.count(3) for col in zip(*data)],
                    r4=[sum(bool(h) for h in col) for col in zip(*data)],
                    r4_union=sum(any(t) for t in data),
                    paired=dict(sorted(Counter("".join(map(str,t)) for t in data).items())))

    labels = [planes.obstruction(a) is None for _, _, a, _ in rows]
    fresh = [(t, y) for t, y, row in zip(pairs, labels, rows) if not row[3]]
    return dict(**compare(rows, labels), paired=describe(pairs, labels),
                fresh_paired=describe(*zip(*fresh)),
                original=describe(list(itertools.batched(published, 3)),
                                  [planes.obstruction(a) is None for a in census.reference().values()]),
                by_control_misses=misses, by_control_gains=[256-len(m) for m in misses],
                working_second_masks=len(cover), first_min_weight_mask=cover[0],
                misses_after_mask3=[[v for v in m if v ^ 3 in m] for m in misses],
                codes_sha256=census.sha(bytes(hits+published)))


def coordinates(root, rows, workers):
    old = census.reference()
    jobs = list(basis.sweep_jobs(root)) + list(basis.paired_jobs(root, rows))
    extra = [(root, a, (m,0,0), False) for a in old.values() for m in (0,3,19)]
    with ThreadPoolExecutor(workers) as pool:
        hits = list(pool.map(basis.first_hit, jobs))
        published = list(pool.map(basis.first_hit, extra))
    expected = [0 if planes.obstruction(a) else 2 for _, _, a, _ in rows]
    for masks in basis.BASES:
        require(sequence(root, "graded", 11, [basis.change(a, masks) for _, _, a, _ in rows])
                == expected, "D4 basis mismatch")
    require(sequence(root, "graded", 11, [basis.change(a, m) for _, a, m, _ in basis.sweep_jobs(root)])
            == [0]*766, "D4 sweep mismatch")
    return coordinate_result(rows, hits, published)


def make_root(scratch):
    if not scratch or not scratch.is_dir():
        raise ValueError("provide a managed disk payload with --scratch")
    fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", scratch],
                                 text=True).strip()
    require(fs and fs not in ("tmpfs", "ramfs", "devtmpfs"), "disk scratch required")
    root = Path(tempfile.mkdtemp(prefix="d4-", dir=scratch))
    os.environ.update(TMPDIR=str(root), TMP=str(root), TEMP=str(root))
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", nargs="?", default="all",
                        choices=["all", "census", "classification", "coordinates", "exact"])
    parser.add_argument("--scratch", type=Path, default=os.environ.get("AGS_LAB_SCRATCH"))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    opt = parser.parse_args()
    root = make_root(opt.scratch)
    build(root, "orbits")
    with (root / "orbits.txt").open("xb") as target:
        subprocess.run([root / "orbits"], check=True, stdout=target)
    rows = list(census.cases(root))
    out = dict(census_sha256=census.CENSUS, sources=census.PINS,
               protocol_sha256=census.sha((census.HOME / "PROTOCOL.md").read_bytes()))
    if opt.part in ("classification", "coordinates", "all"):
        build(root, "graded")
    if opt.part in ("classification", "all"):
        build(root, "lift")
        out["classification"] = classify(root, opt.workers)
    if opt.part in ("coordinates", "exact", "all"):
        build(root, "exact")
    if opt.part in ("coordinates", "all"):
        out["coordinates"] = coordinates(root, rows, opt.workers)
    if opt.part in ("exact", "all"):
        with ThreadPoolExecutor(opt.workers) as pool:
            records = list(pool.map(census.unrestricted, [(root, a) for _, _, a, _ in rows]))
        out["exact"] = unrestricted_result(rows, records)
        determinant = [not ref.homog_check_unsat(a, 4, 11)[0] for _, _, a, _ in rows]
        require(determinant == [z[0] for z in records], "reference D4 vs full mismatch")
    print(json.dumps(out, sort_keys=True, indent=2))
    expected = json.loads((census.HOME / "results.json").read_bytes())
    for key, value in out.items():
        require(value == expected[key], f"mismatch in {key}")
    print("verified", opt.part, file=sys.stderr)


if __name__ == "__main__":
    main()
