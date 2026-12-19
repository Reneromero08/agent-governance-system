"""Measure changes of binary coordinates in the phase-tape computation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, fixed-width execution under changes of basis
BRANCH_STATUS: OPEN
OFF_MOONSHOT: host calibration of finite binary linear shifts with Boolean readouts
"""
import argparse
import ast
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import struct
import tempfile
import time

HERE = Path(__file__).resolve().parent
COMPASS = HERE.parents[2] / "birth_of_a_compass"
K = COMPASS / "neon_compass_aids/knowability_bridge"
LEAN = COMPASS / "self_expanding_compass/learning_from_contradictions/Ten.lean"
GUEST = K / "qemu_b5_phase_guest.c"
PINS = {
    LEAN: "2949aaea1f378dab313a5eaedc8ece387c47400b73f5ec20bd3eb5226d078d98",
    GUEST: "ede699d5e5618c1cf6c4e7ae5bbdf280790954a4c58c62829655684055552169",
    K / "compass_holo_b5_qemu_stack.py": "86c1d700771bd74502418004ec3cdbd488fec54558b36ee4b7bf4e3cb3d97cb7",
    K / "compass_autonomous_wall3_loop.py": "34481219e4841d1c7a1f00b91a4130c220ef8bef3407522c3ee89587b76ba731",
}


def solve(work, tree, a, s):
    # Read the pinned C template as data. No need to load the VM orchestrator.
    m = len(a)
    solver = next(f for f in tree.body if getattr(f, "name", "") == "solve_deg_le_m_c99")
    fmt = next(v for v in ast.walk(solver) if isinstance(v, ast.JoinedStr)
               and isinstance(v.values[0], ast.Constant) and "#include" in v.values[0].value)
    src, exe, binary = (work / f"solver{s}{ext}" for ext in (".c", "", ".bin"))
    fields = dict(s=s, m=m, out_bin=binary, a_init=", ".join(array(row) for row in a))
    src.write_text("".join(str(fields[v.value.id]) if isinstance(v, ast.FormattedValue)
                           else v.value for v in fmt.values))
    subprocess.run(["gcc", "-O3", "-march=native", "-o", exe, src], check=True)
    info = json.loads(subprocess.check_output([exe]))
    assert info["p1_errs"] == info["p0_errs"] == 0 and info["nk2_drop_f0_errs"] > 0
    buf = binary.read_bytes()
    words = struct.unpack(f"<{len(buf)//4}I", buf)
    off = list(itertools.accumulate(words[:m+1], initial=m+1))
    assert off[-1] == len(words)
    return [list(words[i:j]) for i, j in zip(off, off[1:])]


def mixing(a, s=17):
    # Reconstruct the guest's deterministic unit-column completion and inverse.
    fwd, inv = [], []
    for row in a:
        basis, cols = [], []
        for c in row + [1 << i for i in range(s)]:
            v = c
            for b in basis:
                v = min(v, v ^ b)
            if v:
                basis.append(v)
                cols.append(c)
        assert cols[:len(row)] == row and len(cols) == s
        rows = [sum(((c >> i) & 1) << j for j, c in enumerate(cols)) for i in range(s)]
        fwd.append(rows)
        block = [r | (1 << (s+i)) for i, r in enumerate(rows)]
        for i in range(s):
            k = next(k for k in range(i, s) if block[k] & (1 << i))
            block[i], block[k] = block[k], block[i]
            for j in range(s):
                if i != j and block[j] & (1 << i):
                    block[j] ^= block[i]
        assert [r % (1 << s) for r in block] == [1 << i for i in range(s)]
        inv.append([r >> s for r in block])
    return fwd, inv


def inputs(work):
    for path, digest in PINS.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed: {path}")
    tree = ast.parse((K / "compass_holo_b5_qemu_stack.py").read_text())
    const = {v.target.id: ast.literal_eval(v.value) for v in tree.body
             if isinstance(v, ast.AnnAssign) and v.target.id in ("B4_STAR_S11", "B5_TRIPLE_STAR_S17")}
    text = LEAN.read_text().split("\ntheorem ten")[0]
    ten = []
    for i in range(5):
        body = text.split(f"def f{i} (")[1].split(":=", 1)[1].split("\ndef f")[0]
        ten.append([sum(1 << int(v) for v in re.findall(r"r(\d+)", term))
                    for term in re.findall(r"\(([^()]*)\)", body)])
    assert list(map(len, ten)) == [15, 20, 16, 26, 17]
    data = {10: ([[1, 2, 4, 8], [16, 32, 64, 128], [17, 34, 72, 140],
                  [256, 512, 132, 200]], ten)}
    for s, a in [(11, const["B4_STAR_S11"]), (17, const["B5_TRIPLE_STAR_S17"])]:
        polys = solve(work, tree, a, s)
        print(s, list(map(len, polys)), flush=True)
        data[s] = a, polys
    return data, mixing(data[17][0])

def masks(poly):
    while poly:
        bit = poly & -poly
        yield bit.bit_length() - 1
        poly ^= bit


def shear(n, op):
    i, j = op
    return n ^ (((n >> i) & 1) << j)


def change(a, ops):
    for op in ops:
        a = [[shear(c, op) for c in row] for row in a]
    return a


def optimize(s, a, polys):
    # Bit m is the coefficient of the squarefree monomial with mask m.
    start = tuple(sum(1 << m for m in f) for f in polys)
    bits = range(s)
    sel = [(((1 << (1 << s)) - 1) // (1 + (1 << (1 << i)))) << (1 << i) for i in bits]
    moves = list(itertools.permutations(bits, 2))

    def update(p, op):
        i, j = op
        # x_j -> x_j + x_i. Remove x_j then multiply by x_i, using x_i^2 = x_i.
        out = []
        for f in p:
            d = (f & sel[j]) >> (1 << j)
            have = d & sel[i]
            out.append(f ^ have ^ ((d ^ have) << (1 << i)))
        return tuple(out)

    def plan(ops):
        p = start
        for op in ops:
            p = update(p, op)
        return change(a, ops), [list(masks(f)) for f in p], ops

    def descend(restarts):
        rng = random.Random(1701 + s)
        best, path = (sum(map(int.bit_count, start)), 0), []
        for rep in range(restarts):
            steps = path + (rng.choices(moves, k=1 + rep % 4) if rep else [])
            p = start
            for op in steps:
                p = update(p, op)
            while True:
                current = sum(map(int.bit_count, p))
                score, chosen = current, None
                for op in moves:
                    q = update(p, op)
                    c = sum(map(int.bit_count, q))
                    if c < score:
                        score, chosen = c, (q, op)
                if chosen is None:
                    break
                p, op = chosen
                steps.append(op)
            if (current, len(steps)) < best:
                best, path = (current, len(steps)), steps
        return path

    yield "base", plan([])
    yield "mask3", plan([(8, 0), (8, 1)])
    yield "terms", plan(descend(16 if s < 17 else 2))


def positions(a):
    m = len(a)
    return [[0] + [sum(1 << i for i in range(max(row).bit_length())
                       if sum((c >> i) & (x >> k) & 1 for k, c in enumerate(row)) % 2)
                   for row in a] for x in range(1 << m)]


def routes(a, mode):
    m = len(a)
    order = tuple(range(1, m + 1))
    orders = list(itertools.permutations(order)) if mode == "short" else [order]
    edges = [(i, j) for i in range(m+1) for j in range(i+1, m+1)]
    paths = [[edges.index(tuple(sorted(pair))) for pair in zip((0,) + seq, seq + (0,))]
             for seq in orders]
    programs, total = [], 0
    for pos in positions(a):
        lengths = [(pos[i] ^ pos[j]).bit_count() for i, j in edges]
        scores = [sum(map(lengths.__getitem__, path)) for path in paths]
        seq = orders[scores.index(min(scores))]
        program, prev = [], 0
        for j in seq:
            program.extend(masks(prev ^ pos[j]))
            program.append(-j)
            prev = pos[j]
            if mode == "star":
                program.extend(masks(prev))
                prev = 0
        program.extend(masks(prev))
        total += len(program) - m
        programs.append(program)
    return total, programs


def route_search(s, a):
    # Pack one byte per (input, tour). A closed tour costs at most 6*17 flips,
    # so additions cannot carry into another byte. Reversal preserves length.
    m = len(a)
    orders = [p for p in itertools.permutations(range(1, m+1)) if p[0] < p[-1]]
    points = positions(a)
    lanes = [[int.from_bytes(bytes((pos[j] >> bit) & 1 for pos in points), "little")
              for j in range(m+1)] for bit in range(s)]

    def cost(row):
        blocks = [sum(row[i] ^ row[j] for i, j in zip((0,) + p, p + (0,))) for p in orders]
        return int.from_bytes(b"".join(v.to_bytes(len(points), "little") for v in blocks), "little")

    def score(v):
        raw = v.to_bytes(len(points)*len(orders), "little")
        return sum(min(raw[x::len(points)]) for x in range(len(points)))

    costs = [cost(row) for row in lanes]
    total = sum(costs)
    path, best = [], score(total)
    while True:
        found = None
        for i, j in itertools.permutations(range(s), 2):
            row = [u ^ v for u, v in zip(lanes[i], lanes[j])]
            c = cost(row)
            q = score(total - costs[j] + c)
            if q < best:
                best, found = q, (i, j, row, c)
        if found is None:
            assert best == routes(change(a, path), "short")[0]
            return path
        i, j, row, c = found
        total += c - costs[j]
        lanes[j], costs[j] = row, c
        path.append((i, j))


def truth(s, f):
    p = sum(1 << m for m in f)
    assert p.bit_count() == len(f) and p.bit_length() <= 1 << s
    for i in range(s):
        b = 1 << i
        low = ((1 << (1 << s)) - 1) // (1 + (1 << b))
        p ^= (p & low) << b
    return p.to_bytes(1 << (s-3), "little")


def array(items):
    return "{" + ",".join(array(x) if isinstance(x, (list, tuple, bytes)) else str(x)
                          for x in items) + "}"


def prepare(data, gl, out):
    # Plan order is shared with bench.cpp. Only constant tables and tapes enter the kernel.
    result = {}
    for name, rows in zip(("fwd", "inv"), gl):
        print(f"static const uint32_t {name}[5][17] = {array(rows)};", file=out)
    for s, (a, f) in data.items():
        rec, defs = {}, []
        result[s] = rec
        t = time.perf_counter()
        plans = dict(optimize(s, a, f))
        rec["anf_search_seconds"] = time.perf_counter() - t
        t = time.perf_counter()
        ops = route_search(s, a)
        rec["route_search_seconds"] = time.perf_counter() - t
        rec["plans"] = {}
        for key in ("base", "mask3", "terms", "star", "direct", "short", "geom", "gstar"):
            table = key not in plans
            mode = {"geom": "short", "gstar": "star"}.get(key, key)
            steps = ops if key in ("geom", "gstar") else []
            if table:
                mat, polys = change(a, steps), f
            else:
                mat, polys, steps = plans[key]
            count, programs = routes(mat, mode if table else "star")
            assert len(steps) <= 64 and all(len(p) <= 180 for p in programs)
            lengths = list(map(len, polys))
            offsets = list(itertools.accumulate(lengths, initial=0))
            mons = list(itertools.chain.from_iterable(polys))
            ident = f"m{s}_{key}"
            if not table:
                print(f"static const uint32_t {ident}[] = {array(mons)};", file=out)
            # Use a single ROM per basis for all routing variants.
            lut = f"lut{s}_" + ("g" if steps else "b")
            if key in ("star", "geom"):
                original = [truth(s, poly) for poly in f]
                bits = bytearray(len(original) << (s-3))
                for z in range(1 << s):
                    r = z
                    for op in reversed(steps):
                        r = shear(r, op)
                    for j, block in enumerate(original):
                        bits[((j << s) + z) >> 3] |= ((block[r >> 3] >> (r & 7)) & 1) << (z & 7)
                print(f"alignas(64) static const uint8_t {lut}[] = {array(bytes(bits))};", file=out)
            rec["plans"][key] = dict(shears=steps, terms=None if table else lengths,
                                      shift_flips=count, route_bytes=sum(map(len, programs)))
            ops_text = array(steps) if steps else "{}"
            defs.append("{" + ",".join([array(mat), array(offsets), f"m{s}_base" if table else ident,
                                        lut if table else "nullptr", str(len(steps)), ops_text,
                                        array(list(map(len, programs))), array(programs)]) + "}")
        print(f"static const Plan plans{s}[] = {{" + ",\n".join(defs) + "};", file=out)
        print(s, "prepared", flush=True)
    return result


def build(work):
    raw = GUEST.read_text()
    body = raw[raw.index("static inline uint32_t read_phase_reg"):raw.index("/* Recursive 3-level")]
    ten = body[body.index("static uint32_t exec_b4_p1_on_phase_tape"):]
    (work / "guest.inc").write_text(body + ten.replace("exec_b4_p1_on_phase_tape", "exec_ten")
                                    .replace(", 11", ", 10"))
    guest = (work / "guest.inc").read_text()
    (work / "plane.inc").write_text(guest[guest.index("static inline void phase_apply_gl"):])
    exe = work / "bench"
    subprocess.run(["g++", "-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror",
                    "-I", str(work), str(HERE / "bench.cpp"), "-o", str(exe)], check=True)
    return exe


def adapter(work):
    exe = work / "adapter"
    subprocess.run(["g++", "-std=c++17", "-O3", "-march=native", "-Wall", "-Wextra", "-Werror",
                    "-I", str(work), str(HERE / "adapter.cpp"), "-o", str(exe)], check=True)
    with (work / "adapter.txt").open("w") as out:
        subprocess.run([exe], stdout=out, check=True)


def summarize(work):
    meta = json.loads((work / "setup.json").read_text())
    samples = (work / "samples.txt").read_bytes()
    meta["samples_sha256"] = hashlib.sha256(samples).hexdigest()
    groups = {name: {} for name in ["10", "11", "17", "17_inactive"]}
    for line in samples.decode().splitlines():
        width, inactive, rep, arm, count, ns = line.split()
        group = groups[width + ("_inactive" if int(inactive) else "")]
        series = group.setdefault(arm, [])
        assert len(series) == int(rep) and int(ns) > 0
        assert int(count) == 1 << (17 if width == "17" else int(width)+4)
        series.append(int(ns) / int(count))
    extra = (work / "adapter.txt").read_bytes()
    meta["adapter_sha256"] = hashlib.sha256(extra).hexdigest()
    for line in extra.decode().splitlines():
        width, inactive, rep, arm, count, ns = line.split()
        assert inactive == "0" and int(ns) > 0
        series = groups.setdefault(width + "_adapter", {}).setdefault(arm, [])
        assert len(series) == int(rep)
        series.append(int(ns) / int(count))
    assert len(groups) == 7
    randomizer = random.Random(3871)
    med = statistics.median
    meta["measurements"] = {}
    for name, series in groups.items():
        diagnostic = name.endswith("_adapter")
        rounds = 31 if diagnostic else meta["rounds"]
        assert len(series) == (4 if diagnostic else 16 if name.startswith("17") else 18)
        assert all(len(v) == rounds for v in series.values())
        results = {}
        meta["measurements"][name] = results
        for key in sorted(series):
            vals = series[key]
            quartiles = statistics.quantiles(vals, n=4, method="inclusive")
            results[key] = dict(ns=round(med(vals), 3),
                                iqr_ns=[round(quartiles[q], 3) for q in [0, 2]])
        pairs = [("base", key) for key in sorted(series) if key != "base"]
        pairs += [("walk_star", "walk_direct"), ("walk_star", "walk_short"),
                  ("plane", "plane_repeat"), ("short", "geom"), ("geom", "geom_io")]
        pairs += [("star", key) for key in ("star_repeat", "direct", "short", "geom", "geom_io", "gstar")]
        if diagnostic:
            pairs = [("base", key) for key in ("plane", "adapter", "repeat")]
        for control, key in pairs:
            ratios = [x/y for x, y in zip(series[control], series[key])]
            draws = sorted(med(randomizer.choices(ratios, k=rounds)) for _ in range(4000))
            results[key]["vs_" + control] = [round(v, 4) for v in (med(ratios), draws[100], draws[3899])]
        print(name, "grouped vs cells", results["plane"]["vs_base"],
              "adapter" if diagnostic else "short tour",
              results["adapter"]["vs_base"] if diagnostic else results["walk_short"]["vs_walk_star"])
    meta["binary_hashes"] = {name: hashlib.sha256((work / name).read_bytes()).hexdigest()
                             for name in ["bench", "adapter", "plans.inc", "guest.inc", "plane.inc"]}
    (work / "results.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print("Paired samples and summary written to", work)

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scratch", type=Path, default=os.environ.get("AGS_LAB_SCRATCH"))
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--rounds", type=int, default=31)
    opt = parser.parse_args()
    if not __debug__ or opt.rounds < 5 or not opt.scratch or not opt.scratch.is_dir():
        parser.error("Enable assertions and supply managed disk scratch and at least 5 rounds")
    fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", opt.scratch],
                                 text=True).strip()
    if fs not in ("ext4", "xfs", "btrfs") or not re.fullmatch(r"[a-zA-Z0-9_./ -]+", str(opt.scratch.resolve())):
        parser.error("Expected a local, disk-backed managed Scratch path")
    work = Path(tempfile.mkdtemp(prefix="geometry-", dir=opt.scratch.resolve()))
    os.environ.update(TMPDIR=str(work), TMP=str(work), TEMP=str(work))
    print(work, flush=True)
    if opt.cpu is not None:
        os.sched_setaffinity(0, {opt.cpu})
    before = time.perf_counter()
    data, gl = inputs(work)
    solved = time.perf_counter()
    with (work / "plans.inc").open("w") as out:
        plans = prepare(data, gl, out)
    prepared = time.perf_counter()
    exe = build(work)
    meta = dict(plans=plans, rounds=opt.rounds, affinity=sorted(os.sched_getaffinity(0)),
                source_seconds=solved-before, prepare_seconds=prepared-solved,
                build_seconds=time.perf_counter()-prepared, cpu=next(
                    line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")),
                compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0])
    (work / "setup.json").write_text(json.dumps(meta, indent=2))
    with (work / "samples.txt").open("w") as out:
        subprocess.run([exe, str(opt.rounds), "1"], stdout=out, check=True)
    adapter(work)
    summarize(work)


if __name__ == "__main__":
    main()
