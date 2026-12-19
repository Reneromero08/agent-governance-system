"""Run matched fixed-width catalytic sequences on the Lab Multiboot test profile.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, chained fixed-width phase operations under QEMU
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding finite AND kernels and two reversible tape layouts
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import statistics
import struct
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "geometry_speed/run.py"
SOURCE_HASH = "fc944b33474c8369d4212047f95259f1f02aff65f6abe8b7a6c926c2a1aff807"
NAMES = ["cells", "duplicate", "native", "each", "once"]
CASES = ["10", "11", "17_active", "17_mixed", "17_inactive"]
LENGTHS = [1, 8, 64, 256]
BOOTS = 5
REPEATS = 7


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def generate(work):
    # Reuse the checked host experiment's data generator. No VM code is imported.
    require(sha(SOURCE) == SOURCE_HASH, "generator changed")
    src = runpy.run_path(str(SOURCE))
    data, gl = src["inputs"](work)
    fmt = src["array"]
    with (work / "b5_tables.h").open("w") as out:
        for s, tag in [(10, "TEN"), (11, "B4"), (17, "B5")]:
            a, polys = data[s]
            off, flat = [0], []
            for poly in polys:
                flat.extend(poly)
                off.append(len(flat))
            print(f"static const uint32_t {tag}_A[][{len(a)}]={fmt(a)};", file=out)
            print(f"static const uint32_t {tag}_F_OFF[]={fmt(off)};", file=out)
            print(f"static const uint32_t {tag}_F_MONS[]={fmt(flat)};", file=out)
        for name, rows in zip(["FWD", "INV"], gl):
            print(f"static const uint32_t B5_GL_{name}[][17]={fmt(rows)};", file=out)
    raw = src["GUEST"].read_text()
    b4 = raw[raw.index("static inline uint32_t eval_b4_poly"):raw.index("/* Recursive 3-level")]
    ten = b4.replace("B4_", "TEN_").replace("b4_", "ten_").replace(", 11", ", 10")
    original = raw[:raw.index("/* Recursive 3-level")] + ten
    (work / "original.inc").write_text(original)
    # Preserve the arithmetic and all GL pairs. Only the physical accessors differ.
    packed = original[original.index("static inline void phase_apply_gl"):]
    for name in ("read_phase_reg", "phase_xor_tape", "phase_apply_gl", "eval_b5_poly",
                 "eval_b4_poly", "eval_ten_poly", "exec_b5_on_phase_tape",
                 "exec_b4_p1_on_phase_tape", "exec_ten_p1_on_phase_tape"):
        packed = packed.replace(name, "group_" + name)
    (work / "grouped.inc").write_text(packed)
    # Extract the original boot files and inspect the exact, fixed Lab test profile.
    driver = src["K"] / "compass_holo_b5_qemu_stack.py"
    tree = ast.parse(driver.read_text())
    fn = next(n for n in tree.body if getattr(n, "name", "") == "build_and_run_live_qemu_guest")
    for stem, name in [("mb_s", "mb_entry.S"), ("mb_ld", "mb_link.ld")]:
        expr = next(n for n in ast.walk(fn) if isinstance(n, ast.Call)
                    and ast.unparse(n.func) == stem + ".write_text")
        content = ast.literal_eval(expr.args[0])
        if stem == "mb_ld":
            content = content.replace("    .data :", "    . = ALIGN(4096);\n    .data :")
        (work / name).write_text(content)
    profile = next(n.elts for n in ast.walk(fn) if isinstance(n, ast.List) and n.elts
                   and ast.unparse(n.elts[0]) == "'qemu-system-x86_64'")
    require(ast.unparse(profile[2]) == "str(elf)", "unexpected kernel argument")
    cmd = [ast.literal_eval(v) if i != 2 else None for i, v in enumerate(profile)]
    require(cmd == ["qemu-system-x86_64", "-kernel", None, "-display", "none",
                    "-serial", "stdio", "-monitor", "none", "-no-reboot",
                    "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04"], "profile changed")
    return cmd

def boot(work, profile, index, repeats=REPEATS):
    control = index == 0
    source = HERE / ("control.c" if control else "guest.c")
    elf = work / f"sequence-{index}.elf"
    subprocess.run(["gcc", "-m32", "-ffreestanding", "-O2", "-nostdlib", "-fno-pie", "-no-pie",
                    "-Wall", "-Wextra", "-Werror", f"-DBOOT={index}", f"-DREPEATS={repeats}",
                    f"-I{work}", "-T", work / "mb_link.ld", work / "mb_entry.S", source,
                    "-o", elf], check=True)
    # The linker must keep code, data, stack and tables below the Lab tape.
    symbols = subprocess.check_output(["nm", "-n", elf], text=True)
    require(all(int(row.split()[0], 16) < 0x200000 for row in symbols.splitlines()
                if re.match(r"^[0-9a-fA-F]+ ", row)), "guest overlaps tape")
    segments = subprocess.check_output(["readelf", "-lW", elf], text=True)
    require("RWE" not in segments, "unexpected writable executable segment")
    command = list(profile)
    command[2] = str(elf)
    start = time.monotonic()
    proc = subprocess.run(["nice", "-n", "10", "ionice", "-c", "3", *command],
                          cwd=work, stdin=subprocess.DEVNULL, capture_output=True,
                          timeout=25, text=True)
    elapsed = time.monotonic() - start
    (work / f"boot-{index}.txt").write_text(proc.stdout)
    first, last = ("TICKS ", "CONTROL ") if control else ("BEGIN ", "PASS ")
    require(proc.returncode == 1 and not proc.stderr and proc.stdout.startswith(first)
            and proc.stdout.splitlines()[-1].startswith(last),
            f"boot {index} failed: {proc.returncode} {proc.stderr[-300:]} {proc.stdout[-250:]}")
    print(index, round(elapsed, 3), proc.stdout.splitlines()[-1], flush=True)
    return dict(boot=index, seconds=round(elapsed, 4), elf_sha256=sha(elf),
                serial_sha256=sha(work / f"boot-{index}.txt"), exit_code=proc.returncode)

MASK = (1 << 32) - 1


def step(seed):
    seed ^= (seed << 13) & MASK
    seed ^= seed >> 17
    return seed ^ ((seed << 5) & MASK)


def permute(items, seed):
    for n in reversed(range(2, len(items)+1)):
        seed = step(seed)
        i = seed % n
        items[i], items[n-1] = items[n-1], items[i]
    return seed


def oracle(scenario, seed):
    width = (10, 11, 17, 17, 17)[scenario]
    seed = step(seed)
    pos = seed % (1025-width)
    v = first = y = step(seed)
    signature, flips, active = 2166136261, 0, 0
    target = (1 << (4 if width < 17 else 17)) - 1
    for i in range(256):
        v = step(v)
        if width < 17:
            x = v % 16
        elif scenario == 4 or (scenario == 3 and i % 2):
            x = v % 131040
        else:
            x = 131040 + v % 32
        x ^= y >> 31
        active += int(width < 17 or x >= 131040)
        if x == target:
            y ^= 1 << 31
            flips += 1
        for word in (x, y):
            signature = ((signature ^ word) * 16777619) & MASK
    require(active == (256, 256, 256, 128, 0)[scenario], "unexpected branch count")
    return seed, [pos, first, y, signature], flips


def parse(path, index, digest):
    lines = path.read_text().splitlines()
    count = 5 * 4 * 5 * (REPEATS+1) * 256
    require(lines[0] == f"BEGIN {index} {digest}" and lines[-1] == f"PASS {count} {digest}",
            "guest checks or SHA failed")
    require(len(lines) == 2+REPEATS*20, "incomplete or extra serial rows")
    cursor, groups = 1, {}
    scenarios, lengths = list(range(5)), LENGTHS.copy()
    seed = 0xa115aa77 ^ index
    changes = [0]*5
    for rep in range(REPEATS+1):
        seed = permute(scenarios, seed)
        for scenario in scenarios:
            seed = permute(lengths, seed)
            seed = step(seed)
            if rep==0:
                continue
            local, fields, flips = oracle(scenario, seed)
            changes[scenario] += flips
            for n in lengths:
                raw = lines[cursor].split()
                cursor += 1
                require(len(raw)==18 and raw[0]=="PAIR", "bad record")
                row = list(map(int, raw[1:]))
                require(row[:7] == [scenario, rep, n, *fields], "input or prefix reference mismatch")
                order = list(range(5))
                permute(order, local ^ ((n * 0x9e3779b9) & MASK))
                require(row[7::2] == order and all(0 < t <= MASK for t in row[8::2]), "arm/ticks")
                times = {NAMES[arm]: t for arm, t in zip(order, row[8::2])}
                groups.setdefault((CASES[scenario], n), []).append(times)
    return groups, changes


def tape_digest():
    v, tape = 0xc0ffee42, bytearray()
    for _ in range(1024):
        v = (1664525*v + 1013904223) & MASK
        tape.extend(struct.pack("<I", v))
    return hashlib.sha256(tape).hexdigest()


def summarize(work):
    env = json.loads((work / "environment.json").read_text())
    require(len(env["boots"]) == BOOTS, "missing boots")
    require(env["guest"]==sha(HERE / "guest.c") and env["sequence"]==sha(HERE / "sequence.h")
            and env["generator"]==sha(SOURCE)==SOURCE_HASH, "source mismatch")
    digest = tape_digest()
    ctrl = work / "boot-0.txt"
    require(env["control"]["exit_code"] == 1 and env["control"]["boot"] == 0
            and env["control"]["serial_sha256"] == sha(ctrl)
            and env["control_source"] == sha(HERE / "control.c"), "control mismatch")
    sample, status = ctrl.read_text().splitlines()
    require(status == f"CONTROL 128 256 {digest}" and sample.startswith("TICKS "), "control failed")
    empty = list(map(int, sample.split()[1:]))
    require(len(empty)==513 and all(0<=n<=MASK for n in empty), "timer control")
    boots, changes = [], []
    for index, info in enumerate(env["boots"], 1):
        path = work / f"boot-{index}.txt"
        require(info["boot"]==index and info["exit_code"]==1 and sha(path)==info["serial_sha256"],
                "boot or serial file mismatch")
        groups, flips = parse(path, index, digest)
        boots.append(groups)
        changes.append(flips)
    require(all(sum(row[i] for row in changes)>0 for i in range(4)), "missing positive control")
    result = dict(sha256=digest, checked_prefixes=BOOTS*5*4*5*(REPEATS+1)*256,
                  measured_calls=BOOTS*5*4*5*REPEATS*256, flips_by_boot=changes, cases={})
    med = statistics.median
    result["timer"] = dict(empty_median=med(empty), empty_max=max(empty),
                           smallest_batch=min(t for boot_groups in boots for runs in boot_groups.values()
                                              for row in runs for t in row.values()))
    for case in CASES:
        table = result["cases"][case] = {}
        for n in LENGTHS:
            blocks = [b[case,n] for b in boots]
            flat = [row for rows in blocks for row in rows]
            summary = {"ticks_per_call": {arm: round(med(row[arm] for row in flat)/256, 3)
                                         for arm in NAMES}}
            for a, b in [("cells", "duplicate"), ("cells", "native"), ("cells", "each"),
                         ("cells", "once"), ("each", "once"), ("native", "once")]:
                paired = [med(r[a]/r[b] for r in rows) for rows in blocks]
                ratios = [r[a]/r[b] for r in flat]
                q = statistics.quantiles(ratios, method="inclusive")
                summary[a+"_over_"+b] = dict(median=round(med(paired), 5),
                                               boots=[round(v, 5) for v in paired],
                                               iqr=[round(q[0], 5), round(q[2], 5)],
                                               skip_first=round(med(med(r[a]/r[b] for r in rows[1:])
                                                                    for rows in blocks), 5))
            table[n] = summary
            if n==256:
                print(case, "cells / once", summary["cells_over_once"]["median"])
    return json.dumps(result, indent=2, sort_keys=True) + "\n"

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scratch", type=Path, default=os.environ.get("AGS_LAB_SCRATCH"))
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--verify", action="store_true", help="Verify saved evidence without booting")
    args = parser.parse_args()
    if args.verify:
        require(summarize(HERE) == (HERE / "results.json").read_text(), "saved summary mismatch")
        print("Verified five serial logs, case order, reference signatures, SHA and paired timings")
        return
    if not __debug__ or not args.scratch or not args.scratch.is_dir():
        parser.error("provide managed disk scratch and enable Python assertions")
    root = args.scratch.resolve()
    fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", root], text=True).strip()
    require(fs in ("ext4", "xfs", "btrfs") and re.fullmatch(r"[a-zA-Z0-9_./ -]+", str(root)),
            "expected local disk scratch")
    work = Path(tempfile.mkdtemp(prefix="chain-", dir=root))
    os.environ.update(TMPDIR=str(work), TEMP=str(work), TMP=str(work))
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    print(work, flush=True)
    profile = generate(work)
    meta = dict(profile=profile, affinity=sorted(os.sched_getaffinity(0)),
                compiler=subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
                qemu=subprocess.check_output(["nice", "-n", "10", "ionice", "-c", "3",
                                              profile[0], "--version"], text=True).splitlines()[0],
                generator=SOURCE_HASH, tables=sha(work / "b5_tables.h"), guest=sha(HERE / "guest.c"),
                sequence=sha(HERE / "sequence.h"), boots=[])
    for index in range(1, BOOTS+1):
        meta["boots"].append(boot(work, profile, index))
        (work / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    meta["control"] = boot(work, profile, 0)
    meta["control_source"] = sha(HERE / "control.c")
    (work / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    (work / "results.json").write_text(summarize(work))


if __name__ == "__main__":
    main()
