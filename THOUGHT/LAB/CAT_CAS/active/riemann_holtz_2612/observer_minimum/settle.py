"""Full-cost QEMU replay of the registered early repayment panel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B settle.py --verify
OFF_MOONSHOT: finite QCH transition benchmark
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import argparse
import json
import os
from pathlib import Path
from random import Random
import re
from statistics import median
import subprocess as sp
import sys
from time import perf_counter_ns as clock

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[3]
sys.path.insert(0, str(LAB))
from _lib.experiments import paired
from QCAT_HOLO.p0 import direct, geometry

PLAN = LAB / "_research/gates/observer-minimum/031.plan.json"
PIN = "5c957307fa22ee79f52942d4e0729e7b44b77ea742b122a6bafd81722a52aecb"
FROZEN = "16323cf2db781368c5d52527eaf2a453a29503c1"
RAW = HERE / "settle_runs.json"
PAIRS = HERE / "settle_pairs.json"
SUMMARY = HERE / "settle_summary.json"
RESULT = PLAN.with_name("031.result.json")
ARMS = ("direct", "early", "early_index", "parity", "parity_index", "save", "save_index")
LAYOUTS = ("bytes", "flat", "bits", "wide")
FLAGS = ("-static -no-pie -fno-pie -nostdlib -ffreestanding -mno-red-zone "
         "-fno-stack-protector -fno-asynchronous-unwind-tables -fstack-usage "
         "-Wl,--build-id=none -march=x86-64-v2 -Wall -Wextra -Werror").split()
LOW = ["ionice", "-c", "3", "nice", "-n", "15"]
COLUMNS = ["instructions", "loan_reads", "loan_writes", "explicit_memory",
           "stack_refs", "branches", "syscalls"]
SETTINGS = {f"{ARMS[a]}-{LAYOUTS[l]}-O{o}": (a, l, o)
            for a, l, o in product(range(7), range(4), (2, 3))}
GROUPS = {"direct": (0,), "early": (1, 2), "parity": (3, 4), "save": (5, 6),
          "deferred": (3, 4, 5, 6)}
CALIBRATION = """.global _start
_start:
 mov $7, %ecx
again:
 dec %ecx
 jne again
 mov $60,%eax
 xor %edi,%edi
 syscall
"""


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def pins():
    files = [Path(__file__), HERE/"settle.c", HERE/"settle_meter.c", HERE/"SETTLE_PLAN.md",
             Path(geometry.__file__), Path(direct.__file__), Path(paired.__file__)]
    return {p.resolve().relative_to(LAB).as_posix(): digest(p.read_bytes()) for p in files}


def put(file, obj, compact=False):
    with file.open("x", encoding="utf8") as out:
        json.dump(obj, out, indent=None if compact else 2, allow_nan=False)
        out.write("\n")


def stepper(program, left, right):
    # Independent rolling reference. Keep both rows, including the last writes.
    w, tapes, pos, delta, q = len(left), [list(left), list(right)], [0,len(left)-1], [1,-1], 0
    merges = toggles = 0
    for t in range(w*w):
        a, b = (v[i] for i, v in zip(pos, tapes))
        i = 8*q + 4*b
        merges += program[i:i+2] == program[i+2:i+4]
        toggles += a
        q, flags = program[i+2*a:i+2*a+2]
        for j in range(2):
            tapes[j][pos[j]] = flags >> j & 1
            if t % (w//2) == j and flags & (16 << j):
                delta[j] *= -1
            if flags & (4 << j):
                dest = pos[j] + delta[j]
                if not 0 <= dest < w:
                    delta[j] *= -1
                pos[j] += delta[j]
    return (q & 1) | 2*tapes[0][0], merges, toggles


def fixtures(plan):
    groups, metadata = {}, {}
    for name in plan["holdouts"]:
        family, width, span = name.split("-")
        w = int(width)
        first, last = map(int, span.split(".."))
        cases = []
        for seed in range(first, last+1):
            rng = Random(seed)
            left, right = (bytes(rng.randrange(2) for _ in range(w)) for _ in range(2))
            if family == "coupled":
                p = geometry.coupled_program()
            else:
                code = bytearray()
                for q, b in product(range(120), range(2)):
                    u, v = (bytes((rng.randrange(120), rng.randrange(64))) for _ in range(2))
                    code.extend(u + (u if (q+b)%2 == 0 else v))
                p = geometry.Program(bytes(code))
            answer, merges, toggles = stepper(p.code, left, right)
            ref = direct.byte_rows(p, left, right, w*w, 3)
            check(answer == ref[0] + 2*ref[1], "independent reference disagreement")
            for bit in (0, 1):
                loan = 0xa4 | bit
                pkt = p.code + left.ljust(64, b"\0") + right.ljust(64, b"\0") + bytes((w, loan))
                key = str(seed) + "." + str(bit)
                metadata[key] = dict(packet=digest(pkt), answer=answer, loan=loan,
                                     merges=merges, toggles=toggles, steps=w*w)
                cases.append((key, pkt, bytes((answer, loan))))
        groups[name] = cases
    return groups, metadata


def compile_guest(work, name, arm, layout, opt, local=False):
    path = work/name
    cmd = ["gcc", *FLAGS, f"-O{opt}", f"-DARM={arm}", f"-DLAYOUT={layout}"]
    if local:
        cmd.append("-DLOCAL")
    start = clock()
    sp.run([*LOW, *cmd, "settle.c", "-o", str(path)], cwd=HERE, check=True)
    elapsed = clock()-start
    sizes = sp.check_output(["size", "-A", path], text=True)
    sections = {k:int(v) for k,v in re.findall(r"^(\.\S+)\s+(\d+)\s+", sizes, re.M)}
    text = sp.check_output(["objdump", "-d", "-Mintel", "--no-show-raw-insn", path], text=True)
    inst = {int(k,16): s.strip() for k,s in
            re.findall(r"^\s*([a-f0-9]+):\s+([^\n]+)", text, re.M)}
    usage = (work/(name+"-settle.su")).read_text().splitlines()
    check(usage and all(row.endswith("\tstatic") for row in usage), "dynamic stack")
    stack = sum(int(row.split("\t")[1]) for row in usage)
    # All functions are nonrecursive. The .su bounds include return addresses.
    # Charge all sixteen GPRs, flags and all sixteen 128-bit XMM registers.
    # Table is runtime input. Charge its staging to read-only bytes. Charge
    # both input rows again as clean staging even if reused in place.
    check(sections[".bss"] == 1096, "packet storage mismatch")
    clean = stack + 392 + sections[".bss"] - 960
    ro = 960 + sum(v for k,v in sections.items() if k not in (".bss",".comment"))
    meta = dict(sha256=digest(path.read_bytes()), text=sections[".text"], stack=stack,
                clean_bytes=clean, readonly_bytes=ro, dirty_bits=int(bool(arm)),
                compile_ns=elapsed, file_bytes=path.stat().st_size)
    return meta, inst


def trace(emu, work, name, packet, expected, asm=None):
    # Separate pipe prevents large trace files and keeps guest output distinct.
    cmd = [*emu, "-one-insn-per-tb", "-d", "exec,nochain", work/name]
    with sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=sp.PIPE) as guest:
        with sp.Popen([*LOW, work/"meter"], stdin=guest.stderr, stdout=sp.PIPE) as counter:
            guest.stderr.close()
            guest.stdin.write(packet)
            guest.stdin.close()
            answer = guest.stdout.read()
            records = counter.communicate()[0].decode().splitlines()
            check(guest.wait() == counter.returncode == 0 and records, (name, "bad trace"))
    check(answer == expected, (name, "output or return", answer, expected))
    total = int(records[0])
    visits = {int(pc,16):int(n) for pc,n in (row.split() for row in records[1:])}
    check(sum(visits.values()) == total, "PC total")
    if asm is None:
        return total
    reads = writes = memory = stack = branches = calls = 0
    for pc, times in visits.items():
        op = asm[pc]
        ins = op.split()[0]
        mem = "PTR" in op and "nop" not in op
        memory += times * mem
        stack += times * (ins in ("call", "ret", "push", "pop") or (mem and "[rsp" in op))
        branches += times * ins.startswith("j")
        calls += times * (ins == "syscall")
        if mem and "<packet+0x441>" in op:
            dest = op.partition(" ")[2].split(",")[0]
            store = "PTR" in dest
            writes += times * store
            reads += times * (not store or not ins.startswith("mov"))
    return [total, reads, writes, memory, stack, branches, calls]


def run(emu, work, name, data):
    start = clock()
    out = sp.run([*emu, work/name], input=data, stdout=sp.PIPE, check=True).stdout
    return out, clock()-start


def interventions(emu, work, cases):
    tests = {}
    for name, group in cases.items():
        queries, truth, omitted = bytearray(), bytearray(), bytearray()
        changed = 0
        for _, packet, _ in group:
            d = packet[-1]
            for q, b, a in product(range(120), range(2), range(2)):
                queries.extend(packet[:960] + bytes((q,b,a)) + packet[963:])
                j = 8*q + 4*b
                u = packet[j:j+2]
                wanted = packet[j+2*a:j+2*a+2]
                truth.extend(wanted + bytes((d,)))
                omitted.extend(u + bytes((d ^ a,)))
                changed += u != wanted
        for arm, expected in ((1,truth),(2,truth),(7,omitted)):
            check(run(emu, work, "local"+str(arm), queries)[0] == expected, "intervention")
        tests[name] = dict(checked=len(truth)//3, disturbed=len(truth)//6,
                           bad_returns=len(truth)//6, bad_words=changed)
    return tests


def measure(emu_path, work, cases, metadata):
    emu = [*LOW, emu_path, "-cpu", "max"]
    check(work.is_dir() and not (work/"meter").exists(), "use a fresh build directory")
    start = clock()
    sp.run([*LOW, "gcc", "-O2", "-Wall", "-Wextra", "-Werror", HERE/"settle_meter.c",
            "-o", work/"meter"], check=True)
    sp.run([*LOW, "gcc", "-static", "-nostdlib", "-no-pie", "-x", "assembler", "-",
            "-o", work/"calibration"], text=True, input=CALIBRATION, check=True)
    calibration = trace(emu, work, "calibration", b"", b"")
    check(calibration == 18, "instruction meter calibration")
    raw = dict(sources=pins(), frozen=FROZEN, plan_sha256=PIN,
               versions=dict(qemu=sp.check_output([*LOW, emu_path,"--version"], text=True).splitlines()[0],
                             emulator_sha256=digest(emu_path.read_bytes()),
                             gcc=sp.check_output(["gcc","--version"],text=True).splitlines()[0],
                             python=sys.version.split()[0], flags=FLAGS),
               meter=calibration, columns=COLUMNS, jobs=metadata)
    for i in (1,2,7):
        compile_guest(work, "local"+str(i), i, 0, 2, True)
    raw["intervention"] = interventions(emu, work, cases)
    raw["control_setup_ns"] = clock()-start
    print("Meter and intervention checked", flush=True)
    guests, assembly = {}, {}
    for name, config in SETTINGS.items():
        guests[name], assembly[name] = compile_guest(work, name, *config)
    raw["guest"] = guests
    flat = [job for group in cases.values() for job in group]
    all_input = b"".join(pkt for _,pkt,_ in flat)
    all_output = b"".join(truth for _,_,truth in flat)
    complement = b"".join(pkt[:-1]+bytes((pkt[-1]^255,)) for _,pkt,_ in flat)
    flipped = b"".join(bytes((truth[0],truth[1]^255)) for _,_,truth in flat)
    # These are actual QEMU outputs, not a simulated mutation of expected data.
    start = clock()
    raw["returns"] = {}
    for name in SETTINGS:
        output, _ = run(emu, work, name, all_input)
        opposite, _ = run(emu, work, name, complement)
        check(output == all_output and opposite == flipped, (name, "paired control"))
        raw["returns"][name] = [output.hex(), opposite.hex(), digest(output[1::2]+opposite[1::2])]
    raw["control_runs_ns"] = clock()-start
    print("All guest controls checked", len(guests), flush=True)

    def one(name):
        return {key: trace(emu, work, name, pkt, truth, assembly[name]) for key,pkt,truth in flat}

    start = clock()
    raw["counts"] = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name, costs in zip(SETTINGS, pool.map(one, SETTINGS)):
            raw["counts"][name] = costs
            if len(raw["counts"]) % 7 == 0:
                print("Traced", len(raw["counts"]), "of", len(SETTINGS), flush=True)
    raw["trace_ns"] = clock()-start
    raw["timing"] = {}
    for group, fixed in cases.items():
        repeat = 786432//sum(metadata[key]["steps"] for key,_,_ in fixed)
        data = b"".join(p for _,p,_ in fixed)*repeat
        truth = b"".join(t for _,_,t in fixed)*repeat
        row = dict(jobs=repeat*len(fixed), wire_in=len(data), wire_out=len(truth),
                   elapsed_ns={k:[] for k in SETTINGS}, audit_ns={k:[] for k in SETTINGS})
        names = list(SETTINGS)
        for offset in (0, 19, 38):
            for name in names[offset:]+names[:offset]:
                result, elapsed = run(emu, work, name, data)
                start = clock()
                check(result == truth and digest(result[1::2]) == digest(truth[1::2]),
                      (group, name, "batch"))
                row["audit_ns"][name].append(clock()-start)
                row["elapsed_ns"][name].append(elapsed)
        raw["timing"][group] = row
        print("Untraced batches", group, flush=True)
    return raw


def audit(raw, plan, cases, metadata):
    check(raw["plan_sha256"] == PIN and raw["frozen"] == FROZEN and raw["sources"] == pins(),
          "source or plan drift")
    check(raw["meter"] == 18 and raw["columns"] == COLUMNS and raw["jobs"] == metadata, "inputs")
    guests, counts = raw["guest"], raw["counts"]
    for field in (guests, counts, raw["returns"]):
        check(set(field) == set(SETTINGS), "incomplete variants")
    expected = b"".join(ans for group in cases.values() for _,_,ans in group)
    inverse = bytes(x^255 if i%2 else x for i,x in enumerate(expected))
    loan_hash = digest(expected[1::2]+inverse[1::2])
    for name, (a, _, _) in SETTINGS.items():
        check(raw["returns"][name] == [expected.hex(), inverse.hex(), loan_hash], "return mismatch")
        check(set(counts[name]) == set(metadata), "missing trace")
        check(guests[name]["dirty_bits"] == int(a != 0), "loan")
        check(all(0 <= guests[name][k] <= v for k,v in plan["caps"].items()), "memory cap")
        for key, values in counts[name].items():
            n = metadata[key]["steps"]
            check(len(values) == len(COLUMNS) and all(type(v) is int and 0 <= v <= values[0]
                                                      for v in values), "malformed counts")
            check(values[0] > n and values[-1] == 4, "incomplete instruction trace")
            check(values[2] == (0 if not a else 2*n if a in (1,2) else n+1),
                  (name, key, "unexpected physical loan writes", values[2]))

    groups = {g:[k for k,v in SETTINGS.items() if v[0] in aa] for g,aa in GROUPS.items()}
    rows, summary = [], {}
    for group, fixed in cases.items():
        keys = [key for key,_,_ in fixed]
        trial = raw["intervention"][group]
        changed = sum(p[i:i+2] != p[i+2:i+4] for _,p,_ in fixed for i in range(0,960,4))
        check(trial == dict(checked=480*len(keys), disturbed=240*len(keys),
                            bad_returns=240*len(keys), bad_words=changed), "repayment intervention")
        def lat(name, key):
            return counts[name][key][0]
        def total(name):
            return sum(lat(name, key) for key in keys)
        def costs(arm):
            return {k:max(guests[name][k] for name in groups[arm]) for k in plan["caps"]}
        fixed_best = {g:min(names,key=total) for g,names in groups.items()}
        best = {key:{g:min(lat(name,key) for name in names) for g,names in groups.items()}
                for key in keys}
        ratios = [r["early"]/r["direct"] for r in best.values()]
        times = raw["timing"][group]
        jobs = times["jobs"]
        check(jobs*metadata[keys[0]]["steps"] == 786432 and
              (times["wire_in"], times["wire_out"]) == (1090*jobs, 2*jobs), "batch size")
        for k in ("elapsed_ns","audit_ns"):
            check(set(times[k]) == set(SETTINGS) and
                  all(len(v) == 3 and min(v) > 0 for v in times[k].values()), k)
        def med(name):
            return median(times["elapsed_ns"][name])
        fastest = {g:min(names,key=med) for g,names in groups.items()}
        def relative(a,b):
            return [x/y for x,y in zip(times["elapsed_ns"][a], times["elapsed_ns"][b])]
        wall = relative(fastest["early"], fastest["direct"])
        late = [r["early"]/r["deferred"] for r in best.values()]
        summary[group] = dict(per_job=best, best_fixed=fixed_best,
                              fixed_instructions={g:total(k) for g,k in fixed_best.items()},
                              paired_instruction_ratios=ratios, early_over_deferred=late,
                              wall_winners=fastest, wall_ratios=wall,
                              fixed_wall_ratios=relative(fixed_best["early"],fixed_best["direct"]),
                              median_ns_per_job={g:med(k)/jobs for g,k in fastest.items()},
                              wall_corroborated=median(wall) <= 0.95,
                              beats_deferred=max(late) < 1,
                              return_sha256=loan_hash)
        rows.append((group, dict(candidate=dict(value=max(ratios), costs=costs("early")),
                                 baseline=dict(value=1, costs=costs("direct")),
                                 signal=trial["bad_returns"]/trial["disturbed"], noise=0,
                                 valid=True, uncertainty=0)))
    pairs, stops = paired.build(PLAN.read_bytes(), plan_sha256=PIN,
                                trials=["one frozen factorial panel"], observations=rows)
    return pairs, dict(strata=summary, gate_stops=stops,
                       qualifies=not stops and all(s["wall_corroborated"] and s["beats_deferred"]
                                                  for s in summary.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--qemu", type=Path)
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    check(digest(PLAN.read_bytes()) == PIN, "unregistered plan")
    plan = json.loads(PLAN.read_bytes())
    start = clock()
    groups, meta = fixtures(plan)
    prep = clock()-start
    if args.record or args.replay:
        check(args.qemu and args.work, "provide --qemu and --work")
        if args.record:
            check(not any(f.exists() for f in [RAW, PAIRS, SUMMARY, RESULT]), "already recorded")
        start = clock()
        raw = measure(args.qemu.resolve(), args.work.resolve(), groups, meta)
        raw.update(fixture_and_oracle_ns=prep, measure_ns=clock()-start)
        if args.record:
            put(RAW, raw)
        else:
            old = json.loads(RAW.read_bytes())
            for k in ("jobs","counts","returns","intervention","sources","meter"):
                check(old[k] == raw[k], "non-reproducible "+k)
            for name, guest in raw["guest"].items():
                check(guest["sha256"] == old["guest"][name]["sha256"], "binary drift")
            print("Independent QEMU replay matched. Fresh timing is diagnostic only.")
            raw = old
    else:
        raw = json.loads(RAW.read_bytes())
    pairs, summary = audit(raw, plan, groups, meta)
    if args.record:
        put(PAIRS, pairs)
        put(SUMMARY, summary)
    spec = dict(evidence=PAIRS.relative_to(LAB).as_posix(), sha256=digest(PAIRS.read_bytes()),
                replay="python3 -B "+(HERE/"settle.py").relative_to(LAB).as_posix()+" --verify",
                limits="One-bit QCH guest, static x86-64 Linux user emulation. Raw SHA256 "+
                       digest(RAW.read_bytes())+" summary SHA256 "+digest(SUMMARY.read_bytes()))
    if args.record:
        put(RESULT, spec)
    for path, obj in ((RESULT,spec), (SUMMARY,summary), (PAIRS,pairs)):
        check(json.loads(path.read_bytes()) == obj, path)
    for group, row in summary["strata"].items():
        print(group, row["fixed_instructions"], "worst", max(row["paired_instruction_ratios"]),
              "wall", median(row["wall_ratios"]))
    print("Qualifies", summary["qualifies"], summary["gate_stops"])


if __name__ == "__main__":
    main()
