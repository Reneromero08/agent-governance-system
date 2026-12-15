"""V16 build and paired in-guest measurements of the stage commit check.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: reduce repeated work while retaining exact transactional semantics
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, 8 bus words and 88 reserved words
TAPE-NATIVE LOOP: snapshot, execute, compare, commit or restore
REPRO: python -B -W error v16/stage_search.py with managed TMPDIR
HARDWARE DEPENDENCY: x86 QEMU/KVM with TSC for timing
"""

import json
from pathlib import Path
import re
import statistics
import subprocess

import batch_search as bs
from batch_search import HERE, h, sha

CONTROL = json.loads((HERE.parent/"audit_v15_1/guarded_regression_receipt.json").read_text())
CORE = "v11_core_registry.c"
METHODS = ("sha", "first", "xor")
CALL = """    v11_sha256_bytes((const uint8_t *)tape, HOLO_V11_WORK_BYTES, result->work_sha);
    result->dirty = !v11_sha_eq(work_sha, result->work_sha);"""


def registry(scan, meter):
    """Specialize the pinned function in the compiler input only."""
    body = (h.V11_DIR/CORE).read_bytes()
    if sha(body) != CONTROL["full_source_sha256"][CORE]:
        raise ValueError("Retest the stage contract on the new registry before specialization")
    code = body.decode()

    def replace(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError(f"Unexpected stage implementation at {old}")
        code = code.replace(old, new)

    headers = ""
    check = CALL
    if scan != "sha":
        headers += f'#define V16_SCAN {METHODS.index(scan)}\n#include "compare_work.h"\n'
        check = '    v16_confirm_work(tape, work_sha, result);'
    if meter:
        headers += '#include "meter.h"\n'
        for marker, point in (("    uint32_t base[HOLO_V11_BUS_WORDS];", "begin"),
                              ("    m->fn(tape, kill_tape", "enter"),
                              ("    /* Frozen callbacks", "leave")):
            replace(marker, f"    uint64_t {point}=v16_tick();\n"+marker)
        check = "    uint64_t check=v16_tick();\n"+check+"\n    uint64_t checked=v16_tick();"
        marker = "    if (!result->refused && !result->dirty && !result->bus_violation)"
        replace(marker, "    v16_meter(begin, enter, leave, check, checked, v16_tick());\n"+marker)
    replace(CALL, check)
    replace("int v11_execute_stage(", headers+"int v11_execute_stage(")
    return code


def compile_core(dest, scan, meter=False):
    dest.mkdir()
    obj = dest/"v11_core_registry.o"
    subprocess.run(["gcc", *h.CFLAGS_V151, "-I", h.V11_DIR, "-I", HERE,
                    "-x", "c", "-c", "-", "-o", obj], input=registry(scan, meter), text=True, check=True)
    return obj


def link(root, files, obj, output, *, overrides=None, mixed=False, compat=False):
    sources = [k for k in files if k.endswith(".c")]
    if len(sources) != 20 or sources[0] != CORE or sources[2] != "plugin_wall1_turbo_512x.c":
        raise ValueError("Object order differs")
    objects = [obj]
    for name in sources[1:3 if compat else None]:
        filename = Path(name).with_suffix(".o")
        folder = overrides if overrides and (overrides/filename).is_file() else root
        objects.append(folder/filename)
    if mixed:
        objects.append(root/"neo_external.o")
    subprocess.run(["gcc", *h.CFLAGS_V151, "-T", root/"link_v151.ld",
                    root/"multiboot_v151.o", *objects, "-o", output], check=True)
    h.audit_instructions(output)
    if subprocess.check_output(["nm", "-u", output]).strip():
        raise ValueError("Unresolved symbols")
    return output


def build_single(run, build, scan, meter=False):
    if build["elf_sha256"] != CONTROL["build"]:
        raise ValueError("Baseline changed")
    dest = run/("meter_" + scan if meter else "stage_" + scan)
    obj = compile_core(dest, scan, meter)
    return link(run, build["source_sha256"], obj, dest/"guest.elf")


def matched(run, images, trial, order, held):
    seed = 0x160C0000 + trial + (1024 if held else 0)
    jobs = bs.fixtures(seed, held)[:8]
    body = bs.pipeline([(57, pay) for pay in jobs])
    # The filename can differ across measurements. The actual packet does not.
    raw, packet_hash, tag_hash = h.pack_holo_pkt(18, body, seed, f"work_{seed}")
    rows, serial = {}, None
    for name in order:
        tag = f"{seed}_{name}"
        res = h.run_kvm_raw_pkt(images[name], raw, tag)
        h.verify_receipt(res, raw, 18, seed, tag_hash)
        path = run/"boots"/(tag+".serial.txt")
        contents = path.read_bytes()
        pattern = rb"\nV16_TSC((?: [0-9]+){6})\n"
        readings = []
        for line in re.findall(pattern, contents):
            parts = list(map(int, line.split()))
            work, boundary, whole = [(hi<<32)|lo for hi,lo in zip(parts[::2], parts[1::2], strict=True)]
            assert 0 < work <= boundary <= whole
            readings.append([work, boundary, whole])
        assert len(readings)==len(jobs)
        digest = sha(re.sub(pattern, b"", contents))
        if serial is not None and digest != serial:
            raise ValueError("Instrumentation changed guest output")
        serial = digest
        rows[name] = readings
    print("held" if held else "tune", trial, {k:medians(v) for k,v in rows.items()}, flush=True)
    return dict(seed=seed, order=order, packet_sha256=packet_hash, serial_sha256=serial, samples=rows)


def medians(rows):
    return [statistics.median(column) for column in zip(*rows, strict=True)]


def ratios(trials, method):
    out = []
    for trial in trials:
        a = medians(trial["samples"]["sha"])
        b = medians(trial["samples"][method])
        out.append([x/y for x,y in zip(a, b, strict=True)])
    return out


def main():
    run = h.prepare_run()
    print(f"Stage workspace {run}", flush=True)
    build = h.compile_vm_v151(run)
    images = {name: build_single(run, build, name, True) for name in METHODS}
    tuning = [matched(run, images, i, METHODS[i:]+METHODS[:i], False) for i in range(3)]
    # Select on the complete boundary including snapshot cost and policy checks.
    scores = {name:medians(ratios(tuning, name))[1] for name in METHODS}
    best = max(METHODS, key=scores.get)
    with (run/"selection.json").open("x") as f:
        json.dump(dict(tuning=scores, selected=best), f)
    order = ("sha",best) if best != "sha" else ("sha",)
    held = [matched(run, images, i, order[::-1] if i%2 else order, True) for i in range(6)]
    pairs = ratios(held, best)
    gain = medians(pairs)
    accept = gain[1] >= 1.10 and sum(x[1] > 1 for x in pairs) >= 5
    candidate = best if accept else "sha"
    elf = build_single(run, build, candidate)
    report = dict(parent_sha256=build["elf_sha256"], selected=best, candidate=candidate,
                  unmetered_sha256=sha(elf.read_bytes()), metric=["work", "boundary", "stage_including_uart"],
                  units="TSC ticks", samples_per_boot=8, tuning=tuning, held=held, ratios=pairs,
                  median_paired_speedup=gain, candidate_passed_timing=accept,
                  metered_sha256={k:sha(v.read_bytes()) for k,v in images.items()},
                  sources={p.name:sha(p.read_bytes()) for p in (Path(__file__), HERE/"meter.h",
                           HERE/"compare_work.h", Path(bs.__file__), h.V11_DIR/CORE)})
    with (run/"stage_search.json").open("x") as f:
        json.dump(report, f, sort_keys=True, indent=2)
        f.write("\n")
    print("Timing candidate", candidate, gain, "requires complete regression replay", flush=True)


if __name__ == "__main__":
    main()
