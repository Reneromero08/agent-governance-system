"""Tune the two OP57 Q12 Gram diagnostics separately from receipt transport.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: reduce arithmetic work on structured inputs with exact dense parity
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: two 32 by 32 signed matrices per leaf, 4000 dirty work words
TAPE-NATIVE LOOP: compare estimates, uncompute, check closure and verify both moments
REPRO: python -B -W error v16/gram_search.py with managed TMPDIR
HARDWARE DEPENDENCY: none beyond QEMU/KVM with TSC for timing
"""

import itertools
import json
import os
from pathlib import Path
import random
import re
import statistics
import struct
import subprocess

import numpy as np

import serial_search as uart
from stage_search import CONTROL, h, bs, sha, HERE, link

PLUGIN = "plugin_factored_neural_patch.c"
MODES = ("stock", "row", "list", "adaptive")
SERIAL = json.loads((HERE/"serial_verification.json").read_text())
STOCK = SERIAL["images"]["native"]
SIZES = ("sparse", "dense")


def dpr(payload, offset):
    """Dense host oracle. Reproduce the wire format's shared right shifts."""
    w = np.frombuffer(payload, "<i2", 1024, offset=offset).reshape(32, 32).astype(np.int64)
    gram = (w.T @ w) >> 12
    num, den = int(gram.trace())**2, int((gram*gram).sum())
    shift = max(0, num.bit_length()-24, den.bit_length()-32)
    return ((num >> shift)*256)//(den >> shift) if den >> shift else 0


def verify_dpr(payload, msg):
    low, full = dpr(payload, 16), dpr(payload, 2064)
    expected = dict(low_rank_dpr_q8=low, full_rank_dpr_q8=full, diagnostic_only=True,
                    low_at_or_below_cutoff=low <= 1536, full_above_cutoff=full > 1536)
    if msg["dpr_kernel_recomputed"] != expected:
        raise ValueError("OP57 Gram diagnostic mismatch")
    return low, full


def source(mode, meter=False, fault=None):
    raw = (h.V11_DIR/PLUGIN).read_bytes()
    if sha(raw) != CONTROL["full_source_sha256"][PLUGIN]:
        raise ValueError("Recheck OP57 before specializing")
    code = raw.decode()
    if fault:
        code = fault(code)
    if mode != "stock":
        pos = code.index("static uint32_t p57_compute_dpr_from_W")
        start = code.index("    uint64_t tr_g =", pos)
        end = code.index("    uint64_t num = tr_g * tr_g;", start)
        code = (code[:pos]+f'#define V16_GRAM {MODES.index(mode)}\n#include "gram.h"\n'+code[pos:start]
                +"    V16Moments m=v16_gram(W);\n    uint64_t tr_g=m.trace, tr_g2=m.squares;\n"+code[end:])
    if meter:
        def stamp(marker, name, after=False):
            nonlocal code
            assert code.count(marker) == 1
            tick = f"    uint64_t {name}=v16_tick();"
            code = code.replace(marker, marker+"\n"+tick if after else tick+"\n"+marker)

        marker = '#include "holo_v11_abi.h"'
        code = code.replace(marker, marker+'\n#include "meter.h"')
        stamp("    const uint32_t need = 5984U;", "begin")
        stamp("    uint32_t dpr_low_q8  = p57_compute_dpr_from_W(g_p57_Wlow);", "probe")
        marker = "    uint32_t dpr_full_q8 = p57_compute_dpr_from_W(g_p57_Wfull);"
        fence = '    __asm__ volatile ("" : : "r"(dpr_low_q8), "r"(dpr_full_q8) : "memory");'
        code = code.replace(marker, marker+"\n"+fence)
        stamp(fence, "probed", True)
        marker = "    int restored = v11_sha_eq(sha_before, sha_after);"
        assert code.count(marker) == 1
        code = code.replace(marker, marker+r"""
    uint64_t done=v16_tick();
    (void)v16_meter;
    v11_serial_puts("\nV16_DPR");
    v16_print_ticks(probed-probe);
    v16_print_ticks(done-begin);
    v11_serial_putc('\n');""")
    return code


def compile_plugin(dest, mode, meter=False, fault=None):
    obj = dest/Path(PLUGIN).with_suffix(".o")
    subprocess.run(["gcc", *h.CFLAGS_V151, "-fstack-usage", "-I", h.V11_DIR, "-I", HERE,
                    "-x", "c", "-c", "-", "-o", obj], input=source(mode, meter, fault),
                   text=True, check=True)
    return obj


def build(run, base, parent, mode, meter=False):
    if sha(parent.read_bytes()) != STOCK:
        raise ValueError("Unexpected parent")
    dest = run/(("probe_" if meter else "gram_")+mode)
    dest.mkdir()
    os.link(parent.parent/"v11_legacy_ops.o", dest/"v11_legacy_ops.o")
    compile_plugin(dest, mode, meter)
    return link(run, base["source_sha256"], run/("stage_"+SERIAL["stage"])/"v11_core_registry.o",
                dest/"guest.elf", overrides=dest)


def jobs(seed, shape, held):
    rng = random.Random(seed)
    result = []
    for i, payload in enumerate(bs.fixtures(seed, True)[:8]):
        buf = bytearray(payload)
        for offset, scale in ((16, 480), (2064, 32767)):
            weights = [0]*1024
            for col in range(32):
                if shape == "sparse":
                    count = rng.randint(0, 4) if held else 1
                elif shape == "dense":
                    count = rng.randint(18, 32) if held else 32
                elif shape == "edge":
                    count = (0, 1, 2, 7, 8, 9, 31, 32)[(col+i) % 8]
                else:
                    raise ValueError(shape)
                for row in rng.sample(range(32), count):
                    value = rng.randint(-scale-1, scale)
                    if shape == "edge" and offset == 2064:
                        value = rng.choice([-32768, -1, 1, 32767])
                    weights[32*row+col] = value or 1
            if shape == "edge" and offset == 2064 and i < 3:
                weights = [[0, -32768, 32767][i]]*1024
            struct.pack_into("<1024h", buf, offset, *weights)
        buf[-32:] = bytes.fromhex(sha(buf[16:2064]))
        result.append(bytes(buf))
    return result


def matched(run, images, number, shape, order, held):
    seed = 0x57DB0000 + number + (0x100 if held else 0) + {"sparse":0,"dense":512,"edge":1024}[shape]
    group = jobs(seed, shape, held)
    packet, digest, header = h.pack_holo_pkt(18, bs.pipeline([(57,p) for p in group]), seed, f"gram_{seed}")
    data, hashes = {}, set()
    for name in order:
        tag = f"gram_{seed}_{name}"
        res = h.run_kvm_raw_pkt(images[name], packet, tag)
        h.verify_receipt(res, packet, 18, seed, header)
        answers = [verify_dpr(job, msg) for job, msg in zip(group, res["stages"], strict=True)]
        raw = (run/"boots"/(tag+".serial.txt")).read_bytes()
        pattern = rb"\nV16_DPR((?: [0-9]+){4})\n"
        readings = []
        for match in re.findall(pattern, raw):
            a,b,c,d = map(int, match.split())
            ticks = [(a<<32)|b, (c<<32)|d]
            assert 0 < ticks[0] <= ticks[1]
            readings.append(ticks)
        assert len(readings) == len(group)
        data[name] = readings
        hashes.add(sha(re.sub(pattern, b"", raw)))
    if len(hashes) != 1:
        raise ValueError("Diagnostic changed serial output")
    print(shape, number, {name:medians(t) for name,t in data.items()}, flush=True)
    return dict(seed=seed, order=order, packet_sha256=digest, serial_sha256=hashes.pop(),
                samples=data, shape=shape, diagnostics=answers)


def medians(samples):
    return [statistics.median(col) for col in zip(*samples, strict=True)]


def scores(trials, name):
    result = {}
    for shape in SIZES:
        pairs = []
        for trial in trials:
            if trial["shape"] != shape:
                continue
            base = medians(trial["samples"]["stock"])
            variant = medians(trial["samples"][name])
            pairs.append([x/y for x,y in zip(base, variant, strict=True)])
        result[shape] = dict(pairs=pairs, median=medians(pairs))
    return result


def main():
    run = h.prepare_run()
    print("Gram workspace", run, flush=True)
    base = h.compile_vm_v151(run)
    parent = uart.build(run, base, SERIAL["burst"])
    images = {m:build(run, base, parent, m, True) for m in MODES}
    tune = [matched(run, images, i, shape, MODES[i:]+MODES[:i], False)
            for i,shape in itertools.product(range(len(MODES)), SIZES)]
    rank = {m:scores(tune, m) for m in MODES}
    # Require dense competitiveness before choosing the fastest sparse method.
    eligible = [m for m in MODES if rank[m]["dense"]["median"][0] >= .90]
    best = max(eligible, key=lambda m:rank[m]["sparse"]["median"][0])
    with (run/"selection.json").open("x") as f:
        json.dump(dict(scores=rank, winner=best), f)
    if best == "stock":
        raise RuntimeError("No sparseness advantage within dense tolerance")
    held = [matched(run, images, i, shape, ("stock",best) if i%2==0 else (best,"stock"), True)
            for i, shape in itertools.product(range(6), SIZES)]
    edge = matched(run, images, 0, "edge", MODES, True)
    results = scores(held, best)
    accepted = (results["dense"]["median"][0] >= .90 and results["sparse"]["median"][0] >= 1.10
                and sum(pair[0] > 1 for pair in results["sparse"]["pairs"]) >= 5)
    native = build(run, base, parent, best)
    report = dict(tuning=tune, rank=rank, winner=best, held=held, edge=edge, held_scores=results,
                  accepted=accepted, units="TSC ticks", metrics=["two Gram diagnostics", "OP57 before JSON"],
                  metered={k:sha(v.read_bytes()) for k,v in images.items()}, parent=STOCK,
                  guest_sha256=sha(native.read_bytes()), sources={p.name:sha(p.read_bytes()) for p in
                  [Path(__file__), HERE/"gram.h", HERE/"meter.h", HERE/"serial_verification.json",
                   h.V11_DIR/PLUGIN, Path(uart.__file__), Path(bs.__file__)]})
    with (run/"gram_search.json").open("x") as f:
        json.dump(report, f, sort_keys=True, indent=2)
        f.write("\n")
    print("Gram winner", best, results, accepted, flush=True)


if __name__ == "__main__":
    main()
