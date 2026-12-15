"""Retain the dense implementation above a certified nonzero threshold.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: avoid the measured dense regression of an unconditional sparse scan
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: two 32 by 32 Q12 matrices, one 4000-word guest work region
TAPE-NATIVE LOOP: run both inference paths, restore, check diagnostics and receipt bytes
REPRO: python -B -W error v16/gram_dispatch.py with managed TMPDIR
HARDWARE DEPENDENCY: none beyond QEMU/KVM with TSC for timing
"""

import itertools
import json
import os
from pathlib import Path
import subprocess

import gram_search as g
from gram_search import h, HERE, MODES, PLUGIN, SERIAL, sha, link

# Dispatch from the matrix itself. The early exit is only permitted once we
# have seen more than n*n/8 nonzeros. One dense column alone cannot force
# cubic work on a sparse family as the dimension grows.
BRANCH = """
    unsigned total=0;
    for (unsigned r=0; r<P57_D; ++r) {
        unsigned row=0;
        for (unsigned j=0; j<P57_D; ++j) row += W[r][j]!=0;
        total += row;
        if (total > P57_D*P57_D/8U) return v16_original_dpr(W);
    }
"""


def specialized(mode, meter=False, fault=None):
    if mode == "stock":
        return g.source(mode, meter, fault)
    original = g.source("stock")
    start = original.index("static uint32_t p57_compute_dpr_from_W")
    end = original.index("/* Static BSS buffers", start)
    dense = original[start:end].replace("p57_compute_dpr_from_W", "v16_original_dpr")
    code = g.source(mode, meter, fault)
    point = code.index("static uint32_t p57_compute_dpr_from_W")
    body = code.index("    V16Moments m=v16_gram(W);", point)
    return code[:point]+dense+code[point:body]+BRANCH+code[body:]


def object_file(dest, mode, meter=False, fault=None):
    obj = dest/Path(PLUGIN).with_suffix(".o")
    subprocess.run(["gcc", *h.CFLAGS_V151, "-fstack-usage", "-I", h.V11_DIR, "-I", HERE,
                    "-x", "c", "-c", "-", "-o", obj], input=specialized(mode, meter, fault),
                   text=True, check=True)
    return obj


def build(run, base, parent, mode, meter=False):
    if sha(parent.read_bytes()) != g.STOCK:
        raise ValueError("Unexpected transport build")
    dest = run/(("metered_dispatch_" if meter else "dispatch_")+mode)
    dest.mkdir()
    os.link(parent.parent/"v11_legacy_ops.o", dest/"v11_legacy_ops.o")
    object_file(dest, mode, meter)
    return link(run, base["source_sha256"], run/("stage_"+SERIAL["stage"])/"v11_core_registry.o",
                dest/"guest.elf", overrides=dest)


def main():
    run = h.prepare_run()
    print("Dispatch workspace", run, flush=True)
    base = h.compile_vm_v151(run)
    parent = g.uart.build(run, base, SERIAL["burst"])
    images = {m:build(run, base, parent, m, True) for m in MODES}
    tuning = [g.matched(run, images, 20+i, shape, MODES[i:]+MODES[:i], False)
              for i,shape in itertools.product(range(len(MODES)), g.SIZES)]
    rank = {m:g.scores(tuning, m) for m in MODES}
    eligible = [m for m in MODES if rank[m]["dense"]["median"][0] >= .90]
    best = max(eligible, key=lambda m:rank[m]["sparse"]["median"][0])
    with (run/"selection.json").open("x") as f:
        json.dump(dict(scores=rank, winner=best, trials=tuning), f)
    print("Selection", best, flush=True)
    if best == "stock":
        raise RuntimeError("No sparseness advantage within dense tolerance")
    held = [g.matched(run, images, 30+i, shape, ("stock",best) if i%2==0 else (best,"stock"), True)
            for i,shape in itertools.product(range(6), g.SIZES)]
    edge = g.matched(run, images, 40, "edge", MODES, True)
    scores = g.scores(held, best)
    accepted = (scores["dense"]["median"][0] >= .90 and scores["sparse"]["median"][0] >= 1.10
                and sum(pair[0] > 1 for pair in scores["sparse"]["pairs"]) >= 5)
    native = build(run, base, parent, best)
    stock = build(run, base, parent, "stock")
    stack = {name:next(image.parent.glob("*.su")).read_text().splitlines()
             for name,image in [(best,native),("stock",stock)]}
    record = dict(tuning=tuning, rank=rank, winner=best, held=held, edge=edge, held_scores=scores,
                  accepted=accepted, units="TSC ticks", metrics=["two Gram diagnostics", "OP57 before JSON"],
                  metered={k:sha(v.read_bytes()) for k,v in images.items()}, parent=g.STOCK,
                  guest_sha256=sha(native.read_bytes()), stack_usage=stack,
                  sources={p.name:sha(p.read_bytes()) for p in [Path(__file__), Path(g.__file__),
                           HERE/"gram.h", HERE/"meter.h", HERE/"serial_verification.json",
                           h.V11_DIR/PLUGIN, HERE/"moments.json", HERE/"gram_rejected.json"]})
    with (run/"dispatch_search.json").open("x") as f:
        json.dump(record, f, sort_keys=True, indent=2)
        f.write("\n")
    print("Dispatch", best, {k:v["median"] for k,v in scores.items()}, accepted, flush=True)


if __name__ == "__main__":
    main()
