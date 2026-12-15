"""Full seeded router replay, with matched clock and resource controls.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: measure verified seeded recovery including validation on entry and all bus checks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: restricted to the V15.1 seed generator
CARRIER: catalytic_tape
GEOMETRY: all 4096 words, eight independently mutable bus slots
TAPE-NATIVE LOOP: replay successful and broken leaves with exact live-bus rollback
REPRO: python -B -W error v16/check_live_seed.py --preflight
HARDWARE DEPENDENCY: QEMU/KVM only for --live
"""

import argparse
import itertools
import json
from pathlib import Path
import subprocess
import time

import check_stage as gate
import seed_build
import stage_search as stage
from reversible import require
from seal_build import compile_unit, replace
from stage_search import bs, CONTROL, h, HERE, link, sha


def metered():
    body = seed_build.registry()
    for marker,point in (("    uint32_t base[HOLO_V11_BUS_WORDS];","begin"),
                         ("    m->fn(tape, kill_tape","enter"),
                         ("    /* Frozen callbacks","leave"),
                         ("    uint32_t changes = v16_differences(tape, seed);","check"),
                         ("    result->bus_violation = 0;\n    for (uint32_t b=","checked")):
        body = replace(body,marker,f"    uint64_t {point}=v16_tick();\n"+marker)
    marker = "    if (!result->refused && !result->dirty && !result->bus_violation)"
    body = replace(body,marker,"    v16_meter(begin, enter, leave, check, checked, v16_tick());\n"+marker)
    return replace(body,"int v11_execute_stage(",'#include "meter.h"\nint v11_execute_stage(')


def preflight():
    rec = json.loads((HERE/"seed_receipt.json").read_bytes())
    for name,digest in rec["sources"].items():
        require(sha((HERE/name).read_bytes())==digest,"Drift at "+name)
    require(seed_build.measure(seed_build.registry())==rec["seeded"],"Review compiler or registry")
    compile_unit(metered())
    print("PASS compiler and measurement preflight",flush=True)


def build_all(run,base):
    folder = run/"seeded"
    folder.mkdir()
    core = folder/"v11_core_registry.o"
    compile_unit(seed_build.registry(),core)
    images = {}
    for key in ("native","compat","ne15","inverse","suppress","contract"):
        images[key] = link(run,base["source_sha256"],core,folder/(key+".elf"),
                           compat=key=="compat",mixed=key=="ne15",
                           overrides=run/key if key in {"inverse","suppress","contract"} else None)
    return images


def wall(images,order,trial):
    seed = 0x66410000+trial
    jobs = bs.fixtures(seed,True)
    body = bs.pipeline([(57,p) for p in jobs])
    observations = {}
    raw = set()
    for name in order:
        tag = f"seed_{trial}_{name}"
        t0 = time.perf_counter_ns()
        pkt,pin,header = h.pack_holo_pkt(18,body,seed,f"paired_{seed}")
        res = h.run_kvm_raw_pkt(images[name],pkt,tag)
        h.verify_receipt(res,pkt,18,seed,header)
        observations[name] = time.perf_counter_ns()-t0
        raw.add(sha((h.SCRATCH/"boots"/(tag+".serial.txt")).read_bytes()))
    require(len(raw)==1,"Unmetered serial output changed")
    return dict(seed=seed,order=order,packet=pin,serial=raw.pop(),jobs=len(jobs),wall_ns=observations)


def live():
    run,base,_ = gate.r.run_suite()
    print("Seeded rollback workspace",run,flush=True)
    for name,digest in CONTROL["images"].items():
        require(sha((run/name).read_bytes())==digest,"Stock image changed at "+name)
    images = build_all(run,base)
    folder = images["native"].parent
    replay = gate.replay(run,folder/"replay",images)
    h.SCRATCH = folder/"focused"
    results = bs.gf.exercise(images["native"])
    expected = json.loads((HERE.parent/"audit_v15_1/guarded_feedback_receipt.json").read_bytes())
    for k,v in results.items():
        require(v==expected[k],"Focused result mismatch at "+k)
    for name,pins in expected["packet_serial"].items():
        actual = [sha((h.SCRATCH/"boots"/(name+s)).read_bytes()) for s in (".holo.bin",".serial.txt")]
        require(actual==pins,"Guarded serial mismatch at "+name)
    print("PASS",replay["matched"],"+",len(expected["packet_serial"]),flush=True)
    h.SCRATCH = folder/"timings"
    meter = folder/"meter.o"
    compile_unit(metered(),meter)
    timed = {k:stage.build_single(run,base,k,True) for k in ("sha","first")}
    timed["seeded"] = link(run,base["source_sha256"],meter,folder/"meter.elf")
    fresh = dict(sha=base["elf_path"],first=stage.build_single(run,base,"first"),seeded=images["native"])
    pairs,wall_times = [],[]
    for i,order in enumerate(itertools.permutations(fresh)):
        pairs.append(stage.matched(h.SCRATCH,timed,100+i,order,True))
        wall_times.append(wall(fresh,order,i))
    sizes = {k:subprocess.check_output(["size","-B",elf],text=True).splitlines()[-1].split()[:3]
             for k,elf in fresh.items()}
    report = dict(scope="Seeded tapes only. TSC stage boundaries and unmetered whole-packet time.",
                  reference=base["elf_sha256"],replay=replay,focused=len(expected["packet_serial"]),
                  images={k:sha(v.read_bytes()) for k,v in images.items()},
                  metered={k:sha(v.read_bytes()) for k,v in timed.items()},
                  metrics=["work comparison","whole boundary","stage including serial"],
                  timing_trials=pairs,wall_trials=wall_times,text_data_bss_bytes=sizes,
                  sources={p.name:sha(p.read_bytes()) for p in
                           [Path(__file__),HERE/"seed_receipt.json",HERE/"meter.h",Path(stage.__file__)]})
    with (run/"seeded_live.json").open("x") as fp:
        json.dump(report,fp,indent=2,sort_keys=True)
        fp.write("\n")
    print("Saved",run/"seeded_live.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true")
    mode.add_argument("--live",action="store_true")
    opts = parser.parse_args()
    preflight()
    if opts.live:
        live()
