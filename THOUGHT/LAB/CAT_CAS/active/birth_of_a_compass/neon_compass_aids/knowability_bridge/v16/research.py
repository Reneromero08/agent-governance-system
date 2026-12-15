"""Bind offline experiments to their controls and rederive the measured tradeoffs.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: keep host, compiler and live QEMU evidence distinct and reproducible
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite tests and restricted algorithmic bounds
CARRIER: catalytic_tape
GEOMETRY: 4096 words, with two-word transitions and full-stage rollback controls
TAPE-NATIVE LOOP: recheck the recovered sequence, restoration evidence and refusal controls
REPRO: python3 -B v16/research.py
HARDWARE DEPENDENCY: none
"""

import argparse
import json
from pathlib import Path
from statistics import median, geometric_mean

import chain_search
import frontier
import reversible
import shadow_control
import verify_chain
from reversible import HERE, require

FILES = ("seal_offline","stream_receipt","sink_receipt","reversible_receipt","reversible_compiler",
         "chain_search","chain_callbacks","shadow_control","seed_receipt","ritz_receipt")


def read(name):
    return json.loads((HERE/(name+".json")).read_bytes())


def report():
    require(__debug__, "Use Python without -O")
    previous = frontier.report()
    require(previous==read("frontier"),"Verified QEMU frontier changed")
    data = {n:read(n) for n in FILES}
    for file in data.values():
        for name,digest in file["sources"].items():
            frontier.pin(name,digest)
    digest = {n:frontier.sha(HERE/(n+".json")) for n in FILES}
    seal = data["seal_offline"]
    sink = data["sink_receipt"]["records"]
    require((len(seal["successful"]),len(seal["negative"]),seal["unrelated"],seal["inspected"])==
            (25,8,204,237) and sum(seal["faults"].values())==796,"Transport coverage")
    ratios,decodes = [],[]
    for old,rec in zip(read("revision_comparison")["trials"],seal["paired"],strict=True):
        guarded = old["rows"]["guarded"]
        require(guarded["packet_sha256"]==[rec["packet_sha256"]] and
                guarded["serial_sha256"]==[rec["serial_sha256"]] and
                guarded["input_bytes"]==95940 and guarded["serial_bytes"]==rec["raw_bytes"]
                and rec["frame_bytes"]==36+49*16,"Transport reference drift")
        require(sum(s["wire_sha256"]==rec["wire_sha256"] and
                    s["serial_sha256"]==rec["serial_sha256"] for s in sink)==1,"Sink drift")
        ratios.append(rec["raw_bytes"]/rec["frame_bytes"])
        decodes.append(median(rec["decode_ns"]))
    require(median(ratios)==seal["median_byte_ratio"] and median(decodes)==seal["median_decode_ns"],
            "Transport aggregation")
    model = data["reversible_receipt"]
    result = model["result"]
    compiler = data["reversible_compiler"]
    callbacks = data["chain_callbacks"]
    require(model["checks"]==reversible.controls(),"Stage controls")
    require(result["steps"]==compiler["blocks"]*compiler["steps_per_block"]==1_000_000 and
            len(compiler["inputs_sha256"])==compiler["blocks"]==20 and
            len(callbacks["callbacks"])==21 and callbacks["mutations_rejected"]==594,
            "Compiler workload")
    blob = reversible.payload(result["seed"],result["length"],result["steps"])
    independent = verify_chain.reference(blob,basis=True)
    search = data["chain_search"]
    million = search["previous_million"]
    require(verify_chain.sha(blob)==result["workload_sha256"] and
            independent==million["result"] and independent["trace_sha256"]==result["stage_trace_sha256"]
            and [independent[k] for k in ("state","x","y")]==result["last"]
            and result["before"]==result["after"] and result["reverse"]==result["initial"]
            and sum(result["program_uses"])==result["steps"] and result["dirty_words_visited"]==4000,
            "Reversible workload")
    train = search["train"]["samples"]
    rank = sorted(((chain_search.score(p,train),p) for p in chain_search.THRESHOLDS),reverse=True)
    require(list(rank[0][1])==search["length_steps_cut"],"Selection drift")
    held = search["held_out"]["samples"]
    require([tuple(s[:2]) for s in held]==chain_search.TEST and all(len(s[3])==6 for s in held),
            "Held-out corpus")
    speed = [chain_search.ratio(s) for s in held]
    summary = search["held_summary"]
    require(median(speed)==summary["median"] and geometric_mean(speed)==summary["geomean"]
            and sum(x>1 for x in speed)==summary["shapes_won"]
            and million["interpret_ns"]/million["selected_ns"]==million["ratio"],"Timing aggregation")
    control = data["shadow_control"]
    fault = shadow_control.fixture()
    require(verify_chain.sha(fault)==control["payload_sha256"],"Control changed")
    for omit,key in ((True,"suppressed"),(False,"normal")):
        check = shadow_control.replay(fault,17,omit)
        require(json.loads(json.dumps(check))==control[key],"Intermediate restoration regression")
    seed,ritz = data["seed_receipt"],data["ritz_receipt"]
    stock,new = seed["stock"],seed["seeded"]
    arrays = [sum(d["rollback_objects"].values()) for d in (stock,new)]
    stack = [d["stage_stack_bytes"] for d in (stock,new)]
    removed = sum(ritz["original"]["arrays"].values())-sum(ritz["candidate"]["arrays"].values())
    require(arrays==[16384,4] and seed["stage_cases"]==156 and removed==2159040 and
            ritz["host"][-1]["retained_words"]==8*520*519//2,"Memory comparison")
    return dict(schema=1,prior_frontier_sha256=frontier.sha(HERE/"frontier.json"),
                prior_receipts=len(previous["receipts"]),offline=digest,
                gates={p.name:frontier.sha(p) for p in (HERE/"run_reversible.py",HERE/"check_live_seed.py",
                       HERE/"check_live_ritz.py",HERE/"check_live_seal.py",Path(__file__))},
                transport=dict(input_bytes=95940,median_serial_ratio=median(ratios),
                               modeled_output_bytes=820,host_median_ns=median(decodes)),
                chain=dict(continuous_python_steps=result["steps"],compiler_blocks=compiler["blocks"],
                           compiler_steps_each=compiler["steps_per_block"],
                           trace_sha256=result["stage_trace_sha256"],backup_bytes=8,
                           maps_bytes=256,trace_state_bytes=104,input_bytes=len(blob),
                           verified_guest_steps=None,host_verifier_million_ratio=million["ratio"],
                           host_verifier_held=summary),
                counterexample=dict(same_trace=control["normal"]["trace"]==control["suppressed"]["trace"],
                                    closed=[s["closed"] for s in control["suppressed"]["steps"]]),
                seeded=dict(rollback_static_bytes=arrays,stage_frame_bytes=stack,bus_copy_bytes=32,
                            restricted_to_seeded_work_and_tail=True),
                ritz=dict(array_bytes_removed=removed,compiler_word_checks=ritz["compiler_rank_words"],
                          largest_model_words=ritz["host"][-1]["retained_words"]),
                live_gates_passed=[],active_candidates_promoted=[],whole_kernel_speedup=None,
                live_clean_peak_bytes=None,arbitrary_dirty_restoration_proved=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit",action="store_true")
    args = parser.parse_args()
    out = report()
    if args.emit:
        print(json.dumps(out,indent=2,sort_keys=True))
    else:
        require(out==read("research"),"Review changed evidence or gates")
        print("PASS",out["prior_receipts"],"prior receipts,",len(out["offline"]),
              "offline receipts and independent million-step trace")
