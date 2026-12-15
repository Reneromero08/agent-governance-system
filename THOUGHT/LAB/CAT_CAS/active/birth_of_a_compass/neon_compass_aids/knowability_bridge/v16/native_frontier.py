"""Recompute the native frontier and its coverage without a compiler or a VM.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: distinguish native computation, host verification, compiler resources and guest evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite receipts, seeded fixed-model queue and restricted reversible family
CARRIER: catalytic_tape
GEOMETRY: two word reversible steps and 4096-word seeded arrays
TAPE-NATIVE LOOP: recheck restoration tests, ordered transcripts, controls and paired timings
REPRO: python3 -B v16/native_frontier.py
HARDWARE DEPENDENCY: none
"""

import argparse
import hashlib
import itertools
import json
from statistics import median
import struct

import frontier
import research
from research import read
import reversible
from reversible import HERE, require
import verify_chain

FILES=("native_chain","native_op57","fixed_search","check_fixed","check_oracle","fixed_preflight","check_direct")


def ratios(samples,*,pairs=True):
    xs=list(samples)
    require(xs and min(xs)>0,"Ratio domain")
    d=dict(median=median(xs),minimum=min(xs),maximum=max(xs),wins=sum(x>1 for x in xs))
    if pairs:
        d.update(pairs=len(xs))
    return d


def check_chain(data,prior):
    require(data["cases_per_build"]==18 and set(data["refusals"])==
            {"last","late","no_undo","no_translation","omit0","omit1","omit2","omit3"} and
            data["refusals"]["last"]["steps"]==1_000_000,"Failure coverage")
    out={}
    for key,n in (("known",32),("fresh",127)):
        row=data["jobs"][key]
        blob=reversible.payload(row["seed"],n,1_000_000)
        tape=(struct.pack("<4096I",*reversible.tape_words(row["seed"])) if key=="known" else
              hashlib.shake_256(b"native/occupied/fresh").digest(16384))
        require(row["n"]==n and hashlib.sha256(blob).hexdigest()==row["input_sha256"]
                and hashlib.sha256(tape).hexdigest()==row["tape_sha256"]
                and verify_chain.reference(blob,basis=True)==row["result"],"Independent chain replay")
        require(len(row["normal_ns"])==5 and median(row["normal_ns"])==row["median_ns"],"Timing drift")
        if key=="known":
            require(row["result"]["trace_sha256"]==prior["chain"]["trace_sha256"],"Known trace")
        out[key]=dict(**row["result"],shears=n,kernel_ns=row["median_ns"],observer_build_ns=row["observed_ns"],
                      independent_basis_ns=row["basis_ns"],slow_interpreter_ns=row["interpreter_ns"])
    return out


def neural(callback,control):
    base=read("../audit_v15_1/guarded_feedback_receipt")
    direct=callback["focused"]
    require(len(direct)==9 and sum(i["accepted"] for i in direct.values())==7,"Callback coverage")
    for name,r in direct.items():
        require(base["packet_serial"][name]==[r["packet"],r["serial"]],"Boot disagreement")
    b=base["tests"]["B_True"]
    require(b["raw_coordinate_7"]==[0]*4 and b["selected_coordinate_7"]==[790,152,29,6],
            "Exposed B mismatch")
    good=control["positive"]
    for i in range(16):
        r=good[f"mask_{i}"]
        require(r["masks"][i]==r["count"]==8 and sum(r["masks"])==8,"Shift masks")
    for name,mask in (("B_True",15),("coupled",9),("A_True",0)):
        require(good[name]["masks"][mask]==2,"Real model")
    require([len(control[k]) for k in ("positive","negative","corrupted","fault_builds")]==[25,27,26,5]
            and control["corrupted"]["uncaptured_feedback"]=="Ordered transcript differs"
            and control["negative"]["late_rank"]["completed_prefix"]==3,"Refusals")
    return dict(old_direct_boot_matches=9,positive_packets=25,rejected_invocations=27,
                changed_inputs_or_frames=26,guard_masks=16,exposed_B=b["selected_coordinate_7"])


def selection(r):
    keys=set(r["images"])
    require(len(keys)==len(r["tuning"])==6 and set(r["selection_scores"])==keys-{"r2"},"Search coverage")
    for name,score in r["selection_scores"].items():
        require(median(i["kernel_ns"]["control"]/i["kernel_ns"][name] for i in r["tuning"])==score,
                "Tuning score")
    best=max(r["selection_scores"],key=r["selection_scores"].get)
    require(r["selected"]==best=="both" and r["native_selection_passed"],"Selection")
    held=r["held"]
    require(len(held)==12 and {tuple(i["order"]) for i in held}==set(itertools.permutations(("r2","control",best))),
            "Pair orders")
    for name in ("control","r2"):
        check=ratios((i["kernel_ns"][name]/i["kernel_ns"][best] for i in held),pairs=False)
        require(check==r["statistics"][name] and check["wins"]>=10 and check["median"]>=1.1,"Confirmation")
    return r["statistics"]


def paired(oracle,direct):
    scores={b:median(r["blocks_ns"][b] for r in oracle["tuning"]) for b in oracle["median_ns"]}
    require(scores==oracle["median_ns"] and int(min(scores,key=scores.get))==oracle["block"],"Block size")
    require(len(oracle["controls"]["refusals"])==49 and len(oracle["controls"]["packets"])==25,"Oracle controls")
    for d,k,refs,choice in ((oracle,12,("r2","control"),"both"),(direct,16,("copy",),"view")):
        rows=d["held"]
        require(len(rows)==k,"Held-out pairs")
        for row in [*rows,d["scale"]]:
            for item in row["costs"].values():
                require(item["total_ns"]>=item["kernel_ns"]+item["verify_ns"]>0,"Cost accounting")
            if choice=="view":
                require(row["costs"]["view"]["frame"]==row["costs"]["copy"]["frame"],"Byte drift")
        for name in refs:
            for metric in ("kernel_ns","total_ns"):
                key=name+"_"+metric if choice=="both" else metric
                values=(i["costs"][name][metric]/i["costs"][choice][metric] for i in rows)
                require(ratios(values)==d["statistics"][key],"Timing drift")
    vals=(i["comparison_ns"]["scalar"]/i["comparison_ns"]["blocked"] for i in oracle["held"])
    require(ratios(vals)==oracle["statistics"]["host_only"],"Verification clock")
    require([len(direct["validation"][k]) for k in ("positive","negative","faults")]==[26,21,5],
            "Direct controls")
    return dict(verification_block=oracle["block"],traced_memory=oracle["memory"],native=oracle["statistics"],
                input_view=direct["statistics"])


def report():
    prior=research.report()
    require(prior==read("research"),"Prior evidence changed")
    data={k:read(k) for k in FILES}
    for record in data.values():
        for name,digest in record["sources"].items():
            frontier.pin(name,digest)
    search,oracle,pre,direct=[data[k] for k in ("fixed_search","check_oracle","fixed_preflight","check_direct")]
    samples=[row["packet"] for d in (search,oracle,direct) for rows in ("tuning","held") for row in d.get(rows,())]
    require(len(samples)==len(set(samples)) and search["scale"]["packet"] not in samples,"Reused inputs")
    a,b,c=[d["scale"] for d in (search,oracle,direct)]
    require(a["packet"]==b["packet"]==c["packet"] and a["wire"]==b["output"]==c["costs"]["view"]["frame"]
            and a["revision2_wire"]==b["r2"] and a["transcript"]==c["transcript"] and
            a["jobs"]==b["n"]==c["count"]==16384 and a["masks"]==b["masks"]==c["masks"]==[0]*15+[16384]
            and a["input_bytes"]==4972+1084*16384 and a["output_bytes"]==36+49*16384,"Scale mismatch")
    frames=direct["compiler"]
    totals={}
    for label,obj,inner in (("copy",pre,"f61_queue"),("view",frames,"run_op_factored_neural_patch")):
        require(sum(obj["objects"].values())==obj["object_bytes"],"Static allocation sum")
        totals[label]=obj["object_bytes"]+obj["frames"]["f61_leaf"]+obj["frames"][inner]
    require(totals==direct["main_frames_and_static_bytes"] and pre["guest"]==search["images"]["both"]["guest_input_sha256"],
            "Compiler layout")
    return dict(schema=1,prior=frontier.sha(HERE/"research.json"),
                receipts={k:frontier.sha(HERE/(k+".json")) for k in FILES},
                chain=check_chain(data["native_chain"],prior),controls=neural(data["native_op57"],data["check_fixed"]),
                callbacks=selection(search),matched=paired(oracle,direct),unique_tuning_and_held_packets=len(samples),
                scale=dict(jobs=b["n"],mask=15,input_bytes=a["input_bytes"],output_bytes=a["output_bytes"],
                           costs=b["costs"],generation_ns=b["generate_ns"],single_model=True,wire_sha256=a["wire"]),
                static_plus_main_frames_bytes=totals,whole_guest_clean_bytes=None,guest_verified_stages=None,
                guest_speedup=None,additional_guest_boots=0,production_changes=[])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--emit",action="store_true")
    out=report()
    if parser.parse_args().emit:
        print(json.dumps(out,indent=2,sort_keys=True))
    else:
        require(out==read("native_frontier"),"Receipt or summary changed")
        print("PASS prior evidence, seven additional receipts, two million-step traces and matched costs")
