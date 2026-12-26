"""Check the frozen reporter, or reproduce it with fresh x86-64 QEMU processes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B cliff.py --verify
OFF_MOONSHOT: finite checkpoint and exact source rereads
"""
import argparse
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns as clock

import cliff_run as run
from cliff_run import (HERE, LAB, PLAN, RAW, ARMS, CAPS, SCHEDULE, COLS,
                       RESP, MASK, FULL, PIN, check, digest, put)
sys.path.insert(0,str(LAB))
from _lib.experiments import paired

PAIRS = HERE/"cliff_pairs.json"
SUMMARY = HERE/"cliff_summary.json"
RESULT = PLAN.with_name("032.result.json")


def edges():
    blob = bytearray()
    for kind in ("xor","carry"):
        for g,f in product((0,1),(0,(1<<62)-2,(1<<62)-1,1<<62,MASK)):
            for d,c in product((0,1),CAPS):
                row = dict(F=f,g=g,first=1,q=MASK if g else 0,kind=kind)
                for a in run.arms(c):
                    blob.extend(b"".join(run.oracle(row,d,c,a)))
    return dict(pairs=len(blob)//20,rejected=128,sha256=digest(blob))


def check_trace(row,d,c,a,obs):
    first,second,p,r = obs
    expected = run.oracle(row,d,c,a)
    check((bytes.fromhex(first),bytes.fromhex(second))==expected,"answer, wire or return")
    tag = RESP.unpack(expected[1])[2]
    n = row["n"]
    for v in (p,r):
        check(len(v)==len(COLS) and all(type(x) is int and 0<=x<=v[0] for x in v[2:]),
              "trace fields")
        check(0 < v[0] and 0 <= v[2] <= v[4] and v[2] <= v[1] <= 16*v[2],"trace total")
    check((p[1],r[1])==(8*n+int(a=="cheap"),(0,8*n,n,1)[tag]),("source accesses",a,p,r))
    check(p[7]==5 and r[7]==(5 if tag else 3),"source mappings or syscalls")
    stores = dict(direct=(0,0),early=(2,0),retarget=(2,1),replay=(0,0)).get(a,(1,1))
    check((p[3],r[3])==stores,("loan stores",a,p,r))
    return tag


def summarize(raw):
    plan = run.plan()
    check((raw["plan_sha256"],raw["frozen"],raw["sources"])==(PIN,run.FROZEN,run.inputs()),
          "plan or measurement code")
    check(raw["meter"]==18 and raw["columns"]==COLS and raw["edges"]==edges(),"controls")
    check(raw["versions"]["flags"]==run.FLAGS and
          raw["versions"]["emulator_sha256"]==
          "8f2c0c0509fe04cd5d8bdeeaa1fb4a0456ae411693cac7a523eaeafa5e4cc4a6","build")
    guests = raw["guests"]
    for name,(arm,_) in (run.variants("xor") | run.variants("carry")).items():
        m = guests[name]
        check(m["transient_clean_bytes"]==432+m["stack"]<=1024 and
              m["text"]<=m["ro"]<=m["file_bytes"]<=61568-8*4096 and
              m["dirty_bits"]==int(arm not in ("direct","replay")) and
              len(m["sha256"])==64 and m["compile_ns"]>0,name)
    check(len(guests)==32,"binary matrix")
    fixtures = {}
    for spec in run.panels():
        fixtures.setdefault(spec[0],[]).append(run.fixture(spec))
    check(raw["fixtures"]==fixtures,"holdout input drift")
    seen = set()
    strata, observations = {},[]
    for group,rows in fixtures.items():
        n,kind = rows[0]["n"],rows[0]["kind"]
        by_cap = {}
        for c in CAPS:
            fixed = {}
            for a in run.arms(c):
                by_schedule = {}
                for s in SCHEDULE:
                    ns = [0,0,0]
                    totals = [0]*len(COLS)
                    prefix = reread = accesses = passes = 0
                    for j,d in product(range(8),(0,1)):
                        k = f"{group}/{j}/{d}/{c}/{a}/{s}"
                        seen.add(k)
                        obs = raw["counts"][k]
                        tag = check_trace(rows[j],d,c,a,obs)
                        p,r = obs[2:]
                        prefix += p[0]
                        reread += r[1]
                        accesses += int(tag!=0)
                        passes += int(tag in (1,2))
                        totals = [z+x+y for z,x,y in zip(totals,p,r)]
                        times = raw["timing"][k]
                        check(len(times)==3 and min(times)>0,"timing coverage")
                        ns = [x+y for x,y in zip(ns,times)]
                    by_schedule[s] = dict(ledger=dict(zip(COLS,totals)),prefix=prefix,
                                          reread_bytes=reread, reopened=accesses,
                                          all_words=passes, wall_ns=ns)
                best = min(SCHEDULE,key=lambda s:by_schedule[s]["ledger"]["instructions"])
                elapsed = min(SCHEDULE,key=lambda s:median(by_schedule[s]["wall_ns"]))
                fixed[a] = dict(schedule=best, wall_schedule=elapsed,
                                best_wall_ns=by_schedule[elapsed]["wall_ns"], **by_schedule[best])
                width = 64 if a in ("parity","snapshot") else 63
                expected = 16 if a in ("orientation","replay") else 16-(16 >> max(0,width-c))
                check(fixed[a]["all_words"]==expected,(group,c,a,expected))
            by_cap[str(c)] = fixed
        focus = by_cap["63"]
        early,base = focus["early"],focus["direct"]
        ratio = early["ledger"]["instructions"]/base["ledger"]["instructions"]
        wall = [e/b for e,b in zip(early["best_wall_ns"],base["best_wall_ns"])]
        signal = (focus["parity"]["all_words"]-by_cap["64"]["parity"]["all_words"])/16
        def costs(arm):
            m = guests[f"{kind}-{arm}-"+focus[arm]["schedule"]]
            return dict(transient_clean_bytes=m["transient_clean_bytes"],
                        readonly_bytes=m["ro"]+8*n,dirty_bits=m["dirty_bits"],checkpoint_bits=63)
        observations.append((group,dict(candidate=dict(value=ratio,costs=costs("early")),
                                       baseline=dict(value=1,costs=costs("direct")),
                                       signal=signal, noise=0, valid=True, uncertainty=0)))
        strata[group] = dict(capacities=by_cap,early_over_direct=ratio,
                             time_ratios=wall,paired_median=median(wall))
    check(seen==set(raw["counts"])==set(raw["timing"]) and len(seen)==2560,"job matrix")
    pairs,stops = paired.build(PLAN.read_bytes(),plan_sha256=PIN,
                               trials=["one frozen checkpoint panel"],observations=observations)
    return pairs, dict(strata=strata,gate_stops=stops,
                       qualifies=not stops and all(v["paired_median"]<=0.95 and
                         v["capacities"]["63"]["direct"]["reopened"]>0 for v in strata.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    for action in ("record","verify","replay"):
        modes.add_argument("--"+action,action="store_true")
    for path in ("qemu","work","fixtures"):
        p.add_argument("--"+path,type=Path)
    args = p.parse_args()
    run.plan()
    if args.record:
        check(not any(path.exists() for path in (SUMMARY,PAIRS,RESULT)),"receipt already exists")
        if not RAW.exists():
            check(args.qemu and args.work and args.fixtures,"provide fresh measurement paths")
            put(RAW,run.measure(args.qemu.resolve(),args.work.resolve(),
                                args.fixtures.resolve(),timing=True),True)
    raw = json.loads(RAW.read_bytes())
    if args.replay:
        check(args.qemu and args.work and args.fixtures,"provide fresh replay paths")
        new = run.measure(args.qemu.resolve(),args.work.resolve(),args.fixtures.resolve(),timing=False)
        for k in ("sources","frozen","plan_sha256","columns","meter","edges","fixtures","counts"):
            check(new[k]==raw[k],"replay drift "+k)
        for name,m in new["guests"].items():
            for key,value in m.items():
                if key!="compile_ns":
                    check(value==raw["guests"][name][key],(name,key))
        print("Fresh builds matched 32 guests and 5120 traces.",new["overall_ns"]/1e9,"s")
    t = clock()
    pairs,summary = summarize(raw)
    if args.record:
        put(PAIRS,pairs)
        put(SUMMARY,summary)
    result = dict(evidence=PAIRS.relative_to(LAB).as_posix(),sha256=digest(PAIRS.read_bytes()),
                  replay="python3 -B "+(HERE/"cliff.py").relative_to(LAB).as_posix()+" --verify",
                  limits="Two-process checkpoint only. Raw SHA256 "+digest(RAW.read_bytes())+
                         " summary SHA256 "+digest(SUMMARY.read_bytes()))
    if args.record:
        put(RESULT,result)
    for path,obj in ((RESULT,result),(SUMMARY,summary),(PAIRS,pairs)):
        check(json.loads(path.read_bytes())==obj,path)
    for name,s in summary["strata"].items():
        print(name,{a:b["ledger"]["instructions"] for a,b in s["capacities"]["63"].items()},
              "paired median",round(s["paired_median"],4))
    print("Qualifies",summary["qualifies"],summary["gate_stops"],"audit ns",clock()-t)


if __name__=="__main__":
    main()
