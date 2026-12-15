"""Independent endpoint replication on 48 untouched bags after the horizon sweep.

FRAME: bridge
CONSTRUCTION INPUTS: purchased arm, site and bill from failed prefixes and inherited instructions
VERIFICATION INPUTS: sealed suffixes, opposite arms, exact solver results and rollback
CARRIER: catalytic_tape
REPRO: python -B run44.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize a reusable observation rule from the 17 blind bags
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, preexisting compiler and a bounded language
"""
from collections import Counter
import sys

from evidence44 import (historical, require, halves, pick, masked_replay, pin, NAMES, checksum,
                        HERE, previous, FUTURE, PREFIX, RAW, RESET, SIMPLE, replay)
from grade44 import checked, paired
from induct44 import propose, transform, TEST
from trial44 import complete
from scale44 import extend, symbols
from run44 import inputs, seal, fetch
from witness43 import reference, symbol

BEGIN = 4483000
SAMPLE = 48
HORIZONS = (1,16)


def audit(stream, program, inherited, gate, outcome):
    # Verify the frozen predictions with a second, chronological implementation.
    params = (program[0],*inherited[1:])
    xs = [transform(row,program[1:]) for row in stream]
    start = reference(xs[:-TEST],params)[3]
    _,events,_,end = reference(xs,params)
    score = 0 if not start else sum(symbol(0,start[1],start[0],j)*row[0]
                            for j,row in enumerate(stream[-TEST:]))
    dropped = any(t>=len(xs)-TEST and tag=="drop" for t,tag,*_ in events)
    expected = end if start and complete(end) and not dropped and score>=gate else None
    require((expected,score) == (outcome["program"],outcome["val"]), "independent transcript")


def run(source, p, gate, seed):
    old, inherited = source[-2:]
    code,rule,*_ = historical()
    empirical = tuple(previous("reader43.holo")["practice"]["empirical"])
    controls = dict(original=(RAW,old),reset=(RAW,RESET),simple=(RAW,SIMPLE),
                    onebit=(RAW,old[:3]+(1,)),enabled=(empirical,old[:3]+(1,)))
    base = halves(seed, PREFIX*max(HORIZONS),code,rule)
    outputs = {}
    for name,sides,_,_ in extend(seed,len(base[0][0])+FUTURE):
        _, raw = pick(base,sides[:-FUTURE])
        for k in HORIZONS:
            size = k*PREFIX
            book = raw[:size]
            fee, trail, parent = masked_replay(book,inherited)
            orig = parent.export()
            next_table, extra = orig, 0
            if not complete(orig):
                stream = symbols(trail[:-1])
                candidate = propose(stream, p, gate, inherited)
                audit(stream,p,inherited,gate,candidate)
                next_table = candidate["program"] or orig
                extra = candidate["bill"]
            wrote = int(bool(parent.work["write"]))
            tables = {"learn":[orig,fee,wrote],"child":[next_table,fee+extra,
                      int(bool(wrote or complete(next_table)))]}
            for key,(f,instr) in controls.items():
                price,_,g,_ = replay(book,f,instr)
                tables[key] = [g.export(),price,int(bool(g.work["write"]))]
            outputs[str(k)+name] = dict(tables=tables, trace=checksum(trail))
    return outputs


def score(archive):
    code,rule,*_ = historical()
    rows = {k:[] for k in HORIZONS}
    metrics = {k:Counter() for k in HORIZONS}
    for i,bag in enumerate(archive):
        seed = BEGIN+10*i
        suffix = halves(seed+2,FUTURE,code,rule)
        for k in HORIZONS:
            c, counts = metrics[k], Counter()
            for name,sides,_,_ in extend(seed, PREFIX*max(HORIZONS)+FUTURE):
                truth = sides[k*PREFIX:k*PREFIX+FUTURE]
                jobs, book = pick(suffix, truth)
                cache = {}
                for key,(table,fee,wrote) in bag[str(k)+name]["tables"].items():
                    if name == "fair":
                        c[key+"_noise"] += wrote
                        continue
                    if str(table) not in cache:
                        cache[str(table)] = checked(table,truth,jobs,book,code,rule)
                    v = cache[str(table)]
                    c[key] += v["verified"]
                    counts[key] += v["verified"]
                    c[key+"_false"] += v["complete"]-v["exact"]
                    c[key+"_work"] += fee+v["cost"]
            require(counts["child"] >= counts["learn"], "parent loss")
            c["bags"] += int(counts["child"]>0)
            c["parent_bags"] += int(counts["learn"]>0)
            if not any(counts[n] for n in NAMES):
                c["blind"] += 1
                c["reached"] += int(counts["child"]>0)
            rows[k].append(dict(counts))
    for k in HORIZONS:
        print(k,dict(metrics[k]),flush=True)
    return dict(rows=rows, metrics=metrics, intervals={k:paired(rows[k],"child","learn")
                                                      for k in HORIZONS})


if __name__=="__main__":
    mode,step = sys.argv[1:]
    reader,ref = fetch("reader44")
    locks = {f:pin(HERE/f) for f in ("repeat44.py","scale44.py","grade44.py","repeat.md")}
    require(reader["inputs"]==inputs(), "reader drift")
    if step=="predict":
        from inherit44 import cold, parent
        source = parent()
        program, gate = cold(reader["writer"],source)
        archive = []
        for i in range(SAMPLE):
            archive.append(run(source, program,gate,BEGIN+10*i))
            if (i+1)%8==0:
                print("committed predictions in memory",i+1,flush=True)
        seal("predict44", dict(reader=ref,source=locks,archive=archive),mode)
    elif step=="score":
        blind, previous_pin = fetch("predict44")
        require(blind["reader"]==ref and blind["source"]==locks and
                len(blind["archive"])==SAMPLE,"changed trial")
        seal("repeat44",dict(predictions=previous_pin,**score(blind["archive"])),mode)
    else:
        raise SystemExit("predict or score")
