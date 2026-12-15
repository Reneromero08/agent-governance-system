"""Exploratory horizon test. Increase the observation budget with all weights frozen.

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
from random import Random
import sys

from evidence44 import (historical, halves, pick, orders, PRIMARY, PREFIX, FUTURE, RAW,
                        masked_replay, checksum, require, HERE, pin, SIMPLE, RESET, replay,
                        previous)
from trial44 import cohorts, complete, NAMES
from run44 import fetch, seal, inputs
from induct44 import vote, data, transform, propose
from grade44 import checked

MULTIPLES = (1,2,4,8,16)


def extend(seed, length):
    # Evaluator only. The original generator uses the same prefix for each length.
    rng = Random(seed+6)
    def word(reverse, size):
        d = rng.randint(25,53)
        bits = [rng.randrange(2) for _ in range(d)]
        return [bits[t%d]^((t//d)%2 if reverse else 0) for t in range(size)], d
    orig = dict(orders(seed))
    a, x = word(False,length)
    b, y = word(True,length)
    t = rng.randint(210,330)
    left, _ = word(False,t)
    right, z = word(True,length-t)
    noise = Random(seed+7000000)
    fair = orig["fair"]+[noise.randrange(2) for _ in range(length-len(orig["fair"]))]
    for k,s,d,change in (("word",a,x,0),("inverted",b,y,0),("switch",left+right,z,t),
                         ("fair",fair,0,0)):
        require(s[:PREFIX+FUTURE] == orig[k], "changed order")
        yield k,s,d,change


def symbols(trail):
    # Same fields as induct44.data with the length check generalized.
    result = [(vote(a,s), (a,1024+s,2048+f)) for a,s,f in trail]
    require(result[:639] == data(trail[:639]), "field encoding")
    return result


def observations(symbols_, edits, signs, d, start):
    info = Counter()
    covered = set()
    for t,row in enumerate(symbols_):
        raw = row[0]
        x = transform(row, edits)
        info.update(raw=int(bool(raw)), wrong=int(raw != 0 and raw != 2*signs[t]-1),
                    kept=int(bool(x)), kept_wrong=int(x != 0 and x != 2*signs[t]-1))
        if x and t>=start:
            covered.add((t-start)%d)
    info.update(missing=d-len(covered), full=int(len(covered)==d))
    return info


def run(source, program, gate, archive):
    old, inherited = source[-2:]
    code, rule, *_ = historical()
    fee_filter = tuple(previous("reader43.holo")["practice"]["empirical"])
    other = dict(original=(RAW,old), reset=(RAW,RESET), simple=(RAW,SIMPLE),
                 onebit=(RAW,old[:3]+(1,)), enabled=(fee_filter,old[:3]+(1,)))
    group = dict(cohorts())["development"]
    records = {k:[] for k in MULTIPLES}
    for (i,seed), prior in zip(group, archive, strict=True):
        # Continue the same front-row generator. The independent suffix book
        # stays reserved for grading and is shared across observation budgets.
        base = halves(seed, PREFIX*max(MULTIPLES), code, rule)
        for name,sides,d,start in extend(seed, PREFIX*max(MULTIPLES)+FUTURE):
            _,all_rows = pick(base,sides[:-FUTURE])
            for k in MULTIPLES:
                size = k*PREFIX
                book = all_rows[:size]
                bill, trail, parent = masked_replay(book,inherited)
                require(checksum(trail[:PREFIX]) == prior[name]["trace"], "changed old trace")
                stream = symbols(trail[:-1])
                orig = parent.export()
                child, extra = orig, 0
                if not complete(orig):
                    obj = propose(stream,program,gate,inherited)
                    child = obj["program"] or orig
                    extra = obj["bill"]
                if k == 1:
                    require([child,bill+extra] == prior[name]["terms"]["child"][:2], "base drift")
                wrote = int(bool(parent.work["write"]))
                tables = {"learn":[orig,bill,wrote], "child":[child,bill+extra,
                          int(bool(wrote or complete(child)))]}
                for key,(f,p) in other.items():
                    cost,_,g,_ = replay(book,f,p)
                    tables[key] = [g.export(),cost,int(bool(g.work["write"]))]
                obs = observations(stream, program[1:], sides, d, start) if d else {}
                records[k].append(dict(i=i,name=name,tables=tables,coverage=obs))
        print("extended",i,flush=True)
    return records


def grade(records):
    code, rule, *_ = historical()
    counts = {k:Counter() for k in MULTIPLES}
    hits = {k:[] for k in MULTIPLES}
    gaps = {k:[] for k in MULTIPLES}
    for idx,(i,seed) in enumerate(dict(cohorts())["development"]):
        suffix = halves(seed+2,FUTURE,code,rule)
        for j,(name,sides,_,_) in enumerate(extend(seed,PREFIX*max(MULTIPLES)+FUTURE)):
            for k in MULTIPLES:
                c = counts[k]
                row = records[k][4*idx+j]
                require((row["i"], row["name"]) == (i,name), "missing test")
                c.update(row["coverage"])
                truth = sides[k*PREFIX:k*PREFIX+FUTURE]
                jobs, book = pick(suffix,truth)
                solved = {}
                cache = {}
                for key,(table,bill,wrote) in row["tables"].items():
                    if name == "fair":
                        c[key+"_noise"] += wrote
                        continue
                    token = str(table)
                    if token not in cache:
                        cache[token] = checked(table,truth,jobs,book,code,rule)
                    r = cache[token]
                    solved[key] = r["verified"]
                    c[key] += r["verified"]
                    c[key+"_bill"] += bill+r["cost"]
                    c[key+"_false"] += r["complete"]-r["exact"]
                if solved.get("child"):
                    hits[k].append([i,name])
                    if not any(solved[n] for n in NAMES):
                        gaps[k].append([i,name])
    for k,c in counts.items():
        c["bags"] = len({i for i,_ in hits[k]})
        c["extra_bags"] = len({i for i,_ in gaps[k]})
        print(k, {n:c[n] for n in ("learn","enabled","child","bags","child_noise",
                                  "child_false","full","kept_wrong","extra_bags")},flush=True)
    return dict(counts=counts,hits=hits,unique=gaps)


if __name__=="__main__":
    from inherit44 import parent, cold
    reader, ref = fetch("reader44")
    answers, prior = fetch("answers44")
    require(reader["inputs"] == inputs() and answers["reader"] == ref, "changed reader")
    source = parent()
    p, gate = cold(reader["writer"],source)
    records = run(source,p,gate,answers["archive"]["development"])
    report = grade(records)
    seal("scale44", dict(reader=ref,answers=prior,script=pin(HERE/"scale44.py"),
                         outputs=checksum(records),**report),sys.argv[1])
