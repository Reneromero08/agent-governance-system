"""Grade the frozen messages. Then reveal nominal counterexamples in time order.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade244.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a rank message from ambiguous pairs and certify its cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed four-packet recorder on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from collections import Counter, defaultdict, namedtuple
from hashlib import sha256
from itertools import combinations
from math import comb

from bound235 import load, pins
from fit244 import (P, FIRST, CUT, FIT, SRC, labels, learn, examples, word,
                    outside, wave, WIDE)
from forecast241 import C, H
from gas243 import census, packed, ranked, reference, blind
from inspect240 import columns, validate
from mera242 import ERR
from peel227 import encoded, save, lock, need, mode, digest
from screen242 import source, near
from train243 import message

OUTPUT = "grade244.json"
Event = namedtuple("Event","a b kind true_pair")
Record = namedtuple("Record","rows outside events")


def scan(stress,x,classes):
    gas,refs = source("mixed")
    data = columns(gas,(7,),stress)
    slack = validate(data,refs)
    need(max(abs(C*sum(iv)-2*x[i]) for i,iv in enumerate(data[2]))<=2*C*(H+ERR),
         "Wide triple argument lost")
    shortlist,hist = census(len(gas),CUT,near(data))
    total = comb(len(gas),4)-comb(CUT,4)
    need(sum(hist)==total,"Missed a quartet")
    scores = {"possible":{},"sent":{}}
    archive = load("grade243.json")["stress" if stress else "nominal"]
    tape = sha256()
    records = []
    for t in shortlist:
        # Reconstruct the feasible worlds before revealing which link was sent.
        packets,orders = packed(data,t)
        guesses = blind(packets)
        legal = reference(data,t)
        need({ranked(a,t,orders) for a in legal}==set(guesses),"Different support")
        tape.update(bytes(t))
        tape.update(bytes(v for pair in sorted(legal) for v in pair))
        tape.update(b"\xff")
        sender = ranked((0,0),t,orders)
        need(sender in guesses,"Lost true link")
        far = outside(t,x)
        events = set()
        for a,b in combinations(sorted(guesses),2):
            need((classes[a]==classes[b])==(message(a)==message(b)),"Incorrect equality")
            if classes[a]!=classes[b]:
                continue
            v,w = sorted((word(a),word(b)))
            kind = 2 if all(i!=j for i,j in zip(v,w)) else 1
            # The path argument predicts the only possible motion here.
            if far:
                need(w==(v[1],v[0],v[3],v[2]),"New disconnected motion")
            for task,seen in scores.items():
                if task=="possible" or classes[a]==classes[sender]:
                    seen[t] = seen.get(t,0)|kind
            events.add(Event(P.index(v),P.index(w),kind,sender in (a,b)))
        if events:
            records.append(Record(t,far,sorted(events)))
    hashes = {k:digest(encoded(sorted(s.items()))) for k,s in scores.items()}
    need(all(h==archive["scores"][k]["hash"] for k,h in hashes.items()),"Type mismatch")
    need(tape.hexdigest()==archive["support_hash"],"Feasible set changed")
    return records,dict(total=total,checked=len(shortlist),support=tape.hexdigest(),
                        hashes=hashes,records=digest(encoded(records)),slack=slack)


def tally(records,code):
    # "actual" always refers to an alternative to the true assignment.
    # After adding bits, an old sender class can split into several bins.
    # A collision between two rivals in another bin is only a warning.
    result = {k:dict(total=0,outside=0,double=0,rotation=0)
              for k in ("possible","actual")}
    for t,far,events in records:
        mask = actual = 0
        for a,b,kind,true in events:
            if code[a]==code[b]:
                mask |= kind
                if true:
                    actual |= kind
        for key,types in (("possible",mask),("actual",actual)):
            if types:
                item = result[key]
                item["total"] += 1
                item["outside"] += int(far)
                item["double"] += bool(types&2)
                item["rotation"] += bool(types&1)
    return result


def graph_for(records):
    out = {}
    for t,_,events in records:
        for e in events:
            if e.kind==2:
                out.setdefault((P[e.a],P[e.b]),t)
    return out


def panels(records,models):
    late = [s for s in records if s.rows[0]>=CUT]
    mixed = [s for s in records if s.rows[0]<CUT]
    panels = {}
    for name,group,n in (("late",late,comb(2*(76-FIRST),4)),
                         ("overlap",mixed,comb(152,4)-comb(CUT,4)-comb(152-CUT,4)),
                         ("historical",records,comb(152,4)-comb(CUT,4))):
        disjoint = [s for s in group if len({i//2 for i in s.rows})==4]
        grades = {key:tally(group,code) for key,code in models.items()}
        levels = {key:tally(disjoint,code) for key,code in models.items()}
        controls = []
        for i,j in combinations(range(len(P[0])),2):
            result = tally(group,[v[i]<v[j] for v in P])
            controls.append([[i,j],result])
        panels[name] = dict(population=n,grades=grades,distinct=levels,controls=controls)
    return panels


def update(records,empirical):
    """Test on the next level before adding any of its signed histories."""
    graph = {(P[i],P[j]):source for r in empirical["examples"]
             for i,j in [r["words"]] for source in [r["source"][0]]}
    current = empirical["fit"]
    blocks = defaultdict(list)
    for r in records:
        blocks[r.rows[-1]//2].append(r)
    trace,changes = [],{}
    for step in range(FIRST,76):
        batch = blocks[step]
        before = tally(batch,current["code"])
        failures = [r.rows for r in batch if any(e.kind==2 and
                    current["code"][e.a]==current["code"][e.b] for e in r.events)]
        need(len(failures)==before["possible"]["double"],"Online counterexample")
        edges = graph_for(batch)
        additions = sorted(set(edges)-set(graph))
        start = current["bits"]
        if additions:
            for pair in additions:
                graph[pair] = edges[pair]
            fresh, = learn([graph])
            need(fresh["bits"]>=start,"Lost a lower bound")
            need(not tally(batch,fresh["code"])["possible"]["double"],"Failed repair")
            if fresh["code"]!=current["code"] or fresh["symbol_min"]!=current["symbol_min"]:
                changes[str(step)] = dict(model=fresh,examples=examples(graph))
            current = fresh
        trace.append(dict(level=step,before=start,missed=len(failures),
                          actual=before["actual"]["double"],first=failures[:1],
                          new=len(additions),edges=len(graph),after=current["bits"],
                          minimum=current["symbol_min"]))
    return dict(trace=trace,changes=changes,final=current,examples=examples(graph))


def run(write):
    frozen = load(FIT)
    need(frozen["inputs"]==pins(*SRC) and lock(FIT)==encoded(frozen),"Fit changed")
    x,sha = wave(76)
    prev = load("forecast243.json")
    need(sha["values"]==prev["signed_sha256"] and sha["tape"]==prev["tape_sha256"],
         "Wave order changed")
    need(WIDE==prev["screens"]["possible"]["templates"][1][0][1],"Diameter")
    classes = labels()
    models = {"base":[0]*len(P)}
    models.update({k:m["fit"]["code"] for k,m in frozen["models"].items()})
    evaluations = {}
    panels_by_tag = {}
    for tag in ("nominal","stress"):
        records,check = scan(tag=="stress",x,classes)
        scores = panels(records,models)
        panels_by_tag[tag] = records
        evaluations[tag] = dict(check=check,panels=scores)
        for group in ("late","historical"):
            g = scores[group]["grades"]
            print(tag,group,[(k,s["possible"],s["actual"]) for k,s in g.items()],flush=True)

    # These replays are independent of the two frozen score tables.
    stream = update(panels_by_tag["nominal"],frozen["models"]["all_swaps"])
    stream["replay"] = {tag:tally(records,stream["final"]["code"])
                        for tag,records in panels_by_tag.items()}
    print("Changed",list(stream["changes"]),"final",stream["final"]["bits"],
          "replay",stream["replay"],flush=True)
    prior = load("grade243.json")["inputs"]
    need(prior==pins(*prior),"Study 243 sources changed")
    inputs = pins("grade244.py",FIT,"forecast243.json","grade243.json","grade243.py")
    save(OUTPUT,encoded(dict(inputs=inputs,evaluations=evaluations,online=stream,wave=sha)),write)


if __name__=="__main__":
    run(mode())
