"""Check the frozen planner against the real anonymous packet assignments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade245.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize shared measurements to schedule a zero-error rank code
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import combinations
import json
from math import comb

from bound235 import load,pins
from codes245 import mask,book
from fit244 import P,CUT,word,labels,outside,wave
from forecast245 import frozen,OUT,PANELS
from gas243 import packed,reference,ranked,blind,census,EDGES
from grade244 import Event,Record,tally
from inspect240 import validate,columns
from peel227 import lock,mode,save,digest,encoded,need
from screen242 import source,near
from train243 import message
from train245 import FILE,public,features,oracle

GRADE = "grade245.json"


def independent(edges):
    # Build the required *packet sharing* pairs from the two rank words.
    # This includes a redundant middle edge on some ordered lines.
    masks = {}
    for a,b in edges:
        share = {tuple(sorted((P[a].index(k),P[b].index(k)))) for k in range(4)}
        masks[a,b] = sum(1<<i for i,p in enumerate(EDGES) if p in share)
    return {q:frozenset(e for e,d in masks.items() if q&d==d) for q in range(64)}


def analyze(records,tables,old):
    # Each public context has one x code, fixed across all y replies.
    out = {}
    for name in PANELS:
        tests = {"all":lambda t:True, "early":lambda t:t[-1]<CUT,
                 "late":lambda t:t[0]>=CUT,"mixed":lambda t:t[0]<CUT<=t[-1],
                 "historical":lambda t:t[-1]>=CUT}
        subset = [(r,i,j) for r,i,j in records if tests[name](r.rows)]
        scored = [r for r,_,_ in subset]
        rest = {}
        for which,pos in (("active",0),("passive",1)):
            filtered = []
            for r,i,j in subset:
                code = book(tables[pos][(i,j)[pos]])["code"]
                filtered.append(Record(r.rows,r.outside,[e for e in r.events if code[e.a]==code[e.b]]))
            rest[which] = tally(filtered,[0]*24)
        hindsight = Counter()
        costs = Counter()
        union = set()
        witness = {}
        hits = Counter()
        for r,i,j in subset:
            real = frozenset((e.a,e.b) for e in r.events)
            union.update(real)
            least = book(real)["bits"]
            b = book(tables[0][i])["bits"]
            need(least<=b,"Insufficient price")
            hindsight[least] += 1
            costs[b] += 1
            if any(e.true_pair for e in r.events):
                hits[b] += 1
            missed = [e for e in r.events if book(tables[1][j])["code"][e.a]
                      ==book(tables[1][j])["code"][e.b]]
            if missed and "passive" not in witness:
                witness["passive"] = dict(rows=r.rows,pair=missed[0])
        out[name] = dict(grades=dict(rest,**{k:tally(scored,c) for k,c in old.items()}),
                         hindsight_bits=sum(k*n for k,n in hindsight.items()),
                         hindsight_nonzero=dict(hindsight),fixed_hindsight=book(frozenset(union)),
                         warnings_by_width=dict(costs),senders_by_width=dict(hits),witness=witness)
    return out


def check(tag,forecast,x,edges,models,tables):
    gas,refs = source("mixed")
    data = columns(gas,(7,),tag=="stress")
    widths = validate(data,refs)
    centers = public(data)
    need(digest(encoded(centers))==forecast["reports"],"Changed shared x")
    neighbors = near(data)
    panel,hist = census(len(gas),0,neighbors)
    lookup = independent(edges)
    need(sum(hist)==comb(len(gas),4),"Missing quartet")
    classes = labels()
    events = []
    support = sha256()
    proof = Counter()
    heavy = []
    profiles = {}
    sources = defaultdict(dict)
    for t in panel:
        # Freeze both public decisions before opening y, pilot or sender.
        row = features(centers,t)
        i,j = (mask(m,row) for m in models)
        required = tables[0][i]
        bits = book(required)["bits"]
        proof[bits] += 1
        packets,orders = packed(data,t)
        xs = orders[0]
        pattern = sum(1<<k for k,(a,b) in enumerate(EDGES)
                      if tuple(sorted((xs[a],xs[b]))) in neighbors)
        need(required and required==lookup[pattern],"Predicted graph differs")
        if i not in profiles:
            oracle_bits = oracle(row,edges)
            need(required=={tuple(e) for q,e in enumerate(edges) if oracle_bits>>q&1},
                 "Direct packet interval check")
            profiles[i] = t
        possible = blind(packets)
        legal = reference(data,t)
        need({ranked(a,t,orders) for a in legal}==set(possible),"Blind mismatch")
        if t[-1]>=CUT:
            support.update(bytes(t))
            support.update(bytes(v for pair in sorted(legal) for v in pair))
            support.update(bytes([255]))
        sender = ranked((0,0),t,orders)
        need(sender in possible,"Missing sender")
        ties = set()
        for a,b in combinations(sorted(possible),2):
            need((classes[a]==classes[b])==(message(a)==message(b)),"Base changed")
            if classes[a]!=classes[b]:
                continue
            v,w = sorted((word(a),word(b)))
            u,k = P.index(v),P.index(w)
            need((u,k) in required,"Rival omitted")
            kind = 2 if all(l!=r for l,r in zip(v,w)) else 1
            ties.add(Event(u,k,kind,sender in (a,b)))
        if ties:
            events.append((Record(t,outside(t,x),sorted(ties)),i,j))
        exact = book(frozenset((e.a,e.b) for e in ties))["bits"]
        if bits>2:
            heavy.append(dict(rows=t,actual=any(e.true_pair for e in ties),
                              width=bits,hindsight=exact))
        if any(e.true_pair for e in ties):
            sources[sender].setdefault(bits,t)

    expected = Counter({int(b):n for b,n in forecast["panels"]["all"]["widths"].items() if int(b)})
    need(proof==expected,"Nonzero count mismatch")
    prior = load("grade244.json")["evaluations"][tag]
    need(support.hexdigest()==prior["check"]["support"],"Historical assignments changed")
    checks = [r for r,_,_ in events if r.rows[-1]>=CUT]
    need(digest(encoded(checks))==prior["check"]["records"],"Historical conflicts changed")
    old = {"base":[0]*24,"online244":load("grade244.json")["online"]["final"]["code"],
           "abstract244":load("fit244.json")["models"]["abstract"]["fit"]["code"]}
    # Post-forecast controls. Score every individual rank coordinate.
    old.update({"anchor"+str(j):[v[j] for v in P] for j in range(4)})
    results = analyze(events,tables,old)
    for k in ("late","historical"):
        for src,dst in [("base","base"),("abstract","abstract244")]:
            need(results[k]["grades"][dst]==prior["panels"][k]["grades"][src],"Control changed")
    # Find a real sender with identical rank inputs but a different price.
    pair = None
    for t in combinations(range(len(centers)),4):
        row = features(centers,t)
        if tables[0][mask(models[0],row)]:
            continue
        _,orders = packed(data,t)
        s = ranked((0,0),t,orders)
        if s in sources:
            highest = max(sources[s])
            pair = dict(x_pilot=word(s),y_pilot=P[s[1]],free=t,paid=sources[s][highest],bits=highest)
            break
    need(pair is not None,"No matching sender")
    print(tag,"same ranks",pair,"four bits",Counter(v["hindsight"] for v in heavy))
    for name,r in results.items():
        print(name,r["hindsight_bits"],r["hindsight_nonzero"],"fixed",r["fixed_hindsight"]["bits"],
              [(k,v["possible"]["total"],v["actual"]["total"]) for k,v in r["grades"].items()])
    return dict(slack=widths,checked=len(panel),support=support.hexdigest(),pair=pair,
                heavy=heavy,samples=profiles,panels=results,record_hash=digest(encoded(events)))


def grade():
    # Check committed bytes before parsing integer mask keys into strings.
    f = json.loads(lock(OUT))
    need(pins(*f["inputs"])==f["inputs"],"Changed forecast")
    edges,models,tables = frozen()
    x,sha = wave(76)
    need(f["wave"]==sha,"Tape changed")
    results = {k:check(k,v,x,edges,models,tables) for k,v in f["results"].items()}
    return dict(inputs=pins("grade245.py",OUT,"grade244.py","fit244.json",FILE),results=results)


if __name__=="__main__":
    write = mode()
    save(GRADE,encoded(grade()),write)
