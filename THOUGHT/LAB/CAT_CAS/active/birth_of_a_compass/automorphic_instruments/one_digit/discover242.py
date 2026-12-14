"""Replay the sealed rival classes on archived signed Picard triples.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh discover242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer the geometry of packet collisions from a failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from collections import Counter
from itertools import combinations
import subprocess
import sys

from teach242 import MODEL, infer
from rivals242 import LINKS, diameter, price


def verify_model():
    # The stand-alone process imports only the standard library and rivals242.
    subprocess.run([sys.executable,"-B","teach242.py","--check"],check=True)
    return infer()


def classify(support, classes):
    """Compute the collision pairs and all vulnerable senders anonymously."""
    from compass_lazy import borrow

    if not support or not set(support)<=set(LINKS):
        raise ValueError("Invalid packet support")
    tags = bytearray(a in support for a in LINKS)
    pairs = []
    with borrow(tags) as tape:
        for i,j in combinations(range(len(tape)),2):
            if tape[i]&tape[j]&1 and classes[LINKS[i]]==classes[LINKS[j]]:
                tape[i] |= 2
                tape[j] |= 2
                pairs.append((LINKS[i],LINKS[j]))
        vulnerable = {a for a,tag in zip(LINKS,tape,strict=True) if tag&2}
    return pairs,vulnerable


def mirrors(triples):
    from peel227 import need
    triples = set(triples)
    flipped = {tuple(sorted(i^1 for i in t)) for t in triples}
    need(triples==flipped and len(triples)%2==0,"Split conjugate group")
    return len(triples)//2


def waves(costs):
    from bound235 import load
    from forecast241 import C,H,B,T
    from mera242 import ctx, estimate, ERR
    from peel227 import need

    ctx.threads = 1
    readings = load("sample242.json")
    idx = readings["heights"].index(14)
    with ctx.workprec(192):
        x,caps = zip(*(estimate(row,idx) for row in readings["rows"]))
    need(len(x)==76 and max(caps)<ERR/T and min(x)>0,"Wave calibration")
    signed = [s*v for v in x for s in (1,-1)]
    # This control uses the historical ideal point-center rule.
    limits = dict(costs,point=C*H+B)
    kept = {k:set() for k in limits}
    count = 0
    for k in range(86,len(signed)):
        for i,j in combinations(range(k),2):
            count += 1
            spread = max(signed[i],signed[j],signed[k])-min(signed[i],signed[j],signed[k])
            for name,d in limits.items():
                if C*spread<=d:
                    kept[name].add((i,j,k))
    need(count==471460 and all(mirrors(v) for v in kept.values()),"Wave census")
    return signed,kept,dict(signed_triples=count,rows=len(x),max_cap=max(caps),
                           thresholds=limits,denominator=C*T,
                           retained={k:len(v) for k,v in kept.items()})


def grade(stress, classes, costs, keep):
    from bound235 import load
    from forecast240 import OPTIONS
    from forecast242 import PLAN, triples
    from inspect240 import columns
    from match240 import prepare
    from peel227 import need, lock, digest
    from proof_rivals242 import relation
    from read239 import study, truth, byrank
    from screen242 import source, near

    seed = digest(lock(PLAN))
    records = load("screen242.json")["results"]
    warnings,ties,uncertain = set(),set(),set()
    by_class = {k:set() for k in costs}
    example = None
    selected = 0
    for g,offset in (("mixed",0),("new",86)):
        panel = records[g+("_stress" if stress else "")]
        rows,_ = source(g)
        # Recompute the original gas-side shortlist, independent of the waves.
        neighbors = near(columns(rows,(7,),stress))
        ids = []
        for rank,t in enumerate(triples(g)):
            a,b,c = t
            if (a,b) not in neighbors or (a,c) not in neighbors or (b,c) not in neighbors:
                continue
            ids.append(rank)
            tag = g+str(rank)
            base,paid = prepare([rows[i] for i in t],tag,seed,(7,),stress)
            _,_,r = study(base,paid,OPTIONS)
            support = {(p,u) for p,words in r["links"] for (u,) in words}
            pairs,vulnerable = classify(support,classes)
            # Unseal sender and grades only after predicting every sender's risk.
            p,_,(u,) = truth(seed,tag,base,paid)
            original = byrank(base,p),u
            need(original in support,"Sender infeasible")
            flag,hit = bool(pairs),original in vulnerable
            need((flag,hit)==(rank in panel["buys"],rank in panel["actual"]),"Scoring mismatch")
            triple = tuple(i+offset for i in t)
            if flag:
                warnings.add(triple)
            if hit:
                ties.add(triple)
            if vulnerable and vulnerable!=support:
                uncertain.add(triple)
                if example is None or len(support)<len(example["support"]):
                    example = dict(triple=triple,support=sorted(support),sender=original,
                                   vulnerable=sorted(vulnerable),unique=sorted(support-vulnerable))
            for pair in pairs:
                key = relation(original,pair)
                need(triple in keep[key],"Wave excluded a real pair")
                by_class[key].add(triple)
        need(ids==panel["selected"] and rank+1==panel["n"],"Shortlist changed")
        selected += len(ids)
    need(ties==by_class["sent"] and warnings==set.union(*by_class.values()),"Coverage")
    need(example is not None,"Missing anonymous control")
    return dict(selected=selected,clear=selected-len(warnings),
                warning_groups=mirrors(warnings),tie_groups=mirrors(ties),
                warning_count=len(warnings),tie_count=len(ties),mixed_risk=len(uncertain),
                per_class={k:len(v) for k,v in by_class.items()},example=example,
                point_misses=sorted(ties-keep["point"]),warnings=sorted(warnings),ties=sorted(ties))


def adversaries(signed, keep, classes):
    from adversary241 import check
    from band_audit242 import REFERENCES
    from bound235 import load
    from forecast241 import E,H,Y,AX,AY,T,C,lifts
    from mera242 import verify_witness, ERR
    from proof_rivals242 import relation
    from read235 import box
    from screen242 import packet_check
    from peel227 import need

    refs = [r for name in REFERENCES for r in load(name+".json")["rows"]]
    forms = lifts(refs)
    error = max(abs(v-a) for v,r in zip(signed,forms,strict=True) for a in r[0])
    need(error<=ERR,"Uncovered reference")
    examples = load("mera242.json")["audit"]["counterexamples"]
    counts,spreads = Counter(),{}
    for row in examples:
        t = tuple(row["triple"])
        instance = check([forms[i] for i in t],row["missing"],row["reports"])
        need(all(instance[k]==row[k] for k in instance),"Witness drift")
        verify_witness(instance)
        pair = tuple((p,0) for p in instance["perms"])
        pairs,at_risk = classify({*pair,(0,0)},classes)
        need(pair in pairs and (0,0) not in at_risk,"Demonstrated alternatives")
        # Check the entire feasibility problem, including all other assignments.
        x,y,z,ax,ay = zip(*row["reports"])
        data = [[box(v,d) for v in values] for values,d in ((ax,AX),(ay,AY),(x,H),(y,Y))]
        data.append([[(C,T*(v-E),T*(v+E))] for v in z])
        need(packet_check((0,1,2),data)==(True,False),"Full adversarial grade")
        key = relation((0,0),pair)
        need(t in keep[key] and t not in keep["sent"],"Counterexample escaped")
        counts[key] += 1
        values = [signed[i] for i in t]
        spreads[t] = max(values)-min(values)
    need(len(spreads)==len(examples)==28,"Incomplete saved set")
    return dict(count=len(spreads),groups=mirrors(spreads),per_class=dict(counts),
                min_ticks=min(spreads.values()),max_ticks=max(spreads.values()),
                max_example=max(spreads,key=spreads.get),reference_error_ticks=error,unit=T)


def run(model):
    from band_audit242 import REFERENCES
    from bound235 import pins, load
    from forecast241 import C,H,B
    from mera242 import ERR
    from peel227 import encoded, mode, need, save, digest
    from proof_rivals242 import audit
    from replay_window import SRC

    write = mode()
    classes,edges,costs,proof = audit(model,(ERR*C,H*C,B))
    signed,keep,predictions = waves(costs)
    print("Retained",predictions["retained"],flush=True)
    panels = {}
    for s in (False,True):
        d = grade(s,classes,costs,keep)
        print("Stress",s,{k:v for k,v in d.items() if k not in ("warnings","ties")},flush=True)
        panels["stress" if s else "nominal"] = d
    controls = adversaries(signed,keep,classes)
    print("Constructed",controls)
    # Compare with the previous audit after the independent scores are fixed.
    old = load("transfer_audit242.json")
    need(len(keep["sent"])==old["actual_screen"] and
         len(keep["changed_order"])==old["all_messages_screen"] and
         panels["nominal"]["point_misses"]==list(map(tuple,old["missed"])),"Historical comparison")
    files = (*SRC,MODEL,"teach242.py","rivals242.py","discover242.py","proof_rivals242.py",
             "match240.py","forecast240.py","forecast241.py","forecast242.py","screen242.py",
             "screen241.py","compass_lazy.py","inspect240.py","adversary241.py","mera242.py",
             "mera242.json","transfer_audit242.json","SPATIAL_PLAN242.md","band_audit242.py",
             *(name+".json" for name in REFERENCES))
    out = dict(inputs=pins(*files),proof=proof,predictions=predictions,grades=panels,
               signed_ticks_sha256=digest(encoded(signed)),adversaries=controls)
    save("discover242.json",encoded(out),write)


if __name__=="__main__":
    run(verify_model())
