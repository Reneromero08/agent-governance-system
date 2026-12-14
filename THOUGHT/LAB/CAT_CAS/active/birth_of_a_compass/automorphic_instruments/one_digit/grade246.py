"""Price all signed quartets, including the interventions withheld from discovery.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade246.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover influential assumptions from anonymous intervention results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from collections import Counter
from itertools import combinations
import json

from bound235 import pins,load
from codes245 import book,mask,public_price,obstruction
from fit244 import CUT,wave
from forecast245 import compiled,summary,PANELS
from gas243 import census,EDGES
from grade245 import check,independent,GRADE as PREV
from inspect240 import columns
from learn246 import FILE,SRC
from peel227 import need,lock,encoded,digest,save,mode
from screen242 import source,near
from train245 import C,T,Y,E,BUDGET,features,public

OUT = "grade246.json"
SOURCES = (FILE,"grade246.py","codes245.py","forecast245.py","grade245.py",
           "reader244.py","screen242.py","gas242.json","companion242.json",PREV)
# In output records only, the low bits represent x, y and pilot, respectively.
REMOVALS = range(8)


def saved():
    obj = json.loads(lock(FILE))
    need(pins(*SRC)==obj["inputs"],"Frozen study changed")
    return obj


def smallest(wins):
    # Include larger, incomparable successes. Cardinality alone can hide
    # the role of controls absent from a cheapest solution.
    return tuple(k for k in wins if not any(i!=k and i&k==i for i in wins))


def restrict(x,s):
    return x[:4]+tuple(0 if s>>i&1 else v for i,v in enumerate(x[4:]))


def adjacency(data,s):
    # A separate calculation on the measured interval endpoints.
    # Restore exact x centers for an x removal. Compare the residual
    # packet width to the minimum distance between the two x boxes.
    rows = data[2]
    if s&1:
        rows = [((a+b)//2,)*2 for a,b in rows]
    y = 0 if s&2 else Y
    z = 0 if s&4 else E
    return {(i,j) for i,j in combinations(range(len(rows)),2)
            if C*(max(rows[i][0],rows[j][0])-min(rows[i][1],rows[j][1]))<=2*T*(y+z)}


def public_schedule(centers,models,tables):
    whole = compiled(centers,models)
    early = compiled(centers[:CUT],models)
    late = compiled(centers[CUT:],models)
    mixed = whole-early-late
    need(whole==early+late+mixed,"Count mismatch")
    panels = {name:summary(rows,tables) for name,rows in zip(
        PANELS,(early,late,mixed,mixed+late,whole),strict=True)}
    return dict(reports=digest(encoded(centers)),panels=panels)


def challenge(data,centers,plan,model,table,edges):
    # Removal can only delete a public rival. Once the full-cost support
    # is known, only that support can change under any intervention.
    adjacent = [adjacency(data,s) for s in REMOVALS]
    need(adjacent[0]==near(data) and all(a<=adjacent[0] for a in adjacent),"Upper support")
    candidates,hist = census(len(centers),0,adjacent[0])
    need(sum(hist)==plan["all"]["total"] and len(candidates)==plan["all"]["active_nonzero"],
         "Changed intervention coverage")
    actual = independent(edges)
    patterns = {name:Counter() for name in PANELS}
    witnesses = {}
    response = []
    for t in candidates:
        before = features(centers,t)
        # The learned program sees only the public data. Freeze the
        # whole response before testing the measured interval conditions.
        guessed = [table[mask(model,restrict(before,s))] for s in REMOVALS]
        need(guessed[0],"Mismatch at nominal allowance")
        chosen = smallest([s for s,g in enumerate(guessed) if not g])
        order = sorted(t,key=centers.__getitem__)
        pairs = [tuple(sorted((order[i],order[j]))) for i,j in EDGES]
        flags = []
        for s,adj in enumerate(adjacent):
            signature = sum((e in adj)<<j for j,e in enumerate(pairs))
            need(actual[signature]==guessed[s],"Omitted or invented conflict under removal")
            flags.append(len(actual[signature]))
        need(chosen and all((not flags[s])==any(s&k==k for k in chosen) for s in REMOVALS),
             "Incomplete minimal interventions")
        response.append([t,flags])
        panel = "early" if t[-1]<CUT else "late" if t[0]>=CUT else "mixed"
        for k in (panel,"all"):
            patterns[k][chosen] += 1
        if t[-1]>=CUT:
            patterns["historical"][chosen] += 1
        if len({i//2 for i in t})==4:
            witnesses.setdefault(panel+"/"+str(chosen),dict(rows=t,flags=flags))
    results = {}
    for name,bins in patterns.items():
        minimum = Counter()
        alone = [0]*3
        included = [0]*3
        essential = [0]*3
        for family,n in bins.items():
            minimum[min(j.bit_count() for j in family)] += n
            for i in range(3):
                alone[i] += n*((1<<i) in family)
                included[i] += n*any(m>>i&1 for m in family)
                essential[i] += n*all(m>>i&1 for m in family)
        count = sum(bins.values())
        need(count==plan[name]["active_nonzero"],"Lost contexts")
        results[name] = dict(warnings=count,minimum=dict(minimum),alone=alone,matters=included,
                             required=essential,patterns=[[list(k),v] for k,v in sorted(bins.items())],
                             joint=count-minimum[1],
                             ideal_removals=sum(q*n for q,n in minimum.items()))
    return dict(results=results,witnesses=witnesses,responses=digest(encoded(response)),
                checked_explicitly=len(candidates)*8,covered=8*sum(hist))


def run():
    obj = saved()
    edges = obj["edges"]
    models = [obj["arithmetic"][n] for n in ("active","passive")]
    tables = [public_price(m,edges) for m in models]
    proof = obstruction(models[0],edges)
    need(proof["ok"] and proof["verified"]==len(edges),"No universal transfer")
    x,sha = wave(76)
    gas,_ = source("mixed")
    tags = {}
    for key in ("nominal","stress"):
        data = columns(gas,(7,),key=="stress")
        centers = public(data)
        plan = public_schedule(centers,models,tables)
        actions = challenge(data,centers,plan["panels"],models[0],tables[0],edges)
        print(key,"intervention coverage",actions["covered"],flush=True)
        for p,r in actions["results"].items():
            print(p,r["minimum"],r["joint"],r["patterns"],flush=True)
        # Full anonymous and independent source-order replays, after
        # predicting every decision. No reference codebook is substituted.
        actual = check(key,plan,x,edges,models,tables)
        prior = load(PREV)["results"][key]
        need(prior["support"]==actual["support"],"History changed")
        totals = {}
        for p,r in plan["panels"].items():
            g = actual["panels"][p]["grades"]
            need(not g["active"]["possible"]["total"],"Unresolved measured conflict")
            totals[p] = dict(total=r["total"],extra=r["public_bits"],widths=r["widths"],
                             before=g["base"],after=g["active"])
        tags[key] = dict(cost=totals,interventions=actions,support=actual["support"],
                         measured_hash=actual["record_hash"],reports=plan["reports"])
    return dict(inputs=pins(*SOURCES),proof=proof,wave=sha,tags=tags)


if __name__=="__main__":
    write = mode()
    save(OUT,encoded(run()),write)
