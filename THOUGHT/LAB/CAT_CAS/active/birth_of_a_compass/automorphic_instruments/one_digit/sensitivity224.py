"""Check the effect of matched integration limits on the frozen answers without changing scores.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh sensitivity224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from collections import Counter
from fractions import Fraction as Q

from digitbase import HERE, check, finish, options, pins, require
from queue216 import merge
from reach218 import prefixes, inputs, T
from tail224 import longer
from two_heights import describe
from verify_shift212 import relative

KEYS = ("window_test","direct","synthesis","wave_score","sparse","selection","queue","strategy","weights")
SRC = ("sensitivity224.py","window224.py","tail224.py","two_heights.py","reach218.py","gas_boxes208.py",
       "queue216.py","verify_shift212.py","tail_transfer.json",*(f"t224_{k}.json" for k in KEYS))


def project(case,p,x,aff,weights,z):
    lo,hi = map(Q,case["accurate"])
    q = inputs(aff,z,[T]*7)
    short = describe(q,x,lo,hi)["kind"]
    out = dict(short=short)
    if p<157:
        h = inputs(longer(weights,p),z,[T]*7)
        big = describe(h,x,lo,hi)["kind"]
        both = describe(q+h,x,lo,hi)["kind"]
        kind = ("no_short" if short=="empty" else "lost" if big=="empty" else
                "disjoint" if both=="empty" else "overlap")
        out.update(long=big,joint=both,outcome=kind)
    return out


def compare(data,items,old):
    count = {}
    for arm,forecasts in data["synthesis"]["rows"].items():
        decisions = []
        for s,r in zip(forecasts,data["wave_score"]["arms"][arm]["rows"],strict=True):
            inside = not s["abstained"] and all(relative(a,b)<T*T for mesh in items[r["index"]]
                                              for a,b in zip(s["ratios"],mesh,strict=True))
            decisions.append(inside)
        before = [r["dense"] for r in data["wave_score"]["arms"][arm]["rows"]]
        count[arm] = dict(pass_count=sum(decisions),flips=[i for i,(a,b) in
                          enumerate(zip(decisions,before,strict=True)) if a!=b])
    s,c = data["sparse"]["rows"],data["selection"]["rows"]
    for a in (data["queue"],data["strategy"]["arms"]["midpoint"]):
        s,c = merge(a,s,c)
    labels,extensions,overlap,changes = Counter(),Counter(),[],[]
    for i,(f,w) in enumerate(zip(s,data["weights"]["rows"],strict=True)):
        if f["abstained"]:
            continue
        z = items[w["index"]]
        values = f["fit"]["weights"]
        for p,x,aff in prefixes(values):
            row = old[i,p]
            before = dict(short=row["short"])
            if p<157:
                before.update(long=row["long"]["kind"],joint=row["joint"]["kind"],outcome=row["outcome"])
            after = project(row,p,x,aff,values,z)
            labels[after["short"]] += 1
            if p<157 and after["short"]=="wrong_only":
                extensions[after["outcome"]] += 1
                if after["outcome"]=="overlap":
                    overlap.append([i,p])
            if before!=after:
                changes.append(dict(packet=i,prime=p,before=before,after=after))
    require(sum(labels.values())==len(old),"Lost endpoint")
    return dict(waves=count,labels=dict(labels),alarms=dict(extensions),escaped=overlap,changed=changes)


def run(args):
    name = "sensitivity224.json"
    require(not args.write or not (HERE/name).exists(),"Existing record")
    src = pins(*SRC)
    d = {k:check(f"t224_{k}.json") for k in KEYS}
    old = {(r["packet"],r["prime"]):r for r in check("tail_transfer.json")["rows"]}
    base = {r["index"]:r["ratios"] for r in d["direct"]["forms"]}
    pairs = {"registered":base,"46":{},"50":{},"fine50_54":{}}
    require(d["window_test"]["caps"]==[[46,50],[50,54]],"Unexpected caps")
    for r in d["window_test"]["rows"]:
        i = r["index"]
        (a,b),(c,g) = r["extra"]
        pairs["46"][i] = [a,base[i][1]]
        pairs["50"][i] = [b,c]
        pairs["fine50_54"][i] = [c,g]
    panels = list(pairs.items())
    out = {}
    for k,v in panels if args.write else reversed(panels):
        out[k] = compare(d,v,old)
        print(k,out[k]["labels"],out[k]["alarms"],len(out[k]["changed"]),out[k]["waves"],flush=True)
    require(not out["registered"]["changed"] and all(not x["flips"] for x in
            out["registered"]["waves"].values()),"Registered panel changed")
    finish(name,src,args.write,panels=out,scope="Post hoc sensitivity. Ratios only. The extra limits "
           "reuse the two specified quadratures and the same coefficient vector. No gate is reopened.")


if __name__=="__main__":
    run(options(__doc__))
