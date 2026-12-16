"""Detect ambiguous pairs and choose a replacement from a priced menu of two-log instruments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify271.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test two frozen sign rules and derive a frequency selection law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: transfer on the archived odd Picard windows only
OFF-FRAME: resolves signs against existing fitted data and bounded wave families
"""
from itertools import combinations,product
from grade254 import load
from grade271 import target,evaluate
from peel227 import save,mode,encoded,need,digest

U=10**12
PER=12*U//1000
MENU=[(k,j) for k in ("64_7","8_7","8_14") for j in range(3)]


def judge(data):
    # A comparison is a signed difference. The uncertainty in the two
    # worlds is independent. Both raw pairs can be shifted by common gain.
    out=[]
    for (i,(a,b),u),(j,(c,d),v) in combinations(data,2):
        if u==v:
            continue
        gap=max(a-d,c-b)
        if gap<=4*PER:
            point=None
            # A point in both intersections across ALL true contrasts.
            lo=max(b,d)-2*PER
            hi=min(a,c)+2*PER
            if lo<=hi:
                point=(lo+hi)//2
                need(all(abs(x-point)<=2*PER for x in (a,b,c,d)),"Overlap witness")
            out.append(dict(ids=[i,j],gap=gap,common=point,mask=u^v))
    bound,i,j=min((max(a-d,c-b),i,j) for (i,(a,b),u),(j,(c,d),v)
                  in combinations(data,2) if u!=v)
    return dict(conflicts=out,margin=bound,closest=[i,j])


def compile_reader(rows):
    results=[]
    for k,j in MENU:
        data=[(i,row["contrasts"][k][j],target(row)) for i,row in enumerate(rows,4)]
        results.append(dict(channel=k,probe=j,**judge(data)))
    best=max(range(len(results)),key=lambda i:results[i]["margin"])
    rule=results[best]
    need(not rule["conflicts"],"No fully safe two-log instrument")
    model=[]
    for r in rows:
        a,b=r["contrasts"][rule["channel"]][rule["probe"]]
        model.append([a-2*PER,b+2*PER,target(r)])
    model.sort()
    regions=[]
    for a,b,t in model:
        if regions and regions[-1][1]>=a:
            need(t==regions[-1][2],"Contradictory answers")
            regions[-1][1]=max(b,regions[-1][1])
        else:
            regions.append([a,b,t])
    return results,best,regions


def receive(buf,regions,unit=U):
    # Only two borrowed words and a public interval table enter.
    original=bytes(buf)
    y=int.from_bytes(buf[8:],"little",signed=True)
    def add(n):
        x=int.from_bytes(buf[:8],"little",signed=True)+n*y
        buf[:8]=x.to_bytes(8,"little",signed=True)
    add(-1)
    d=int.from_bytes(buf[:8],"little",signed=True)
    need(buf!=original,"Untouched words")
    labels={t for a,b,t in regions if unit*a<=d*U<=unit*b}
    add(1)
    need(buf==original and len(labels)<=1,"Tape or reader")
    return next(iter(labels),None)


def borrowed(x,y):
    return bytearray(x.to_bytes(8,"little",signed=True)+y.to_bytes(8,"little",signed=True))


def replay(rows,rule,regions):
    traces=[]
    for row in rows:
        interval=row["contrasts"][rule["channel"]][rule["probe"]]
        for d,g,a,b in product(interval,(-4*U,3*U),(-PER,PER),(-PER,PER)):
            buf=borrowed(d+g+a,g+b)
            before=digest(buf)
            out=receive(buf,regions)
            need(out==target(row) and digest(buf)==before,"Boundary failure")
            traces.append([before,out])
    need(receive(borrowed(6*U,U),regions) is None,"Reject impossible signal")
    return dict(trials=len(traces),restored=digest(encoded(traces)))


def outside(rule,regions):
    # Deliberately leave the eight-window catalogue. A reply here need
    # not mean catalogue membership, even when it gives the correct signs.
    ref=load("arcs271.json")
    unit=ref["unit"]
    unit_key={"8_7":"spatial8","64_7":"spatial64"}
    key=unit_key[rule["channel"]]
    out=dict(correct=[],wrong=[],refused=[],unresolved=[])
    for row in ref["rows"][8:]:
        a,b=row[key][rule["probe"]]
        read={receive(borrowed(z+unit,unit),regions,unit) for z in (a,b)}
        if len(read)>1:
            label="unresolved"
        elif None in read:
            label="refused"
        else:
            label="correct" if target(row) in read else "wrong"
        out[label].append(row["id"])
    return out


def run():
    coarse=load("field271.json")
    fine=load("tight271.json")
    late=load("shell271.json")
    wave=load("wall271.json")
    need(coarse["unit"]==fine["unit"]==late["unit"]==U,"Resolution")
    rows=fine["rows"]
    need(len(rows)==8,"Population")
    data={}
    for a,b,c,d in zip(coarse["rows"],rows,late["rows"],wave["rows"],strict=True):
        need(a["seed"]==b["seed"]==c["seed"]==d["seed"] and b["simple"] and
             2*b["norm"]>b["allowance"] and d["inside"] and d["damaged_rejected"],"Occupancy")
        need(target(a)==target(b),"Inconsistent sign enclosures")
        for k in a["contrasts"]:
            for x,y in zip(a["contrasts"][k],b["contrasts"][k],strict=True):
                need(max(x[0],y[0])<=min(x[1],y[1]),"Disjoint bounds")
        for tag,z in (("fixed",b["contrasts"]["64_7"][0]),
                      ("first",[b["contrasts"]["8_7"][1],c["bounds"][2]]),
                      ("late",c["bounds"][:2]),("right",b["contrasts"]["8_14"][1:])):
            data.setdefault(tag,[]).append((z,target(b)))
    summary={k:evaluate(v,U,k=="fixed") for k,v in data.items()}
    checks,best,regions=compile_reader(rows)
    replayed=replay(rows,checks[best],regions)
    other=outside(checks[best],regions)
    return dict(unit=U,per=PER,comparisons=checks,selected=best,regions=regions,
                replay=replayed,outside=other,scores=summary)


if __name__=="__main__":
    result=run()
    print(result["comparisons"][0],result["comparisons"][result["selected"]])
    print(result["regions"],{k:len(v) for k,v in result["outside"].items()})
    print({k:[v["nominal"]["both"],v["noisy"]["both"]] for k,v in result["scores"].items()})
    save("compass271.json",encoded(result),mode())
