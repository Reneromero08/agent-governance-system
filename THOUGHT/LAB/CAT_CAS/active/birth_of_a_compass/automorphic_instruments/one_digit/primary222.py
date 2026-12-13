"""Score every primary forecast before giving any separate credit to cell-only clips.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh primary222.py grade --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
from unittest.mock import patch

from band222 import prior, route, options, require, SEALED
from band218 import routed
from sealed222 import DECISIONS
from digitbase import micro
import panel_audit214 as audit
import profile_compare220 as profile
from rescue_score220 import metric, location, BASE
from grade218 import DATA, panel

RECORDS = (*DATA,"profile","profile_matches","profile_fourths","clip","results","judgment",*DECISIONS)
SRC = ("primary222.py","sealed222.py","queries222.py","rescue_score220.py","panel_audit214.py",
       *BASE,*profile.SRC,*(k+".json" for k in RECORDS))


def grade(args):
    prior.committed(*SEALED,*RECORDS)
    src = prior.pins(*SRC)
    data = {k:prior.check(k+".json") for k in RECORDS}
    with prior.translated(),routed(audit):
        ordered,targets,refs,health = audit.references(data)
    require(health["faults"]==data["results"]["health"]["faults"],"Reference drift")
    dense,rows = profile.merged(data)
    d = dict(data,predictions=dense,matches=data["profile_matches"],fourths=data["profile_fourths"])
    ident = audit.identities(d,ordered,targets,refs)
    _,baseline,_,_ = panel(data,"midpoint")
    old = data["results"]["report"]["midpoint"]["rows"]
    clips = {r["packet"]:r["clip"] for r in data["clip"]["rows"]}
    triggers = {t["packet"]:t for t in data["profile"]["rows"]}
    require(len(clips)==len(data["clip"]["rows"]) and
            sorted(clips)==[i for i,s in enumerate(rows) if not s["abstained"] and s["fit"]["faults"]==["cell"]],
            "Cell inventory")
    out,locations,cells = [],[],[]
    for i in range(len(ordered)) if args.write else reversed(range(len(ordered))):
        f,s,ref,idn = ordered[i],rows[i],data["weights"]["rows"][i],ident["rows"][i]
        idx = f["index"]
        packet = data["eleven"]["packets"][i]
        valid = idx not in {x[0] for x in health["faults"]} and health["catalogue"]
        require(idn["index"]==idx==ref["index"]==old[i]["index"] and s["abstained"]==idn["abstained"],
                "Wrong state")
        if i in triggers:
            arms = {k:location(triggers[i][k],f) for k in ("fixed","profile")}
            locations.append(dict(packet=i,index=idx,valid=valid,arms=arms,nodes=idn["nodes"]))
        else:
            require(s==baseline[i],"Non-trigger changed")
        row = dict(packet=i,index=idx,valid=valid,abstained=s["abstained"],match=idn["match"],
                   count=idn["count_resolved"],fourth=idn["fourth"],nodes=idn["nodes"],
                   dense=bool(idn["gas"] and max(idn["gas"])<1e-5),eligible=False,full=False,strict=False)
        if not s["abstained"]:
            m = metric(s,packet,ref,targets[idx]["ratios"])
            row["weight"] = m
            row["clean"] = not m["faults"] and not m["cells"]
            row["eligible"] = valid and row["nodes"] and row["clean"]
            row["full"] = row["eligible"] and row["dense"] and m["through157"]
            row["strict"] = row["full"] and m["quarter"]
            if i not in triggers:
                require(m["missed"]==old[i]["missed"] and m["passed"]==old[i]["passed"],"Baseline drift")
            if i in clips:
                c = clips[i]
                a,b = s["fit"]["weights"],c["fit"]["weights"]
                require(c["r"]==s["r"] and a[11:]==b[11:] and all(x==y or micro(x)!=p
                        for x,y,p in zip(a[:11],b[:11],packet,strict=True)),"Clip changed fixed entries")
                cm = metric(c,packet,ref,targets[idx]["ratios"])
                require(not cm["cells"] and m["maximum"]==cm["maximum"] and m["boundary"]==cm["boundary"],
                        "Tail changed")
                cells.append(dict(packet=i,original=m,clip=cm,valid=valid,
                                  separate_pass=valid and row["nodes"] and row["dense"] and
                                  cm["through157"] and not cm["faults"] and cm["quarter"]))
        out.append(row)
    if not args.write:
        for group in (out,locations,cells):
            group.reverse()
    located = {a:sum(t["valid"] and t["arms"][a]["located"] for t in locations) for a in ("fixed","profile")}
    cost = {a:{k:sum(t["arms"][a][k] for t in locations) for k in ("sweep","products","rank","local_calls")}
            for a in located}
    lost = [i for i,v in enumerate(old) if v["match"] and not out[i]["match"]]
    counts = {k:sum(bool(v.get(k)) for v in out) for k in
              ("valid","abstained","match","count","nodes","dense","clean","eligible","full","strict")}
    active = [r for r in out if not r["abstained"]]
    tail = [r["packet"] for r in active if not r["weight"]["through157"]]
    misses = [r["packet"] for r in active if 163 in r["weight"]["missed"]]
    faults = [r["packet"] for r in active if not r["clean"]]
    info = dict(admitted=len(ordered),counts=counts,located=located,triggered=list(sorted(triggers)),cost=cost,
                lost=lost,tail=tail,miss163=misses,faults=faults,clipped=sum(t["separate_pass"] for t in cells),
                guide=sum(t["weight"]["quarter"] for t in active),
                errors=dict(Counter(str(p) for r in active for p in r["weight"]["missed"])),
                tests=dict(gain=located["profile"]>located["fixed"] and not lost if triggers else None,
                           nodes=counts["nodes"]==len(ordered),boundary=bool(misses),
                           clean=all(r["dense"] and r["weight"]["quarter"] and r["weight"]["through157"]
                                     for r in active if r["clean"]) if counts["clean"] else None))
    print(info)
    prior.finish("primary.json",src,args.write,rows=out,summary=info,identities=ident,locations=locations,cells=cells,
                 scope="Primary includes every triggered profile attempt. Full includes dense and through 157. "
                 "Strict adds the corrected guide. No credit restored by clipping or by later digit checks.")


def digits(args):
    import digits220
    import reach218
    prior.committed("primary")
    _,rows = profile.merged({n:prior.check(n+".json") for n in profile.PARTS})
    def save(name,src,write,**data):
        data["scope"] = data["scope"].replace("original fit","primary fit")
        prior.finish(name,src,write,**data)
    with patch.object(reach218,"read",lambda:[(s,None) for s in rows]),patch.object(digits220,"finish",save), \
            patch.object(digits220,"SRC",(*digits220.SRC,*profile.SRC,"primary222.py","primary.json")):
        digits220.main(args)


if __name__=="__main__":
    args = options(__doc__,("grade","digits"))
    with route():
        (grade if args.stage=="grade" else digits)(args)
