"""Validate disks, true field totals, refusals, controls and joint transcripts.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from records import S,U,E,groups,triples,operator,load,pin,require,emit,indices
from fractions import Fraction as F
from collections import defaultdict,Counter


def metrics(items):
    counts=[sum(row["passes"][i] for row in items) for i in range(5)]
    cert=[row for row in items if row["passes"][1]]
    return dict(n=len(items),passed=counts,choice=dict(Counter(str(r["last"]) for r in items)),
                worst_radius=max((row["widths"][1] for row in cert),default=0),
                worst_actual=str(max((F(row["error"]) for row in cert),default=0)))


def grade():
    obs,truth,answers=map(load,["observed","truth","answers"])
    require(answers["observed"]==truth["observed"]==pin("observed")
            and obs["waves"]==pin("waves"),"pins")
    table,_=operator()
    cases=defaultdict(list)
    ordinary,controls=[],[]
    seen={}
    for j,(packet,record,out) in enumerate(zip(obs["samples"],truth["cases"],
                                               answers["packets"],strict=True)):
        kind,source,x=record
        w=list(map(F,x))
        require(len(w)==89 and len(packet)==58 and sum(w)==1 and min(w)>=0,"normalization")
        totals=[sum((v for h,v in zip(groups,w) if h==k),F(0)) for k in range(7)]
        active=tuple(k for k,t in enumerate(totals) if t)
        require(len(active)<=3,"active fields")
        for row,val in zip(table,packet):
            delta=abs(sum(t*a for t,a in zip(w,row))/S-F(val,U))+F(1,S)
            require(2*E*delta<1,"measurement")
        reports=[out["before"],out["after"]]+out["fixed"]
        require(out["choice"]==27+out["scores"].index(min(out["scores"])) and
                out["after"]==out["fixed"][out["choice"]-27],"routing")
        ok=[]
        for z in reports:
            require(any(set(active)<=set(triples[t]) for t in z["survivors"]),"dropped support")
            require(z["width"]==max(b-a for a,b in zip(z["lo"],z["hi"])),"width")
            require(all(a<=t*U<=b for a,t,b in zip(z["lo"],totals,z["hi"])),"enclosure")
            passed=z["width"]*4096<U
            ok.append(passed)
            if passed and all(t==0 or t>=F(1,4096) for t in totals):
                require(tuple(k for k,(a,b) in enumerate(zip(z["lo"],z["hi"]))
                              if (a+b)*4096>U)==active,"presence")
        err=max(abs(F(a+b,2*U)-t) for a,t,b in zip(out["after"]["lo"],totals,out["after"]["hi"]))
        if ok[1]:
            require(err<F(1,8192),"midpoint")
        key=tuple(packet[:52])
        route=(out["choice"],out["scores"])
        require(seen.setdefault(key,route)==route,"answer leakage")
        item=dict(passes=ok,last=out["choice"],widths=[z["width"] for z in reports],
                  error=str(err),id=j,source=source)
        cases[kind].append(item)
        if kind in ("equal","edge","ramp","one"):
            ordinary.append(item)
        else:
            controls.append(item)
    for tag in ("equal","edge","ramp"):
        require(sorted(r["source"] for r in cases[tag])==list(range(35)),"census")
    def common(i,j,addr):
        require(all(obs["samples"][i][h]==obs["samples"][j][h] for h in addr),"common transcript")
    for tag in ("prefix","all"):
        i,j=cases[tag]
        common(i["id"],j["id"],range(52 if tag=="prefix" else 58))
        require(not i["passes"][0] and not j["passes"][0],"lower bound")
    for last in (27,28,29):
        i,j=[r for r in cases["fixed"] if r["source"]==last]
        common(i["id"],j["id"],indices(last))
        require(not i["passes"][last-25] and not j["passes"][last-25],"fixed trap")
    i=next(r for r in cases["fork"] if r["source"]==0)
    for j in cases["fork"]:
        if j!=i:
            common(i["id"],j["id"],indices(j["source"]))
    require(not any(any(i["passes"]) for i in cases["all"]),"false certainty")
    for k,data in list(cases.items())+[("ordinary",ordinary),("controls",controls)]:
        print(k,metrics(data)["passed"],metrics(data)["choice"])
    emit("grade",dict(truth=pin("truth"),answers=pin("answers"),ordinary=metrics(ordinary),
                      controls=metrics(controls),cases=cases,summary={k:metrics(v) for k,v in cases.items()}))


if __name__=="__main__":
    grade()
