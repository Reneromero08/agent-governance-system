"""Check frozen row enclosures, pair obstructions and held-out answer accuracy.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: sealed calls, arms, anonymous raw replies and answer ledger.
VERIFICATION INPUTS: independent product shells and character readings, held-out weights.
"""
from data24 import read,need,pin,save,N,S,EPS,TOL,dot
from math import ceil


def gap(direction,mass,row):
    # True response gap is in [(center-2)/S, (center+2)/S].
    a=abs(dot(row,direction))
    return max(0,a//mass-2),(a+mass-1)//mass+2


def panel(p,c,f,t,answers):
    y=t["products"]
    d,m=f["direction"],f["mass"]
    need(len(d)==N and m>0,"kernel size")
    need(sum(abs(v) for v in d)==2*m,"normalization")
    need(all(dot(d,r)==0 for r in c["H"]),"pair")
    active=sum(r["nonzero"] for r in f["controls"])
    need(all(r["nonzero"]==r["shift_reject"]==r["independent_reject"]
             for r in f["controls"]),"validation controls")
    informative=wrong=cells=worst=widest=0
    for i,block in enumerate(y):
        for j,line in enumerate(block):
            pred=f["rows"][i][j]
            if any(line):
                informative+=1
            for k,v in enumerate(line):
                error=abs(pred["v"][k]-v)
                rad=pred["e"][k]+1
                need(error<=rad,"uncovered measured product")
                worst=max(worst,error)
                widest=max(widest,rad)
                cells+=1
            # Also check the simpler null at the same calibration precision.
            # Both true marginal means have modulus <= 1. Their observed
            # product is within 2/S+1/S^2. Allow a further 1/S for truth.
            if any(abs(c["X"][i][k]*c["Y"][j][k]-v*S)>3*S+1 for k,v in enumerate(line)):
                wrong+=1
    probes=[r for block in y for r in block[:12]]
    future=[r for block in y for r in block[12:]]
    need(len(probes)==96 and len(future)==32 and cells==128*N,"row coverage")
    gaps=[gap(d,m,r) for r in probes]
    yes=sum(a>2*EPS for a,b in gaps)
    no=sum(b<=2*EPS for a,b in gaps)
    flags=[t>2*EPS for t in f["gap_floors"]]
    need(sum(flags)==f["separations"] and all(not b or g[0]>2*EPS
              for b,g in zip(flags,gaps,strict=True)),"separation")
    peak=gaps[f["best"]][0]
    max_other=max(b for j,(_,b) in enumerate(gaps) if j!=f["best"])
    raw={"choice":probes[f["best"]],"weak":probes[f["worst"]],"first":probes[0],
         "single":(c["X"]+c["Y"])[f["single"]],"alternate":c["other"][0],"next":c["other"][-1]}
    results={}
    need(len(t["weights"])==18,"packet coverage")
    for name,outs in answers.items():
        claim=f["tests"][name]
        lo,hi=gap(d,m,raw[name])
        need(not claim["separates"] or lo>2*EPS,"arm exposure")
        decoder=claim["decoder"]
        count=decoder["certified"] if decoder else 0
        tested=0
        maxerr=0
        seen=[]
        for out,w in zip(outs,t["weights"],strict=True):
            total=sum(w)
            need(total>0 and min(w)>=0,"positive weights")
            seen.append([])
            for j,(z,v) in enumerate(zip(out,future,strict=True)):
                if z is None:
                    need(decoder is None or decoder["errors"][j]>fprec*TOL,"unexpected abstention")
                    seen[-1].append(None)
                    continue
                err=abs(z*total-dot(w,v))
                need(err+total<=TOL*total,"wrong reported answer")
                need(max(0,err-total)*fprec<=decoder["errors"][j]*total,"bound missed")
                upper=(err+total-1)//total+1
                seen[-1].append(upper)
                tested+=1
                maxerr=max(maxerr,upper)
        need(tested==18*count,"incomplete")
        results[name]=dict(pair_lower=lo,pair_upper=hi,certified=count,checked=tested,
                           worst_upper=maxerr if tested else None,errors=seen)
    fgaps=[gap(d,m,r) for r in future]
    hard=sum(a>2*TOL for a,b in fgaps)
    need(results["choice"]["certified"]==32 and results["choice"]["pair_lower"]>2*EPS,
         "failed E24 endpoint")
    return dict(active=active,informative=informative,naive_falsified=wrong,cells=cells,
                center_error=worst,widest=widest,gaps=gaps,separated=yes,ambiguous=no,
                unresolved=96-yes-no,strict_best=peak>max_other,future_gaps=fgaps,
                nonzero_future=sum(any(row) for row in future),baseline_blocked=hard,
                results=results)


if __name__=="__main__":
    f,a,t,c=map(read,("forecasts","answers","truth","calibration"))
    need(t["seal"]==pin("forecasts.json") and f["calibration"]==pin("calibration.json"),"version")
    need(a["packets"]==t["packets"]==pin("packets.json"),"packet identity")
    fprec=f["precision"]
    out=[]
    for p,vals in enumerate(zip(c["panels"],f["panels"],t["panels"],a["panels"],strict=True)):
        row=panel(p,*vals)
        out.append(row)
        print(p,{k:v for k,v in row.items() if k not in ("results","gaps","future_gaps")})
        print([(k,v["checked"],None if v["worst_upper"] is None else v["worst_upper"]/S)
               for k,v in row["results"].items()])
    need(len(out)==2,"panels")
    save("scores",dict(panels=out,truth=pin("truth.json"),replies=pin("answers.json"),
                       score=pin("audit24.py")))
