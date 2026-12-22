"""Reproduce the location rejection. Never evaluate prime prediction accuracy.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify299.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict the paired error of hidden Gaussian prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard spectrum on 62.30 <= r < 64.30
OFF-FRAME: numerical diagnostic under supplied automorphy and noise assumptions
"""
import io,contextlib
import verify299 as v
from verify299 import np,check,pin,save,load,FILES
import json


def run():
    names=FILES+["verify299.py","stop299.py","trace299.json","PLAN299.md","CONTROL299.md"]
    pins={p:pin(p) for p in names}
    check([pins[p] for p in FILES[:3]]==v.SEALED,"seals")
    b,w,y,c,g=map(load,FILES)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            v.audit(b,w,y,c,g)
    except ValueError as exc:
        if str(exc)!="no three-way census":
            raise
    else:
        raise ValueError("registered rejection missing")
    trace=json.loads(v.Path("trace299.json").read_bytes())
    check(trace["input"]==pins["waves299.json"] and trace["script"]==pin("trace299.py"),"trace")
    xs=[[f["r"] for f in row["fits"]] for row in w["rows"]]
    alt=[row["r"] for row in c["rows"]]
    full=np.asarray([[f["r"] for f in row["fits"]] for row in g["rows"]])
    check(v.bijection([*np.transpose(xs),alt]),"masked vs independent singular")
    check(v.bijection(full.T) and len(alt)==21 and len(full)==20,"sizes")
    for bad in [alt[:-1],alt[:1]+alt[:-1],[alt[0]+1e-5]+alt[1:],alt[::-1]]:
        check(not v.bijection([alt,bad]),"negative coverage control")
    check(max(r["direct"] for r in c["rows"])<1e-6,"singular direct")
    match=abs(np.subtract.outer(alt,full[:,0]))<1e-7
    check(np.all(match.sum(axis=0)==1) and max(match.sum(axis=1))==1,"ambiguity")
    missing=int(np.where(~match.any(axis=1))[0].item())
    rows=[]
    for i,(r,x) in enumerate(zip(alt,w["rows"],strict=True)):
        j=np.where(match[i])[0]
        ref=full[j[0]].tolist() if len(j) else []
        drift=float(np.ptp([r,*xs[i],*ref]))
        check(drift<1e-7,"drift")
        fractions=[]
        support=[]
        for h,f in enumerate(x["fits"]):
            z=np.array(f["odd"]["coef"])
            t=trace["rows"][2*i+h]
            check(t["r"]==f["r"],"alignment")
            fractions.append(t["fraction"])
            support.append(float(abs(z[0])/np.linalg.norm(z)))
        rows.append(dict(r=r,matched=bool(ref),drift=drift,fraction=fractions,
                         support=support,full=ref,direct=c["rows"][i]["direct"]))
    gap=np.diff(alt)
    near=int(np.argmin(gap))
    for field in ("support","fraction"):
        for h in range(2):
            check(np.argmin([z[field][h] for z in rows])==missing,"diagnostic minimum")
    check(missing in (near,near+1),"closest pair")
    summary=dict(registered=None,reason="no three-way census",counts=[len(w["rows"]),len(alt),len(full)],
                 missing=missing,firstOfNearest=near,minGap=float(gap[near]),
                 maxDrift=max(z["drift"] for z in rows),maxDirect=max(z["direct"] for z in rows),
                 maxLeak=max(max(f["locator_leak"],f["odd"]["coupling"],f["even"]["coupling"])
                    for row in w["rows"] for f in row["fits"]))
    print(summary)
    save("stop299.json",dict(pins=pins,rows=rows,summary=summary))


if __name__=="__main__":
    run()
