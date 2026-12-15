"""Grade the new circles and replay arithmetic controls without changing the frozen decisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

import numpy as np
from flint import acb,arb,ctx
from grid263 import lift,logs,phases,ball,H,NS,Z,N,P,AERR,jacobian
from grade254 import load,check
from grade262 import account,contains,center,bound,coding,A,UNIT,RADIUS
from signed263 import summarize,BANDS
from peel227 import lock,digest,save,mode,encoded,need

SRC = ("PLAN263.md","grade263.py","grade262.py","grade261.py","grade261.json","grade254.py",
       "coarse263.json","fine263.json","scout262.json","fine262.json","pilot262.json",
       "posterior260.json","grid263.py","signed263.py","pack262.json","peel227.py")


def cross():
    # Audit the folded-grid derivative against direct unfactored
    # complex quotients. All modes, both ends and the block seam.
    ctx.prec,ctx.threads = 192,1
    grid = phases()
    sites = [0,1,127,128,129,2007,N//2,N-1]
    peak = count = 0
    for name,i in (("pilot262",5),("posterior260",47)):
        x = load(name+".json")["rows"][i]["x"]
        beta = [arb(b)/Z for b in lift(x)]
        J = jacobian(grid,x)
        for j in sites:
            ph = [acb(0,-ball(H*j)*h).exp() for h in logs()]
            val = 1+sum(a*b for a,b in zip(beta,ph,strict=True))
            for m,p in enumerate(ph):
                u = acb(int(grid[0][m,j]),-int(grid[1][m,j]))/P
                err = abs((p/val).real-arb(int(J[m,j]))/P)
                need(abs(u-p)<arb(1)/P and err<ball(AERR),"Direct comparison")
                peak = max(peak,int((err*UNIT).ceil().unique_fmpz()))
                count += 1
        test = np.arange(N,dtype=np.int64)*10
        test[0] = -test.sum()
        need(abs(test).sum()<2**30,"Probe")
        test //= 2
        need(test.sum()==0 and abs(test).sum()<2**29,"Audit size")
        adj = test.astype(np.float64)@J.T.astype(np.float64)
        need(all(int(adj[m])==sum(int(t)*int(v) for t,v in zip(test,J[m],strict=True))
                 for m in range(0,len(NS),13)),"Exact dot")
    return dict(entries=count,peak=peak,sites=sites,dots=2*len(range(0,len(NS),13)))


def grade(old,table,refs):
    scored = []
    for original,r,answer in zip(old,table["rows"],refs,strict=True):
        ids = account(original,answer)
        pts = [p["reference"] for p in answer["points"]]
        need(original["input"]==r["input"] and original["count"]==r["count"],"Input")
        if r["count"] is not None:
            need(r["count"]==len(pts),"Count")
        items = []
        for g,t,i in zip(original["groups"],r["cases"],ids,strict=True):
            need(g["center"]==t["center"] and g["inner"]==t["old"],"Changed center")
            actual = bound(center(t),pts[i])
            for key in ("half","signed"):
                need(0<t[key]<=t["old"] and contains(t,pts,t[key])==[i] and
                     actual<=A*t[key],"Root escaped")
                slack = t["slack" if key=="signed" else "half_slack"]
                need((slack is None and t[key]==t["old"]) or (slack or 0)>0,"Unpriced")
            items.append(dict(root=i,actual=actual,signed=t["signed"]))
        scored.append(dict(level=answer["id"],count=len(pts),hits=items))
    return scored


def run():
    coarse,fine,first,last,truth = map(load,("coarse263.json","fine263.json","scout262.json",
                                           "fine262.json","grade261.json"))
    for obj in (coarse,fine,first,last,truth):
        check(obj["inputs"])
    need(truth["uncertainty"]==RADIUS and truth["reference_unit"]==UNIT and
         not truth["summary"]["problems"],"Independent grade")
    for t in (coarse,fine):
        need(t["summary"]==summarize(t["rows"]) and t["restored"] and t["unit"]*A==UNIT,"Seal")
    refs = truth["rows"]
    a = grade(first["rows"][:-1],coarse,refs)
    b = grade([t["refit"] for t in last["rows"]],fine,refs)
    need(len(a)==len(b)==76,"Archive")
    for c,d,r,t in zip(coarse["rows"],fine["rows"],last["rows"],refs,strict=True):
        need(c["input"]==r["coarse"] and d["input"]==r["fine"]==t["input"],"Binding")
    for c,d,r in zip(a,b,last["rows"],strict=True):
        need(len(d["hits"])==d["count"],"Fine coverage")
        for h,t in zip(c["hits"],r["cases"],strict=True):
            if t["index"] is not None:
                need(h["root"]==d["hits"][t["index"]]["root"],"Lost link")
    events = []
    for test in coarse["summary"]["signed"]:
        h = test["h"]
        stop = set(test["stop"])
        selected = []
        for j,(c,d,r) in enumerate(zip(a,b,last["rows"],strict=True)):
            if j in stop:
                selected.extend(c["hits"])
                continue
            # Reuse every already certified coarse location with
            # a blinded unique match in the refined table.
            at = list(d["hits"])
            for u,t in zip(c["hits"],r["cases"],strict=True):
                if u["signed"]<=h and t["index"] is not None:
                    at[t["index"]] = u
            selected.extend(at)
        m = 76-len(stop)
        need(len(selected)==sum(v["count"] for v in b),"Omission")
        events.append(dict(radius=h,refined=m,sites=N*76,depth=N*(24*76+3*m),
                           observation_bits=N*(43*76+20*m),request_bits=76,
                           total_bits=N*(43*76+20*m)+76,control_extra_bits=N*20*len(stop),
                           control_extra_depth=N*3*len(stop),largest=max(t["signed"] for t in selected),
                           error=max(t["actual"] for t in selected),
                           located=sum(t["signed"]<=h for t in selected)))
    s = []
    for grade_rows in (a,b):
        flat = [t for r in grade_rows for t in r["hits"]]
        s.append(dict(checked=len(flat),worst=max(t["actual"] for t in flat),
                      complete=sum(len(r["hits"])==r["count"] for r in grade_rows),
                      missed=[[j,r["level"],t] for j,r in enumerate(grade_rows)
                              for t in r["hits"] if t["signed"]>min(BANDS)]))
    score = fine["summary"]["signed"]
    predicted = dict(all_primary=score[0]["hits"]==417,secondary=score[1]["hits"]>347,
                     upgrade=events[0]["refined"]<73,identity=True)
    print("Graded",predicted,events,"fine",s[1],flush=True)
    return dict(coarse=a,fine=b,totals=s,policies=events,predictions=predicted,
                unit=UNIT,root_unit=UNIT//A,codec=coding(),numeric=cross())


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("grade263.json",encoded(dict(inputs=src,**run())),write)
