"""Score all three views, retain every unmatched candidate and control.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify300.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 carry a hidden relation across independent coordinate frames
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 64.30 <= r < 65.80
OFF-FRAME: numerical diagnostic of automorphic compatibility
"""
from decode300 import np,check,load,save,pin,unpack,json,Path,FILES,smallest,decode
from itertools import product


def pairs(a,b):
    good=[]
    for i,r in enumerate(a):
        candidates=[j for j,s in enumerate(b) if abs(r-s)<1e-7]
        if len(candidates)==1:
            j=candidates[0]
            if sum(abs(t-b[j])<1e-7 for t in a)==1:
                good.append((i,j))
    return good


def census(obj):
    xs=[r["r"] for r in obj["rows"]]
    check(xs==[r["r"] for r in obj["scan"]["free"] if r["accepted"]],"census")
    for scan in obj["scan"].values():
        check(all(x["accepted"]==(x["value"]<1e-12) for x in scan),"location cutoff")
    check(xs==sorted(set(xs)) and all(64.30<=x<65.80 for x in xs),"band")
    return xs


def reference(g):
    raw=[np.array(f["K"]) for f in g["fits"]]
    if min(np.trace(k) for k in raw)<=0:
        return None
    targets=[k/np.trace(k) for k in raw]
    if max(f["res"] for f in g["fits"])>=1e-6:
        return None
    if max(np.linalg.norm(targets[0]-targets[1]),*(np.linalg.norm(k@k-k) for k in targets))>=1e-5:
        return None
    return targets


def score(x,k):
    P,H=unpack(x["P"]),unpack(x["H"])
    dist=float(np.linalg.norm(P-k))
    delta=[]
    flips=[]
    for i in range(3):
        sign=np.ones(3)
        sign[i]=-1
        alt=k*np.outer(sign,sign)
        check(np.array_equal(np.diag(k),np.diag(alt)),"diagonal control")
        delta.append(float(np.linalg.norm(P-alt))-dist)
        flips.append(float(np.trace(H@(alt-k)).real))
    check(np.array_equal((-np.eye(3))@k@(-np.eye(3)),k),"exchange")
    least=smallest(flips)
    return dict(error=dist,margin=min(delta),cost=min(flips),
                deviation=float(max(abs(np.subtract(flips,x["flip"])))),
                hits=[i==least and least>=0 for i in x["forecast"]],least=least)


def run():
    f=json.loads(Path("forecast300.json").read_bytes())
    check(f==decode(),"precommitted forecasts")
    a,g=map(load,("audit300.json","even300.json"))
    A,B=census(a),census(g)
    check([r["r"] for r in f["rows"]]==A,"alignment")
    C=[r["r"] for r in a["scan"]["anchored"] if r["accepted"] and r["direct"]<1e-6]
    ab=pairs(A,B)
    ac=pairs(A,C)
    check(A and len(pairs(A,[A[0]+1e-4]+A[1:]))<len(A),"coverage control")
    U=len(A)+len(B)-len(ab)
    unmatched=[[r for k,r in enumerate(z) if k not in {t[i] for t in ab}] for i,z in enumerate([A,B])]
    cases=[]
    for t,(i,j) in enumerate(ab):
        ar,gr=a["rows"][i],g["rows"][j]
        y=f["rows"][i]
        targets=reference(gr)
        if targets is None or max(ar["direct"],gr["direct"])>=1e-6:
            cases.append(dict(r=A[i],passed=False,invalid=True))
            continue
        frames=y["frames"]
        shifted=f["rows"][ab[(t+1)%len(ab)][0]]["frames"]
        def baseline(key):
            return float(max(np.linalg.norm(k-z[key]) for k,z in product(targets,ar["fits"])))
        shift=float(max(np.linalg.norm(k-unpack(x["P"])) for k,x in product(targets,shifted)))
        tests=[score(x,k) for x,k in product(frames,targets)]
        high=lambda name:max(z[name] for z in tests)
        low=lambda name:min(z[name] for z in tests)
        probe=max(z["errors"][0] for z in frames)
        unique=all(z["unique"] for z in frames)
        passed=unique and probe<=1e-8 and y["spread"]<1e-7 and high("error")<1e-4 and low("margin")>1e-6
        cases.append(dict(r=A[i],passed=passed,invalid=False,shift=shift,raw=baseline("raw"),
            direct=baseline("direct"),probe=probe,unique=unique,spread=y["spread"],error=high("error"),
            margin=low("margin"),cost=low("cost"),deviation=high("deviation"),
            hits=[all(z["hits"][b] for z in tests) for b in range(3)],
            weakest=tests[0]["least"],gap=min(z["gap"] for z in frames)))

    valid=[z for z in cases if not z["invalid"]]
    F=[x for y in f["rows"] for x in y["frames"]]
    byframe=[]
    for k in range(3):
        group=[x for x in F if x["kind"]==k]
        byframe.append(dict(n=len(group),family=[sum(x["model"]==h for x in group) for h in range(3)],
            probePass=[sum(x["errors"][h]<=1e-8 for x in group) for h in range(3)]))
    diag=sum(x["errors"][1]>1e-8 for x in F)
    shift=sum(x["shift"]>=1e-4 for x in valid)
    controls=2*diag>=len(F) and 2*shift>=len(ab) and len(ab)>=6
    success=sum(x["passed"] for x in cases)
    out=dict(first=len(A),second=len(B),matched=len(ab),union=U,valid=len(valid),
        anchored=len(C),anchorMatch=len(ac),anchorMiss=[r for i,r in enumerate(A) if i not in {j for j,k in ac}],
        anchorExtra=[r for i,r in enumerate(C) if i not in {k for j,k in ac}],
        unmatched=unmatched,drift=max([abs(A[i]-B[j]) for i,j in ab],default=None),
        controls=controls,shiftFailed=shift,diagonalFailed=diag,frames=byframe,
        success=success,useful=controls and success>=.9*U,full=controls and success==U,
        directPass=sum(x["direct"]<1e-4 for x in valid),rawPass=sum(x["raw"]<1e-4 for x in valid),
        hits=[sum(y["hits"][i] for y in valid) for i in range(3)],
        law=len(valid)==len(ab)>=6 and all(y["hits"][0] and y["cost"]>0 and y["deviation"]<1e-4 for y in valid))
    if valid:
        out["maxima"]={k:max(x[k] for x in valid) for k in ("probe","spread","error","deviation","direct")}
        out["minima"]={k:min(x[k] for x in valid) for k in ("cost","margin","gap","shift")}
    print(json.dumps(out))
    save("score300.json",dict(summary=out,cases=cases,inputs={p:pin(p) for p in
        FILES+["forecast300.json","verify300.py","PLAN300.md","LAW300.md"]}))


if __name__=="__main__":
    run()
