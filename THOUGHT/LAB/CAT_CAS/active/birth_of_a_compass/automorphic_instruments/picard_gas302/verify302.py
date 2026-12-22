"""Compare forecasts to the withheld shells at both numerical resolutions.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify302.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover cross-prime constraints from angular channels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 65.85 <= r < 67.35
OFF-FRAME: numerical transfer from filtered gas measurements
"""
from pathlib import Path
from itertools import combinations
from math import sin,atan2
import sys,json,hashlib
sys.path.insert(1,str(Path("../picard_reach298").resolve()))
from sensor302 import Grid,kernel,shells,series,support,check

PAIRS=list(combinations(range(4),2))
N=(493,1105,2465)
EPS=1e-4


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(name):
    return json.loads(Path(name+"302.json").read_bytes())


def controls(call):
    a,b,c,d=call["singles"]
    ab,ac,ad,bc,bd,_=call["pairs"]
    # Direct formula using both paths, independent of the integer search.
    k=ab-a*b
    check(k!=0,"baseline denominator")
    cd=c*d+((ac-a*c)*(bd-b*d)+(ad-a*d)*(bc-b*c))/(2*k)
    direct=[cd,a*bc+b*ac+c*ab-2*a*b*c,a*cd+c*ad+d*ac-2*a*c*d]
    return direct,[c*d,a*b*c,a*c*d]


def signs(call,odd):
    s=call["singles"]
    u=[sin(call["m"]*atan2(b,a)) for a,b in [(2,1),(3,2),(4,1),(5,2)]]
    inferred=[-(z-s[i]*s[j])/(4*u[i]*u[j])
              for (i,j),z in zip(PAIRS,call["pairs"],strict=True)]
    return [bool(odd[i]*odd[j]*v>0) for (i,j),v in zip(PAIRS,inferred,strict=True)],min(map(abs,inferred))


def difference(v,w):
    return max(abs(i-j) for i,j in zip(v,w,strict=True))


def run():
    audit,pred,ref,pack=map(read,("audit","pred","truth","packet"))
    for data in (audit,pred,ref):
        check(all(sha(Path("..")/k)==v for k,v in data["inputs"].items()),"pinned dependencies")
    check(set(Path(k).name for k in pred["inputs"])=={"guard302.py","learn302.py","packet302.json"},"learner")
    check({"audit302.json","truth302.json","pred302.json"}<=set(pred["denied"]),"traps")
    check(sha("packet302.json")==audit["packet_digest"],"packet")
    check(pack["testN"]==support() and pack["trainN"]==support()+[493,1105],"support")
    check(all(n%d for n in pack["testN"] for d in N),"mask")
    check(len(pack["train"])==16 and all(x["m"]==4 for x in pack["train"]),"cal")
    a,b=[[v for v in src["scan"] if v["accepted"]] for src in (audit,ref)]
    check(len(b)==len(ref["rows"]) and len(pack["test"])==2*len(a),"counts")
    check(sorted(audit["order"])==list(range(2*len(a))),"key")
    check(len(audit["residual"])==16+len(a),"residuals")
    candidates=[[j for j,r in enumerate(b) if abs(r["r"]-z["r"])<1e-7] for z in a]
    unique=[t[0] if len(t)==1 and sum(t[0] in s for s in candidates)==1 else None for t in candidates]
    matched=sum(j is not None for j in unique)
    union=len(a)+len(b)-matched
    quality=max([z["direct"] for z in a+b]+audit["residual"]+[z["res"] for z in ref["rows"]])
    ready=len(pred["calls"])==2*len(a)
    sham=any(r not in pred["sham"]["useful"] for r in pred["laws"]["useful"])
    cases=[]
    rows=[]
    g=Grid(28,53)
    if ready:
        for i in range(len(a)):
            rows.append([pred["calls"][audit["order"].index(2*i+t)] for t in range(2)])
    for i,j in enumerate(unique):
        if j is None or not ready:
            continue
        z=ref["rows"][j]
        check(z["r"]==b[j]["r"],"second location")
        res,table=shells(kernel(a[i]["r"]),g,N,False)
        check(res==audit["residual"][16+i],"primary replay")
        channels=[]
        for t,m in enumerate((4,12)):
            call=rows[i][t]
            check(call["m"]==m,"channel")
            left=series(table,m)
            right=z["target"][t]
            direct,product=controls(call)
            v=call["values"]
            agree,margin=signs(call,z["odd"])
            def errors(x):
                return [max(abs(u-y),abs(w-y)) for u,w,y in zip(left,right,x,strict=True)]
            channels.append(dict(m=m,first=left,second=right,forecast=v,errors=errors(v),
                spread=difference(left,right),direct=max(errors(direct)),
                gap=difference(v,direct),product=max(errors(product)),
                shifted=max(errors(rows[(i+1)%len(a)][t]["values"])),
                signs=agree,minGap=margin))
        cases.append(dict(r=a[i]["r"],delta=abs(a[i]["r"]-b[j]["r"]),channels=channels))
    def count(f):
        return sum(all(f(t) for t in r["channels"]) for r in cases)
    def passed(t):
        return max(t["errors"])<EPS and t["spread"]<EPS
    result=dict(first=len(a),second=len(b),union=union,matched=matched,worstResidual=quality,
        correct=count(passed),direct=count(lambda t:t["direct"]<EPS),
        product=count(lambda t:t["product"]<EPS),shifted=count(lambda t:t["shifted"]<EPS),
        sham=sham,identified=ready)
    result["success"]=bool(ready and sham and quality<1e-6 and union==matched>=6
        and result["correct"]>=.9*union and max(result["product"],result["shifted"])<=union/2)
    print(result)
    for t in range(2):
        q=[x["channels"][t] for x in cases]
        if q:
            print(q[0]["m"],[max(v["errors"][i] for v in q) for i in range(3)],
                "spread",max(v["spread"] for v in q),"signs",sum(sum(v["signs"]) for v in q))
    return dict(summary=result,cases=cases,
        inputs={f:sha(f) for f in ["verify302.py","pred302.json","audit302.json","truth302.json"]})


if __name__=="__main__":
    raw=(json.dumps(run(),sort_keys=True,indent=1,allow_nan=False)+"\n").encode()
    out=Path("score302.json")
    if sys.argv[1:]==["--write"]:
        with out.open("xb") as f:
            f.write(raw)
    check(sys.argv[1:] in (["--write"],["--check"]) and out.read_bytes()==raw,"grade replay")
