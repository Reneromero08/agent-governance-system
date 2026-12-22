"""Compare sealed odd signs with the archived independent even matrices.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify301.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 can any admissible infinite odd expansion reverse the retained arithmetic pairing?
BRANCH_STATUS: OPEN
OFF_MOONSHOT: frozen Study 300 locations and all 48 relative reversals
OFF-FRAME: conditional analytic exclusion for bounded automorphic waves
"""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
from itertools import combinations
import hashlib,json,sys

ROOT=Path("../picard_global300")
EDGES=list(combinations(range(3),2))
EPS=F(1,10**4)


def check(c,msg):
    if not c:
        raise ValueError(msg)


def pin(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sign(x):
    return int(x>0)-int(x<0)


def ceiling(n,d):
    return -(-n//d)


def predicted(data,box):
    q=data["Q"]
    # Independently check conservative decimal ratio endpoints using rounded-up M and leak.
    if not box["ratios"]:
        return [0]*3
    check(box["feedback"]<q,"contraction")
    out=[]
    for (p,a,b),(lo,hi) in zip(box["price"],box["ratios"],strict=True):
        # Check the reported center lies inside and all sign calls survive a coarser charge.
        check(lo<=hi and data["W"]*lo<=p<=data["W"]*hi,"center")
        call=1 if lo>0 else -1 if hi<0 else 0
        if call:
            check((abs(p)-a)*(q-box["feedback"])>b*box["mass"],"unpaid sign")
        out.append(call)
    check(out[0]==1,"first direction")
    return [out[i]*out[j] for i,j in EDGES]


def reference(row):
    values=[]
    for fit in row["fits"]:
        K=[[F(x) for x in r] for r in fit["K"]]
        tr=sum(K[i][i] for i in range(3))
        check(tr>0 and all(K[i][i]>0 for i in range(3)),"reference")
        values.append([K[i][j]/tr for i,j in EDGES])
    check(len(values)==2,"grids")
    check(all(sign(a)==sign(b)!=0 for a,b in zip(*values,strict=True)),"ambiguous signs")
    v=[sign(a) for a in values[0]]
    check(v[0]*v[1]*v[2]==1,"cycle")
    return v,[min(abs(a),abs(b)) for a,b in zip(*values,strict=True)]


def conflicting(pred,ref,flip):
    return [k for k,(i,j) in enumerate(EDGES)
        if pred[k] and pred[k]!=ref[k]*flip[i]*flip[j]]


def run():
    pins={str(p):pin(p) for p in ("proof301.json","verify301.py","centers301.py",
          ROOT/"audit300.json",ROOT/"even300.json",ROOT/"score300.json")}
    check(pins["proof301.json"]=="56f16b2c8000160200193950f271c5a2defa5690ca2e61485204ac790d0f94d3","seal")
    check([pin(ROOT/f) for f in ("audit300.json","even300.json","score300.json")]==[
        "ba51a149554a0bacb77d38169d7bbfbfa8b5fd8e9d749b8d631a4d817e14f3e6",
        "99585261d8164972d6a6d27b23fc5b21cd12ba63f57965c68afafc9cb9484e16",
        "59ed29be28c0ea6819e94fbafba14ef3f1da0a799c6fc30afef56076140b3675"],"archive")
    p=json.loads(Path("proof301.json").read_bytes())
    check(set(p["inputs"])=={"centers301.json","guard301.py","proof301.py","PLAN301.md"}
          and all(pin(k)==v for k,v in p["inputs"].items()),"inputs")
    check(len(set(p["denied"]))==9 and "even300.json" in p["denied"],"traps")
    old=json.loads((ROOT/"score300.json").read_bytes(),parse_float=Decimal)["cases"]
    even=json.loads((ROOT/"even300.json").read_bytes(),parse_float=Decimal)["rows"]
    centers=json.loads(Path("centers301.json").read_bytes())
    check(len(centers)==len(old)==len(even)==16 and all(x["passed"] for x in old),"levels")
    check([r["center"] for r in p["rows"]]==centers==[str(r["r"]) for r in old],"binding")
    check(all(abs(F(a)-F(b["r"]))<F(1,10**10) for a,b in zip(centers,even,strict=True)),"window")
    check(all(F(y)-F(x)>F(2,10**7) for x,y in zip(centers,centers[1:])),"disjoint")
    refs=[reference(r) for r in even]
    results=[]
    for idx,k in enumerate([10,9,8,7]):
        cases=[]
        for i,r in enumerate(p["rows"]):
            box=r["bounds"][idx]
            check(box["power"]==k,"width")
            pred=predicted(p,box)
            ref,margin=refs[i]
            bad=conflicting(pred,ref,[1]*3)
            check(bad==conflicting(pred,ref,[-1]*3),"exchange")
            witnesses=[]
            for j in range(3):
                flip=[-1 if l==j else 1 for l in range(3)]
                edges=conflicting(pred,ref,flip)
                check(not conflicting([0]*3,ref,flip),"zero dual")
                check(all(f*f==1 for f in flip),"diagonal")
                check(edges==conflicting(pred,ref,[-f for f in flip]),"complement")
                best=max([margin[e] for e in edges],default=F(0))
                witnesses.append(dict(edges=edges,marginFloor=int(best*10**12),robust=best>EPS))
            shifted=conflicting(pred,refs[(i+1)%16][0],[1]*3)
            cases.append(dict(center=r["center"],predicted=pred,reference=ref,
                originalConflict=bad,shiftedConflict=shifted,witnesses=witnesses))
        summary=dict(power=k,contracted=sum(bool(r["bounds"][idx]["ratios"]) for r in p["rows"]),
            full=sum(all(x["predicted"]) for x in cases),
            conflict=sum(bool(x["originalConflict"]) for x in cases),
            shifted=sum(bool(x["shiftedConflict"]) for x in cases),
            excluded=sum(bool(w["edges"]) for x in cases for w in x["witnesses"]),
            robust=sum(w["robust"] for x in cases for w in x["witnesses"]))
        summary["minMarginFloor"]=min(w["marginFloor"] for x in cases for w in x["witnesses"])
        print(summary)
        results.append(dict(summary=summary,cases=cases))
    s=results[0]["summary"]
    return dict(pins=pins,tests=results,success=s["robust"]==48 and s["conflict"]==0 and s["shifted"]>0)


if __name__=="__main__":
    data=(json.dumps(run(),indent=1,sort_keys=True)+"\n").encode("ascii")
    dest=Path("verdict301.json")
    if sys.argv[1:]==["--write"]:
        with dest.open("xb") as f:
            f.write(data)
    check(sys.argv[1:] in (["--write"],["--check"]) and dest.read_bytes()==data,"replay")
