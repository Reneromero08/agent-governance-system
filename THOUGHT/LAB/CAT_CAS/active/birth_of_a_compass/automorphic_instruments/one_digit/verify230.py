"""Bind the parity identities, projected bounds, sealed scores and sign margins to the current FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify230.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict Hecke weights from the opposite reflection sector
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp reconstruction from published spectral seeds
OFF-FRAME: estimates individual coefficients under a fixed orientation convention
"""


from fractions import Fraction as Q
import json
import subprocess

from cover210 import proof as arithmetic
from digitbase import HERE,options,finish,pins,require
from order212 import engine
from prove210 import le
from theory194 import proof
from verify188 import find_lean_binary
from verify229 import outward

UNIT = 10**12
LIMIT = 3*UNIT//100
DATA = ("picard","predict","grade","audit","clocks","follow","measure")
SRC = ("verify230.py","PicardLaw.lean","PICARD_PLAN230.md","FOLLOW_PLAN230.md",
       "ReturnLaw.lean","AdaptiveLaw.lean","angular229.py","lattice229.py","grade229.py",
       "budget229.py","verify229.py","order212.py","cover210.py","theory194.py","verify188.py",
       "prove210.py","peel227.py","produce230.py","even230.py")
ARMS = ("return","eight","eight_plus","eight_minus","conjugate","raw_odd")
METHODS = ("four","five","six","neon","eight")


def distances(text,interval):
    v = Q(text)*UNIT
    lo,hi = interval
    require(v.denominator==1 and lo<=hi,"Invalid reading or reversed box")
    x = int(v)
    far = max(abs(x-lo),abs(x-hi))
    near = 0 if lo<=x<=hi else min(abs(x-lo),abs(x-hi))
    return near,far


def original(pred,grade,check):
    counts = {arm:0 for arm in ARMS}
    for p,w in zip(pred["rows"],grade["rows"],strict=True):
        d,a,b = w["bounds"]
        require(w["gap"]==a[0]-b[1],"Gap")
        check(2*LIMIT,w["gap"])
        for key in ARMS:
            truth = (d,b,a) if key=="conjugate" else (d,a,b)
            est = p[key] if key in p else p["primary"][key]
            for s,i,g in zip(est,truth,w["score"][key],strict=True):
                near,far = distances(s,i)
                hit = far<=LIMIT
                check(far,LIMIT,False) if hit else check(LIMIT,near)
                require(g==[near,far,"pass" if hit else "miss"],"Wrong verdict")
                counts[key] += hit
    require(list(counts.values())==[8,18,18,18,18,0],"Changed experiment")
    for key,n in counts.items():
        s = grade["summary"][key]
        require((s["pass"],s["miss"],s["open"])==(n,18-n,0),"Wrong summary")
    return counts


def signed(rows,ref,budget,summary,check):
    skipped = []
    for j,(r,(_,a,b)) in enumerate(zip(rows,ref,strict=True)):
        delta = r["logs"][-1]-r["logs"][-2]
        if not budget["positive"]:
            delta = -delta
        h = budget["error"]*100
        decision = r["pred"]["choice"]
        if decision:
            require(decision in (-1,1),"Sign")
            check(h,decision*delta)
            check(0,a[0]-b[1] if decision>0 else b[0]-a[1])
        else:
            check(abs(delta),h,False)
            check(max(abs(a[1]-b[0]),abs(b[1]-a[0])),96*UNIT//1000,False)
            skipped.append(j)
    require(summary==dict(correct=len(rows)-len(skipped),open=skipped,wrong=[],missed_large=[]),
            "Wrong sign or unsupported skip")
    return skipped


def supplement(follow,measure,grade,clocks,check):
    require(follow["ticks"]==100*UNIT and clocks["unit"]=="1e-12","Log units")
    require(len(follow["pairs"])==6 and len(follow["fresh"])==48,"Panel length")
    cap = {}
    for name in METHODS:
        row = clocks["designs"][name]
        cap[name] = outward(row)
        require(cap[name]==row["ceiling"],"Projection changed")
        for c in cap[name]:
            check(c,LIMIT)
    sign = clocks["sign"]
    check(2*sign["error"]*1000,96*sign["slope"])
    groups = dict(primary=[a for a,b in follow["pairs"]],
                  conjugate=[b for a,b in follow["pairs"]],fresh=follow["fresh"])
    peaks = {}
    decisions = 0
    for label,rows in groups.items():
        ref = measure["reference"][label]
        summary = measure["panels"][label]
        if label!="fresh":
            order = (0,2,1) if label=="conjugate" else (0,1,2)
            require(ref==[[v["bounds"][i] for i in order] for v in grade["rows"]],"Labels")
        missing = signed(rows,ref,sign,summary["sign"],check)
        require(missing==([21] if label=="fresh" else []),"Abstentions")
        for name in METHODS:
            for arm in ("clean","plus","minus"):
                errors = []
                for j,(row,truth) in enumerate(zip(rows,ref,strict=True)):
                    values = row["pred"][name][arm]
                    require(len(values)==len(truth)==3,"Missing coordinate")
                    errors.extend([distances(values[k],truth[k])[1],j,k] for k in range(3))
                decisions += len(errors)
                peak = max(errors)
                require(summary[name][arm]==dict(count=len(errors),peak=peak,above_03=[],above_bound=[]),
                        "Score mismatch")
                worst = [max(v for v,j,i in errors if k==i) for k in range(3)]
                for v,b in zip(worst,cap[name],strict=True):
                    check(v,b,False)
                peaks[label+"_"+name+"_"+arm] = worst
    require(decisions==2700,"Total scores")
    return peaks


def run(args):
    dst = "verify230.json"
    require(not args.write or not (HERE/dst).exists(),"Already sealed")
    files = [n+"230.json" for n in DATA]
    src = pins(*SRC,*(n+"230.py" for n in DATA),*files)
    start = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Pinned Lean version")
    docs = [json.loads((HERE/name).read_bytes()) for name in files]
    for obj in docs:
        require(all(src[f]==h for f,h in obj["inputs"].items()),"Stale input")
    packet,pred,grade,audit,clocks,follow,measure = docs
    require(grade["scale"]==measure["scale"]==UNIT and audit["scale"]==10**15,"Score units")
    require(all(len(x["rows"])==6 for x in (packet,pred,grade,audit)),"Holdout size")
    statements = []
    def check(a,b,strict=True):
        require(0<=a and (a<b if strict else a<=b),"Invalid comparison")
        statements.append(le(Q(a),Q(b),strict))
    hits = original(pred,grade,check)
    peaks = supplement(follow,measure,grade,clocks,check)
    check(audit["tail"]["log"],209*10**6)
    for v,g in zip(audit["rows"],grade["rows"],strict=True):
        require(v["seed"]==g["seed"] and v["hecke_count"]==4896,"Mode mismatch")
        check(max(v["same_radius"]),10**8)
    law = proof("PicardLaw",("translate","variance","oddSquare","oddMixed","invariant",
                             "folded","constantFactor","collision","decideSign","resolve"))
    receipt = arithmetic({"picard"+str(j):statements[j:j+18] for j in range(0,len(statements),18)})
    require(sum(receipt["counts"].values())==len(statements) and engine()==start,"Drift")
    print(law["status"],len(statements),"comparisons",hits)
    finish(dst,src,args.write,engine=start,version=version,law=law,arithmetic=receipt,
           primary_hits=hits,peak_by_coordinate=peaks,
           scope="Ring identities, conditional inequalities and numeric comparisons. "
                 "Python extracts endpoints and maxima and evaluates the rounded recurrence. "
                 "Spectral existence, analytic bounds, interval computations, sums, "
                 "and floating-point accuracy are outside the Lean proof.")


if __name__=="__main__":
    run(options(__doc__))
