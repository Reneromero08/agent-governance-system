"""Check strict fits at both ends of the 43 axis and test its role with 37 and 41 held fixed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh liberty222.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from statistics import median
import subprocess

from band222 import prior, route, options, require
from cover210 import proof as arithmetic
from order212 import engine
from prove210 import le
from range220 import vertices, restrict, ACC
from score198 import align
from theory194 import proof
from third222 import residual
from verify188 import find_lean_binary

DATA = ("third","gauge","catalogue","eleven","window")
SRC = ("liberty222.py","SharedFreedom.lean","third222.py","range220.py","score198.py","prove210.py",
       "cover210.py","order212.py","verify188.py","theory194.py",*(k+".json" for k in DATA))


def endpoint(mx,e,z,clauses):
    # An average of all vertices lies in the relative interior.
    poly = vertices([(a+d*z,b,c) for a,b,c,d in mx],e)
    x,y = [sum(v)/len(v) for v in zip(*poly)]
    w = (x,y,Q(z))
    r = residual(mx,w)
    require(max(map(abs,w))<=2 and r<e,"A closed endpoint needs a separate strict feasibility check")
    clauses.extend([le(abs(x),Q(2)),le(abs(y),Q(2)),le(r,e,True)])
    return dict(point=list(map(str,w)),error=str(r))


def conditioned(mx,e,w,clauses):
    x,y,z = w
    r = residual(mx,w)
    require(max(map(abs,w))<=2 and r<e,"Reference violates the model")
    lo,hi = Q(-2),Q(2)
    for a,b,c,d in mx:
        lo,hi = restrict(lo,hi,a+b*x+c*y,d,e)
    zero = residual(mx,(x,y,Q(0)))
    require(lo<=z<=hi and (lo<0<hi)==(zero<e),"Slice drift")
    clauses.extend([le(r,e,True),le(zero,e,True) if zero<e else le(e,zero)])
    return dict(interval=[str(lo),str(hi)],width=str(hi-lo),reference=str(z),error=str(r),zero=str(zero),
                omitted=zero>=e)


def run(write):
    prior.committed(*DATA)
    src = prior.pins(*SRC)
    d = {k:prior.check(k+".json") for k in DATA}
    e = Q(d["gauge"]["cutoff"])
    forms = align(d["catalogue"]["forms"],d["eleven"]["packets"],11)
    before = engine()
    ver = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require(before==d["window"]["engine"] and "version 4.35.0," in ver,"Verifier drift")
    laws = {"SharedFreedom":proof("SharedFreedom",("segment","bounded","free","omitted"))}
    clauses,rows = [],[]
    jobs = list(zip(d["third"]["rows"],d["gauge"]["rows"],forms,strict=True))
    for t,g,f in jobs if write else reversed(jobs):
        require(t["index"]==g["index"]==f["index"] and t["packet"]==g["packet"],"Wrong form")
        mx = [tuple(map(Q,q)) for q in g["probes"][0]["controls"]]
        ends = [endpoint(mx,e,z,clauses) for z in (-2,2)]
        refs = [conditioned(mx,e,[Q(f[k][j-1]) for j in (37,41,43)],clauses) for k in ("first","second")]
        require(t["previous"]==(not any(r["omitted"] for r in refs)),"Zeroing 43 changed grades")
        width = Q(t["weights"]["41"]["width"])
        require(t["weights"]["43"]["interval"]==["-2","2"] and width<=2*ACC and t["joint"],"Joint case")
        clauses.append(le(width,2*ACC))
        clauses.extend(le(e,Q(v)) for v in t["scores"][1:])
        rows.append(dict(packet=t["packet"],index=t["index"],ends=ends,conditional=refs))
    if not write:
        rows.reverse()
    clauses.sort()
    proofs = [arithmetic({"free"+str(i):clauses[i:i+32] for i in range(j,min(j+512,len(clauses)),32)})
              for j in range(0,len(clauses),512)]
    require(sum(sum(v["counts"].values()) for v in proofs)==len(clauses) and before==engine(),"Receipt drift")
    widths = [Q(v["width"]) for r in rows for v in r["conditional"]]
    endpoint_max = max(Q(v["error"]) for r in rows for v in r["ends"])
    info = dict(n=len(rows),strict_endpoints=2*len(rows),worst=str(endpoint_max),
                conditional_width=list(map(str,(min(widths),median(widths),max(widths)))),
                conditioned_narrow=sum(w<=2*ACC for w in widths),
                both_exclude_zero=sum(all(v["omitted"] for v in r["conditional"]) for r in rows),
                comparisons=len(clauses))
    print(len(rows),"strict endpoint max",float(endpoint_max),"conditional width",float(median(widths)),
          "both exclude zero",info["both_exclude_zero"])
    prior.finish("liberty.json",src,write,rows=rows,summary=info,engine=before,version=ver,
                 laws=laws,arithmetic=proofs,scope="Retrospective strict checks on 222 to 224. "
                 "Lean proves rational interpolation and checks supplied comparisons. Python constructs the "
                 "slices and residuals. Each free endpoint can have a different fitted pair at 37 and 41.")


if __name__=="__main__":
    with route():
        run(options(__doc__).write)
