"""Test whether any strict residual cutoff can retain both references, reject both rivals and constrain 41.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cutoff222.py verify --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations, product
from statistics import median
import subprocess

from band222 import LOW, SEALED, options, path, prior, require, route
from digitbase import check as raw, pins as exact_pins
from score198 import align
from range220 import vertices, target, ACC
from normal220 import read
from gauge220 import BANDS, THRESHOLD

W = 2*ACC
LAWS = ("pair","cutoff","width","window")
SRC = ("cutoff222.py","CUTOFF222.md","range220.py","gauge220.py","normal220.py","score198.py")
VER = ("CutoffWindow.lean","BoundedFit.lean","FreeAxis.lean","verify188.py","theory194.py",
       "order212.py","cover210.py","prove210.py")


def envelope(matrix):
    # Eliminate x in |a+b*x+c*y| <= e with |x|, |y| <= 2.
    # A strip has the form |a+c*y| <= k+m*e. Zero slopes impose
    # only a feasibility condition already satisfied at/above start.
    strips = [(a,c,2*abs(b),Q(1)) for a,b,c in matrix]
    for (a,b,c),(u,v,w) in combinations(matrix,2):
        strips.append((v*a-b*u,v*c-b*w,Q(0),abs(b)+abs(v)))
    edges = [(Q(-2),Q(2),Q(0))]
    for a,c,k,m in strips:
        if c:
            require(m>0,"Nonconstant strip needs positive slope")
            edges.append((-a/c-k/abs(c),-a/c+k/abs(c),m/abs(c)))
    return edges


def width_at(edges,e):
    return min(h+s*e for _,h,s in edges)-max(l-s*e for l,_,s in edges)


def critical(edges):
    lines = [(h-l,m+n,i,j) for (i,(l,_,m)),(j,(_,h,n)) in product(enumerate(edges),repeat=2)]
    require(all(m>0 or (m==0 and a>W) for a,m,_,_ in lines),"Wrong box bound")
    cuts = [((W-a)/m,i,j) for a,m,i,j in lines if m]
    if not cuts:
        return None,None
    t,i,j = max(cuts)
    require(all(a+m*t>=W for a,m,_,_ in lines) and width_at(edges,t)==W,"Bad critical cutoff")
    return t,[i,j]


def trial(g,f):
    center,left,right = g["probes"][:3]
    require(g["index"]==f["index"] and center["r"]==float(f["r"]),"Mismatched form")
    matrix = [tuple(map(Q,r[:3])) for r in center["controls"]]
    refs = [[Q(f[k][p-1]) for p in (37,41)] for k in ("first","second")]
    fits = all(max(map(abs,r))<=2 for r in refs)
    start = max(abs(a+b*x+c*y) for a,b,c in matrix for x,y in refs)
    rival = min(read(p["controls"],p["results"]["37+41"],2) for p in (left,right))
    edges = envelope(matrix)
    t,active = critical(edges)
    hi = None if t is None else min(t,rival)
    viable = fits and hi is not None and start<hi
    fixed = viable and start<THRESHOLD<=hi
    witness,wide = None,None
    if fits:
        points = vertices(matrix,start)
        wide = max(y for x,y in points)-min(y for x,y in points)
        require(wide==width_at(edges,start) and (wide<W)==(t is not None and start<t),
                "Independent vertex check failed")
        require(viable==(start<rival and wide<W),"Inconsistent cutoff test")
        if viable:
            # The upper endpoint itself is legal. Rival rejection and
            # the price bound are both weak, reference inclusion is strict.
            l,h,_,_ = target(matrix,hi)
            estimate = (l+h)/2
            require(start<hi<=rival and h-l==width_at(edges,hi)<=W and
                    all(abs(y-estimate)<=ACC for _,y in refs),"No joint witness")
            witness = dict(cutoff=str(hi),estimate=str(estimate),interval=[str(l),str(h)])
    return dict(band=g["band"],packet=g["packet"],index=g["index"],in_box=fits,start=str(start),
                rival=str(rival),critical=None if t is None else str(t),active=active,
                width=None if wide is None else str(wide),location=fits and start<rival,viable=viable,
                fixed=fixed,witness=witness,barriers=[k for k,v in (
                    ("box",not fits),("rival",start>=rival),("width",t is None or start>=t)) if v])


def summary(rows):
    n = len(rows)
    eligible = [r for r in rows if r["viable"]]
    lo = max(Q(r["start"]) for r in rows)
    hi = min((Q(r["witness"]["cutoff"]) for r in eligible),default=None)
    same = len(eligible)==n and lo<hi
    widths = [Q(r["width"]) for r in rows if r["width"] is not None]
    fixed = sum(r["fixed"] for r in rows)
    return dict(n=n,location=sum(r["location"] for r in rows),joint=len(eligible),fixed=fixed,
                shared=same,median_width=str(median(widths)) if widths else None,
                tests=dict(location=all(r["location"] for r in rows),fraction=n<=3*len(eligible)<=2*n,
                           more=len(eligible)>fixed,no_common=not same))


def study(args):
    archived = args.stage=="archive"
    bands = tuple(BANDS) if archived else (LOW,)
    name = "t220_gauge.json" if archived else path("gauge.json")
    inputs = [f"t{b}_{k}.json" for b in bands for k in ("eleven","catalogue")]
    for n in ("CUTOFF222.md",name,*inputs):
        prior.frozen(n)
    src = exact_pins(*prior.COMMON,*SRC,name,*inputs)
    forms = {b:align(raw(f"t{b}_catalogue.json")["forms"],raw(f"t{b}_eleven.json")["packets"],11)
             for b in bands}
    rows = raw(name)["rows"]
    require([(r["band"],r["packet"]) for r in rows]==[(b,i) for b in bands for i in range(len(forms[b]))],
            "Lost or repeated packets")
    out = [trial(r,forms[r["band"]][r["packet"]]) for r in (rows if args.write else reversed(rows))]
    if not args.write:
        out.reverse()
    info = summary(out)
    print(args.stage,info)
    prior.finish(("archive" if archived else "cutoff")+".json",src,args.write,rows=out,summary=info,
                 scope="Existence with supplied paired catalogue values at one location. No blind credit.")


def verify(args):
    from order212 import engine
    from theory194 import proof
    from verify188 import find_lean_binary
    from prove210 import le
    from cover210 import proof as arithmetic
    prior.committed(*SEALED,"archive","cutoff","local")
    src = prior.pins(*SRC,*VER,"archive.json","cutoff.json","local.json")
    start = engine()
    ver = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in ver,"Lean pin")
    laws = {"CutoffWindow":proof("CutoffWindow",LAWS),
            "BoundedFit":proof("BoundedFit",("term","linear","noise","bound","optimal")),
            "FreeAxis":proof("FreeAxis",("segment","free","price"))}
    clauses = []
    for r in prior.check("cutoff.json")["rows"]:
        a,b = Q(r["start"]),Q(r["rival"])
        if r["in_box"]:
            w = Q(r["width"])
            clauses.extend([le(a,b,True) if a<b else le(b,a),le(w,W,True) if w<W else le(W,w)])
        if r["viable"]:
            t = Q(r["witness"]["cutoff"])
            l,h = map(Q,r["witness"]["interval"])
            clauses.extend([le(a,t,True),le(t,b),le(h-l,W)])
    clauses.extend(prior.check("local.json")["clauses"])
    clauses.sort()
    certs = [arithmetic({"cut"+str(i):clauses[i:i+40] for i in range(j,min(j+600,len(clauses)),40)})
             for j in range(0,len(clauses),600)]
    require(sum(sum(v["counts"].values()) for v in certs)==len(clauses) and start==engine(),"Proof inventory")
    print("Lean",len(clauses),"comparisons",list(laws))
    prior.finish("window.json",src,args.write,laws=laws,version=ver,engine=start,arithmetic=certs,
                 comparisons=len(clauses),scope="Conditional interval laws and supplied rational comparisons. "
                 "Python constructs the model, eliminates variables and verifies the data and extrema.")


if __name__=="__main__":
    args = options(__doc__,("archive","study","verify"))
    with route():
        (verify if args.stage=="verify" else study)(args)
