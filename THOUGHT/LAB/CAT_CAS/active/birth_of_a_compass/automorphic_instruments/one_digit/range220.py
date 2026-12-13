"""Project the whole successful two-weight set onto 37 and 41 on each historical reference.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh range220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations
from statistics import median

from band220 import check, committed, finish, options, pins, require
from gauge220 import BANDS
from digitbase import check as previous
from score198 import align

SRC = ("range220.py","gauge220.py","box220.py","score198.py","gauge.json")
ACC = Q(3,100)


def restrict(lo,hi,a,b,e):
    if not b:
        require(abs(a)<=e,"Empty slice")
        return lo,hi
    u,v = sorted(((-e-a)/b,(e-a)/b))
    return max(lo,u),min(hi,v)


def target(controls,e):
    # Rows a + b*x + c*y. Project the closed set onto y, eliminating x.
    # Each individual x interval must meet [-2,2], and every two
    # intervals must intersect. The single-row test covers b=0 as well.
    lo,hi = Q(-2),Q(2)
    for a,b,c in controls:
        lo,hi = restrict(lo,hi,a,c,e+2*abs(b))
    slopes = []
    for (a,b,c),(u,v,w) in combinations(controls,2):
        lo,hi = restrict(lo,hi,v*a-b*u,v*c-b*w,e*(abs(v)+abs(b)))
        if b or v:
            slopes.append(abs(v*c-b*w)/(abs(v)+abs(b)))
    require(lo<=hi,"No passing two-weight choice")
    def witness(y):
        l,h = Q(-2),Q(2)
        for a,b,c in controls:
            l,h = restrict(l,h,a+c*y,b,e)
        x = (l+h)/2
        require(l<=h and abs(x)<=2 and all(abs(a+b*x+c*y)<=e for a,b,c in controls),
                "Unattained projected endpoint")
        return x
    points = [witness(y) for y in (lo,hi)]
    gain = max(slopes,default=Q(0))
    require((hi-lo)*gain<=2*e,"Projection width")
    return lo,hi,points,gain


def vertices(controls,e):
    # Independent check by intersecting all boundary lines in the plane.
    rows = [(b,c,e-a) for a,b,c in controls]+[(-b,-c,e+a) for a,b,c in controls]
    rows += [(Q(s),Q(t),Q(2)) for s,t in ((1,0),(0,1),(-1,0),(0,-1))]
    out = set()
    for (b,c,d),(v,w,h) in combinations(rows,2):
        det = b*w-c*v
        if not det:
            continue
        x,y = (d*w-c*h)/det,(b*h-d*v)/det
        if all(i*x+j*y<=k for i,j,k in rows):
            out.add((x,y))
    require(out,"No vertices")
    return out


def study(item,form,e):
    case = item["probes"][0]
    matrix = [tuple(map(Q,line[:3])) for line in case["controls"]]
    v = case["results"]["37+41"]
    require(Q(v["absolute"])<e and form["index"]==item["index"] and float(form["r"])==case["r"],
            "Need a strict interior residual at the reference")
    x,y = map(Q,v["weights"])
    require(max(abs(a+b*x+c*y) for a,b,c in matrix)==Q(v["absolute"]),"Local witness")
    points = vertices(matrix,e)
    refs = [[Q(form[k][p-1]) for p in (37,41)] for k in ("first","second")]
    actual = [max(abs(a+b*u+c*v) for a,b,c in matrix) for u,v in refs]
    out = {}
    for j,p in enumerate((37,41)):
        controls = matrix if j else [(a,c,b) for a,b,c in matrix]
        lo,hi,ends,h = target(controls,e)
        require(lo==min(t[j] for t in points) and hi==max(t[j] for t in points),"Vertex disagreement")
        center = (lo+hi)/2
        z = (x,y)[j]
        require(lo<=z<=hi,"Lost optimum")
        errors = [abs(z-q[j]) for q in refs]
        require(str(max(errors))==item["errors"]["37+41"][str(p)],"Weight comparison drift")
        out[str(p)] = dict(lo=str(lo),hi=str(hi),width=str(hi-lo),other=list(map(str,ends)),gain=str(h),
             inside=all(lo<=q[j]<=hi for q in refs),
             returned=max(errors)<=ACC,midpoint=max(abs(center-q[j]) for q in refs)<=ACC,
             center_guarantee=hi-lo<=2*ACC,fit_guarantee=max(z-lo,hi-z)<=ACC,
             all_near=all(abs(t-q[j])<=ACC for t in (lo,hi) for q in refs))
    return dict(packet=item["packet"],band=item["band"],index=item["index"],weights=out,
                reference_fits=all(z<e for z in actual),reference_error=list(map(str,actual)),
                vertices=len(points))


def summary(rows):
    out = {}
    for key in ("37","41"):
        values = [v["weights"][key] for v in rows]
        z = {k:sum(t[k] for t in values) for k in ("inside","returned","midpoint","center_guarantee",
             "fit_guarantee","all_near")}
        for k in ("width","gain"):
            v = [Q(t[k]) for t in values]
            z[k] = list(map(str,(min(v),median(v),max(v))))
        out[key] = z
    return dict(n=len(rows),both=sum(r["reference_fits"] for r in rows),stats=out)


def run(write):
    committed("gauge")
    src = pins(*SRC)
    history = check("gauge.json")
    e = Q(history["cutoff"])
    refs = {b:align(previous(f"t{b}_catalogue.json")["forms"],previous(f"t{b}_eleven.json")["packets"],11)
            for b in BANDS}
    jobs = history["rows"]
    rows = [study(item,refs[item["band"]][item["packet"]],e) for item in (jobs if write else reversed(jobs))]
    if not write:
        rows.reverse()
    table = {str(b):summary([t for t in rows if t["band"]==b]) for b in BANDS}
    totals = summary(rows)
    for b,d in [*table.items(),("all",totals)]:
        v = d["stats"]["41"]
        print(b,d["n"],d["both"],v["returned"],v["inside"],v["center_guarantee"],
              v["all_near"],float(Q(v["width"][1])),float(Q(v["gain"][1])))
    finish("range.json",src,write,rows=rows,bands=table,summary=totals,
           scope="Retrospective. Exact projections of the closure at the supplied reference parameter. "
                 "A strict witness makes every closed endpoint approximable by convex interpolation. "
                 "Guarantees about the true weight require it to be feasible in the truncated model.")


if __name__=="__main__":
    run(options(__doc__).write)
