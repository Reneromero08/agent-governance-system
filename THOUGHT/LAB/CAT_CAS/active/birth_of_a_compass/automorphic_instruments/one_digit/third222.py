"""Restore a missing coefficient at 43 and test joint coverage independently of projected width.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh third222.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations, product
from math import lcm
from statistics import median

from band222 import options, require, route, prior
from normal220 import read
from range220 import ACC
from score198 import align

DATA = ("gauge","local","cutoff","catalogue","eleven")
SRC = ("third222.py","THIRD222.md","gauge220.py","range220.py","local222.py","normal220.py",
       "score198.py",*(n+".json" for n in DATA))


def inequalities(mx,e):
    # b*x + c*y + d*z <= h. Positive integer scaling per constraint.
    rows = []
    for sign in (-1,1):
        for a,b,c,d in mx:
            v = (sign*b,sign*c,sign*d,e-sign*a)
            scale = lcm(*(q.denominator for q in v))
            rows.append(tuple(int(q*scale) for q in v))
        for j in range(3):
            rows.append(tuple(sign*int(k==j) for k in range(3))+(2,))
    return rows


def det(x,y,z):
    return (x[0]*(y[1]*z[2]-z[1]*y[2])+x[1]*(y[2]*z[0]-z[2]*y[0])+
            x[2]*(y[0]*z[1]-z[0]*y[1]))


def vertices(rows):
    out = set()
    for triple in combinations(rows,3):
        x,y,z,h = zip(*triple)
        den = det(x,y,z)
        if not den:
            continue
        u,v,w = det(h,y,z),det(x,h,z),det(x,y,h)
        if den<0:
            den,u,v,w = -den,-u,-v,-w
        if all(b*u+c*v+d*w<=r*den for b,c,d,r in rows):
            out.add((Q(u,den),Q(v,den),Q(w,den)))
    require(out,"No vertices")
    return sorted(out)


def eliminate(rows):
    pos = [r for r in rows if r[0]>0]
    neg = [r for r in rows if r[0]<0]
    out = [r[1:] for r in rows if not r[0]]
    for a,b in product(pos,neg):
        out.append(tuple(a[0]*v-b[0]*u for u,v in zip(a[1:],b[1:],strict=True)))
    return out


def projected(rows,j):
    ordered = [tuple(r[i] for i in range(3) if i!=j)+(r[j],r[-1]) for r in rows]
    final = eliminate(eliminate(ordered))
    require(all(u or v>=0 for u,v in final),"Empty projection")
    return max(Q(v,u) for u,v in final if u<0),min(Q(v,u) for u,v in final if u>0)


def residual(mx,w):
    x,y,z = w
    return max(abs(a+b*x+c*y+d*z) for a,b,c,d in mx)


def some_third(mx,x,y,e):
    if max(abs(x),abs(y))>2:
        return None
    l,h = Q(-2),Q(2)
    for a,b,c,d in mx:
        v = a+b*x+c*y
        if not d:
            if abs(v)>=e:
                return None
            continue
        u,w = sorted(((-e-v)/d,(e-v)/d))
        l,h = max(l,u),min(h,w)
    if l>=h:
        return None
    t = (l+h)/2
    require(residual(mx,(x,y,t))<e,"Not a strict continuation")
    return str(t)


def assess(mx,e,opt,refs,j,rows,points):
    l,h = projected(rows,j)
    require(l==min(v[j] for v in points) and h==max(v[j] for v in points),"Independent projection")
    width = h-l
    center = (l+h)/2
    out = dict(interval=[str(l),str(h)],width=str(width),narrow=width<=2*ACC,
               inside=all(l<=v[j]<=h for v in refs),
               midpoint=all(abs(center-v[j])<=ACC for v in refs),
               accurate=all(abs(opt[j]-v[j])<=ACC for v in refs))
    if width>2*ACC:
        alpha = (width+2*ACC)/(2*width)
        samples = []
        for z in (l,h):
            tip = next(t for t in points if t[j]==z)
            w = [p+alpha*(q-p) for p,q in zip(opt,tip,strict=True)]
            require(max(map(abs,w))<=2 and residual(mx,w)<e,"Strict witness")
            samples.append(list(map(str,w)))
        require(Q(samples[1][j])-Q(samples[0][j])>2*ACC,"Insufficient width")
        out["opposite"] = samples
    return out


def trial(g,rec,c,f,e):
    i = g["packet"]
    require(g["index"]==rec["index"]==c["index"]==f["index"] and
            i==rec["packet"]==c["packet"],"Wrong packet")
    p = g["probes"][:3]
    key = "37+41+43"
    scores = [read(q["controls"],q["results"][key],3) for q in p]
    mx = [tuple(map(Q,k)) for k in p[0]["controls"]]
    opt = tuple(map(Q,p[0]["results"][key]["weights"]))
    require(scores[0]==residual(mx,opt)<e,"Need a strict center for the closure")
    refs = [[Q(f[k][j-1]) for j in (37,41,43)] for k in ("first","second")]
    error = [residual(mx,w) for w in refs]
    included = all(max(map(abs,v))<=2 for v in refs) and max(error)<e
    free = [some_third(mx,x,y,e) for x,y,z in refs]
    restored = None not in free
    require(not included or restored,"Lost strict reference")
    rows = inequalities(mx,e)
    points = vertices(rows)
    t = [assess(mx,e,opt,refs,j,rows,points) for j in (1,2)]
    old = rec["projection"]
    l,h = map(Q,t[0]["interval"])
    v = old["weights"]["41"]
    require(l<=Q(v["lo"])<=Q(v["hi"])<=h and
            (not old["reference_fits"] or restored),"Non-nested regions")
    return dict(packet=i,index=f["index"],included=included,restored=restored,free=free,
                previous=old["reference_fits"],impossible=not c["viable"],scores=list(map(str,scores)),
                reference_error=list(map(str,error)),reject=min(scores[1:])>=e,
                joint=included and min(scores[1:])>=e and t[0]["narrow"],
                weights={"41":t[0],"43":t[1]},vertices=len(points))


def run(write):
    prior.committed(*DATA)
    prior.frozen("THIRD222.md")
    src = prior.pins(*SRC)
    d = {k:prior.check(k+".json") for k in DATA}
    e = Q(d["gauge"]["cutoff"])
    forms = align(d["catalogue"]["forms"],d["eleven"]["packets"],11)
    jobs = list(zip(d["gauge"]["rows"],d["local"]["rows"],d["cutoff"]["rows"],forms,strict=True))
    rows = [trial(*job,e) for job in (jobs if write else reversed(jobs))]
    if not write:
        rows.reverse()
    n = len(rows)
    totals = {k:sum(t[k] for t in rows) for k in ("previous","included","restored","reject","joint")}
    by = {}
    for k in ("41","43"):
        v = [t["weights"][k] for t in rows]
        by[k] = {a:sum(q[a] for q in v) for a in ("narrow","accurate","midpoint","inside")}
        by[k]["median_width"] = str(median(Q(q["width"]) for q in v))
    solved = [t["packet"] for t in rows if t["impossible"] and t["joint"]]
    info = dict(n=n,**totals,weights=by,solved=solved,
                tests=dict(inclusion=2*totals["included"]>n,precision=2*by["41"]["narrow"]>=n,
                           impossible=bool(solved),broad=2*by["43"]["narrow"]<n))
    print(info)
    prior.finish("third.json",src,write,rows=rows,summary=info,
                 scope="Diagnostic on existing local rows. Exact rational vertex enumeration and elimination. "
                 "Including both catalogue triples is separate from a flexible third coordinate.")


if __name__=="__main__":
    with route():
        run(options(__doc__).write)
