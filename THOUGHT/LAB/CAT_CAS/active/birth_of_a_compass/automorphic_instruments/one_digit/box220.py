"""Find the exact bounded reflection error and a single certificate for every positive optimum.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh box220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations, product
from math import gcd

from band220 import check, committed, finish, options, pins, require
from rank220 import invert, dot

SRC = ("box220.py","rank220.py","rank.json")
K = (1,6)


def det4(a,b,c,d):
    # The six complementary 2 by 2 minors of the first and last pairs.
    def pairs(x,y):
        s,t,u,v = x
        p,q,r,h = y
        return s*q-t*p,s*r-u*p,s*h-v*p,t*r-u*q,t*h-v*q,u*h-v*r
    f,g,h,i,j,k = pairs(a,b)
    l,m,n,o,p,q = pairs(c,d)
    return f*q-g*p+h*o+i*n-j*m+k*l


def normals(generators):
    for basis in combinations(generators,4):
        vec = [(-1)**j*det4(*(v[:j]+v[j+1:] for v in basis)) for j in range(5)]
        if any(vec):
            yield vec


def dual(y,cols,units):
    # For any w, |w.y| <= 2 sum_j |w.B_j| + rho sum_i |w_i|.
    # Look for a lower bound at a normal to four generators.
    num,den,w = 0,1,[0]*5
    for v in normals(cols+units):
        a = abs(dot(v,y))-2*sum(abs(dot(v,c)) for c in cols)
        b = sum(map(abs,v))
        if num*b>a*den or a<=0:
            continue
        if num*b==a*den:
            continue
        g = gcd(*v)*(1 if dot(v,y)>0 else -1)
        num,den,w = a,b,[x//g for x in v]
    return Q(num,den),w


def primal(y,cols,units,delta,w):
    # Represent y as B z + e. Coefficients with nonzero dot products
    # are forced by equality in the dual bound. Recover the rest by
    # solving a small rational system, including degenerate faces.
    g = cols+units
    limits = [Q(2)]*len(cols)+[delta]*len(units)
    dots = [dot(w,col) for col in g]
    free = [j for j,t in enumerate(dots) if not t and limits[j]]
    dim = min(4 if any(w) else 5,len(free))
    for basis in combinations(free,dim):
        extra = [j for j in free if j not in basis]
        for ix in combinations(range(5),dim):
            mat = [[Q(g[j][i]) for j in basis] for i in ix]
            inv = invert(mat)
            if inv is None:
                continue
            for signs in product((-1,1),repeat=len(extra)):
                z = [d if a>=0 else -d for a,d in zip(dots,limits,strict=True)]
                for j,s in zip(extra,signs,strict=True):
                    z[j] *= s
                for j in basis:
                    z[j] = Q(0)
                rhs = [y[i]-dot(z,[c[i] for c in g]) for i in ix]
                for j,a in zip(basis,inv,strict=True):
                    z[j] = dot(a,rhs)
                if any(abs(z[j])>limits[j] for j in basis):
                    continue
                if all(dot(z,row)==r for row,r in zip(zip(*g,strict=True),y,strict=True)):
                    return [-t for t in z[:len(cols)]]
            break
    raise ValueError("No primal witness for proposed lower bound")


def verify(controls,k,certificate):
    y,*cols = [list(map(Q,c)) for c in zip(*(r[:k+1] for r in controls[:5]),strict=True)]
    w = certificate["normal"]
    x = list(map(Q,certificate["weights"]))
    scale = max(map(abs,y))
    gap = Q(certificate["relative"])*scale
    require(scale>0 and all(abs(t)<=2 for t in x),"Bad box")
    residual = [a+dot(x,row) for a,row in zip(y,zip(*cols,strict=True),strict=True)]
    require(gap==max(map(abs,residual)),"Upper bound missing")
    require((gap==0 or any(w)) and
            dot(w,y)==gap*sum(map(abs,w))+2*sum(abs(dot(w,c)) for c in cols),"Lower bound missing")
    return gap/scale


def solve(controls,k):
    data = [[Q(x) for x in r[:k+1]] for r in controls[:5]]
    scale = max(x.denominator for r in data for x in r)
    require(all(scale%x.denominator==0 for r in data for x in r),"Expected dyadic entries")
    y,*cols = [[int(v*scale) for v in c] for c in zip(*data,strict=True)]
    units = [[int(i==j) for i in range(5)] for j in range(5)]
    delta,w = dual(y,cols,units)
    x = primal(y,cols,units,delta,w)
    norm = max(map(abs,y))
    one = max([0]+[abs(a)-2*sum(map(abs,r)) for a,r in zip(y,zip(*cols,strict=True),strict=True)])
    require(norm>0 and delta>=one,"Dominance")
    out = dict(normal=w,relative=str(delta/norm),single=str(Q(one,norm)),weights=list(map(str,x)))
    verify(controls,k,out)
    return out


def summary(rows,k):
    result = {}
    for field in ("relative","single"):
        vals = [[Q(t[str(k)][field]) for t in r["trials"]] for r in rows]
        centers = [t[3] for t in vals]
        others = [min(t[:3]+t[4:]) for t in vals]
        result[field] = dict(zero=sum(x==0 for t in vals for x in t),
            center_wins=sum(a<b for a,b in zip(centers,others,strict=True)),
            ties=sum(a==b for a,b in zip(centers,others,strict=True)),
            worst_center=str(max(centers)),best_decoy=str(min(others)),
            common_threshold=max(centers)<min(others))
    return result


def run(write):
    committed("rank")
    src = pins(*SRC)
    data = check("rank.json")
    rows = []
    for row in data["rows"] if write else reversed(data["rows"]):
        trials = [{str(k):solve(t["controls"],k) for k in K} for t in row["rows"]]
        rows.append(dict(packet=row["packet"],trials=trials))
    if not write:
        rows.reverse()
    stats = {str(k):summary(rows,k) for k in K}
    for k,v in stats.items():
        for field,s in v.items():
            print(k,field,s["zero"],s["center_wins"],s["ties"],
                  float(Q(s["worst_center"])),float(Q(s["best_decoy"])),s["common_threshold"])
    finish("box.json",src,write,summary=stats,rows=rows,
           scope="Retrospective on eight probes of the rounded five-row reflection matrix. "
                 "The center came from an earlier fitted location. Neither the probes nor "
                 "this relative error comparison are an independent global search.")


if __name__=="__main__":
    run(options(__doc__).write)
