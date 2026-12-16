"""Expand the previous 80 spatial evaluations before any Hecke mixing.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify275.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize a robust measurement code from the unresolved records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: changed mixing of the same spatial inputs under bounded error
"""
import json
from itertools import combinations
from flint import arb, acb, ctx
from field273 import MODES, angular, base, down, up
from catalogue274 import vector, distance
from score274 import read_fields, combine, E
from peel227 import lock, need, mode, save, encoded

SCALE = 10**26


def addresses():
    u,v = base()
    # The public name is (base height, real, imaginary, residue).
    # Residue -1 represents the upper branch.
    for h in (7,8):
        for a,b in ((2,1),(3,2)):
            n = a*a+b*b
            t = arb(n).sqrt()
            for r in (b,-b):
                yield (h,a,r,-1), a*u-r*v, r*u+a*v, h*t
                for j in range(n):
                    yield (h,a,r,j), (a*(u+j)+r*v)/n, (a*v-r*(u+j))/n, h/t


def direct(row, sites):
    r = arb(row["r"])
    order = acb(0,r)
    gain = (arb.pi()*r/2).exp()
    coeff = [arb(x) for x in row["coefficients"]]
    radial = {}
    out = []
    for (h,a,b,j),t,angles in sites:
        total = arb(0)
        for (p,q),w,z in zip(MODES,coeff,angles,strict=True):
            m = p*p+q*q
            key = h,a,j<0,m
            if key not in radial:
                u = 2*arb.pi()*arb(m).sqrt()*t
                if u>240:
                    cap = t*gain*(-u).exp()*(arb.pi()/(2*u)).sqrt()
                    radial[key] = arb(0,cap.upper())
                else:
                    radial[key] = t*gain*acb(u).bessel_k(order).real
            total += radial[key]*z*w
        out.append(total)
    return out


def run():
    ctx.prec = 288
    ctx.threads = 1
    sites = [(key,h,[angular(a,b,u,v) for a,b in MODES]) for key,u,v,h in addresses()]
    names = [s[0] for s in sites]
    need(len(set(names))==len(sites)==80,"tap count")
    rows = [r for f in ("first272","trials271") for r in json.loads(lock(f+".json"))["rows"]]
    for first,small in zip(rows[:4],json.loads(lock("trial270.json"))["rows"],strict=True):
        need(first["seed"]==small["seed"] and
             [x for x,(a,b) in zip(first["coefficients"],MODES,strict=True) if a*a+b*b<=324]
             == small["coefficients"], "spectral identity")
        first["r"] = small["r"]
    original = read_fields()
    single = [vector(w) for w in original]
    need(len(rows)==len(original)==76, "archive count")
    pairs = []
    edges = 0
    for i,j in combinations(range(76),2):
        x = vector(combine(original[i],original[j]))
        gaps = [distance(p,x)-2*E for p in single]
        need(min(map(abs,gaps)) > 2, "tick ambiguity")
        if min(gaps)<0:
            pairs.append((i,j))
            edges += sum(g<0 for g in gaps)
    need(len(pairs)==719,"ties")
    data = []
    for i,row in enumerate(rows):
        need(i==row["id"],"archive order")
        vals = direct(row,sites)
        for k,h in enumerate((7,8)):
            for a,b in ((2,1),(3,2)):
                q = sum((1 if r>0 else -1)*v for (y,p,r,j),v in zip(names,vals,strict=True)
                        if (y,p)==(h,a))/arb(a*a+b*b).sqrt()
                old = original[i][k][a-2]
                need(q.overlaps(old) and abs(q-old)<arb(1)/10**30,"Hecke replay")
        words = [down(z*SCALE+arb(1)/2) for z in vals]
        need(all(abs(z*SCALE-w)<1 for z,w in zip(vals,words,strict=True)), "precision")
        data.append(words)
        if i in (0,11,75):
            print("Verified",4*(i+1),"prior signed responses",flush=True)
    print(len(pairs),"sums",edges,"old cross-class overlaps")
    return dict(scale=SCALE, taps=names, single=data, cases=pairs, old_edges=edges)


if __name__ == "__main__":
    create = mode()
    save("taps275.json",encoded(run()),create)
