"""Check the even-to-odd transform with exact rational endpoints.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify280.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover the odd line from the even Fourier data and test exact rank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: resolves coefficient ratios at fixed spectral windows
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
import json
from math import isqrt
from pathlib import Path

from infer279 import check, pin, save, S

PR = (2+1j,3+2j,4+1j)
A,B,C = PR
NEW = [f"partner280_{i}.json" for i in range(3)]
ODD = ["first272","trials271"]
PROOF = ["wall270","wall271","simple270","tight271","field270","field271"]
FILES = NEW+[k+".json" for k in ODD+PROOF+["score279"]]+["verify280.py"]
UNIT = (Q(1),Q(1))
ZERO = (Q(0),Q(0))


def load(k):
    return json.loads(Path(k+".json").read_bytes())


def xy(z):
    return int(z.real),int(z.imag)


def key(z):
    return "%d,%d"%xy(z)


def norm(z):
    u,v = xy(z)
    return u*u+v*v


def modes(n):
    return [complex(u,v) for u in range(2,isqrt(n)+1)
            for v in range(1,u) if u*u+v*v<=n]


def prime(z):
    n = norm(z)
    return all(n%k for k in range(2,isqrt(n)+1))


def add(a,b):
    return a[0]+b[0],a[1]+b[1]


def sub(a,b):
    return a[0]-b[1],a[1]-b[0]


def times(a,b):
    v = [x*y for x in a for y in b]
    return min(v),max(v)


def mul(k,a):
    return times((k,k),a)


def sign(a):
    return 1 if a[0]>0 else -1 if a[1]<0 else 0


def ratio(a,b):
    return times(a,(1/b[1],1/b[0])) if sign(b) else None


def meets(a,b):
    return a is not None and b is not None and max(a[0],b[0])<=min(a[1],b[1])


def holds(a,x):
    return a is not None and a[0]<=x<=a[1]


def encode(a):
    return None if a is None else list(map(str,a))


def coefficient(z,even):
    return even[tuple(sorted(map(abs,xy(z)),reverse=True))]


def difference(get,p,m,correct=True):
    def apply(q):
        upper = get(q*m)
        div = m*q.conjugate()
        if correct and all(x%norm(q)==0 for x in xy(div)):
            return add(upper,get(div/norm(q)))
        return upper
    return sub(apply(p),apply(p.conjugate()))


def panel():
    rows = {}
    for j,f in enumerate(NEW):
        d = json.loads(Path(f).read_bytes())
        check(d["cap"]==150 and d["scale"]==S and len(d["targets"])==110,"envelope")
        check(all(pin(k)==v for k,v in d["inputs"].items()),"inversion source")
        check([r["id"] for r in d["rows"]]==list(range(j,76,3)),"shard")
        for r in d["rows"]:
            even = {(1,0):UNIT}
            for m,(lo,hi) in zip(d["targets"],r["coeff"],strict=True):
                check(lo<=hi and tuple(m) not in even,"interval")
                even[tuple(m)] = Q(lo,S),Q(hi,S)
            rows[r["id"]] = r,even
    check(sorted(rows)==list(range(76)),"coverage")
    return rows


def windows():
    result = []
    for n,label in [(270,"simple270"),(271,"tight271")]:
        wall = load("wall"+str(n))["rows"]
        field = load("field"+str(n))["rows"]
        simple = load(label)["rows"]
        data = load("field270" if n==270 else "tight271")
        for w,t,s,o in zip(wall,field,simple,data["rows"],strict=True):
            check(w["seed"]==t["seed"]==s["seed"]==o["seed"],"window")
            check(w["inside"] and s["simple"] and 0<t["ratio"]<=109,"premises")
            check(9*t["ratio"]**2<5*150**2,"partner bound")
            result.append((w["seed"],tuple(Q(x,data["unit"]) for x in o["mode13"])))
    check(len(result)==12,"enclosed rows")
    return result


def line(even):
    def get(z):
        return coefficient(z,even)
    return {p:{m:difference(get,p,m) for m in modes(625//norm(p))} for p in PR}


def fourth(even,H):
    # Evaluate P^4 at the unit twice, once through the full recurrence.
    def rec(k,z):
        if k==0:
            return coefficient(z,even)
        if k%2 and (not z.real or not z.imag or abs(z.real)==abs(z.imag)):
            return ZERO
        return difference(lambda w:rec(k-1,w),A,z)
    def c(z):
        return coefficient(z,even)
    m2 = mul(2,H[A][A])
    check(m2==rec(2,1+0j),"second moment")
    m4 = mul(10,UNIT)
    for k,z in [(2,A**4),(-8,A**3*A.conjugate()),(6,25),(18,A**2),(-16,5)]:
        m4 = add(m4,mul(k,c(z)))
    check(m4==rec(4,1+0j),"fourth moment")
    sq = times(m2,m2)
    return dict(second=encode(m2),fourth=encode(m4),projected_unit=encode(ratio(sq,m4)),
                partner_test=meets(m4,sq))


def grade(i,row,even,known,odd,sham,previous):
    h = line(even)
    check(all(h[p][q]==h[q][p] for p,q in combinations(PR,2)),"symmetry")
    ratios = {p:{m:ratio(z,d[A]) for m,z in d.items()} for p,d in h.items()}
    scores = {}
    for p,d in ratios.items():
        total = Counter()
        bad = []
        for m,x in d.items():
            if m==A:
                continue
            ok = holds(x,odd[m])
            if not ok:
                bad.append(key(m))
            total["columns"] += 1
            total["fit"] += ok
            total["sham"] += holds(x,sham[m])
            total["unavailable"] += x is None
            total["straddles"] += x is not None and not sign(x)
            total["signed"] += x is not None and sign(x)!=0 and x[0]*odd[m]>0
            total["composite"] += not prime(m)
            total["composite_fit"] += not prime(m) and ok
            if any(all(k%norm(q)==0 for k in xy(m*q.conjugate())) for q in (p,p.conjugate())):
                bare = difference(lambda w:coefficient(w,even),p,m,False)
                total["divisible"] += 1
                total["divisible_fit"] += ok
                total["omitted_fit"] += holds(ratio(bare,h[p][A]),odd[m])
        scores[key(p)] = dict(counts=dict(total),miss=bad,
                             normalized={key(m):encode(x) for m,x in d.items()})
    common = Counter()
    for p,q in combinations(PR,2):
        for m in set(h[p])&set(h[q]):
            if m!=A:
                common["columns"] += 1
                common["overlap"] += meets(ratios[p][m],ratios[q][m])
    minors = []
    for p,q in combinations(PR,2):
        for u,v in combinations(PR,2):
            minors.append(sub(times(h[p][u],h[q][v]),times(h[q][u],h[p][v])))
    common["minors"] = len(minors)
    common["zero_possible"] = sum(not sign(t) for t in minors)
    for (p,q),name in zip(combinations(PR,2),("ab","ac","bc"),strict=True):
        common["relative"] += sign(h[p][q])!=0 and sign(h[p][q])==previous["relative"][name]["sign"]
    proof = None
    if i<len(known):
        seed,b = known[i]
        check(row["seed"]==seed,"enclosure ID")
        proof = dict(odd=encode(b),agreement=[meets(ratios[p][B],b) for p in PR],
                     old_width=str(b[1]-b[0]))
    return dict(id=i,anchor=[encode(h[p][A]) for p in PR],scores=scores,proof=proof,
                common=dict(common),fourth=fourth(even,h))

def summarize(rows):
    total = {}
    for p in PR:
        c = Counter()
        for r in rows:
            c.update(r["scores"][key(p)]["counts"])
        total[key(p)] = dict(c)
    joint = Counter()
    for r in rows:
        joint.update(r["common"])
    enclosed = [r for r in rows if r["proof"]]
    contractions = []
    for r in enclosed:
        v = r["scores"][key(A)]["normalized"][key(B)]
        if v is not None:
            contractions.append(float(Q(r["proof"]["old_width"])/(Q(v[1])-Q(v[0]))))
    return dict(levels=len(rows),counts=total,common=dict(joint),
                old_agreement=[sum(r["proof"]["agreement"][j] for r in enclosed) for j in range(3)],
                width_ratios=contractions,using_nonzero=[sum(sign(tuple(map(Q,r["anchor"][j])))!=0
                                                            for r in rows) for j in range(3)],
                fourth_compatible=sum(r["fourth"]["partner_test"] for r in rows),
                projectable=sum(r["fourth"]["projected_unit"] is not None for r in rows))


def adversary():
    # Coordinates (even, odd) in each of two orthogonal blocks.
    # Reflection fixes the first entry of each block. The coefficient
    # functional at the unit adds the even entries.
    def d(v,w):
        x,y,z,t = v
        a,b = w
        return (a*y,a*x,b*t,b*z)
    def unit(v):
        return v[0]+v[2]
    def apply(v,gen):
        return [[unit(d(d(v,p),q))/2 for q in gen] for p in gen]
    def det(M):
        return M[0][0]*M[1][1]-M[0][1]*M[1][0]
    pure = (Q(1),0,0,0)
    mix = (Q(1,3),0,Q(2,3),0)
    silent = [(2,0),(-1,0)]
    active = [(2,1),(-1,1)]
    base = apply(pure,silent)
    blurred = apply(mix,silent)
    extra = apply(mix,active)
    check(det(base)==det(blurred)==0 and det(extra)>0,"multiplicity")
    check(all(u[0]/base[0][0]==v[0]/blurred[0][0] for u,v in zip(base,blurred)),"ratios")
    x = d(d(mix,silent[0]),silent[0])
    y = d(d(x,silent[0]),silent[0])
    check(tuple(a/unit(x) for a in x)==pure and unit(x)**2/unit(y)==Q(1,3),"projection")
    return dict(pure=str(base),mixed=str(blurred),extra=str(extra),det=str(det(extra)),
                visible_unit=str(unit(x)**2/unit(y)))


def run():
    roots = panel()
    known = windows()
    old = load("score279")["rows"]
    trials = sum((load(k)["rows"] for k in ODD),[])
    check(len(old)==len(trials)==76,"lineage")
    data = [dict(zip(modes(23**2),map(Q,r["coefficients"]),strict=True)) for r in trials]
    rows = []
    for i,t in enumerate(trials):
        r,even = roots[i]
        check(t["id"]==old[i]["id"]==i and t["seed"]==r["seed"] and data[i][A]==1,"binding")
        rows.append(grade(i,r,even,known,data[i],data[(i+1)%76],old[i]))
    return dict(inputs={f:pin(f) for f in FILES},equations=sum(r["equations"] for r,_ in roots.values()),
                all=summarize(rows),enclosed=summarize(rows[:12]),control=adversary(),rows=rows)


if __name__=="__main__":
    out = run()
    print(json.dumps({k:v for k,v in out.items() if k not in ("rows","inputs")}))
    save("score280.json",out)
