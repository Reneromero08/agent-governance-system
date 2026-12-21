"""Choose sign programs from exact unit pilot responses, with no wave input.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh design282.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize a causal intervention from anonymous calibration responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: synthetic signed coefficient access with two phase switches
"""
from functools import lru_cache
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations,product
from math import gcd
from pathlib import Path
import json
import sys


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def pin(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def save(path,data):
    content = (json.dumps(data,sort_keys=True,indent=1)+"\n").encode("ascii")
    if sys.argv[1:]==["--write"]:
        with Path(path).open("xb") as f:
            f.write(content)
    else:
        check(sys.argv[1:]==["--check"],"mode")
    check(content==Path(path).read_bytes(),"replay")


def command(control,source,local):
    # Only the bench knows the circuit. Bits are changed simultaneously.
    return (-1 if control&1 else 1)*((-1 if control&2 else 1)*source+local)


def pilot():
    return [(command(i,1,0),command(i,0,1)) for i in range(4)]


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def det(x,y,z,u):
    return (y-x)*u[z]+(x-z)*u[y]+(z-y)*u[x]


@lru_cache(None)
def circuits(u):
    # Primitive row dependencies on the nuisance columns [1, time, u].
    n = len(u)
    found = set()
    for a,b,c in combinations(range(n),3):
        if det(a,b,c,u)==0:
            v = [0]*n
            v[a],v[b],v[c] = c-b,a-c,b-a
            found.add(tuple(v))
    for idx in combinations(range(n),4):
        v = [0]*n
        for k,i in enumerate(idx):
            v[i] = (-1)**k*det(*(j for j in idx if j!=i),u)
        if all(v[i] for i in idx):
            found.add(tuple(v))
    result = set()
    for v in found:
        scale = gcd(*v)
        if next(x for x in v if x)<0:
            scale = -scale
        z = tuple(x//scale for x in v)
        check(sum(z)==dot(z,range(n))==dot(z,u)==0,"annihilator")
        result.add(z)
    return sorted(result)


@lru_cache(None)
def layouts(n):
    return [(1<<i)|(1<<j) for i,j in combinations(range(n),2)]


def geometry(target,nuisance):
    n = len(target)
    out = []
    for z in circuits(nuisance):
        slope = dot(z,target)
        if slope:
            support = sum(1<<i for i,x in enumerate(z) if x)
            out.append((Q(abs(slope),sum(map(abs,z))),support,z,slope))
    out.sort(key=lambda r:(-r[0],r[2]))
    marked = []
    for bad in layouts(n):
        best = next((r for r in out if not r[1]&bad),None)
        if best is None:
            return Q(0),[]
        marked.append(best)
    if not marked:
        return Q(0),[]
    return min(v[0] for v in marked),[list(r[2]) for r in sorted(set(marked))]


def assess(table,seq,both):
    u,l = zip(*(table[k] for k in seq))
    a,local = geometry(l,u)
    b,source = geometry(u,l) if both and a else (a,[])
    return min(a,b),dict(local=local,source=source,local_margin=str(a),source_margin=str(b) if both else None)


def search(table,both=False,alphabet=range(4)):
    history = []
    for n in range(3,8):
        best = None
        feasible = count = 0
        for tail in product(alphabet,repeat=n-1):
            seq = (0,)+tail
            margin,info = assess(table,seq,both)
            count += 1
            if not margin:
                continue
            feasible += 1
            flips = sum((x^y).bit_count() for x,y in zip(seq,seq[1:]+(0,),strict=True))
            order = -margin,flips,seq
            if best is None or order<best[0]:
                best = order,info
        history.append([n,count,feasible])
        if best:
            (neg,flips,seq),info = best
            return dict(history=history,sequence=seq,margin=str(-neg),flips=flips,**info)
    return dict(history=history,sequence=None)


def run():
    table = pilot()
    out = dict(inputs={k:pin(k) for k in ("PLAN282.md","design282.py")},pilot=table,
               local=search(table),joint=search(table,True))
    out["restricted"] = [search(table,alphabet=a) for a in ((0,),(0,1),(0,2))]
    return out


if __name__=="__main__":
    d = run()
    save("frozen282.json",d)
    print(d)
