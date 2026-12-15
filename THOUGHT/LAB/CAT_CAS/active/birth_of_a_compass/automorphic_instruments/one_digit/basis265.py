"""Pack the active equations and record every literal fallback.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh basis265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction
from math import comb
from codec265 import width,solve,objective,Family
from pick264 import put
from prices264 import D,C,CAP,E,UNIT,ball,bounds
from grade254 import load,check
from peel227 import mode,save,encoded,need,digest,lock

SRC = tuple("""
BASIS265.md basis265.py codec265.py pick264.py angle264.json angle264.py
swap265.json sites262.py prices264.py grade254.py peel227.py
""".split())


def rank(n,x):
    k = len(x)
    b = width(n,k)
    low = value = 0
    for i in x:
        for j in range(low,i):
            value += comb(n-j-1,k-1)
        low = i+1
        k -= 1
    return put(value,b) if b else ""


def errors(m,ids,c,w):
    q = [(m.bank[j],t) for j,t in zip(ids,w,strict=True) if t]
    err = [abs(v-sum(a[i]*t for a,t in q)/D) for i,v in enumerate(c)]
    width = (sum(err)+ball(CAP*Fraction(sum(map(abs,w)),D)))*ball(E)*C
    return err,bounds(width,UNIT)[1]


def price(m,ids,c,w):
    src,prior = errors(m,ids,c,w)
    sites = [i for i,t in enumerate(w) if t]
    k = len(sites)
    coords = sorted(sorted(range(len(c)),key=lambda i:(float(src[i]),i))[:k-1])
    case = dict(size=k,prior=prior)
    try:
        new = solve(m,ids,c,sites,coords)
        _,cost = errors(m,ids,c,new)
        case["reconstructed"] = cost
        if cost<=prior:
            return "1"+put(k,7)+rank(len(ids),sites)+rank(139,coords),new,case
        case["reason"] = "Wider"
    except (ValueError,ArithmeticError) as exc:
        case["reason"] = str(exc)
    bitmap = "".join("1" if t else "0" for t in w)
    return "0"+bitmap+"".join(put(t,40,True) for t in w if t),w,case


def send(z):
    check(z["inputs"])
    p = z["selected"]
    ids = p["ids"]
    m = Family()
    m.extend(ids)
    time = put(len(ids),9)+"".join(put(i,14) for i in ids)
    ex = p["extra"]
    proof = put(len(ex),4)+"".join(put(k,8) for k,w in ex)
    rows,records = [],[]
    for c,w in zip(m.targets+[objective(m.f,k) for k,w in ex],
                   p["rows"]+[w for k,w in ex],strict=True):
        word,v,a = price(m,ids,c,w)
        proof += word
        rows.append(v)
        records.append(dict(**a,bits=len(word),compressed=word[0]=="1"))
    print(len(ids),len(time),len(proof),[r.get("reason","ok") for r in records],flush=True)
    return dict(time=time,proof=proof,rows=digest(encoded(rows)),trace=records)


if __name__=="__main__":
    write = mode()
    pins = {k:digest(lock(k)) for k in SRC}
    save("basis265.json",encoded(dict(inputs=pins,packets=[
        send(load(k+".json")) for k in ("angle264","swap265")])),write)
