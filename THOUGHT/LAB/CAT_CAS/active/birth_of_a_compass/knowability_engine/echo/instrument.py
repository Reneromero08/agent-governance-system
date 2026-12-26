"""Select the experiment on arithmetic evidence, then read a packet alone.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: elementary class incidence and explicit observation promises.
VERIFICATION INPUTS: none. No companion outcome or wave labels.
"""
from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
PANEL = {151: 7, 167: 11, 191: 13, 251: 7, 311: 19, 383: 17}


def A(p):
    return 1 + Q(1, p**3)


def promise(h, p, q):
    M = Q(49, 16)
    S = M * (1+A(p)+Q(2, p*p)) * (1+A(q)+Q(2, q*q))
    floor = Q(16, h*h)**2 / ((p*q*h*M)**2 * S)
    t = Q(p*p, q*q)
    amplification = max(1, abs(A(q)-t*A(p))+t)
    bits = 0
    while 2 * amplification >= 2**bits * floor:
        bits += 1
    return floor, amplification, bits


def decide(h, p, q, bits, words):
    """Pure packet function. Values are integer dyadic numerators."""
    floor, amp, _ = promise(h, p, q)
    x, u, z, *external = [Q(k, 2**bits) for k in words]
    if len(external) > 1:
        raise ValueError("packet shape")
    radius = Q(1, 2**bits)
    if external:
        v, = external
    else:
        v = A(q)*x - Q(p*p, q*q)*(A(p)*x-u)
        radius *= amp
    if min(x, u, v, z) < 0 or x+u+v+z == 0:
        return "open"
    det = x*z-u*v
    if det < -radius*(x+u+v+z):
        return "outside"
    distance = abs(det)/(x+u+v+z)
    if distance > radius:
        return "multiple"
    return "one" if distance+radius < floor else "open"


def signs(h, step):
    # Compare cosine tones by distance on the cycle. No floating point.
    order = [min((step*j) % h, (-step*j) % h) for j in range(h//2+1)]
    return [(i, j) for i, j in combinations(range(len(order)), 2)
            if order[i] >= order[j]]


def design(d, h):
    sys.path.insert(0, str(HERE.parent/"conductor"))
    from bank import prime, forms, mass, count, check
    rows = forms(d)
    check(prime(d) and prime(h) and h == sum(map(mass, rows)), "class promise")
    probes = {}

    def column(n):
        if n not in probes:
            probes[n] = [count(g, n) for g in rows]
        return probes[n]

    def single(v):
        nz = [i for i, x in enumerate(v) if x]
        check(len(nz) <= 1 and min(v) >= 0, v)
        return nz[0] if nz else None

    loc = {r: single(column(r)) for r in range(3, 158)
           if prime(r) and d % r}
    p = next(r for r in loc if loc[r])
    wheel = [0]
    for k in range(1, h//2+1):
        top = column(p**k)
        old = column(p**(k-2)) if k >= 2 else [0]*len(rows)
        wheel.append(single([x-y for x, y in zip(top, old, strict=True)]))
    check(sorted(wheel) == list(range(len(rows))), "insufficient generator")
    indices = {r: wheel.index(i) if i is not None else None
               for r, i in loc.items() if r > p}
    errors = {r: signs(h, i or 0) for r, i in indices.items()}
    passing = [r for r in indices if not errors[r]]
    q = passing[0]
    inert = next(r for r, i in indices.items() if i is None)
    wrong = next(r for r, i in indices.items() if i and errors[r])
    floor, amp, bits = promise(h, p, q)
    return dict(d=d, h=h, p=p, q=q, pass_list=passing, wheel=wheel,
                next_prime=min(indices), next_split=next(r for r in indices if indices[r]),
                inert=inert, wrong=wrong, reversed_pair=errors[wrong][0],
                candidates=len(indices), counts=len(probes)*len(rows),
                largest=max(probes), lower=str(floor), amplification=str(amp),
                bits=bits)


def forecast():
    return json.loads(json.dumps([design(d, h) for d, h in PANEL.items()]))


if __name__ == "__main__":
    data = forecast()
    path = HERE/"forecast.json"
    if sys.argv[1:] == ["--seal"]:
        with path.open("x") as f:
            f.write(json.dumps(data, indent=2)+"\n")
    elif sys.argv[1:] != ["--check"] or data != json.loads(path.read_text()):
        raise ValueError("forecast drift")
    for entry in data:
        print(*(entry[k] for k in ("d", "h", "p", "q", "bits", "pass_list")))
