"""Finite attempts to break the unbounded inverse. No parameter selection.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import json
from math import isqrt
from pathlib import Path
import sys
from inverse import family


def count(form,n):
    # Pull back by (x,y) -> (x+3y,y) or (x+y,x+2y), both determinant 1.
    a,b,c = form
    bound = isqrt(4*a*n//(4*a*c-b*b))
    ans = 0
    for y in range(-bound,bound+1):
        d = (b*y)**2 - 4*a*(c*y*y-n)
        t = isqrt(d)
        if t*t == d:
            for u in {t,-t}:
                ans += (u-b*y) % (2*a) == 0
    return ans


def instrument(key, shear):
    b,c = key
    form = (1,6+b,9+3*b+c) if shear else (1+b+c,2+3*b+4*c,1+2*b+4*c)
    units = count(form,1)
    def ask(n):
        v,r = divmod(count(form,n),units)
        if r:
            raise ArithmeticError(form)
        return v
    return ask


def require(x, note):
    if not x:
        raise ValueError(note)


def verify():
    # A single fixed theorem check. An upper limit belongs only to this tester.
    specimens = [(b,c) for c in range(1,257) for b in range(2)]
    specimens += [(b,c) for c in (511,1024,4096,10007) for b in (0,1)]
    seen = set()
    records = []
    for key in specimens:
        ask = instrument(key, key[1]>256)
        packets = []
        def stream():
            for n in range(1,40035,2):
                packets.append(ask(n))
                yield packets[-1]
        result = family(stream())
        require(result is not None, key)
        m, compatible, q, predictions = result
        require(key in compatible and family(packets[:-1]) is None, key)
        seen.add(compatible)
        if q is not None:
            require(ask(q)==predictions[compatible.index(key)] and
                    len(set(predictions))==2, key)
            other = instrument(compatible[1-compatible.index(key)], True)
            require(other(q)!=ask(q), key)
            for n in (m+4,m+6,m+14,2*m+1):
                require(ask(n)==other(n), (key,n))
        records.append(dict(key=key, first=m, candidates=compatible, odd_reads=len(packets),
                            query=q, prediction=predictions))
    # Negative control: m alone cannot separate these two neighboring classes.
    a,b = instrument((0,2),False), instrument((1,3),False)
    require(a(3)==b(3) and a(5)!=b(5), "second excess not necessary")
    return dict(forms=len(specimens), distinct_families=len(seen),
                paired_families=sum(len(s)==2 for s in seen),
                paired_inputs=sum(x["query"] is not None for x in records),
                two_step_witness=[[a(3),a(5)],[b(3),b(5)]],
                max_odd_reads=max(x["odd_reads"] for x in records),
                last_eight=records[-8:])


if __name__ == "__main__":
    d = verify()
    path = Path(__file__).with_name("inverse.json")
    if sys.argv[1:]==["--record"]:
        with path.open("x") as f:
            f.write(json.dumps(d,indent=2)+"\n")
    elif sys.argv[1:]==["--check"]:
        require(json.loads(path.read_text())==json.loads(json.dumps(d)), "drift")
    else:
        raise SystemExit("use --check or --record")
    print({k:v for k,v in d.items() if k != "last_eight"})
