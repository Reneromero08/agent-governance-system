"""Audit all selected witnesses with elementary scalar arithmetic.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from collections import Counter
from math import isqrt
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent


def require(ok):
    if not ok:
        raise ArithmeticError("invalid certificate")


def catalogue():
    for n in range(1,16385):
        d = n if n%4 == 3 else 4*n
        if 8192 < d <= 16384 and all(n%(k*k) for k in range(2,isqrt(n)+1)):
            yield d


def principal(d,p):
    # Root of x^2 + bxy + cy^2 = p for each positive y, b=0 or 1.
    b, c = d%2, (d+d%2)//4
    hits = []
    for y in range(1,isqrt(4*p//d)+1):
        x = (isqrt(4*p-d*y*y)-b*y)//2
        for u in (x,-x-b*y):
            if u*u+b*u*y+c*y*y == p:
                hits.append((u,y))
    return hits


def audit(rows,key):
    fields = sorted(catalogue())
    require([r["d"] for r in rows] == fields)
    primes = {p for row in rows for p in row["code"]+row["natural"]}
    for p in primes:
        require(16384 < p <= 1048576 and all(p%k for k in range(2,isqrt(p)+1)))
    targets = {t for t,_ in key["pairs"]}
    details = {}
    for name in ("code","natural"):
        witnesses = []
        sizes, used = [], set()
        total_tests, directed, shortened = 0,0,0
        for row in rows:
            t = row["d"]
            live = [d for d in fields if d != t]
            seq = row[name]
            sizes.append(len(seq))
            used.update(seq)
            for index,p in enumerate(seq):
                require(p <= row["cap"] and len(set(principal(t,p))) == 2)
                before = len(live)
                require(before > 0)
                if index == len(seq)-1:
                    shortened += len(live)
                    if t in targets or not witnesses:
                        witnesses.append(dict(target=t, before=len(live), rival=live[0],
                                              withheld=p, roots=principal(t,p)))
                total_tests += before
                # Euler's criterion at p, independent of the compiler's
                # prime-factor reciprocity table. No p divides d.
                live = [d for d in live if pow(p-d,(p-1)//2,p) == 1]
                require(len(live) < before)
                directed += before-len(live)
                if name == "code":
                    require(row["left"][index] == len(live))
            require(live == row["missing"])
        details[name] = dict(histogram=sorted(Counter(sizes).items()),length=sum(sizes),
                             largest=max(used), addresses=len(used),
                             unresolved_before_last=shortened, examples=witnesses,
                             direct_symbols=total_tests,directed=directed,
                             possible=len(fields)*(len(fields)-1))
    require(key["addresses"] == details["code"]["addresses"])
    # 4p=z^2+35y^2 implies p is a nonzero square mod 7 for p>35.
    # Supplement this proof with actual principal primes from the same menu.
    example = sorted(p for p in primes if principal(35,p))
    require(bool(example) and all(pow(p-7,(p-1)//2,p)==1 for p in example))
    return dict(fields=len(fields), controls=details, checked_primes=len(primes),
                nested=dict(principal=len(example), first=example[0], inert=0))


if __name__ == "__main__":
    rows = json.loads((HERE/"bank.json").read_text())["rows"]
    key = json.loads((HERE/"key.json").read_text())
    data = audit(rows,key)
    path = HERE/"independent.json"
    serial = json.dumps(data,indent=2)+"\n"
    if sys.argv[1:]==["--record"]:
        with path.open("x") as f:
            f.write(serial)
    elif sys.argv[1:]!=["--check"] or path.read_text()!=serial:
        raise ValueError("independent audit drift")
    print(data["fields"],data["controls"]["code"]["directed"],data["nested"])
