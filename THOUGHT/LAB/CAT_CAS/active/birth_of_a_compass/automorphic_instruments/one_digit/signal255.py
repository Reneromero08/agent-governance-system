"""Transmit a completed plan at minimum fixed length with arbitrary level order and a shared histogram.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh signal255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from math import comb, factorial
from pathlib import Path
from random import Random
from grade255 import load
from peel227 import mode, need, lock, encoded, digest, save


def ways(hist):
    k = factorial(sum(hist))
    for v in hist:
        k //= factorial(v)
    return k


def rank(seq,hist):
    residual = list(hist)
    index = 0
    for x in seq:
        for y in range(x):
            if residual[y]:
                residual[y] -= 1
                index += ways(residual)
                residual[y] += 1
        need(residual[x]>0,"Unexpected action")
        residual[x] -= 1
    need(not any(residual),"Incomplete")
    return index


def decode(index,hist):
    need(0<=index<ways(hist),"Invalid code")
    residual = list(hist)
    out = []
    for _ in range(sum(hist)):
        for i,n in enumerate(residual):
            if n:
                residual[i] -= 1
                size = ways(residual)
                if index<size:
                    out.append(i)
                    break
                index -= size
                residual[i] += 1
    need(index==0 and not any(residual),"Residual")
    return out


def audit(seq,classes):
    hist = [seq.count(x) for x in classes]
    v = [classes.index(x) for x in seq]
    k = ways(hist)
    width = (k-1).bit_length()
    index = rank(v,hist)
    need(decode(index,hist)==v,"Round trip")
    rng = Random(255)
    for r in [0,k-1]+[rng.randrange(k) for _ in range(512)]:
        need(rank(decode(r,hist),hist)==r,"Unrank")
    need(2**(width-1)<k<=2**width and k==comb(76,2)*comb(74,hist[0]),"Count")
    return dict(classes=classes,hist=hist,width=width,plans=k,code=format(index,f"0{width}b"))


if __name__=="__main__":
    write = mode()
    old = load("optimum255.json")["rule"]["minima"]
    new = [r["action"][1] for r in load("menu255.json")["rows"]]
    results = [audit(old,[1,5]),audit(new,[0,1,5])]
    print(results)
    pins = {f:digest(lock(f)) for f in ("optimum255.json","menu255.json")}
    pins["signal255.py"] = digest(Path(__file__).read_bytes())
    save("signal255.json",encoded(dict(inputs=pins,results=results)),write)
