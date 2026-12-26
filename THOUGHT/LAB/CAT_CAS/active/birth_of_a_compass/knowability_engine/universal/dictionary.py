"""Class modes in the absolutely convergent region and a spatial walk.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from core import ROOT, require, emit, S
import sys
sys.path.insert(0, str(ROOT.parent/"menu"))
from common import forms, prime
from calibrate import row, word, quantum
from release import orbit
from independent import grid, theta, walk, R, ctx, catos, derivative, invert, box
ctx.prec = 920
ctx.threads = 1


def census():
    fields, skipped = [], []
    for d in range(1031,2048,8):
        if not prime(d):
            continue
        require(list(forms(d)) == grid(d), "independent forms")
        if orbit(d):
            fields.append(d)
        else:
            skipped.append(d)
        if len(fields) == 7:
            return fields, skipped
    raise ValueError("census exhausted")


def verify(w, value, rem):
    for v,n in zip((value.real,value.imag),w):
        require(abs(v*S-n)+rem*S < 1, "independent numerical check")


def build():
    ds, skipped = census()
    print("classes",ds,skipped,flush=True)
    oracle = catos(256)
    for d in ds:
        a = invert(derivative(oracle,d),range(1,257))
        counts = box(grid(d)[0],64)
        require(all(a[4*i-1] == counts.get(i,0) for i in range(1,65)), "principal")
    calls = pairs = 0
    gas, cycle = [], []
    for j in range(1,4):
        t = R(20*j)
        plain = [word(quantum(17,k,t)) for k in range(1,8)]
        for w,z in zip(plain,walk(17,j,6)[:7],strict=True):
            verify(w,z,0)
        cycle.append(plain)
        line = []
        for d in ds:
            c = orbit(d)
            require(abs(sum(c)-1)<R(2)**-150, "mass of character")
            v, n = row(d,t)
            calls += n
            w = word(sum(x*y for x,y in zip(c,v,strict=True)))
            u, tail, n = theta(d,j,6)
            pairs += n
            verify(w,sum(x*y for x,y in zip(c,u,strict=True)),tail*sum(map(abs,c)))
            line.append(w)
        gas.append(line)
        print("site",j,calls,pairs,flush=True)
    return dict(gas=gas,cycle=cycle,fields=ds,skipped=skipped,
                orders=[2*len(grid(d))-1 for d in ds],bessel=calls,
                gamma_pairs=pairs,catos_principal=64*len(ds),exponentials=3)


if __name__ == "__main__":
    emit("dictionary",build())
