"""Correct the first three reflected images on the norm-53 peak sampler.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh fold255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import ceil,factorial
from pathlib import Path

from observer255 import parts,P,U,NOISE,rows,discover
from transfer252 import angle,width,span,root,mul,add
from frontier255 import support
from peel227 import digest,encoded,lock,mode,save,need

C,SIN = angle((2,1),64)
D,E = angle((7,2),64)
C2 = 2*C*C-1
J = F(P,5)
A,B,L = F(P*P,5),J**2,5*P
GAIN = (F(5,A)**2,F(25,B)**2,F(J,L)**2)
STEPS = 6


def multisets(t):
    atoms = sorted({F(a*a+b*b,5) for a in range(2,69) for b in range(1,a)
                    if 5<a*a+b*b<=4624})
    def walk(y,start):
        if y==1:
            yield ()
        for i in range(start,len(atoms)):
            x = atoms[i]
            if x>y:
                return
            remain = y/x
            if remain==1 or remain in valid:
                for z in walk(remain,i):
                    yield (x,)+z
    valid = set(support())
    return list(walk(t,0))


def algebra():
    # Enumerate the actual multiplicative support, not additive powers.
    paths = {x:multisets(x) for x in (5,25,J,P,A,B,L)}
    count = 0
    for a,b,u,v in product(range(-2,3),repeat=4):
        if a==b:
            continue
        def sine(x,y):
            return (x-y)/(SIN*(a-b))
        def joined(x,y,si,co):
            return sine(x*u,y*v)*(si*D+co*E) + sine(x*v,y*u)*(si*D-co*E)
        # Full local odd coefficients before the logarithm. The term
        # at ratio 25 is the anchor cube, including both inner factors.
        f = {5:sine(a*a-1,b*b-1)*2*SIN*C,
             25:sine(a**3-2*a,b**3-2*b)*SIN*(4*C*C-1)+
                sine((a*a-1)*b,(b*b-1)*a)*SIN,
             J:sine(u,v)*E,P:joined(a,b,SIN,C),
             A:sine(u*u-1,v*v-1)*2*E*D,
             L:joined(a*a-1,b*b-1,2*SIN*C,C2)+a*b*sine(u,v)*E}
        def logpart(r):
            z = F(0)
            for seq in paths[r]:
                coeff = F((-1)**(len(seq)+1)*factorial(len(seq)-1))
                for n in Counter(seq).values():
                    coeff /= factorial(n)
                for x in seq:
                    coeff *= f[x]
                z += coeff
            return z
        s,q,h,g = a+b,a*a+b*b,logpart(J),logpart(P)
        need(logpart(5)==2*C*s and logpart(25)==C2*q+3-8*C*C,"Moment algebra")
        need(g==D*(u+v)-C*s*h,"Sum rule")
        need([logpart(r) for r in (A,B,L)]==
             [h*(g+2*C*s*h),-h*h/2,h*(a*b+4*C*C-1)],"Image rule")
        count += 1
    return dict(checks=count,paths={str(x):[[str(v) for v in row] for row in z]
                                  for x,z in paths.items()})


def scale(x,y):
    return mul((x,x),y)


def diff(x,y):
    return add(x,scale(-1,y))


def tick(v):
    # Monotone rounding bounds the actual finite algorithm, not the
    # fixed point. Round every update to keep rational arithmetic small.
    return tuple(F(round(x*U),U) for x in v)


def repair(z,steps=STEPS):
    s0,q0,h0,g = z
    s,q,h = s0,q0,h0
    for _ in range(steps):
        a = mul(h,add(g,scale(2*C,mul(s,h))))
        b = scale(F(-1,2),mul(h,h))
        l = mul(h,add(scale(F(1,2),diff(mul(s,s),q)),span(4*C*C-1,0)))
        s,q,h = (tick(diff(x,scale(f,v))) for x,f,v in zip(
            (s0,q0,h0),(GAIN[0]/(2*C),GAIN[1]/C2,GAIN[2]),(a,b,l),strict=True))
    disc = diff(scale(2,q),mul(s,s))
    if disc[0]<=0:
        return None
    rootbox = root(disc[0])[0],root(disc[1])[0]
    total = scale(1/D,add(g,scale(C,mul(s,h))))
    contrast = scale(SIN/E,mul(h,rootbox))
    return [[round(t*U/2) for t in add(total,scale(sign,contrast))] for sign in (1,-1)]


def apply(tape,b=None,steps=STEPS):
    raw = parts(tape,P,"edge")
    vectors = rows(P,"edge")[0]
    inp = [span(v,0 if b is None else width(w)/2**b) for v,w in zip(raw,vectors,strict=True)]
    box = repair(inp,steps)
    if b is None and box:
        need(all(x==y for x,y in box),"Point interval")
        return [x for x,_ in box]
    return box


if __name__=="__main__":
    write = mode()
    data = algebra()
    print(data)
    pins = {"fold255.py":digest(Path(__file__).read_bytes())}
    pins.update({k:digest(lock(k)) for k in ("frontier255.py","transfer252.py","observer255.py")})
    save("fold255.json",encoded(dict(inputs=pins,**data)),write)
