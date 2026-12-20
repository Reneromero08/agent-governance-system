"""Independent tests of the phase projections and counterexamples.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B phase_balance.py
"""
import cmath
import math
from pathlib import Path
import sys
import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'entropy_hardening'))
from eh02_zero_puncture_functor import winding_pi1, run_catalytic_tape_loop


def require(test, label):
    if not test:
        raise ValueError(label)


def epstein(k, s, limit=13):
    # Unit area, Poisson split at 1. Group equal lengths by quadrant.
    r = mp.sqrt(k)
    total = 1 / (s * (s - 1))
    for i in range(limit + 1):
        for j in range(4):
            a = mp.pi * (i*i/r + j*j*r)
            if not a or a > 85:
                continue
            total += (4 if i*j else 2) * sum(
                mp.gammainc(v, a, mp.inf) / a**v for v in (s, 1-s))
    return total


def dh(s):
    k = (mp.sqrt(10-2*mp.sqrt(5))-2)/(mp.sqrt(5)-1)
    return sum(b*mp.zeta(s, mp.mpf(n)/5)
               for n,b in enumerate([1,k,-k,-1],1)) / 5**s


def contour(f, center, radius, expected):
    values = [complex(f(center + radius*cmath.exp(2j*math.pi*j/48))) for j in range(48)]
    for stride in (2,1):
        w, raw, clearance = winding_pi1(values[::stride])
        require(w == expected and abs(raw-w)<1e-8 and clearance>1e-10, 'contour')
    tape = run_catalytic_tape_loop(bytes(range(64)), w)
    require(tape['restored'] and tape['mid_mutated'] and tape['winding']==w, 'EH02')
    return w


def li_checks():
    # lambda_n/n is the nth Taylor coefficient of log completion at s=1/(1-w).
    with mp.workdps(40):
        def ep_log(u):
            return mp.log(u*(1+u)*epstein(100,1+u))
        for h in (mp.mpf('1e-6'),mp.mpf('1e-8')):
            plus,minus = ep_log(h),ep_log(-h)
            first = (plus-minus)/(2*h)
            second = 2*first+(plus+minus)/h**2
            require(first>0 and abs(second+14.6143736252)<1e-7, 'Epstein Li')
        print('Epstein Li',float(first),float(second))
        def series(N):
            r = mp.mpf('.75')
            angles = [mp.expjpi(2*mp.mpf(i)/N) for i in range(N)]
            values = []
            for u in angles:
                s = 1/(1-r*u)
                v = (s+1)/2
                values.append(mp.loggamma(v)+v*mp.log(5/mp.pi)+mp.log(dh(s)))
            require(max(abs(a-b) for a,b in zip(values,values[1:]+values[:1]))<1,'branch')
            return [n*mp.fsum(y/u**n for y,u in zip(values,angles))/(N*r**n)
                    for n in range(1,81)]
        first,second = series(192),series(256)
        require(max(abs(a-b) for a,b in zip(first,second))<1e-12,'Li stability')
        require(all(v.real>0 and abs(v.imag)<1e-12 for v in second),'DH Li')
        print('DH Li 1..80 minimum',float(min(v.real for v in second)))


def main():
    li_checks()
    mp.mp.dps = 24
    zeros = [float(mp.zetazero(n).imag) for n in range(1,201)]
    for x, logbase, ref in zip([2,math.e,3,4,5,6,7],[2,1,3,2,5,1,7],
                               [-.156,.002,-.196,-.110,-.228,.014,-.229]):
        measured = sum(math.cos(t*math.log(x)) for t in zeros)/200
        leading = -zeros[-1]*math.log(logbase)/(400*math.pi*math.sqrt(x))
        require(abs(measured-ref)<.0005, 'widget')
        print('x, mean, leading', round(x,5), round(measured,7), round(leading,7))
    # Same projected phase at every base, different radial modes.
    for t in zeros + [0]:
        for b in (.2,.5,.8):
            s = complex(b,t)
            w = 1-1/s
            z = s*(1-s)
            require(abs(w*(1-1/(1-s))-1)<1e-12, 'Li reciprocal')
            require((abs(abs(w)-1)<1e-12)==(b==.5), 'Li circle')
            require((abs(z.imag)<1e-12 and z.real>=.25)==(b==.5), 'ray')
            for p in (2,3,5):
                u = cmath.exp((s-.5)*math.log(p))
                require(abs(u/abs(u)-cmath.exp(1j*t*math.log(p)))<1e-12, 'projection')
                require(abs(math.log(abs(u))/math.log(p)-(b-.5))<1e-12,'signed radius')
    for s in (mp.mpf('.31'),mp.mpf('1.7')):
        check = 4*mp.zeta(s)*mp.dirichlet(s,[0,1,0,-1])*mp.gamma(s)/mp.pi**s
        require(abs(epstein(1,s)-check)<1e-19, 'square normalization')
    k0 = mp.findroot(lambda k: epstein(k,mp.mpf('.5')), (49,51))
    print('critical k and aspect', k0, mp.sqrt(k0))
    for k,seed in [(50,'.53'),(100,'.81')]:
        root = mp.findroot(lambda s: epstein(k,s), mp.mpf(seed))
        require(abs(epstein(k,1-root,17))<1e-18 and root>.5, 'reflected root')
        print(k,root,1-root,root*(1-root))
    d = mp.findroot(dh,.81+85.7j)
    require(abs(dh(1-d.conjugate()))<1e-17,'DH partner')
    print('DH',d)
    print('EH02',contour(mp.zeta,.813,.04,0),contour(lambda s: epstein(1,s),.813,.04,0),
          contour(lambda s: epstein(100,s),.813,.04,1),contour(dh,.81+85.7j,.04,1),
          contour(mp.zeta,.5+zeros[0]*1j,.04,1))


if __name__ == '__main__':
    main()
