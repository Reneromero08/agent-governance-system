"""A post-derivation uniform actuation bound. No sampled commands or replies.

FRAME: readout
OFF-FRAME: sign identification in the learned adapter coordinates with exact and approximate actuation
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error ironwood_box.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generate a falsification experiment from a learned calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: mathematical certification on a finite grid only, no hardware or deployment claim
"""
from fractions import Fraction as F
import json
from hashlib import sha256
from pathlib import Path
from math import isqrt


def box():
    raw = Path(__file__).with_name('hickory.holo').read_bytes()
    assert sha256(raw).hexdigest()=='da89b71cfddee83afe2d7dd6a221bff8e935694f10106ab3da8e3b1d19bf4db1'
    data = json.loads(raw)['geometry']['coordinates']
    h = data['setup']
    fit = data['found']['scores'][0]
    rho = list(map(F,h['ret']))
    v = F(h['s'])**2*(1-rho[0])*rho[1]
    scale = v*rho[2]/F(h['rates'][0])**2
    lo = hi = F(1)
    eps = F(1,10**12)
    limit = F(1,4)+eps
    margins = []
    for i,(a,b,r,u) in enumerate(zip(map(F,fit['C']),map(F,fit['D']),
                                    rho[2:],map(F,h['rates']),strict=True)):
        v *= r
        c,d = u*u*scale/v,(1-r)/v
        q = limit**2/a
        assert 0<b*q<1 and 0<d*limit**2<c
        # Exact range for ratio of true and predicted normalized histories.
        # Endpoint evaluation on a rectangle for a bilinear recurrence.
        lo = min(lo,lo*(1-b*q)+d*q)
        hi = max(hi,hi*(1-b*q)+d*q)
        low,high = c/(a*hi),c/(a*lo)
        assert 0<low<=high
        unit = 10**24
        def down(val):
            return isqrt(val.numerator*unit**2//val.denominator)
        err = limit*max(unit-down(low),down(high)+1-unit)/unit
        margins.append(err)
        print(i, "error at most",err,"within target",err<=eps)
    print("uniform sufficient condition",max(margins)<=eps)


if __name__=='__main__':
    assert __debug__
    box()
