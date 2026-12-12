"""Validate root brackets for the finite sine sum of recorded samples.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 fresh Maass state identification and numerical error audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
from decimal import Decimal
from math import ceil, floor

import mpmath as mp


def sign(interval):
    if interval > 0:
        return 1
    if interval < 0:
        return -1
    return 0


def certify_brackets(grid, samples, predictions):
    weights = samples.copy()*(grid[1]-grid[0])
    weights[[0,-1]] *= .5
    previous = mp.iv.dps
    mp.iv.dps = 48
    certificates = []
    try:
        with mp.workdps(48):
            coordinates = [mp.mpf(float(x)) for x in grid]
            values = [mp.mpf(float(y)) for y in weights]
            ix = [mp.iv.mpf(float(x)) for x in grid]
            iw = [mp.iv.mpf(float(y)) for y in weights]
            third_bound = sum(abs(w)*x**3 for x,w in zip(ix,iw,strict=True))

            def finite(t):
                return mp.fsum(v*mp.sin(x*t) for x,v in zip(coordinates,values,strict=True))

            for predicted in predictions:
                try:
                    center = mp.findroot(finite,(predicted-.0002,predicted+.0002),
                                         tol=mp.mpf("1e-40"))
                except (ValueError, ZeroDivisionError):
                    certificates.append(dict(valid=False, contains_reported=False, predicted=predicted))
                    continue
                # Integer endpoints give a reproducible bracket at most 3e-8 wide.
                low = floor(center*10**8)-1
                high = ceil(center*10**8)+1
                endpoint = lambda integer: mp.iv.mpf(integer)/10**8
                left, right = endpoint(low), endpoint(high)
                m = (left+right)/2
                h = (right-left)/2
                sd = sum(w*x*mp.iv.cos(x*m) for x,w in zip(ix,iw,strict=True))
                sdd = -sum(w*x*x*mp.iv.sin(x*m) for x,w in zip(ix,iw,strict=True))
                spread = abs(sdd)*h+third_bound*h*h/2
                derivative_sign = sign(sd+mp.iv.mpf([-1,1])*spread)
                eval_at = lambda t: sum(w*mp.iv.sin(x*t) for x,w in zip(ix,iw,strict=True))
                endpoints = [sign(eval_at(left)),sign(eval_at(right))]
                reported = mp.mpf(str(predicted))*10**8
                valid = bool(derivative_sign and endpoints == [-derivative_sign,derivative_sign])
                certificates.append(dict(valid=valid, predicted=predicted, bracket_units=[low,high],
                                        scale=100000000, contains_reported=bool(low <= reported <= high),
                                        derivative_sign=derivative_sign,
                                        endpoint_signs=endpoints,
                                        delta=str(Decimal(str(round(float(abs(center-predicted)),12))))))
    finally:
        mp.iv.dps = previous
    return certificates
