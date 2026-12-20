"""When can a translated pair distinguish the two phase examples?
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B phase_visibility.py
"""
from math import log, cosh, acosh
from prime_phase_forms import form


def overlap(offset):
    u = 2*abs(offset)
    if u < 1:
        return (2/3 - u*u + u**3/2)/2
    return max(0, 2-u)**3/12


def check_pair(q):
    length = log(q)
    # Same heights, different distances to the line.
    for c in (2, 3):
        radius = acosh(c/2)/length
        if radius >= .5 or abs(2*cosh(radius*length)-c) > 1e-12:
            raise ValueError('strip control')
    # Smallest eigenvalue first changes sign when g(offset)=2/9.
    lo, hi = 0., .5
    for _ in range(55):
        mid = (lo+hi)/2
        if overlap(mid) > 2/9:
            lo = mid
        else:
            hi = mid
    for offset in (1.1, 1., .75, .5, .25, hi, .125, 0.):
        # Probe approaches log q from below. No length >=2 log q is sampled.
        values = []
        for c in (2, 3):
            value, filtered = form(2, length-offset, 0, {q:c*q**.5*length}, 0, length, [], {q})
            if abs(value-length*(2/3-c*overlap(offset))) > 1e-11 or value != filtered:
                raise ValueError((q,c,offset,value))
            values.append(value)
        if ((abs(values[0]-values[1])>1e-10) != (offset<1)
                or (values[1]<-1e-10) != (offset<lo)):
            raise ValueError((offset, values))
        print(q, round(offset, 7), *(round(x, 7) for x in values))


if __name__ == '__main__':
    for prime in (2053, 8191):
        check_pair(prime)
