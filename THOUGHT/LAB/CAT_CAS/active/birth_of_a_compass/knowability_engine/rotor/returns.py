"""Independent position-space construction of two families of circle returns.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: starting angle, physical generators, moment, heat time and phase.
VERIFICATION INPUTS: none. Fourier coefficients are not supplied.
"""
from cmath import exp as cexp
from math import cos, exp, log, pi, remainder, sqrt, tau

TURN = 3*pi/5


def heat(t, angle):
    # Circle heat kernel relative to uniform probability, via its images.
    x = remainder(angle, tau)
    return sqrt(pi/t)*sum(exp(-(x+tau*k)**2/(4*t)) for k in range(-9, 10))


def jump_law(a):
    rate = -log(a)/(1-cos(TURN))
    prob = exp(-rate)
    current, combined = [1.]+[0.]*9, [0.]*10
    for k in range(65):
        for j, mass in enumerate(current):
            combined[j] += prob*mass
        current = [(current[(j-1)%10]+current[(j+1)%10])/2 for j in range(10)]
        prob *= rate/(k+1)
    if abs(sum(combined)-1) > 1e-14:
        raise ArithmeticError("mass")
    return combined


def spatial(process, a):
    if process == "diffusion":
        return [(heat(2-log(a), j*tau/8)-1)/2 for j in range(8)]
    if process == "jump":
        law = jump_law(a)
        return [(sum(p*heat(2, j*tau/8-k*TURN) for k, p in enumerate(law))-1)/2
                for j in range(8)]
    raise ValueError(process)


def propagate(samples, time):
    # At multiples of pi/8, exp(-it n^2) is periodic mod 8. The DFT
    # gives the exact finite translation rule on the infinite series.
    if abs(time*8/pi-round(time*8/pi)) > 1e-14 or len(samples) != 8:
        raise ValueError("unsupported translation table")
    return sum(value*sum(cexp(-1j*(time*m*m+tau*j*m/8)) for m in range(8))/8
               for j, value in enumerate(samples))
