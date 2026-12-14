"""Test the signed measurement before and after folding and audit the minimal harmonic designs.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find how many readings determine a target sign when other coefficients stay unknown
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite classical measurement models, with phase access supplied before folding
"""
from cmath import exp as cexp
from collections import Counter
import math
from random import Random
import sys

import numpy as np

from one_sign import check,reopen,keep,pack,sites

PIN = "f1e3f9b74427b05e82664bc4c7c92fe3983d7e67d0d14b29e7484858bfbd693e"
TRAINING = (15,21,35,64)
RADIUS = 1/125


def pair(angle,gain,fold=False):
    # Direct magnitudes in the external scalar instrument. Its gain
    # remains fixed during the pair. No complex response reaches the reader.
    y = []
    for phase in (-math.pi/2,math.pi/2):
        d = 1-RADIUS*cexp(1j*(angle+phase))
        if fold:
            d *= 1-RADIUS*cexp(1j*(-angle+phase))
        y.append(gain/abs(d))
    return y


def decode(values):
    a,b = values
    return int(a>b)-int(a<b)


def legacy(angle,gain):
    phases = (0,2*math.pi/3,4*math.pi/3)
    u = sum(cexp(-1j*p)*math.log(gain/abs(1-RADIUS*cexp(1j*(angle+p)))) for p in phases)
    return 1 if u.imag>0 else -1


def dihedral(moduli):
    rng = Random(868493)
    count = Counter()
    separation = float("inf")
    for n in moduli:
        for d in range(1,(n+1)//2):
            gain = 2**rng.uniform(-10,10)
            angle = 2*math.pi*d/n
            folded = []
            for polarity in (1,-1):
                t = polarity*angle
                y = pair(t,gain)
                folded.append(pair(t,gain,True))
                separation = min(separation,abs(y[0]-y[1])/max(y))
                check(decode(y)==polarity and decode(y[::-1])==-polarity,"Bad orientation")
                check(legacy(t,gain)==polarity,"Three-phase discrepancy")
                # Without a common gain the opposite sign can produce
                # exactly these same readings, by rescaling each separately.
                opposite = pair(-t,1)
                gains = [a/b for a,b in zip(y,opposite,strict=True)]
                check(gains[0]!=gains[1] and all(math.isclose(x*g,z,rel_tol=1e-14)
                      for x,g,z in zip(opposite,gains,y,strict=True)),"Drift control failed")
            count["pairs"] += 1
            count["two_site"] += 1
            count["three_site"] += 1
            count["reversed"] += 1
            count["drift"] += 1
            count["folded_separable"] += int(folded[0]!=folded[1])
    check(count["folded_separable"]==0,"Folding leak")
    return dict(**count,minimum_relative_gap=separation)


def exact_rank(m):
    # Multiply the trigonometric moment matrix by a nonzero complex
    # scalar to obtain the skew tridiagonal matrix with off-diagonals
    # +1 and -1. Eliminate its integer rows without any tolerance.
    pivots = {}
    for i in range(m+1):
        row = {}
        if i:
            row[i-1] = -1
        if i<m:
            row[i+1] = 1
        while row:
            k = min(row)
            x = row[k]
            if k not in pivots:
                check(abs(x)==1,"Nonunit pivot")
                pivots[k] = {j:v*x for j,v in row.items()}
                break
            for j,v in pivots[k].items():
                row[j] = row.get(j,0)-x*v
                if not row[j]:
                    del row[j]
    return len(pivots)


def project(angles,values,q):
    return (2/q)*(np.sin(angles)@values)


def probe(plan,rng):
    m,q,K = (plan[k] for k in ("m","q","cost"))
    lower = exact_rank(m)
    check(K==lower==2*((m+1)//2) and plan["sites"]==sites(q) and len(sites(q))==K,
          "Nonminimal grid")
    # Verify the whole basis independently, including the free intercept.
    a = 2*np.pi*np.array(plan["sites"])/q
    z = np.outer(a,np.arange(1,m+1))
    design = np.column_stack((np.ones(K),np.cos(z),np.sin(z)))
    target = np.zeros(2*m+1)
    target[m+1] = 1
    error = float(np.max(np.abs(project(a,design,q)-target)))
    check(error<1e-12,"Leaked nuisance frequency")

    null = np.zeros(2*m+1)
    rival = plan["rival"]
    if rival["kind"]=="sine":
        null[m+rival["frequencies"][0]] = 1
    else:
        null[rival["frequencies"]] = 2
        null[0] = 1
    check(null[m+1]==0 and np.max(np.abs(design@null))<1e-10 and np.any(null),
          "No unresolved rival")

    # A grid of q-1 = m+1 sites aliases sin(m*x) with -sin(x)
    # for m >= 2. For m=1 the two-point grid sees only zeros.
    shortened = 2*np.pi*np.arange(q-1)/(q-1)
    plus = np.sin(shortened)
    minus = -plus-2*np.sin(m*shortened) if m>1 else -plus
    check(np.max(np.abs(plus-minus))<1e-11,"Missing short-grid collision")

    samples = rng.integers(-100,101,size=(2*m+1,12)).astype(float)/7
    samples[m+1] = np.array([-1,1,-.25,.25,-.01,.01]*2)
    observations = design@samples
    signed = project(a,observations,q)
    deviation = float(np.max(np.abs(signed-samples[m+1])))
    check(deviation<1e-9 and np.array_equal(np.sign(signed),np.sign(samples[m+1])),
          "Wrong signed mixture")
    return dict(m=m,sites=K,rank=lower,full=2*m+1,others=2*m+1-lower,
                mixtures=12,alias=q-1,projection=error,deviation=deviation)


def assess():
    data = reopen(PIN)
    rng = np.random.default_rng(201214)
    laws = [probe(p,rng) for p in data["plans"]]
    measured = dihedral(TRAINING)
    new = dihedral([n for n in range(3,258) if n not in TRAINING])
    check(measured["pairs"]==65 and new["pairs"]==16319,"Missing trials")
    return dict(source=PIN,wall=data["wall"],legacy=measured,extension=new,laws=laws,
                mixtures=sum(t["mixtures"] for t in laws),cases=len(laws),
                largest_error=max(t["deviation"] for t in laws))


if __name__=="__main__":
    result = assess()
    keep("results.json",sys.argv[1],pack(result)+b"\n")
    print(result["legacy"],result["extension"],result["mixtures"],result["largest_error"])
