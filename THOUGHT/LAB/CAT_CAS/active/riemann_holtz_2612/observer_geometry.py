"""Observer geometry on products of reciprocal phase pairs.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B observer_geometry.py --verify
"""
import argparse
from fractions import Fraction as F
from functools import lru_cache
import cmath
import json
from pathlib import Path

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def g(x):
    t = abs(F(x))
    if t <= F(1, 2):
        return F(1, 3) - 2*t*t + 2*t**3
    return F(2, 3)*max(0, 1-t)**3


def weights(lengths, d):
    return tuple(L*g(d-L) for L in lengths)


def code(lengths, position):
    return [weights(lengths, lengths[j]+position) for j in range(0, 8, 2)]


def score(row, x):
    return sum((w for j,w in enumerate(row) if x >> j & 1), F(0))


def spectral_check(lengths, placements):
    # Compute off-diagonal response from the two vertical zero progressions.
    # No hat autocorrelation or arithmetic coefficients enter this calculation.
    k = np.arange(-4096, 4097)
    worst = 0.
    for L in lengths:
        heights = np.pi*(2*k+1)/L
        for c in (2, 3):
            a = np.arccosh(c/2)/L
            require(a < .5, 'outside strip')
            gamma = np.concatenate([heights+1j*a, heights-1j*a])
            density = .25*np.sinc(gamma/(4*np.pi))**4
            for d in placements:
                value = np.sum(density*np.exp(1j*gamma*float(d)))
                wanted = 2*L/3 if d == 0 else -c*L*float(g(d-L))
                worst = max(worst, abs(value-wanted))
    require(worst < 1e-6, 'zero-side mismatch')


def compare(rows, eps):
    # Independent additive errors in closed intervals. An observation can
    # represent both states iff all of their measurement intervals intersect.
    alphabet = [sorted({score(r, x) for x in range(256)}) for r in rows]
    values = [tuple(a.index(score(r,x)) for r,a in zip(rows,alphabet)) for x in range(256)]
    # Bitsets indexed by all states agreeing with one interval, per sensor.
    by_sensor = []
    for j,a in enumerate(alphabet):
        by_sensor.append([sum(1<<x for x,v in enumerate(values)
                              if abs(a[v[j]]-u)<=2*eps) for u in a])
    collisions = []
    for x,v in enumerate(values):
        possible = (1<<256)-1
        for j,i in enumerate(v):
            possible &= by_sensor[j][i]
        require((possible>>x)&1, 'missing self')
        collisions.append(possible.bit_count()-1)
    return dict(exact_transcripts=len(set(values)),
                ambiguous_pairs=sum(collisions)//2,
                ambiguous_with_null=collisions[0],
                min_local_gap=str(min((b-a for levels in alphabet
                                       for a,b in zip(levels,levels[1:])),default=0)))


def lower_bound(lengths, divisor, eps, detect):
    """Find a cheapest cover against one legal response policy.

    Each measurement gets a fixed valid answer for one hidden state. Every
    successful adaptive path on it must separate all relevant alternatives.
    """
    target = 0 if detect else 0b01010101
    covers = {}
    for k in range(7*divisor+1):
        d = lengths[0]+F(k,divisor)
        row = weights(lengths,d)
        v = score(row,target)
        big,small = sorted(row)[-1:-3:-1]
        if detect:
            y = eps
        elif small<=2*eps:
            # Hide the weak coordinate by returning its interval midpoint.
            j = row.index(big)
            y = big*((target>>j)&1)+small/2
        elif big-small<=2*eps:
            y = (big+small)/2
        else:
            y = v
        require(abs(y-v)<=eps, 'illegal adversarial answer')
        active = [(i,w) for i,w in enumerate(row) if w]
        mask = sum(1<<x for x in range(256)
                   if abs(sum(w for i,w in active if x>>i&1)-y)>eps)
        covers.setdefault(mask,d)
    # If one query excludes a superset, the smaller set is redundant.
    maximal = [m for m in covers if m and not any(m!=n and (m|n)==n for n in covers)]

    @lru_cache(None)
    def solve(todo):
        if not todo:
            return 0
        first = todo & -todo
        return 1+min(solve(todo & ~m) for m in maximal if m & first)

    return solve(((1<<256)-1) ^ (1<<target))


def costs(lengths):
    table = []
    for eps in (F(0),F(1,4),F(3,4)):
        for grid in (4,8,16):
            detect_rows = code(lengths,F(1,2)) if eps<F(3,4) else [
                weights(lengths,L) for L in lengths]
            full_rows = []
            # Partition into pairs if one query is sufficient, otherwise
            # use two direct measurements. The cover tests minimality.
            for L in lengths[::2]:
                for t in (F(1,2),F(3,8),F(7,16)):
                    if grid%t.denominator:
                        continue
                    row = weights(lengths,L+t)
                    a,b = sorted(row)[-2:]
                    if min(a,b-a)>2*eps:
                        full_rows.append(row)
                        break
                else:
                    full_rows.extend(weights(lengths,L+j) for j in (0,1))
            for detect,rows in [(True,detect_rows),(False,full_rows)]:
                field = 'ambiguous_with_null' if detect else 'ambiguous_pairs'
                require(compare(rows,eps)[field]==0,'invalid upper bound')
                bound = lower_bound(lengths,grid,eps,detect)
                require(bound==len(rows),(lengths,eps,grid,detect,bound,len(rows)))
            table.append([str(eps),grid,len(detect_rows),len(full_rows)])
    return table


def representation(lengths):
    # Recover the two z roots and project to heights modulo the period.
    # Exact coincidences count twice. Distances supply the positive control.
    roots = {}
    for c in (2,3):
        pair = [(-c+sign*cmath.sqrt(c*c-4))/2 for sign in (-1,1)]
        roots[c] = (tuple(round(abs(cmath.phase(r)),12) for r in pair),
                    max(abs(cmath.log(r).real) for r in pair))
    heights, radial, flags = set(),set(),set()
    for x in range(256):
        pattern = [roots[2+((x>>j)&1)] for j in range(8)]
        heights.add(tuple(tuple(t/L for t in angles)
                          for L,(angles,_) in zip(lengths,pattern)))
        radii = tuple(round(a/L,12) for L,(_,a) in zip(lengths,pattern))
        radial.add(radii)
        flags.add(max(radii)>0)
    require((len(heights),len(radial),len(flags))==(1,256,2),'representation')
    return dict(heights=len(heights),radii=len(radial),any_radius=len(flags))


def calibrated(lengths):
    # Fixed offset 7/16. Decoding uses known sensor coefficients and no label.
    rows = code(lengths,F(7,16))
    eps = F(1,4)
    for x in range(256):
        estimates = []
        for j,r in enumerate(rows):
            left,right = r[2*j:2*j+2]
            levels = [F(0),right,left,left+right]
            cuts = [(a+b)/2 for a,b in zip(levels,levels[1:])]
            v = score(r,x)
            labels = {(0,2,1,3)[sum(y>t for t in cuts)] for y in (v-eps,v+eps)}
            require(len(labels)==1,'unstable comparator output')
            estimates.append(labels.pop())
        require(sum(v<<(2*j) for j,v in enumerate(estimates))==x,'wrong decoded state')


def instrumentation(lengths):
    """Hold the comparator bank and null subtraction fixed under positioning error."""
    rows = code(lengths,F(7,16))
    eps = F(1,4)
    broken = {}
    direct_broken = {}
    # Count states for which some allowed measurement error causes a wrong label.
    for shift in (F(0), F(-1,64), F(1,64)):
        actual = code(lengths,F(7,16)+shift)
        errors = 0
        for x in range(256):
            for j,(r,u) in enumerate(zip(rows,actual)):
                a,b = r[2*j:2*j+2]
                cuts = [b/2,(a+b)/2,a+b/2]
                v = score(u,x)+2*(sum(u)-sum(r))
                if any((0,2,1,3)[sum(y>t for t in cuts)] != (x>>(2*j))&3
                       for y in (v-eps,v+eps)):
                    errors += 1
                    break
        broken[str(shift)] = errors
        errors = 0
        for x in range(256):
            for j,L in enumerate(lengths):
                actual_row = weights(lengths,L+shift)
                v = score(actual_row,x)+2*(sum(actual_row)-F(L,3))
                if any((y>F(L,6))!=bool(x>>j&1) for y in (v-eps,v+eps)):
                    errors += 1
                    break
        direct_broken[str(shift)] = errors
    require(broken['0']==0, 'nominal calibration')

    def adc_ok(r,bits):
        # Uniform floor quantizer on [-1,7), applied after baseline subtraction.
        levels = sorted({score(r,x) for x in range(256)})
        def adc(v):
            require(-1<=v<7, 'ADC overload')
            return (v+1)*(1<<bits)//8
        return all(adc(a+eps)<adc(b-eps) for a,b in zip(levels,levels[1:]))

    adc = {}
    for name,bank in [('direct',[weights(lengths,L) for L in lengths]),('fine',rows)]:
        adc[name] = next(bits for bits in range(1,10) if all(adc_ok(r,bits) for r in bank))
    return dict(states_without_guarantee=broken,direct_without_guarantee=direct_broken,
                uniform_bits_per_sample=adc)


def experiment(start):
    lengths = tuple(range(start,start+8))
    require(lengths[-1]+1 < 2*start,'higher harmonics in range')
    eps = [F(0),F(1,4),F(3,4)]
    probes = {'miss':[weights(lengths,7)]*8,
              'direct':[weights(lengths,L) for L in lengths],
              'quarter':code(lengths,F(1,4)), 'midpoint':code(lengths,F(1,2)),
              'fine':code(lengths,F(7,16))}
    # The sign of the original minimum eigenvalue before subtracting the null.
    base = F(2*sum(lengths),3)
    signs = {tuple(base-2*sum(row)-score(row,x)>0 for row in probes['fine'])
             for x in range(256)}
    require(signs=={(True,)*4},'sign control')
    classes = representation(lengths)
    placements = {F(0),F(7),*map(F,lengths)}
    for t in (F(1,4),F(1,2),F(3,8),F(7,16)):
        placements.update(L+t for L in lengths[::2])
    spectral_check(lengths,sorted(placements))
    calibrated(lengths)
    results = {name:{str(e):compare(rows,e) for e in eps} for name,rows in probes.items()}
    for name,answers in results.items():
        for e,r in answers.items():
            full = name=='direct' or (name=='fine' and e!='3/4') or (
                name in ('quarter','midpoint') and e=='0')
            detect = full or (name=='midpoint' and e=='1/4')
            require((r['ambiguous_pairs']==0)==full, (name,e,'identity'))
            require((r['ambiguous_with_null']==0)==detect, (name,e,'detection'))
    return dict(lengths=lengths,representation=classes,sign_classes=len(signs),
                costs_error_grid_detection_identity=costs(lengths),instrument=instrumentation(lengths),
                zero_terms_per_factor=16386,zero_check_tolerance='1e-6',probes=results)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    report = json.dumps([experiment(10),experiment(11)],indent=2)+'\n'
    if args.verify:
        require(report==Path(__file__).with_name('observer_geometry.json').read_text(),'receipt drift')
        print('Both observer families verified')
    else:
        print(report,end='')
