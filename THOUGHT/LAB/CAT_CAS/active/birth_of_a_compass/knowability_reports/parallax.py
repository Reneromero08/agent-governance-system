"""Design safe interventions against the unresolved responses of an Eigen projection.

FRAME: readout
OFF-FRAME: power-only calibration of a terminal weight edit on isolated NativeEigenCore instances
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_parallax.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, make an experiment admissible by eliminating a physically realizable alternative
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated exposure limit on random models with an exact service archive
"""
from fractions import Fraction
from itertools import product

import numpy as np


def coordinates(pure, star, law=None):
    """Recover every row up to common phase. No hidden orientation or labels."""
    p = int(np.argmax(pure))
    base = pure[p]
    if law is not None:
        def coeff(a):
            out = np.zeros((3,3))
            for factor,indices in law['full']['best']['terms']:
                if 1 in indices:
                    continue   # Imaginary part of the multiplier is zero.
                out[indices.count(2),indices.count(3)] += (
                    float(Fraction(factor))*a**indices.count(0))
            return out
        f = coeff(0)
        g = coeff(-1)-f
        assert g[1,0] != 0 and np.count_nonzero(g[1:,1:]) == 0
        assert g[0,1] == g[0,2] == g[2,0] == 0 and f[0,2] != 0
    choices = []
    for k,u in enumerate(pure):
        if k == p:
            choices.append([1.+0j])
            continue
        if law is None:
            re = (base+u-star[k])/(2*base)
            dy = np.sqrt(u/base-re**2)
            im = 0.
        else:
            # Solve for the displacement that cancels this edit with the pivot.
            x = ((star[k]-u)/base-g[0,0])/g[1,0]
            a,b = f[0,2], f[0,1]+x*f[1,1]
            c = f[0,0]+x*f[1,0]+x*x*f[2,0]-u/base
            re,im = -x,b/(2*a)
            dy = np.sqrt(b*b-4*a*c)/(2*abs(a))
        assert dy > 0 and np.isfinite(dy)
        choices.append([complex(re,im-dy),complex(re,im+dy)])
    return np.array(list(product(*choices)))*np.sqrt(base/sum(pure))


def bins(power):
    return np.minimum(7,np.floor(32*power).astype(int))


def clear(power):
    scaled = 32*power
    nearest = np.rint(scaled)
    return (nearest < 1) | (nearest > 7) | (abs(nearest-scaled)>1e-8)


def split(rows, safe, pivot):
    # For either orientation the imaginary coordinate shifts power across 1/32.
    options = []
    for i in range(rows.shape[1]):
        pos = int(sum(rows[:,i].imag > 0))
        if 0 < pos < len(rows):
            options.append((abs(2*pos-len(rows)),i))
    if not options:
        return None
    i = min(options)[1]
    w = np.zeros(rows.shape[1],complex)
    w[pivot],w[i] = 1,1j
    w /= np.sqrt(32*(abs(rows[0,i])**2+abs(rows[0,pivot])**2))
    power = abs(safe@w)**2
    if np.linalg.norm(w) <= 1 and max(power)<=.25 and clear(power).all():
        return w
    return None


def isotropic(rng,shape):
    return rng.normal(size=shape)+1j*rng.normal(size=shape)


def fresh(rows,rng):
    n,d = rows.shape
    a,b,c = rows[rng.integers(n,size=(3,16))].conj()
    delta = b-c
    return np.vstack([isotropic(rng,(32,d)),a,np.where((b==c).all(axis=1)[:,None],b,delta)])


def design(rows,safe,pivot,seed,method):
    if method == 'analytic':
        return split(rows,safe,pivot),1,-1
    rng = np.random.default_rng(seed)
    elite = []
    count = 0
    for gen,jitter in enumerate([None,.2,.06,.02]):
        size = 63 if gen == 3 else 64
        if method == 'fresh' or not elite:
            candidates = fresh(rows,rng)[:size]
        else:
            bank = np.array([w for _,w in elite])
            a,b,c = bank[rng.integers(len(bank),size=(3,size))]
            d = rows.shape[1]
            candidates = (a+.5*isotropic(rng,(size,1))*(b-c)
                          +jitter/np.sqrt(d)*isotropic(rng,(size,d)))
        unit = candidates/np.linalg.norm(candidates,axis=1,keepdims=True)
        peak = np.max(abs(safe@unit.T),axis=0)
        amps = np.ones(size)
        np.divide(.5*(1-1e-6),peak,out=amps,where=peak>0)
        probe = unit*np.minimum(amps,1)[:,None]
        powers = abs(rows@probe.T)**2
        assert np.max(powers) <= .25
        valid = clear(powers).all(axis=0)
        answers = bins(powers)
        for j in np.flatnonzero(valid):
            hits = np.bincount(answers[:,j])
            elite.append(((int(hits@hits),int(max(hits)),count+int(j)),unit[j]))
        count += size
        elite = sorted(elite,key=lambda pair:pair[0])[:8]
    if not elite or elite[0][0][1] == len(rows):
        return split(rows,safe,pivot),count+1,-1
    key,w = elite[0]
    peak = max(abs(safe@w))
    return w*min(.5*(1-1e-6)/peak,1),count,key[-1]


def encode(w):
    return np.column_stack([w.real,w.imag]).tolist()


def decode(values):
    a = np.asarray(values)
    return a[:,0]+1j*a[:,1]


def run(pure,star,law,method,seed,read):
    all_rows = coordinates(pure,star,None if method == 'analytic' else law)
    rows = all_rows
    trace = []
    pivot = int(np.argmax(pure))
    work = []
    for step in range(14):
        if len(rows)==1:
            break
        safe = all_rows if method == 'frozen' else rows
        w,count,parent = design(rows,safe,pivot,seed+100000+step,method)
        work.append(count)
        if w is None:
            break
        assert np.linalg.norm(w) <= 1+1e-12 and max(abs(safe@w)**2) <= .25
        predicted = abs(rows@w)**2
        assert clear(predicted).all()
        reply = read(w)
        before = len(rows)
        rows = rows[bins(predicted)==reply]
        assert 0 < len(rows) < before
        trace.append(dict(w=encode(w),reply=reply,before=before,after=len(rows),proposal=parent))
    choice = rows[0].conj()/np.linalg.norm(rows[0]) if len(rows)==1 else None
    return dict(trace=trace,work=work,choice=encode(choice) if choice is not None else None)
