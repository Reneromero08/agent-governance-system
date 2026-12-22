"""Learn a new phase measurement by isolating unexplained prediction errors.

FRAME: readout
OFF-FRAME: blind transport across phase trajectories from isolated Eigen Buddy token encoders
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_larch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn unpredictable residuals into new physical measurements without a stage schedule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: native fields drive simulated gauge changes, no deployment or semantic accuracy claim
"""
from math import pi, tau
import numpy as np

from heron_proof import certificate

MODES = ('live', 'direct', 'velocity', 'rank1', 'rank2', 'spectral', 'pivot', 'informed')
LIMIT = 5
BOUND = .0005


def wrap(x):
    return np.angle(np.exp(1j*x))


def measure(read, depth):
    angles = []
    for j in range(32):
        lo, hi = 0., tau
        for _ in range(depth):
            m = (lo+hi)/2
            if read('angle', [j], [1j*np.exp(1j*m)]):
                lo = m
            else:
                hi = m
        angles.append((lo+hi)/2)
    return np.array(angles)


def harmonic(history, frequencies):
    steps = len(history)-1
    if steps < 1+2*len(frequencies):
        return wrap(2*history[-1]-history[-2])
    t = np.arange(steps+1)[:,None]
    x = t*np.asarray(frequencies)
    basis = np.column_stack((np.ones(steps+1), np.sin(x), np.cos(x)))
    velocities = np.unwrap(wrap(np.diff(history,axis=0)),axis=0)
    coeff = np.linalg.lstsq(basis[:-1],velocities,rcond=None)[0]
    return wrap(history[-1]+basis[-1]@coeff)


def promote(basis, residual):
    error = residual.copy()
    for _ in range(2):
        for u in basis:
            error -= (u@error)*u
    length = float(np.linalg.norm(error))
    if length > BOUND and len(basis) < LIMIT:
        basis.append(error/length)
        return dict(norm=length, row=basis[-1].tolist())
    return dict(norm=length, row=None)


def spectrum(history, mode):
    if len(history) < 3:
        return []
    x = wrap(np.diff(history, n=2, axis=0))
    _,s,v = np.linalg.svd(x,full_matrices=False)
    n = min(LIMIT,int(sum(s>BOUND))) if mode == 'spectral' else int(mode[-1])
    return list(v[:n])


def correct(read, p, u, pivot):
    if pivot:
        j = int(np.argmax(abs(u)))
        js = [j]
        vec = np.array([np.sign(u[j])])
    else:
        js = list(range(32))
        vec = u
    lo, hi = -2., 2.
    for _ in range(16):
        m = (lo+hi)/2
        w = 1j*vec*np.exp(1j*(p[js]+m*u[js]))
        if read('pivot' if pivot else 'mixed', js, w):
            lo = m
        else:
            hi = m
    return (lo+hi)/2


class Controller:
    def __init__(self, mode, frequencies=()):
        self.history = []
        self.bank = []
        self.mode = mode
        self.frequencies = frequencies

    def step(self, read):
        history = self.history
        mode = self.mode
        result = dict(checks=[], corrections=[], birth=None, fallback=False)

        def verify(p):
            bits = [read('cert', list(range(32)), w) for w in certificate(np.exp(1j*p))]
            result['checks'].append(bits)
            return all(bits)

        if mode == 'direct' or len(history) < 2:
            p = measure(read, 12 if mode == 'direct' else 18)
            result['fallback'] = True
        else:
            prediction = (harmonic(history,self.frequencies) if mode == 'informed'
                          else wrap(2*history[-1]-history[-2]))
            p = prediction
            if mode in ('live','pivot'):
                rows = self.bank
            elif mode in ('rank1','rank2','spectral'):
                rows = spectrum(history,mode)
            else:
                rows = []
            result['available'] = len(rows)
            if not verify(p):
                for u in rows:
                    amplitude = correct(read,p,u,mode == 'pivot')
                    p = wrap(p+amplitude*u)
                    result['corrections'].append(amplitude)
                    if verify(p):
                        break
                else:
                    p = measure(read,18)
                    result['fallback'] = True
                    if mode in ('live','pivot'):
                        result['birth'] = promote(self.bank,wrap(p-prediction))
        history.append(p)
        result['angles'] = p.tolist()
        return result
