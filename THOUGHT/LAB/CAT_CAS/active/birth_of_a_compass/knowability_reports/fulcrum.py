"""Induce and execute a small program using only recorded basis responses.

FRAME: readout
OFF-FRAME: counterfactual activation patches at two frozen Eigen Buddy R3 vocabulary heads
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_fulcrum.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use responses to synthesize an intervention outside the original attainable set
BRANCH_STATUS: OPEN
OFF_MOONSHOT: instructed token control with oracle targets, no language learning or hardware claim
"""
from itertools import product

import numpy as np
from scipy.special import logsumexp

RATES = (1/16, 1/8, 1/4, 1/2, 1.)
REG = ('zero', 'target', 'previous', 'mean', 'peak')
SHAPE = ('rms', 'sign')


def unit(v, mode='rms'):
    if mode == 'sign':
        return np.sign(v)
    d = np.sqrt(np.mean(v*v, axis=-1, keepdims=True))
    return v/np.where(d == 0, 1., d)


class Archive:
    def __init__(self, basis, ids):
        self.w = basis
        self.y = np.array(ids)
        self.rows = np.arange(len(ids))
        self.center = basis.mean(axis=1)
        self.t = basis[:, self.y].T-self.center
        self.floor = np.log(basis.shape[1])-np.abs(self.t).sum(axis=1)
        self.gain = 6/np.sqrt(np.square(basis).sum()/basis.shape[1])
        self.zero = np.zeros_like(self.t)

    def start(self):
        return self.zero, self.zero, self.zero

    def response(self, h):
        z = (h @ self.w)*self.gain
        den = logsumexp(z, axis=1)
        return den-z[self.rows, self.y], z, den

    def feedback(self, h, z, den):
        mean = np.exp(z-den[:, None]) @ self.w.T-self.center
        z[self.rows, self.y] = -np.inf
        peak = self.w[:, z.argmax(axis=1)].T-self.center
        return h, mean, peak

    def registers(self, state):
        return dict(zip(REG, map(unit, (self.zero, self.t, *state)), strict=True))

    @staticmethod
    def apply(ins, registers, prev):
        a, b, shape, rate = ins
        return np.clip(prev+rate*unit(registers[a]-registers[b], shape), -1., 1.)

    def induce(self, clock):
        state = self.start()
        best = np.full(len(self.y), np.inf)
        program, rounds = [], []
        for _ in range(4):
            reg = self.registers(state)
            losses = []
            choice = None
            for ins in product(REG, REG, SHAPE, RATES):
                clock()
                h = self.apply(ins, reg, state[0])
                ce, z, den = self.response(h)
                score = float(np.minimum(best, ce).mean())
                if not losses or score < min(losses):
                    choice = (ins, h, ce, z, den)
                losses.append(score)
            ins, h, ce, z, den = choice
            best = np.minimum(best, ce)
            state = self.feedback(h, z, den)
            program.append(list(ins))
            rounds.append(dict(best=best.tolist(), attempted=ce.tolist(),
                               selected=losses.index(min(losses)), losses=losses))
        return dict(program=program, rounds=rounds)

    def execute(self, program, cut=False, rival=None):
        state = self.start()
        hs, losses = [], []
        for i, ins in enumerate(program):
            prev, mean, peak = state
            if rival is None:
                h = self.apply(ins, self.registers(state), prev)
            else:
                source, shape, rate, decay = rival
                if source == 'direct':
                    h = np.clip((2**i/8)*unit(self.t, shape), -1., 1.)
                else:
                    delta = self.t-(mean if source == 'mean' else peak)
                    h = np.clip(prev+rate*decay**i*unit(delta, shape), -1., 1.)
            ce, z, den = self.response(h)
            hs.append(h)
            losses.append(ce)
            state = (h, self.zero, self.zero) if cut else self.feedback(h, z, den)
        j = np.argmin(losses, axis=0)
        return np.array(hs)[j, self.rows], np.array(losses)


def comparators():
    for shape in SHAPE:
        yield 'direct_'+shape, ('direct', shape, None, None)
    for trial in product(('mean', 'peak'), SHAPE, RATES, (1., .5)):
        yield '_'.join(map(str, trial)), trial
