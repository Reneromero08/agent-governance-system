"""Compute common-scale branch prices on the complete mixed query alphabet.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_link.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 select a missing relation and Q34 transfer a decision across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: noisy questions on the two unknown interleavings of each phase offset
"""
import numpy as np

from link_source import SETTING, UNIT, bits, check, graphs
from edge_moments import Integrator, leaves
from two_queries import single

# Public controls 0..10 read B, 11..21 read A, 22+11*i+j test Ai-Bj.
SITES = list(range(1, 22, 2))+list(range(0, 22, 2))
INCIDENCE = graphs()
INSTRUMENTS = tuple(Integrator(SETTING, INCIDENCE[:, g].reshape(11, 11)) for g in range(22))
# Both instruments have integer rows at this denominator.
Q = 670
PRICE = 8978
PAY = 196*UNIT
YES = 67*(1+8*INCIDENCE)
ASK = np.stack([Q-YES, YES], axis=1).reshape(242, 22)
PAIR = (ASK @ ASK.T).reshape(121, 2, 121, 2)
SINGLE = ASK.sum(axis=1).reshape(121, 2).astype(object)
MOVE = np.array([[11*i+(j-k) % 11 for i in range(11) for j in range(11)] for k in range(11)])


def shift(code, k):
    if 11 <= code < 22:
        return code
    return code//11*11+(code+k) % 11


def sensor(z):
    # One B0 observation times every candidate second reading.
    hit, branches = leaves(SETTING, z)
    one = 10*np.stack([67*z[22, 22]-hit[SITES], hit[SITES]], axis=1)
    two = np.stack([b[1, SITES] for b in branches]).reshape(2, 2, 22)
    return one, 100*two.transpose(1, 2, 0)


class Prices:
    def __init__(self, h):
        # Every prefix uses common denominator N_h * 22 * Q^3 * PRICE * UNIT.
        m = h.bit_count()
        coefs = single(m)[1]
        bordering = np.array(bits(h)) @ INCIDENCE.reshape(11, 11, 22)[:, 0, :]
        values = []
        for g, oracle in enumerate(INSTRUMENTS):
            n, c = oracle.tables(h)
            one, two = sensor(11*c-32*n)
            check(all(one[0, a] == 10*(k+v*int(bordering[g]))
                      for a, (k, v) in enumerate(coefs)), "First B price")
            values.append(two)
        self.n = n[22, 22]
        check(self.n == single(m)[0], "Warm mass")
        self.fee = self.n*22*Q**3*PRICE
        self.read, self.twice = sensor(n)
        self.first = np.vstack((self.read*22, self.n*SINGLE))*Q**2*PRICE
        check((self.first.sum(axis=1) == self.fee).all(), "First question mass")
        # Gross rewards include the terminal decision. Axes are
        # B0 reply, second sensor, its reply, link, link reply.
        mixed = np.stack(values, axis=-1) @ ASK.astype(object).T
        self.rrl = np.maximum(mixed.reshape(2, 22, 2, 121, 2), 0)*PAY
        # One reading, one link. Unused units give a factor Q.
        raw = np.array([
            [10*(k+v*int(b)) for b in bordering] for k, v in coefs], dtype=object)
        self.rl = np.maximum((raw @ ASK.astype(object).T).reshape(2, 121, 2), 0)*PAY*Q
        # One reading and two links. Sum over the 22 possible orders.
        moments = ((ASK*bordering) @ ASK.T).reshape(PAIR.shape)
        self.rll = np.stack([np.maximum(0, PAIR.astype(object)*(10*k)+
                                       moments.astype(object)*(10*v))*PAY for k, v in coefs])
        check((self.rrl.sum(axis=2) >= self.rl[:, None, :, :]).all(), "Discard reading")
        check((self.rll.sum(axis=4) >= self.rl[:, :, :, None]).all(), "Discard test")

    def terminal(self, path):
        # Each terminal amount includes its absolute path mass.
        reads = [(p, a) for p, a in path if p < 22]
        tests = [(p, a) for p, a in path if p >= 22]
        if not tests or not reads or min(reads)[0] >= 11:
            return 0
        first, a = min(reads)
        reads.remove((first, a))
        i, u = tests[0]
        i = shift(i, -first)-22
        if reads:
            second, b = reads[0]
            return self.rrl[a, shift(second, -first), b, i, u]
        if len(tests) == 2:
            j, v = tests[1]
            return self.rll[a, i, u, shift(j, -first)-22, v]
        return self.rl[a, i, u]

    def prepaid(self):
        rl = int(self.rl.sum(axis=(0, 2)).max())
        rrl = int(self.rrl.sum(axis=(0, 2, 4)).max())
        rll = int(self.rll.sum(axis=(0, 2, 4)).max())
        return rl, rrl, rll
