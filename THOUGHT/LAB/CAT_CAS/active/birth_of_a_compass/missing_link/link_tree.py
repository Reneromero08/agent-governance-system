"""Solve the three-purchase Bellman equations and extract executable binary trees.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_link.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 select a missing relation and Q34 transfer a decision across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: noisy questions on the two unknown interleavings of each phase offset
"""
from link_source import check
from link_prices import MOVE, PAIR, PRICE, Q, SINGLE, shift
import numpy as np


def top(x, offset=0):
    # Last axis is an action index, never a reply.
    return x.max(axis=-1), x.argmax(axis=-1)+offset


class Last:
    def __init__(self, p):
        self.p = p
        self.rr, self.rr_code = top(p.rrl.sum(axis=4), 22)
        self.rr_fee = p.twice*22*Q*PRICE
        # One A and one link, with the test endpoint rotated to B0.
        # A second reading must be on the other cycle.
        u = p.rrl[:, 11:, :, :, :].sum(axis=0)
        self.al, self.al_code = top(np.stack([u[:, :, row[::11], :] for row in MOVE], axis=-1))
        self.al_fee = p.read[11:, :, None, None]*SINGLE[None, None, ::11, :]*PRICE*Q
        # Two link tests. Rotate each possible B reading to B0.
        v = p.rll.sum(axis=0)
        self.ll, self.ll_code = top(np.stack([v[row[::11]][:, :, row, :] for row in MOVE], axis=-1))
        self.ll_fee = PAIR[::11].astype(object)*p.n*PRICE*Q
        # B0 followed by a link. Both instruments can still matter.
        self.options = np.concatenate((p.rrl.sum(axis=2).transpose(0, 2, 3, 1),
                                       p.rll.sum(axis=4)), axis=-1)
        self.rl, self.rl_code = top(self.options)
        self.rl_fee = p.read[0, :, None, None]*SINGLE[None, :, :]*PRICE*Q
        # Link first followed by a B reading. Use the same array of
        # prices but honor ties in the original, unrotated coordinates.
        self.reverse = []
        for j in range(11):
            opt = self.options[:, MOVE[j, ::11], :, :]
            order = [shift(z, -j) for z in range(143)]
            self.reverse.append(opt[:, :, :, order].argmax(axis=-1))
        self.pairs = self.index()

    def state(self, x, a, y, b):
        # After two probes return stop reward, best reward after
        # one more purchase, its fee weight, and its action code.
        if x == 0:
            if y < 22:
                k = a, y, b
                return 0, self.rr[k], self.rr_fee[k], int(self.rr_code[k])
            k = a, y-22, b
            return self.p.rl[k], self.rl[k], self.rl_fee[k], int(self.rl_code[k])
        if x < 22:
            if y == 0:
                return self.state(0, b, x, a)
            k = x-11, a, (y-22)//11, b
            return 0, self.al[k], self.al_fee[k], int(self.al_code[k])
        if y < 11:
            k = b, shift(x, -y)-22, a
            code = int(self.reverse[y][b, (x-22)//11, a])
            return self.p.rl[k], self.rl[k], self.rl_fee[k], code
        if y < 22:
            return self.state(y, b, x, a)
        k = (x-22)//11, a, y-22, b
        return 0, self.ll[k], self.ll_fee[k], int(self.ll_code[k])

    def index(self):
        # Before any B name has been used, all B rotations tie.
        # Two A readings cannot leave a profitable final purchase.
        ordinary = list(range(143))
        first = [0]+list(range(11, 22))+list(range(22, 143, 11))
        out = {}
        for x in first:
            second = [0]+list(range(22, 143, 11)) if 11 <= x < 22 else ordinary
            for a in (0, 1):
                options = []
                for y in second:
                    low, high = (self.state(x, a, y, b) for b in (0, 1))
                    check(low[2]+high[2] == self.p.first[x, a], "Prefix mass")
                    options.append((y, low, high))
                out[x, a] = options
        return out


def branch(end, x, a, fee, cap):
    # Starting from the first paid reply, compare stopping with
    # every legal second action. Third probes all have the same fee.
    value = 0
    costs = fee*end.p.first[x, a]
    decision = None
    for y, lo, hi in end.pairs[x, a]:
        low, high = lo[0], hi[0]
        if cap == 3:
            low = max(low, lo[1]-lo[2]*fee)
            high = max(high, hi[1]-hi[2]*fee)
        gain = low+high-costs
        if gain > value:
            value, decision = gain, (y, lo, hi)
    if decision is None:
        return 0, 0
    y, lo, hi = decision
    subtree = [y]
    for b, (stop, reward, price, action) in enumerate((lo, hi)):
        if cap == 2 or reward-price*fee <= stop:
            subtree.append(int(stop > 0))
        else:
            leaf = [end.p.terminal([(x, a), (y, b), (action, c)]) for c in (0, 1)]
            check(sum(leaf) == reward, "Rotated third control")
            subtree.append([action, int(leaf[0] > 0), int(leaf[1] > 0)])
    return value, subtree


def optimize(end, fee, cap):
    check(cap in (2, 3), "Budget")
    # Values by restricted first instrument also allow staying out.
    result = dict(A=0, B=0, link=0)
    best, tree = 0, 0
    for x, a in end.pairs:
        if a:
            continue
        left, right = (branch(end, x, b, fee, cap) for b in (0, 1))
        gain = left[0]+right[0]-fee*end.p.fee
        family = "B" if not x else ("A" if x < 22 else "link")
        result[family] = max(result[family], gain)
        if gain > best:
            best, tree = gain, [x, left[1], right[1]]
    result["best"] = best
    return result, tree
