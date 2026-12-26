"""Count purchased paths from ordered prefixes, using six incidence counters for likelihood.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_frequency.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price frequency evidence for a single complete measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite histories on a three-action cube
"""
from functools import cache
from math import factorial
import numpy as np

from history import (ARITY, EDGES, ORBIT, POPS, bounds, check, worlds)
from histograms import Layer, live, splits
from optimum import BITS, decision

EVEN = (0, 3, 5, 6)
ODD = (1, 2, 4, 7)
MEMBERS = np.array([[int(v in w) for v in range(8)] for w in POPS], dtype=np.int16)
TOUCH = np.array([[int(v in e) for v in range(8)] for e in EDGES], dtype=np.int16)


def weights(m, t):
    # Reconstruct the last vertex of each parity from the clock.
    h = splits(t, len(m))
    d = np.zeros((len(h), 8), dtype=np.int16)
    for side in (EVEN, ODD):
        d[:, side[:3]] = h @ TOUCH[list(m)][:, side[:3]]
        d[:, side[-1]] = t-d[:, side[:3]].sum(axis=1)
    power = d @ MEMBERS[worlds(m)].T-t
    check((power >= 0).all() and (power <= t).all(), "Bad incidence")
    return np.left_shift(np.int64(1), power, dtype=np.int64)


def weighted_counts(prefixes, likelihood, buy):
    # Each limb contributes at most 48620 * 2**22 * 2**19 per
    # world/edge. Reassemble in Python integers before suffix counts.
    check(len(prefixes) <= 48620 and prefixes.min() >= 0, "Integer guard")
    counts = np.zeros((likelihood.shape[1], 12), dtype=object)
    for shift in range(0, int(prefixes.max()).bit_length(), 22):
        limb = (prefixes >> shift) & ((1 << 22)-1)
        counts += (likelihood.T @ (limb[:, None]*buy)).astype(object) * (1 << shift)
    return counts


def strict_prefix(result, m, h):
    @cache
    def recurse(counts):
        if not any(counts):
            return ()
        for i, v in enumerate(counts):
            if v:
                left = counts[:i]+(v-1,)+counts[i+1:]
                seq = recurse(left)
                if seq is not None and not decision(result, seq, m[i]):
                    return seq+(m[i],)
        return None

    seq = recurse(tuple(map(int, h)))
    check(seq is not None, "Unreachable prefix")
    return seq


def contrast(result, m, t, layer, prefix, mass, buy):
    # Only inspect early layers retained for the display witness.
    if t+1 not in result["early"] or len(prefix) < 2:
        return
    for e in range(12):
        reachable = prefix > 0
        if not (buy[:, e] & reachable).any() or not (~buy[:, e] & reachable).any():
            continue
        take = mass @ result["tables"][t][m][:, e]
        target, ids = layer.next(m, e)
        keep = result["early"][t+1][target][ids]
        wins = np.flatnonzero((take > keep) & reachable)
        losses = np.flatnonzero((take < keep) & reachable)
        if not len(wins) or not len(losses):
            continue
        pair = {}
        for name, i in (("buy", wins[0]), ("wait", losses[0])):
            h = splits(t, len(m))[i]
            seq = strict_prefix(result, m, h)
            check(decision(result, seq, e) == (name == "buy"), "Wrong witness")
            den = int(mass[i] @ ARITY[worlds(m), e])*12**(result["horizon"]-t-1)
            pair[name] = dict(prefix=list(seq), counts=h.tolist(), take=int(take[i]),
                              keep=int(keep[i]), paths=den)
        return dict(previous=list(m), current=e, draw=t+1, cases=pair)


def recover(grouped):
    # The optimal tie rule commutes with every action permutation.
    # Each orbit total therefore splits equally among its members.
    totals = []
    for orbit in ORBIT:
        count, rem = divmod(sum(grouped[i] for i in orbit), len(orbit))
        check(rem == 0, "Broken symmetry")
        totals.append(int(count))
    return totals


def forward(result):
    horizon = result["horizon"]
    prefix = {(): np.ones(1, dtype=np.int64)}
    successes, paths = [0]*70, [0]*70
    time, win, witness = [], [], None
    for t in range(horizon):
        layer = Layer(t)
        nxt = {s: np.zeros(len(splits(t+1, len(s))), dtype=np.int64)
               for s in live(t+1)} if t+1 < horizon else {}
        before, prior = sum(paths), sum(successes)
        for m, freq in prefix.items():
            if not freq.any():
                continue
            # At most six permutations of a single histogram contribute.
            check(int(freq.max()) <= 6*factorial(t), "Prefix overflow")
            chosen = (result["flags"][t][m][:, None] & BITS) != 0
            mass = weights(m, t)
            if witness is None:
                witness = contrast(result, m, t, layer, freq, mass, chosen)
            joint = weighted_counts(freq, mass, chosen)
            invited = (joint * ARITY[worlds(m)]).sum(axis=1)
            wins = (joint * result["tables"][t][m]).sum(axis=1)
            for w, a, b in zip(worlds(m), invited, wins):
                paths[w] += int(a)*12**(horizon-1-t)
                successes[w] += int(b)
            if t+1 < horizon:
                for e in range(12):
                    remainder = freq * ~chosen[:, e]
                    if remainder.any():
                        target, ids = layer.next(m, e)
                        nxt[target][ids] += remainder
            else:
                check(chosen.all(), "Unused purchase")
        time.append(sum(paths)-before)
        win.append(sum(successes)-prior)
        prefix = nxt
        if horizon == 20 and t in (4, 12, 16, 18, 19):
            print("Forward", t, sum(time), flush=True)
    check(recover(paths) == [12**horizon]*70, "Lost paths")
    check(sum(successes) == result["value"], "Bellman disagreement")
    answer = recover(successes)
    for w in bounds()[1]:
        check(2*answer[w] <= 12**horizon, "Half limit")
    return dict(by_world=answer, purchases=time, resolved=win, contrast=witness)
