"""Apply explicit world weights in planning and restore a uniform score for evaluation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_frequency.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price frequency evidence for a single complete measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite histories on a three-action cube
"""
from hashlib import sha256
import numpy as np

from history import (ARITY, HOME, HORIZON, ORBIT, POS, baseline, check, digest, prepare, read,
                     seal, source_hashes, total, worlds)
from histograms import Layer, likelihood, live, splits
from optimum import BITS, offers
from forward_counts import recover, weighted_counts, weights

LOCK = {"frequency.json": "65bc66cab0b7f30a6fe050ef9a55737ea30cacc9577a690e3e2410766e16cb91",
        "FLOORS.md": "9f3a35c69fd29d4ab007a7d3789511acbebdd849f0d618986c6b990c5bb0e952"}


def prices(unit, changes):
    cost = [unit]*70
    for root, value in changes.items():
        check(ORBIT[root][0] == root and value >= unit > 0, "Invalid bonus")
        for w in ORBIT[root]:
            cost[w] = value
    return cost


def table(prepared):
    from history import rows
    return {t: {m: gain[rows(m)] for m in live(t)} for t, gain in offers(HORIZON, prepared)}


def optimize(prior, payoff):
    # Weight only the decision criterion. The table of successful
    # continuations for an observed endpoint never uses these weights.
    policy, values, hashes = {}, {}, []
    for t in reversed(range(HORIZON)):
        big = max(prior)*70*2**t*12**(HORIZON-t) > np.iinfo(np.int64).max
        cost = np.array(prior, dtype=object if big else np.int64)
        layer = Layer(t)
        now, action = {}, {}
        checksum = sha256()
        for m, returns in payoff[t].items():
            gain = returns*cost[worlds(m), None]
            mass = likelihood(t, m)
            if t == HORIZON-1:
                now[m] = mass @ gain.sum(axis=1)
                action[m] = np.full(len(mass), 4095, dtype=np.uint16)
            else:
                take = mass @ gain
                keep = np.empty_like(take)
                for e in range(12):
                    target, ids = layer.next(m, e)
                    keep[:, e] = values[target][ids]
                action[m] = (take >= keep) @ BITS
                now[m] = np.maximum(take, keep).sum(axis=1)
            checksum.update(action[m].astype("<u2").tobytes())
        hashes.append(checksum.hexdigest())
        policy[t], values = action, now
    return int(values[()][0]), policy, hashes[::-1]


def score(policy, payoff):
    # Propagate the number of distinct unspent ordered prefixes.
    # Compute the path weight only when the endpoint is purchased.
    prefix = {(): np.ones(1, dtype=np.int64)}
    successes, purchases = [0]*70, [0]*70
    times = []
    for t in range(HORIZON):
        before = sum(purchases)
        layer = Layer(t)
        nxt = {}
        for m, orders in prefix.items():
            if not orders.any():
                continue
            mask = policy[t][m]
            active = np.flatnonzero((mask != 0) & (orders > 0))
            if len(active):
                w = worlds(m)
                mass = weights(m, t)[active]
                if t == HORIZON-1:
                    check((mask == 4095).all(), "Missing purchase")
                    # All last-edge choices agree. A single column suffices.
                    joint = np.zeros(len(w), dtype=object)
                    for shift in (0, 22, 44):
                        limb = (orders[active] >> shift) & ((1 << 22)-1)
                        joint += (limb @ mass).astype(object)*(1 << shift)
                    spent = joint*12
                    wins = joint*payoff[t][m].sum(axis=1)
                else:
                    choices = (mask[active, None] & BITS) != 0
                    joint = weighted_counts(orders[active], mass, choices)
                    spent = (joint*ARITY[w]).sum(axis=1)
                    wins = (joint*payoff[t][m]).sum(axis=1)
                for j, count, hit in zip(w, spent, wins):
                    purchases[j] += int(count)*12**(HORIZON-t-1)
                    successes[j] += int(hit)
            if t < HORIZON-1:
                for e, bit in enumerate(BITS):
                    waiting = orders*((mask & bit) == 0)
                    if waiting.any():
                        target, ids = layer.next(m, e)
                        if target not in nxt:
                            nxt[target] = np.zeros(len(splits(t+1, len(target))), dtype=np.int64)
                        nxt[target][ids] += waiting
        times.append(sum(purchases)-before)
        prefix = nxt
    check(recover(purchases) == [12**HORIZON]*70, "Purchase mass")
    return recover(successes), times


def evaluate(payoff, unit, changes):
    check(source_hashes(HOME, LOCK) == LOCK, "Study changed")
    prior = prices(unit, changes)
    optimum, policy, hashes = optimize(prior, payoff)
    print("Weighted optimum", optimum, flush=True)
    result, times = score(policy, payoff)
    old = baseline()["selective"]
    check(sum(v*c for v, c in zip(result, prior)) == optimum, "Weighted count")
    check(all(0 <= a <= b for a, b in zip(result, baseline()["oracle"])), "Oracle")
    check(sum(result) <= read("frequency.json")["totals"]["frequency"]["all"], "Uniform limit")
    upper = (optimum-sum((c-unit)*a for c, a in zip(prior, old)))//unit
    check(upper >= sum(old), "Dual infeasible")
    delta = [v-a for v, a in zip(result, old)]
    print(unit, changes, "Overall", sum(result)/(70*12**20),
          "upgrade", total(result)["upgrade"]/(5*12**20), "bound", upper/(70*12**20),
          "changes pp", {w: round(d*100/12**20, 5) for w, d in enumerate(delta)
                         if ORBIT[w][0] == w and (d < .02*12**20 or w in changes)}, flush=True)
    return dict(unit=unit, weights=prior, by_world=result, weighted_optimum=optimum,
                upper=upper, purchases=times, totals=total(result), delta=delta, policy_by_time=hashes)
