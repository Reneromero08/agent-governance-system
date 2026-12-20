"""Independent exhaustive mask fits, decision checks and transition accounting.

FRAME: bridge
CONSTRUCTION INPUTS: visible rows, training interventions, current lamps, target, guard and price
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run81.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, value causal tests by guarded control
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations
import json
from pathlib import Path
from grade80 import scene, check

HERE = Path(__file__).resolve().parent
pairs = list(permutations(range(6), 2))
masks = sorted(range(256), key=int.bit_count)


def signatures(world, order):
    x = order[0]
    adj = [x ^ (1 << i) for i in range(8)]
    seen = [z for z in order if z not in adj][:17]
    check(seen[0] == x and len(set(seen)) == 17)
    lamps = []
    for j in range(6):
        edges = {a ^ b for a,b in combinations(seen, 2) if world[a][j] != world[b][j]}
        fits = []
        for m in masks:
            if fits and m.bit_count() > fits[0].bit_count():
                break
            if all(m & e for e in edges):
                fits.append(m)
        linear = [m for m in masks if all(
            ((m & (z ^ x)).bit_count()+world[z][j]+world[x][j]) % 2 == 0 for z in seen)]
        def classify(states):
            return "0" if states == {False} else "1" if states == {True} else "?"
        codes = []
        for y in adj:
            states = set()
            for m in fits:
                matches = [z for z in seen if not (z ^ y) & m]
                states.update({world[z][j] != world[x][j] for z in matches} or {True,False})
            codes.append(classify(states)+classify({bool(m & (x ^ y)) for m in linear}))
        lamps.append(codes)
    return lamps, adj


def audit():
    seen = set()
    fitted = {}
    summary = json.loads((HERE/"counts81.json").read_text())
    traces = json.loads((HERE/"traces81.json").read_text())
    for name, start, size in [("train",791200,128),("train",792200,128),
                              ("arbitrary81",791500,64),("interaction81",792500,64),
                              ("dense81",793700,64)]:
        totals = Counter()
        gain = Counter()
        calibration = Counter()
        if name != "train":
            it = iter(traces[name])
            check(fitted == json.loads((HERE/"fit81.json").read_text())["full"])
        for seed in range(start, start+size):
            w, order = scene(seed)
            fingerprint = bytes(v for row in w for v in row)
            check(fingerprint not in seen)
            seen.add(fingerprint)
            f, adj = signatures(w, order)
            x = order[0]
            for t,g in pairs:
                keys = [a+b for a,b in zip(f[t], f[g])]
                wins = [(w[x][t]^w[y][t], w[x][g]^w[y][g]) == (1,0) for y in adj]
                if name == "train":
                    for k,win in zip(keys,wins):
                        counts = fitted.setdefault(k,[1,2])
                        counts[0] += win
                        counts[1] += 1
                    continue
                probs = [Fraction(*fitted.get(k,[1,2])) for k in keys]
                p = max(probs)
                b = probs.index(p)
                calibration["predicted"] += float(p)
                calibration["feasible"] += any(wins)
                calibration["observed"] += int(wins[b])
                calibration["unseen"] += keys[b] not in fitted
                for c in (1,3,7):
                    test = 10*min(p,1-p) > c
                    direct = p > Fraction(1,2)
                    action = "test" if test else "direct" if direct else "skip"
                    execute = wins[b] if test else direct
                    net = (10 if wins[b] else -10)*execute - c*test
                    check(next(it) == [seed,t,g,c,b,action,execute,net])
                    totals.update(net=net, repairs=int(execute and wins[b]),
                                  losses=int(execute and not wins[b]), tests=int(test),
                                  guard=int(execute and w[x][g]!=w[adj[b]][g]))
                    if test:
                        gain.update(saved=int(direct and not wins[b]),
                                    added=int(not direct and wins[b]), paid=c)
        if name != "train":
            a = summary[name]["arms"]
            check(next(it,None) is None and all(a["full"][k]==v for k,v in totals.items()))
            check(10*(gain["added"]+gain["saved"])-gain["paid"] ==
                  totals["net"]-a["disabled"]["net"])
            print(name, totals, gain, calibration)
    print(len(seen), "distinct full worlds")


if __name__ == "__main__":
    audit()
