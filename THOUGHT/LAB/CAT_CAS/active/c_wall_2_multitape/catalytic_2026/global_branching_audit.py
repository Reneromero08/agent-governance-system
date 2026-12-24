"""Tuple verification of the rank theorem and explicit premise saturation.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_branching
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
OFF_MOONSHOT: independent proof and controls
Research-Gate: diagnostic direct tuple enumeration
CONSTRUCTION INPUTS: permutation generators, initial words, position projections
VERIFICATION INPUTS: stored ranks, digests, transfer and gate tests
REPRO: python3 -B global_branching_audit.py
"""
from collections import Counter
from hashlib import sha256
from itertools import product, permutations
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
data = json.loads((HERE/'global_branching.json').read_text())
group = list(permutations(range(5)))
gens = (((1, 2, 3, 4, 0), (1, 0, 2, 3, 4)), ((1, 2, 0, 3, 4), (0, 2, 3, 4, 1)))


def need(ok):
    if not ok:
        raise ValueError('independent check failed')


def run(p, x, d):
    row = list(x)
    for j in range(len(x)):
        i = len(x)-1-j if d else j
        p = tuple(p[k] for k in gens[d][x[i]])
        a, b, c, e, f = p
        row[i] ^= ((f > e and b != 1) or c == 4) if d else ((a > b and c != 2) or e == 0)
    return p, tuple(row)


def verify_laws():
    for d in (0, 1):
        law = data['laws'][d]
        for length, num in enumerate(law['sizes']):
            need(num == len({run(group[0], bits, d)[0] for bits in product((0, 1), repeat=length)}))
        need(law['sizes'][-1] == 120)
        for bits, counts in zip(product(range(2), repeat=2), law['pairs']):
            word = bits[::-1] if d else bits
            observed = Counter(run(p, word, d)[1][::(-1 if d else 1)] for p in group)
            need([observed[v] for v in product(range(2), repeat=2)] == counts and min(counts) > 0)
    for case in data['large']:
        w = case['width']
        for x, answer in zip([(0,)*w, (1,)*w, tuple(i % 2 for i in range(w)),
                              (0,)*(w-1)+(1,)], case['outputs']):
            p = group[0]
            for i in range(w):
                p, x = run(p, x, i % 2)
            need([group.index(p), ''.join(map(str, x))] == answer)


def tiny():
    # Width two. List the truth sets of all strongest one-premise claims.
    # Enumerate conjunctions as subsets of the 480 possible states.
    states = [(p, bits) for p in group for bits in product(range(2), repeat=2)]
    index = {s: i for i, s in enumerate(states)}
    def cols(s):
        p, (a, b) = s
        return (p, a, b, (a, b))
    forward = [run(p, bits, 0) for p, bits in states]
    end = [run(p, bits, 1)[1][0] for p, bits in states]
    full = frozenset(range(len(states)))
    last = Counter()
    for x in product(range(2), repeat=2):
        start = index[group[0], x]
        mid = index[forward[start]]
        goal = end[mid]
        winners = frozenset(i for i in full if end[i] == goal)
        # A joint head+row question pulls through two sweeps on one chain.
        pre = {i for i in full if index[forward[i]] in winners}
        need(start in pre and 0 < len(pre) < len(full))
        weak = set()
        strong = set()
        for j in range(4):
            fixes = [i for i in full if cols(states[i])[j] == cols(states[start])[j]]
            strong.add(frozenset(i for i in full if cols(states[i])[j] == cols(states[mid])[j]))
            for k in range(4):
                vals = {cols(forward[i])[k] for i in fixes}
                weak.add(frozenset(i for i in full if cols(states[i])[k] in vals))
        all_conjunctions = {full}
        for fact in weak:
            all_conjunctions |= {a & fact for a in all_conjunctions}
        if any(a <= winners for a in weak):
            last[0] += 1
        elif any(a & b <= winners for a in strong for b in all_conjunctions):
            last[1] += 1
        else:
            need(frozenset.intersection(*strong) == {mid})
            last[2] += 1
    need(sorted(last.items()) == list(map(tuple, data['small'][1]['last'])))
    # Falsify extension to every early cell on an actual prefix.
    p, bits = run(group[0], (0, 1), 0)
    need(len({run(p, alt, 1)[1][1] for alt in product(range(2), repeat=2)}) == 1)
    need(data['small'][1]['early']['rank'] == 1)
    return dict(last)


def gate_ranks():
    def best(a, b, op):
        x, left = a
        y, right = b
        v = op >> (2*x+y) & 1
        answer = max(left, right)+int(left == right)
        if op in (0, 15):
            answer = 0
        if (op >> (2*x+(1-y)) & 1) == v:
            answer = min(answer, left)
        if (op >> (2*(1-x)+y) & 1) == v:
            answer = min(answer, right)
        return v, answer
    totals = Counter()
    for x, y, f, g in product(range(2), range(2), range(16), range(16)):
        inner = best((x, 0), (y, 0), f)
        totals[best(inner, (y, 0), g)[1]] += 2
    need(sorted(totals.items()) == list(map(tuple, data['circuits']['ranks'])))
    for x in product(range(2), repeat=4):
        l, r = [best((x[i], 0), (x[i+1], 0), 6) for i in (0, 2)]
        need(best(l, r, 6) == (sum(x) % 2, 2))
    need(data['circuits']['rank_two'] == 32)
    return dict(totals)


if __name__ == '__main__':
    for path in [HERE/'global_branching.py', HERE.parent/'moonshot_core/core_wall2_harness.py']:
        need(sha256(path.read_bytes()).hexdigest() == data['source'][path.name])
    verify_laws()
    print('Width two', tiny(), 'gate ranks', gate_ranks())
