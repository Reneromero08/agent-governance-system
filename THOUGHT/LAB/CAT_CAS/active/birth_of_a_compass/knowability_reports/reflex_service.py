"""Meter a reversible odd-cycle lamp and diagnose workers with the restored 027 chooser.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_reflex.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive falsification and reuse with online Eigen updates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter, deque
from itertools import combinations
from random import Random

import torch
from protocol_service import maps, rings, inverse, carry
from protocol_language import execute
from reflex import ties


class World:
    def __init__(self, kind, seed, slot):
        rng = Random(seed)
        x, y = (rings(rng, 30, 3), rings(rng, 30, 3)) if kind == 'training' else maps(kind, rng)
        self.n = len(x)
        self.actions = {'X': x, 'Y': y, 'x': inverse(x), 'y': inverse(y)}
        w = execute(slot, 'X', 'Y')
        p = list(range(self.n))
        for letter in w:
            p = [self.actions[letter][v] for v in p]
        self.setup = len(w)*self.n
        self.bits = [-1]*self.n
        for i in range(self.n):
            if self.bits[i] < 0:
                group, v = [], i
                while v not in group:
                    group.append(v)
                    v = p[v]
                assert v == i
                for k in group:
                    self.bits[k] = len(group) % 2

    def meter(self, negative=False):
        bill = Counter(permutation_steps=self.setup, tape_failures=0, updates=0,
                       columns=0, scalar=0)
        def ask(word, worker=None):
            positions = list(range(self.n)) if worker is None else [worker]
            current = positions.copy()
            for a in word:
                current = [self.actions[a][i] for i in current]
            symbols = (213, 48) if negative else (48, 213)
            raw = carry(bytes(symbols[self.bits[i]] for i in current))
            for a in reversed(word):
                current = [self.actions[a.lower()][i] for i in current]
            assert current == positions
            bill['columns'] += worker is None
            bill['scalar'] += len(positions)
            bill['permutation_steps'] += 2*len(positions)*len(word)
            return ''.join(str(symbols.index(v)) for v in raw)
        return ask, bill

    def distances(self):
        back = [[] for _ in range(self.n**2)]
        queue, distance = deque(), {}
        for i, j in combinations(range(self.n), 2):
            for a in 'XY':
                u, v = sorted((self.actions[a][i], self.actions[a][j]))
                back[u*self.n+v].append((i, j))
            if self.bits[i] != self.bits[j]:
                distance[i, j] = 0
                queue.append((i, j))
        while queue:
            i, j = queue.popleft()
            for pair in back[i*self.n+j]:
                if pair not in distance:
                    distance[pair] = 1+distance[i, j]
                    queue.append(pair)
        return distance


@torch.no_grad()
def diagnose(history, chooser, ask):
    table = torch.tensor([[int(c) for c in r['column']] for r in history],
                         dtype=torch.float64).T
    n, m = table.shape
    features = chooser.embed(table[None])
    fees = torch.ones(1, m, dtype=torch.float64)
    paths, wins = [], 0
    memo = {}
    for i in range(n):
        keep = tuple(range(n))
        used, path = [], []
        for depth in range(min(8, m)):
            if len(keep) == 1:
                break
            key = keep, tuple(used)
            if key not in memo:
                options = [k for k in range(m) if k not in used]
                if chooser is None:
                    raise ValueError('decoder')
                mask = torch.tensor([[k in keep for k in range(n)]])
                scores = chooser(features, mask, fees, torch.tensor([8.-depth], dtype=torch.float64))
                memo[key] = max(options, key=lambda k: round(scores[0, k].item(), 8))
            k = memo[key]
            bit = ask(history[k]['word'], i)
            keep = tuple(x for x in keep if history[k]['column'][x] == bit)
            assert i in keep
            path.append([k, bit])
            used.append(k)
        wins += len(keep) == 1
        paths.append(path)
    return dict(wins=wins, paths=paths)


def balanced(history, ask):
    n = len(history[0]['column'])
    paths, wins = [], 0
    for i in range(n):
        keep, path = set(range(n)), []
        for _ in range(8):
            if len(keep) == 1:
                break
            def quality(r):
                yes = sum(r['column'][j] == '1' for j in keep)
                return min(yes, len(keep)-yes)
            k = max(range(len(history)), key=lambda j: quality(history[j]))
            if not quality(history[k]):
                break
            bit = ask(history[k]['word'], i)
            keep = {j for j in keep if history[k]['column'][j] == bit}
            path.append([k, bit])
        assert i in keep
        wins += len(keep) == 1
        paths.append(path)
    return dict(wins=wins, paths=paths)


def closure(world, history):
    pending = set(ties(history))
    stable = all(tuple(sorted([world.actions[a][i], world.actions[a][j]])) in pending
                 for i, j in pending for a in 'XY')
    return dict(remaining=len(pending), stable=stable,
                resolvable=len(pending.intersection(world.distances())))
