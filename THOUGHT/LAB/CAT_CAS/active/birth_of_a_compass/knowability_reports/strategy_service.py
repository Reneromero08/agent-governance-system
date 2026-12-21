"""Transfer fixed weights to permuted one-bit menus with an identical decoder.

FRAME: readout
OFF-FRAME: diagnosing an anonymous measurement on a finite dispatcher
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_strategy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning question choice from terminal feedback on unrelated tables
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter
from math import log2
from random import Random
import numpy as np

from audit_questions import Bench, columns, inputs, restore, device

CONTROLS = ('initial', 'yoked', 'blocked', 'random')
RIVALS = ('balance', 'ratio', 'cheap')
ARMS = ('live', 'rename') + CONTROLS + RIVALS


def menus():
    _, _, words, archive, slot, parent = inputs()
    tables = restore(words, archive, False)
    masks, actions = zip(*columns(tables))
    assert len(masks) == 26
    return words, actions, slot, parent, tables, masks


def offer(seed, fit, cycle, masks, tariff):
    rnd = Random(1000*seed + 10*fit + cycle)
    rows, order = list(range(15)), list(range(26))
    rnd.shuffle(rows)
    rnd.shuffle(order)
    polarity = [rnd.randrange(2) for _ in order]
    fees = [rnd.randint(1, 3) for _ in order]
    if tariff == 'unit':
        fees = [1]*26
    data = [[((masks[w] >> r) & 1) ^ polarity[k] for k, w in enumerate(order)] for r in rows]
    return dict(rows=rows, order=order, polarity=polarity, fees=fees, table=data,
                budget=5 if tariff == 'unit' else 6)


class Policy:
    def __init__(self, arm, obs, parameters):
        self.arm = arm
        rename = arm == 'rename'
        self.keys = np.arange(26)[::-1] if rename else np.arange(26)
        self.rows = np.array(obs['rows'])[::-1] if rename else np.array(obs['rows'])
        self.x = np.array(obs['table'], dtype=float)
        if rename:
            self.x = self.x[::-1, ::-1]
        self.fee = np.array(obs['fees'])[self.keys]
        self.cache = {}
        if arm not in RIVALS + ('random',):
            self.p = {k: np.asarray(v) for k, v in parameters.items()}
            raw = self.x*2-1
            context = np.broadcast_to(raw.mean(1, keepdims=True), raw.shape)
            self.features = np.tanh(self.layer('cell.0', np.stack([raw, context], -1)))

    def layer(self, name, x):
        return x @ self.p[name+'.weight'].T + self.p[name+'.bias']

    def scores(self, keep, funds):
        where = np.flatnonzero(keep)
        if self.arm in RIVALS:
            yes = self.x[where].sum(0).astype(int)
            n = len(where)
            minority = np.minimum(yes, n-yes)
            if self.arm == 'balance':
                return minority
            if self.arm == 'cheap':
                return np.where(minority == 0, 0, 100-20*self.fee+minority)
            def ratio(k, f):
                if k == 0:
                    return 0
                p = k/n
                return (-p*log2(p)-(1-p)*log2(1-p))/f
            return [ratio(k, f) for k, f in zip(minority, self.fee)]
        if self.arm == 'random':
            return np.zeros(26)
        z = self.features[where].mean(0)
        h = np.column_stack((z, self.fee/3, np.full(26, funds/6)))
        return self.layer('head.2', np.tanh(self.layer('head.0', h))).ravel().round(8)

    def choose(self, keep, used, funds):
        if self.arm == 'blocked':
            keep = np.ones(15, dtype=bool)
        key = keep.tobytes(), tuple(used), funds
        if key not in self.cache:
            score = self.scores(keep, funds)
            legal = [j for j in range(26) if self.fee[j] <= funds and j not in used
                     and (self.arm not in RIVALS or score[j] > 0)]
            self.cache[key] = max(legal, key=lambda j: (score[j], -self.keys[j]), default=None)
        return self.cache[key]


def episode(policy, obs, rack, parent, words, actions, tables):
    b = Bench(rack, parent, policy.arm == 'rename')
    assert b.bound
    keep = np.ones(15, dtype=bool)
    path, used = [], []
    funds = obs['budget']
    while funds and keep.sum() > 1:
        j = policy.choose(keep, used, funds)
        if j is None:
            break
        k = int(policy.keys[j])
        index, left, right = actions[obs['order'][k]]
        reply = b.ask(words[index], (dict.fromkeys(left, 1), dict.fromkeys(right, 1)))
        bit = int(reply is not None) ^ obs['polarity'][k]
        keep &= policy.x[:, j] == bit
        path.append([k, bit])
        used.append(j)
        funds -= obs['fees'][k]
    assert funds >= 0
    b.bill['credits'] = obs['budget']-funds
    result = list(tables[policy.rows[keep][0]][0]) if keep.sum() == 1 else None
    return dict(p=b.eye.calls, path=path, result=result, bill=b.bill)


def transfer(key, tariff, fits, service, stream):
    words, actions, slot, parent, tables, masks = service
    _, kind, number = key.split('_')
    bills = {a: Counter() for a in ARMS}
    wins = {a: [0]*len(fits) for a in ARMS}
    noise = wrong = 0
    for f, fit in enumerate(fits):
        for cycle in range(8):
            obs = offer(int(number), f, cycle, masks, tariff)
            policies = {a: Policy(a, obs, fit.get(a, fit['live'])) for a in ARMS}
            for k in range(15):
                j = cycle*15+k
                rack = device(kind, int(number), j, slot)
                rows = {a: episode(p, obs, rack, parent, words, actions, tables)
                        for a, p in policies.items()}
                grade = Bench(rack, parent)
                assert grade.bound and tuple(tuple(grade.table(w)) for w in words) == tables[k]
                truth = list(tables[k][0])
                noise += rows['live'] != rows['rename']
                for a, row in rows.items():
                    wins[a][f] += row['result'] == truth
                    wrong += row['result'] is not None and row['result'] != truth
                    bills[a].update(row['bill'])
                stream.write([key, tariff, f, j, rows])
    return bills, wins, noise, wrong
