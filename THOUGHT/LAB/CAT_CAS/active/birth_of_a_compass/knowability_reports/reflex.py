"""Challenge equivalences and feed every consequence back into native Eigen weights.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_reflex.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive falsification and reuse with online Eigen updates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from copy import deepcopy
from itertools import combinations
from math import pi
from random import Random

import torch
from torch import nn

from audit_vantage import open_record, digest, envelope, transition
from EIGEN_HOLO.eigen_buddy.core.engine import NativeEigenCore
from EIGEN_HOLO.eigen_buddy.core.phase import unit_phasors

KIND = 'compass.reflex.v1'
DIRECT = ('short', 'recent', 'random')


class Eigen(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = NativeEigenCore(d=8, heads=2, layers=1)
        self.head = nn.Linear(16, 1)
        self.double()

    def forward(self, tokens):
        angles = torch.tensor(tokens, dtype=torch.float64) * pi
        z, _ = self.core(unit_phasors(torch.polar(torch.ones_like(angles), angles)))
        v = torch.view_as_real(z[:, -1]).reshape(len(tokens), 16)
        return self.head(v).flatten().sigmoid()

    def export(self):
        return {k: v.tolist() for k, v in self.state_dict().items()}

    def restore(self, data):
        self.load_state_dict({k: torch.tensor(v, dtype=torch.float64) for k, v in data.items()})
        assert self.export() == data

    def update(self, score, target, head_only):
        self.zero_grad(set_to_none=True)
        (score-target).square().backward()
        params = list(self.head.parameters() if head_only else self.parameters())
        nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        with torch.no_grad():
            for p in params:
                if p.grad is not None:
                    p.add_(p.grad, alpha=-.04)


def encode(model, history):
    state = dict(weights=model.export(), history=history)
    raw = envelope(KIND, state, [transition({}, state, 'project', 0)],
                   'reuse a falsifying word and the response-trained core')
    restored = open_record(raw, digest(raw), KIND)
    assert restored == state
    model.restore(restored['weights'])
    return raw, restored['history']


def ties(history):
    groups = {}
    for i, signature in enumerate(zip(*(r['column'] for r in history))):
        groups.setdefault(signature, []).append(i)
    return sorted(pair for group in groups.values() for pair in combinations(group, 2))


def options(log, cut):
    active = {}
    tried = set()
    for r in log:
        w = r['word']
        if not w or w == cut and not r.get('repurchase'):
            continue
        tried.add(w)
        if len(w) == 1 or r['witness'] or r.get('repurchase'):
            active.setdefault(w, r)
    menu = {}
    for u in active:
        for v in active:
            if len(u+v) <= 16 and u+v not in tried:
                menu.setdefault(u+v, (u, v))
    return active, menu


def tokens(active, menu, step, ambiguity):
    code = {}
    for k, (w, r) in enumerate(active.items()):
        code[w] = [1., len(w)/16, w.count('X')/len(w), int(w[0] == 'X'),
                   int(w[-1] == 'X'), r['column'].count('1')/len(r['column']),
                   k/len(active), r['gain']]
    return [[code[u], code[v], [0., step/8, ambiguity, len(w)/16, len(active)/10,
                               float(u == v), len(u)/len(w), 1.]]
            for w, (u, v) in menu.items()]


def observation(word, parents, lamp, pairs, repurchase=False):
    col = lamp(word)
    changes = [[i, j] for i, j in pairs if col[i] != col[j]]
    return dict(word=word, parents=list(parents), column=col, witness=changes[0] if changes else [],
                gain=len(changes)/max(1, len(pairs)), repurchase=repurchase)


def acquire(model, lamp, mode, seed, cut=None, skip=None, start=None):
    rng = Random(seed)
    if start is None:
        history = []
        for w in ('', 'X', 'Y'):
            history.append(observation(w, (), lamp, ties(history)))
    else:
        history = deepcopy(start)
    checkpoints, trace = [], []
    raw = None
    for step in range(len(history)-3, 8):
        pairs = ties(history)
        active, menu = options(history, cut)
        if not pairs or not menu:
            break
        if mode == 'short':
            word = min(menu, key=lambda w: (len(w), w))
        elif mode == 'recent':
            word = next((u+v for u in reversed(active) for v in 'XY' if u+v in menu),
                        min(menu, key=lambda w: (len(w), w)))
        elif mode == 'random':
            word = rng.choice(sorted(menu))
        else:
            n = len(history[0]['column'])
            scores = model(tokens(active, menu, step, len(pairs)*2/(n*(n-1))))
            values = dict(zip(menu, scores.detach().tolist()))
            word = min(menu, key=lambda w: (-round(values[w], 8), w))
        row = observation(word, menu[word], lamp, pairs, word == cut)
        if mode == 'live' and cut is None and skip is None:
            checkpoints.append(model.export())
        do_update = mode not in DIRECT + ('frozen',) and step != skip
        if do_update:
            reward = row['gain']
            if mode == 'lag':
                reward = history[-1]['gain'] if step else 0.
            model.update(scores[list(menu).index(word)], reward, mode == 'head')
        history.append(row)
        if mode not in DIRECT:
            raw, history = encode(model, history)
        trace.append([step, word, do_update, digest(raw) if raw else None])
    return dict(history=history, trace=trace), checkpoints, raw
