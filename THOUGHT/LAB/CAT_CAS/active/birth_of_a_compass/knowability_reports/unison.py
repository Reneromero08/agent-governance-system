"""Construct a population sensor by chaining empirically distinct raw implementations.

FRAME: readout
OFF-FRAME: recovery of finite mixtures from independent groups of linked replies
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_unison.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize instruments from invisible population differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software reference, no hardware claim
"""
from hashlib import sha256
from itertools import combinations_with_replacement
import numpy as np


def order(w):
    return len(w), w


def join(wires):
    out = {}
    for a, b in combinations_with_replacement(sorted(wires, key=order), 2):
        out.setdefault(tuple(sorted(a+b)), (a, b))
    return out


def measure(tensor, words):
    # Shapes x equiprobable frames x anonymous reader. Use new reads at repeats.
    out = {}
    for d in sorted(set(map(len, words))):
        group = sorted(w for w in words if len(w) == d)
        for start in range(0, len(group), 128):
            block = group[start:start+128]
            raw = np.ones((len(block), *tensor.shape[:2]), dtype=np.int8)
            for indices in zip(*block):
                raw *= tensor.transpose(2, 0, 1)[list(indices)]
            for w, counts in zip(block, raw.sum(axis=2)):
                out[w] = tuple(counts.tolist())
    return out


def whiten(menu, events):
    v = np.array(list(menu), dtype=float) / events
    weight = np.array([len(w) for w in menu.values()]) / 24
    variance = weight * (1 - ((v*v).mean(1) + v.mean(1)**2)/2)
    # A noiseless constant has no population information.
    assert np.all((variance > 0) | (np.ptp(v, axis=1) == 0))
    return (v-v.mean(1)[:, None])/np.sqrt(np.where(variance>0, variance, 1))[:, None]


def extend(x, chosen, qr):
    # D is the minimum-norm reconstructor on the current visible space.
    # Adding a row exposes its projection on the still invisible population
    # differences. Updating along that direction keeps previous readings exact.
    n = x.shape[1]
    d = np.empty((n, 0))
    old = len(chosen)
    path = []
    for t in range(n-1):
        weights = x @ d
        hidden = x - weights @ x[chosen[:t]]
        signal = (hidden*hidden).sum(1)
        score = signal if qr else signal / (1 + (weights*weights).sum(1))
        score[signal < 1e-12] = -1
        if t >= old:
            j = int(np.round(score, 10).argmax())
            if score[j] < 0:
                break
            chosen.append(j)
            path.append([j, float(score[j]).hex()])
        j = chosen[t]
        assert signal[j] >= 1e-12
        step = hidden[j, :, None]/signal[j]
        d = np.column_stack((d-step*weights[j], step))
    assert np.allclose(x[chosen] @ d, np.eye(len(chosen)), atol=1e-7)
    return path


def exchange(x, chosen):
    swaps = []
    if len(chosen)+1 != x.shape[1]:
        return swaps
    for _ in range(x.shape[1]):
        b = x[chosen]
        d = np.linalg.inv(np.vstack([b, np.ones(x.shape[1])]))[:, :-1]
        k = d.T @ d
        w = x @ d
        # D' = D - D[:,j] (w - unit_j)^T / w_j.
        good = abs(w) > 1e-10
        u = np.where(good, w, 1)
        gain = (2*(w@k)/u - (1+(w*w).sum(1))[:, None]*k.diagonal()/u**2)/k.trace()
        gain[~good] = -1
        gain[chosen] = -1
        gain[gain <= 1e-10] = -1
        a, j = map(int, np.unravel_index(np.round(gain, 10).argmax(), gain.shape))
        if gain[a, j] < 0:
            break
        swaps.append([j, a])
        chosen[j] = a
    return swaps


def design(tensor, mode):
    shapes, events, sites = tensor.shape
    cold = mode.startswith('global')
    chosen = []
    wires = {(i,) for i in range(sites)}
    generated = {}
    parents = {}
    stages = []
    for level in range(1, 4):
        if cold:
            query = {w: () for h in (2, 4, 6, 8)
                     for w in combinations_with_replacement(range(sites), h)}
        else:
            query = join(wires)
        fresh = [w for w in query if w not in generated]
        parents.update({w: query[w] for w in fresh})
        generated.update(measure(tensor, fresh))
        menu = {}
        for w in sorted(generated, key=order):
            menu.setdefault(generated[w], w)
        means = list(menu)
        x = whiten(menu, events)
        ids = [means.index(v) for v in chosen]
        path = extend(x, ids, mode.endswith('qr'))
        new = [means[j] for j, _ in path]
        chosen.extend(new)
        active = set(chosen)
        if mode == 'single':
            wires = {menu[v] for v in chosen}
        else:
            wires = {w for w, v in generated.items() if v in active}
        stages.append(dict(fresh=len(fresh), means=len(menu), installed=len(wires),
                           rank=len(chosen)+1, steps=[
                               [list(menu[v]), [list(a) for a in parents[menu[v]]], gain]
                               for v, (_, gain) in zip(new, path, strict=True)]))
        if cold or len(chosen)+1 == shapes or not new:
            break
    words = list(menu.values())
    pre = [list(words[i]) for i in ids]
    swaps = exchange(x, ids)
    return dict(stages=stages, raw=pre, swaps=swaps,
                final=[list(words[i]) for i in ids],
                parents=[[list(a) for a in parents[words[i]]] for i in ids],
                mean_pin=sha256(repr(sorted(generated.items())).encode('ascii')).hexdigest(),
                generated=len(generated), alternatives=len(menu))
