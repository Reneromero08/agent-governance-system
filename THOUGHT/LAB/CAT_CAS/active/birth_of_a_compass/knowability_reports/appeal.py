"""Challenge a reward comparison using leave-one-question-out witnesses.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_appeal.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revising the value of a measurement from later decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import defaultdict

from audit_reflex import new_model, digest, open_record
from audit_vantage import envelope, transition
from reflex import encode, observation, ties
from return_lens import menu, features

KIND = 'compass.appeal.v1'
PAIR = [1., 0., 0., 0., 0.]


def checkpoint(model, utility):
    data = dict(weights=model.export(), utility=utility)
    raw = envelope(KIND, data, [transition({}, data, 'self-training', 0)],
                   'only coefficients and native weights cross to the next worker bank')
    state = open_record(raw, digest(raw), KIND)
    assert state == data
    return raw, state


def signature(history, row):
    blocks = defaultdict(list)
    col = row['column']
    for code, answer in zip(zip(*(r['column'] for r in history)), col):
        blocks[code].append(answer)
    old = [group for group in blocks.values() if len(group) > 1]
    total = sum(map(len, old))
    split = [group for group in old if len(set(group)) > 1]
    made = sum(group.count(bit) == 1 for group in split for bit in '01')
    return [row['gain'], len(split)/len(old), sum(map(len, split))/total,
            made/total, 2*min(col.count('1'), col.count('0'))/len(col)]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def acquire(state, initial, ask, start=None, cut=None, save=False):
    model = new_model(state['weights'])
    utility = state['utility']
    log = [observation(initial, (), ask, [])] if start is None else list(start)
    trace, before = [], []
    for step in range(len(log)-1, 10):
        pairs = ties(log)
        active, choices = menu(log, cut)
        if not pairs or not choices:
            break
        n = len(log[0]['column'])
        scores = model(features(active, choices, step, 2*len(pairs)/(n*(n-1))))
        ranks = dict(zip(choices, scores.detach().tolist(), strict=True))
        w = min(choices, key=lambda q: (-round(ranks[q], 8), q))
        parent, op = choices[w]
        row = observation(w, (parent,), ask, pairs, w == cut)
        phi = signature(log, row)
        target = min(1., max(0., dot(phi, utility)))
        row.update(edit=op, level=active[parent].get('level', 0)+1, phi=phi, target=target)
        if save:
            before.append(dict(weights=model.export(), utility=utility))
        model.update(scores[list(choices).index(w)], target, False)
        log.append(row)
        raw, log = encode(model, log)
        trace.append([w, ranks[w], digest(raw)])
    return dict(history=log, trace=trace), model, before


def credit(history, d):
    counts = [0]*(len(history)-1)
    wins = 0
    for i, path in enumerate(d['paths']):
        indispensable = set()
        for j in range(len(d['paths'])):
            if i == j:
                continue
            gaps = [k for k, answer in path if history[k]['column'][j] != answer]
            if not gaps:
                break
            if len(gaps) == 1:
                indispensable.add(gaps[0])
        else:
            wins += 1
            for k in indispensable - {0}:
                counts[k-1] += 1
    assert wins == d['wins']
    return counts


def revise(utility, edits, counts):
    # The most contradicted comparison determines a minimal Euclidean correction.
    conflicts = []
    for i, a in enumerate(edits):
        for j, b in enumerate(edits):
            gap = counts[i]-counts[j]
            if gap <= 0 or a['phi'] == b['phi']:
                continue
            delta = [x-y for x, y in zip(a['phi'], b['phi'])]
            margin = dot(utility, delta)
            if margin <= 0:
                conflicts.append((margin, -gap, i, j, delta))
    if not conflicts:
        return utility, None
    margin, _, i, j, delta = min(conflicts)
    scale = (.125-margin)/dot(delta, delta)
    revised = [v+scale*x for v, x in zip(utility, delta)]
    assert abs(dot(revised, delta)-.125) < 1e-8
    return revised, dict(preferred=i+1, demoted=j+1, margin=margin)
