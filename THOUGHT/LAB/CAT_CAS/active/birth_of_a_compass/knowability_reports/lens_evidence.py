"""Certify shortest distinguishing edits and test separate token and weight knockouts.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_return_lens.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning to change the measured loop when motion preserves a blind spot
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import deque

from audit_reflex import new_model
from return_lens import OPS, edit, acquire, measured


def periods(world, word):
    mapping = list(range(world.n))
    for a in word:
        mapping = [world.actions[a][x] for x in mapping]
    sizes = [0]*world.n
    for i in range(world.n):
        if not sizes[i]:
            orbit = [i]
            while mapping[orbit[-1]] != i:
                orbit.append(mapping[orbit[-1]])
            for k in orbit:
                sizes[k] = len(orbit)
    return sizes


def distances(world, history):
    unknown = {tuple(r['witness']) for r in history if r['witness']}
    if not unknown:
        return {}, 0
    limit = max(r['level'] for r in history if r['witness'])
    initial = history[0]['word']
    pending = deque([(initial, 0)])
    seen, result, work = {initial}, {}, 0
    while pending and unknown and work < 100000:
        word, depth = pending.popleft()
        sizes = periods(world, word)
        work += 1
        for i, j in sorted(unknown):
            if (sizes[i]-sizes[j]) % 2:
                result[i, j] = depth
                unknown.remove((i, j))
        if depth < limit:
            for a in OPS:
                new = edit(word, a)
                if new and len(new) <= 16 and new not in seen:
                    pending.append((new, depth+1))
                    seen.add(new)
    return result, work


def causal(world, slot, seed, live, states):
    history = live['history']
    shortest, work = distances(world, history)
    minima, depth, forks, links = {}, {}, {}, []
    for i, row in enumerate(history):
        if not row['witness']:
            continue
        w = row['word']
        minima[w] = shortest.get(tuple(row['witness']))
        if minima[w] == row['level']:
            depth[w] = 1
        children = [r for r in history[i+1:] if r['parents'] == [w] and r['witness']]
        if not children:
            continue
        forks[w] = {}
        for mode in ('operand', 'weight'):
            model = new_model(states[i if mode == 'operand' else i-1])
            initial, ask, cost = measured(world, slot)
            alt, _, _ = acquire(model, initial, ask, 'live', seed, start=history[:i+1],
                                cut=w if mode == 'operand' else None)
            cost['updates'] = len(alt['trace'])
            forks[w][mode] = dict(out=alt, bill=cost)
        for child in children:
            a, b = child['witness']
            def lost(mode):
                return all(r['column'][a] == r['column'][b]
                           for r in forks[w][mode]['out']['history'])
            links.append([w, child['word'], lost('operand'), lost('weight')])
    for link in links:
        parent, child, gone, _ = link
        strict = gone and parent in depth and child in depth
        if strict:
            depth[child] = max(depth[child], depth[parent]+1)
        link.append(strict)
    return dict(minima=minima, work=work, links=links, forks=forks, depths=depth,
                depth=max(depth.values(), default=0), weight=any(e[3] and e[4] for e in links))
