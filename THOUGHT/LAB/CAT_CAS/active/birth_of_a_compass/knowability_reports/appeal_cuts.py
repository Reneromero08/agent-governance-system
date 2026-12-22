"""Fork only the operand or gradient while preserving the revised utility.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_appeal.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revising the value of a measurement from later decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from appeal import acquire
from lens_evidence import distances
from return_lens import measured


def certify(world, slot, live, before):
    log = live['history']
    shortest, work = distances(world, log)
    minima, depths, forks, links = {}, {}, {}, []
    for row in log:
        if row['witness']:
            w = row['word']
            minima[w] = shortest.get(tuple(row['witness']))
            if minima[w] == row['level']:
                depths[w] = 1
    for i, row in enumerate(log):
        w = row['word']
        children = [c for c in log[i+1:] if c['parents'] == [w] and c['witness']]
        if not row['witness'] or not children:
            continue
        forks[w] = {}
        for mode, model in [('operand', before[i]), ('weight', before[i-1])]:
            initial, ask, bill = measured(world, slot)
            alt, _, _ = acquire(model, initial, ask, log[:i+1], w if mode == 'operand' else None)
            bill['updates'] = len(alt['trace'])
            forks[w][mode] = dict(out=alt, bill=bill)
        for child in children:
            a, b = child['witness']
            v = child['word']
            def lost(mode):
                return all(r['column'][a] == r['column'][b]
                           for r in forks[w][mode]['out']['history'])
            operand = lost('operand')
            strict = operand and w in depths and v in depths
            if strict:
                depths[v] = max(depths[v], depths[w]+1)
            links.append([w, v, operand, lost('weight'), strict])
    return dict(minima=minima, work=work, links=links, forks=forks, depths=depths,
                depth=max(depths.values(), default=0), weight=any(e[3] and e[4] for e in links))
