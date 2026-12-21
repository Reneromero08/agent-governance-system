"""Learn a finite observation for each request, then test the lift.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_grain.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering the unit of action and feeding the result back
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim
"""
from collections import Counter

from kindling import Closure
from motifs import act, compile_board, mine, pad


def name(values):
    ids = {}
    return bytes(ids.setdefault(v, len(ids)) for v in values)


def refine(color, actions, cost):
    trace = [max(color)+1]
    while True:
        cost['successor_reads'] += len(color)*len(actions)
        current = name((c, *(color[a[x]] for a in actions)) for x,c in enumerate(color))
        if current == color:
            return color, trace
        color = current
        trace.append(max(color)+1)


def dependencies(guards, cost):
    parents = []
    for g in guards:
        found = 0
        for j in range(len(guards)):
            for x in range(1 << len(guards)):
                cost['guard_comparisons'] += 1
                if (g >> x ^ g >> (x ^ (1 << j))) & 1:
                    found |= 1 << j
                    break
        parents.append(found)
    return parents


def ancestors(p, parents):
    mask = 1 << p
    while True:
        before = mask
        for j,m in enumerate(parents):
            if mask >> j & 1:
                mask |= m
        if mask == before:
            return mask


def project(color, col):
    out = [None]*(max(color)+1)
    for x,c in enumerate(color):
        y = color[col[x]]
        assert out[c] in (None, y)
        out[c] = y
    assert sorted(out) == list(range(len(out)))
    return pad(bytes(out))


def model(dirs, image, guards):
    inv = [0]*len(image)
    for i,x in enumerate(image):
        inv[x] = i
    goals = [bytes(x ^ d for x in range(len(inv))) for d in dirs]
    cols = [bytes(goal[x] if g >> i & 1 else x for x,i in enumerate(inv))
            for goal,g in zip(goals,guards,strict=True)]
    return inv, cols, goals


def learn(dirs, image, guards, trail, wanted, budget, cabinet, mode):
    inv, cols, goals = model(dirs,image,guards)
    cost, views, traces = Counter(), {}, []
    if mode in ('direct','three'):
        parents = dependencies(guards,cost)
    for p in wanted:
        if mode == 'flat':
            color = bytes(range(len(image)))
        elif mode in ('direct','three'):
            mask = ancestors(p,parents)
            color = name(i & mask for i in inv)
        else:
            start = bytes(i >> p & 1 for i in inv)
            color, trace = refine(start,cols+[goals[p]],cost)
            traces.append((p, trace))
        views.setdefault(color,[]).append(p)

    journal, accepted = [], {}
    full = [pad(c) for c in cols]
    for color, targets in views.items():
        maps = [project(color,c) for c in cols]
        keep = [j for j,c in enumerate(maps) if c != bytes(range(256))]
        remap = {j:i for i,j in enumerate(keep)}
        local = [maps[j] for j in keep]
        observed = bytes(remap[q] for q in trail if q in remap)
        tasks = [(p,project(color,goals[p])) for p in targets]
        cost['projection_reads'] += len(color)*(len(cols)+len(tasks))
        cost['walk_scans'] += len(trail)
        seeds, mining = mine(local,observed)
        out, attempts, stats = compile_board(local,seeds,tasks,budget,cabinet,
                                             'direct' if mode == 'three' else 'live')
        leaks = []
        for p,entry in out.items():
            word = tuple(keep[q] for q in entry['word'])
            perm = act(full,word)
            cost['lift_pulses'] += len(word)
            if perm != pad(goals[p]):
                x = next(x for x,y in enumerate(perm) if goals[p][x] != y)
                assert color[perm[x]] == color[goals[p][x]]
                leaks.append((p,x,perm[x],goals[p][x]))
            else:
                accepted[p] = word
                budget -= len(word)
        journal.append(dict(classes=list(color),keep=keep,targets=targets,
                            projected=len(observed),seeds=list(seeds.items()),mining=mining,
                            attempts=attempts, issued=list(out.items()), search=stats, leaks=leaks))
    return accepted, dict(traces=traces,cost=dict(cost),views=journal)


def fund(engine, budget, skip):
    issued = {}
    for p in sorted(engine.outputs, key=lambda q:(engine.birth[q],q)):
        w = engine.outputs[p]
        if p not in skip and w is not None and len(w) <= budget:
            issued[p] = w
            budget -= len(w)
    return issued, budget


def feedback(guards, fixed, learned, budget):
    if not learned or len(fixed)+len(learned) == len(guards):
        return {}, {}
    machine = Closure(guards,'recursive')
    for p,w in learned.items():
        assert machine.spaces[p].add(machine.goal,lambda:w)
    machine.run()
    issued, _ = fund(machine,budget,set(fixed)|set(learned))
    return issued, dict(cost=dict(machine.cost),birth=sorted(machine.birth.items()),
                        unfunded=[p for p,w in machine.outputs.items()
                                  if p not in fixed and p not in learned and p not in issued])
