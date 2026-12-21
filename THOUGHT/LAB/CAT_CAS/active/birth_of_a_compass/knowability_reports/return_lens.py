"""Self-edit a return measurement, retaining observations independently of operand access.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_return_lens.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning to change the measured loop when motion preserves a blind spot
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter
from random import Random

from protocol_language import execute
from protocol_service import carry
from reflex import encode, ties, observation

DIRECT = ('random', 'shortest', 'rotation')
LEARN = ('live', 'rename', 'frozen', 'reset')
OPS = 'XYxy@'


def reduce_word(word):
    stack = []
    for a in word:
        if stack and stack[-1] == a.swapcase():
            stack.pop()
        else:
            stack.append(a)
    return ''.join(stack)


def edit(w, op):
    return reduce_word(w[1:]+w[:1] if op == '@' else op+w)


def measured(world, slot, moving=False, negative=False):
    initial = execute(slot, 'X', 'Y')
    bill = Counter(columns=0, scalar=0, permutation_steps=0, updates=0, tape_failures=0)
    symbols = [199, 43] if negative else [43, 199]

    def ask(w, worker=None):
        prefix, loop = (w, initial) if moving else ('', w)
        assert loop
        population = range(world.n) if worker is None else (worker,)
        reply = []
        for i in population:
            x = i
            for a in prefix:
                x = world.actions[a][x]
            start = x
            for period in range(1, world.n+1):
                for a in loop:
                    x = world.actions[a][x]
                if x == start:
                    break
            assert x == start
            for a in prefix[::-1].swapcase():
                x = world.actions[a][x]
            assert x == i
            bill['permutation_steps'] += 2*len(prefix)+period*len(loop)
            reply.append(symbols[period % 2])
        bill['scalar'] += len(population)
        bill['columns'] += worker is None
        return ''.join(str(symbols.index(s)) for s in carry(bytes(reply)))
    return initial, ask, bill


def menu(history, cut):
    operands = {}
    for r in history:
        if r['word'] != cut or r['repurchase']:
            operands[r['word']] = r
    choices = {}
    for w, r in operands.items():
        for op in OPS:
            if op == '@' and len(set(r['column'])) == 1:
                continue
            q = edit(w, op)
            if q and len(q) <= 16 and q not in operands:
                choices.setdefault(q, (w, op))
    return operands, choices


def features(parents, choices, step, ambiguity):
    known = {}
    for k, (w, r) in enumerate(parents.items()):
        known[w] = [1., len(w)/16, w.count('X')/len(w), int(w[0] == 'X'),
                    int(w[-1] == 'X'), r['column'].count('1')/len(r['column']),
                    k/len(parents), r['gain']]
    return [[[1., 1/16, float(op == 'X'), float(op in 'Xx'), float(op.islower()),
              .5, OPS.index(op)/5, float(op == '@')], known[w],
             [0., step/10, ambiguity, len(q)/16, len(parents)/11,
              float(op == '@'), len(w)/16, 1.]] for q, (w, op) in choices.items()]


def acquire(model, initial, ask, mode, seed, start=None, cut=None):
    rng = Random(seed)
    history = ([observation(initial, (), ask, [])] if start is None else list(start))
    trace, states = [], []
    raw = None
    for step in range(len(history)-1, 10):
        pairs = ties(history)
        active, choices = menu(history, cut)
        if not pairs or not choices:
            break
        if mode == 'random':
            chosen = rng.choice(sorted(choices))
        elif mode in DIRECT:
            rotations = [q for q, (w, op) in choices.items() if op == '@']
            if rotations and mode == 'rotation':
                def quality(q):
                    col = active[choices[q][0]]['column']
                    return -min(col.count('1'), col.count('0')), q
                chosen = min(rotations, key=quality)
            else:
                chosen = min(choices, key=lambda q: (len(q), q))
        else:
            n = len(history[0]['column'])
            scores = model(features(active, choices, step, 2*len(pairs)/(n*(n-1))))
            rank = dict(zip(choices, scores.detach().tolist()))
            chosen = min(choices, key=lambda q: (-round(rank[q], 8), q))
        parent, op = choices[chosen]
        row = observation(chosen, (parent,), ask, pairs, chosen == cut)
        row['edit'] = op
        row['level'] = active[parent].get('level', 0)+1
        if mode == 'live' and start is None:
            states.append(model.export())
        update = mode not in DIRECT + ('frozen',)
        if update:
            model.update(scores[list(choices).index(chosen)], row['gain'], False)
        history.append(row)
        if mode not in DIRECT:
            raw, history = encode(model, history)
        from audit_vantage import digest
        trace.append([chosen, update, digest(raw) if raw else None])
    return dict(history=history, trace=trace), states, raw
