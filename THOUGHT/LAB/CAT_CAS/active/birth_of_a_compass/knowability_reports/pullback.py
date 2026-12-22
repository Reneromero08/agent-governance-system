"""Infer invariant counts from measured transports and predict block splits.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_pullback.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inferring reversible motion from shared distinctions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import defaultdict
from math import comb
from random import Random

from audit_reflex import digest, new_model
from return_lens import features, reduce_word
from reflex import encode, observation, ties

LETTERS = 'XYxy'
LEARN = ('live', 'rename', 'global', 'frozen', 'source', 'warm')


def word(w, letter, move):
    return reduce_word(letter+w+(letter.swapcase() if move else ''))


def options(log, cut):
    active = {r['word']: r for r in log if r['word'] != cut or r['repurchase']}
    choices = {}
    for move in (True, False):
        for w, row in active.items():
            if move and len(set(row['column'])) == 1:
                continue
            for a in LETTERS:
                q = word(w, a, move)
                if q and len(q) <= 16 and q not in active:
                    choices.setdefault(q, (w, a, move))
    return active, choices


def groups(n, columns):
    out = defaultdict(list)
    for i in range(n):
        out[tuple(c[i] for c in columns)].append(i)
    return out


class Motion:
    def __init__(self, log, marginal):
        columns = {r['word']: r['column'] for r in log}
        self.n = len(log[0]['column'])
        self.blocks = [v for v in groups(self.n, columns.values()).values() if len(v) > 1]
        self.fibers = {}
        for a in LETTERS:
            eq = []
            for row in log:
                if not row.get('transport') or marginal:
                    continue
                arg = columns[row['parents'][0]]
                if a == row['edit']:
                    eq.append((row['column'], arg))
                if a == row['edit'].swapcase():
                    eq.append((arg, row['column']))
            left = groups(self.n, [v for v, _ in eq])
            right = groups(self.n, [v for _, v in eq])
            assert {k: len(v) for k,v in left.items()} == {k: len(v) for k,v in right.items()}
            self.fibers[a] = [(v, right[k]) for k, v in left.items()]

    def forecast(self, col, letter, move):
        if not move:
            return sum(1-2/(len(b)+1) for b in self.blocks)/len(self.blocks), []
        table, count = [], {}
        for group, images in self.fibers[letter]:
            k = sum(col[j] == '1' for j in images)
            table.append([group, k])
            for i in group:
                count[i] = len(group), k
        p = 0.
        for b in self.blocks:
            n, k = count[b[0]]
            m = len(b)
            p += 1-(comb(k, m)+comb(n-k, m))/comb(n, m)
        return p/len(self.blocks), table


def choose(model, motion, active, candidates, pairs, step, arm, rng):
    forecasts = {q: motion.forecast(active[w]['column'], a, move)
                 for q, (w, a, move) in candidates.items()}
    pool = {q: args for q, args in candidates.items()
            if forecasts[q][0] > 0 or arm in ('random', 'balance')}
    if not pool:
        return None
    score, estimate = None, None
    if arm == 'random':
        sel = rng.choice(sorted(pool))
    elif arm == 'balance':
        def key(q):
            w, _, move = pool[q]
            c = active[w]['column']
            return not move, -min(c.count('1'),c.count('0')) if move else 0, len(q), q
        sel = min(pool, key=key)
    else:
        ranks = {q: forecasts[q][0] for q in pool}
        if arm in LEARN:
            selection = {q: (w, '@' if move else a) for q,(w,a,move) in pool.items()}
            x = features(active, selection, step, len(pairs)/comb(motion.n,2))
            for t, (q, (_, a, _)) in zip(x, pool.items(), strict=True):
                t[0][2:6] = [float(a in 'Xx'), float(a.islower()), ranks[q], LETTERS.index(a)/4]
            scores = model(x)
            estimates = scores.detach().tolist()
            for q, value in zip(pool, estimates, strict=True):
                ranks[q] += value-.5
        sel = min(pool, key=lambda q: (-round(ranks[q], 8), q))
        if arm in LEARN:
            i = list(pool).index(sel)
            score, estimate = scores[i], estimates[i]
    return sel, forecasts[sel], score, estimate, len(candidates)-len(pool)


def acquire(weights, initial, ask, arm, seed, log=None, cut=None, save=False):
    model = new_model(weights) if weights is not None else None
    rng = Random(seed)
    log = [observation(initial, (), ask, [])] if log is None else list(log)
    before, trace = [], []
    raw = None
    for step in range(len(log)-1, 10):
        pairs = ties(log)
        if not pairs:
            break
        active, candidates = options(log, cut)
        motion = Motion(log, arm == 'global')
        choice = choose(model, motion, active, candidates, pairs, step, arm, rng)
        if choice is None:
            break
        q, (p, table), score, estimate, pruned = choice
        parent, a, move = candidates[q]
        forecast = dict(word=q, edit=a, transport=move, p=p, table=table, estimate=estimate,
                        considered=len(candidates), pruned=pruned)
        from audit_vantage import pack
        pin = digest(pack(forecast))
        row = observation(q, (parent,), ask, pairs, q == cut)
        col = row['column']
        for group, k in table:
            assert sum(col[i] == '1' for i in group) == k
        y = sum(len({col[i] for i in b}) > 1 for b in motion.blocks)/len(motion.blocks)
        row.update(forecast, prediction_pin=pin, split=y, level=active[parent].get('level', 0)+1)
        log.append(row)
        if model is not None:
            if save:
                before.append(model.export())
            if arm != 'frozen':
                model.update(score, (1+y-p)/2, False)
            raw, log = encode(model, log)
            trace.append([q, digest(raw)])
    return dict(history=log, trace=trace), before, raw, model.export() if model is not None else None
