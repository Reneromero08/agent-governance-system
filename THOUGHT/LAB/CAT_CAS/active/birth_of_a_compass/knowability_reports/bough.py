"""Learn a finite continuation rule from positive reference sets.

FRAME: readout
OFF-FRAME: adaptive diagnosis on anonymous directory services
CARRIER: catalytic_tape
REPRO: python3 -B audit_bough.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inferring which earlier answers have to generate new experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product


def learn(read, rows, alphabet, max_length, bound):
    """The callback supplies one bit per reference and literal word."""
    parts = [''.join(x) for k in range(1, max_length+1)
             for x in product(alphabet, repeat=k)]
    support = {(): tuple(range(rows))}
    observed = {}
    log = []

    def expand(path):
        if path not in observed:
            assert len(support[path]) >= 2
            labels = []
            rest = list(support[path])
            for label in parts:
                if not rest:
                    break
                if any(label.startswith(x) for x in labels):
                    continue
                child = path+(label,)
                literal = ''.join(child)
                hits = tuple(i for i in rest if read(i, literal))
                if hits:
                    support[child] = hits
                    labels.append(label)
                    rest = [i for i in rest if i not in hits]
            assert len(labels) == 2 and not rest
            assert all(2*len(support[path+(x,)]) == len(support[path]) for x in labels)
            observed[path] = tuple(sorted(labels))
        return observed[path]

    @lru_cache(None)
    def view(path, h):
        if not h:
            return ()
        return tuple((s, view(path+(s,), h-1)) for s in expand(path))

    # Never equate two states from a matching menu alone. Refine until
    # distinguishable histories exhaust capacity or the universal horizon.
    horizon = max(1, bound-1)
    for h in range(1, horizon+1):
        reps = {}
        queue = [()]
        for path in queue:
            reps.setdefault(view(path, h), path)
            if len(reps) == bound:
                break
            if len(path) < bound-1:
                queue.extend(path+(s,) for s in expand(path))
        log.append([h, len(reps), len(observed)])
        if len(reps) == bound:
            break

    index = {v: i for i, v in enumerate(reps)}
    machine = []
    for path in reps.values():
        machine.append([[s, index[view(path+(s,), h)]] for s in expand(path)])

    def witness(p, q):
        todo = [(p, q, ())]
        for a, b, tail in todo:
            left, right = expand(a), expand(b)
            if left != right:
                s = min(set(left) ^ set(right), key=lambda x: (len(x), x))
                # A segment missing from one menu could itself be two
                # segments. A shortest symmetric difference cannot be.
                return tail+(s,)
            if len(tail)+1 < h:
                todo.extend((a+(s,), b+(s,), tail+(s,)) for s in left)
        raise AssertionError('no distinguishing continuation')

    reps = list(reps.values())
    proofs = [[i, j, witness(p, reps[j])] for i, p in enumerate(reps) for j in range(i)]
    return machine, observed, dict(refinement=log, representatives=reps, witnesses=proofs,
                                   nodes=len(observed), cache=view.cache_info().currsize)


def memory(observed):
    votes = defaultdict(Counter)
    for p, menu in observed.items():
        for i in range(len(p)+1):
            votes[p[i:]][menu] += 1
    return {k: min(v, key=lambda s: (-v[s], s)) for k, v in votes.items()}


def submit(ask, depth, model, mode):
    """No judge feedback. One batch is one call, even for a miss."""
    path = ()
    state = 0
    if mode in ('short', 'extra'):
        options = [(s+t, q) for s, u in model[0] for t, q in model[u]]
        count = 2 if mode == 'short' else 3
        replies = ask([w for w, _ in options[:count]])
        j = next((i for i, reply in enumerate(replies) if reply), count)
        word, state = options[j]
        depth -= 2
    else:
        word = ''
    for _ in range(depth):
        if mode == 'suffix':
            menu = next(model[path[i:]] for i in range(len(path)+1) if path[i:] in model)
            choices = [(s, 0) for s in menu]
        else:
            choices = model[state]
        hit, = ask([word+choices[0][0]])
        s, state = choices[0 if hit else 1]
        if mode == 'fixed':
            state = 0
        if mode == 'suffix':
            path += (s,)
        word += s
    return word
