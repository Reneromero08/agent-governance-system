"""Infer additive tree computations from paid context experiments.

FRAME: readout
OFF-FRAME: scalar cost returned on ordered binary trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_selvedge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discovering which substitutions preserve experimental cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from itertools import product


def short(tree):
    return len(tree), tree


def fill(context, tree):
    return context.replace('?', tree)


def boundary(reps):
    return sorted(['0', '1']+[a+b+'+' for a in reps for b in reps], key=short)


def grow(contexts, siblings):
    for c in sorted(['?']+contexts, key=short):
        for r in sorted(siblings, key=short):
            for pair in ['?'+r+'+', r+'?+']:
                yield fill(c, pair), c


def compile_model(reps, classify, buy):
    def node(t, children=0):
        return [classify(t), buy(t)-children]
    return dict(leaves=[node(x) for x in '01'],
                joins=[[node(x+y+'+', buy(x)+buy(y)) for y in reps] for x in reps])


def learn(bound, buy, full=False):
    reps = ['0']
    tests, events, branch = [], [], {}
    paths = [()]
    def delta(t, c):
        return buy(fill(c, t))-buy(t)
    def path(t):
        if full:
            return tuple((c, delta(t, c)) for c in tests)
        p = ()
        while p in branch:
            c = branch[p]
            p += ((c, delta(t, c)),)
        return p

    def challenge(rows):
        # If substituting the representative anywhere were sound,
        # adding a common operation could never invalidate the equality.
        bc = boundary(reps)
        for siblings in (reps, sorted(set(bc)-set(reps), key=short)):
            for c, outer in grow(tests, siblings):
                for t, j in rows:
                    if t != reps[j] and delta(t, c) != delta(reps[j], c):
                        return c, outer, t, j
        raise ValueError("closure exhausted below requested bound")

    while True:
        paths = [path(x) for x in reps]
        index = {p:i for i,p in enumerate(paths)}
        assert len(index) == len(reps) <= bound
        rows = []
        for t in boundary(reps):
            p = path(t)
            if p not in index:
                reps.append(t)
                events.append(dict(new=t, proof=[list(pair) for pair in p]))
                break
            rows.append((t, index[p]))
        else:
            if len(reps) == bound:
                break
            c, outer, t, j = challenge(rows)
            if not full:
                branch[paths[j]] = c
            tests.append(c)
            events.append(dict(split=c, parent=outer, old=reps[j], new=t,
                               replies=[delta(reps[j], c), delta(t, c)]))
    model = compile_model(reps, lambda t:index[path(t)], buy)
    return dict(reps=reps, tests=tests, events=events, model=model)


def tile(word, choice):
    if choice == '0':
        return word
    return ''.join(str(int(x)^int(y)) for x,y in zip(word, '0'+word))


def encode(word, code):
    return ''.join(tile(word[4*i:4*i+4], c) for i,c in enumerate(code))


def optimize(model, word):
    def join(a, b):
        k, toll = model['joins'][a[0]][b[0]]
        return k, a[1]+b[1]+toll
    def add(d, state, cost, text):
        if state not in d or (cost, text) < d[state]:
            d[state] = cost, text
    def solve(w):
        d = {}
        if len(w) == 4:
            for option in '01':
                a,b,c,e = [model['leaves'][int(x)] for x in tile(w, option)]
                add(d, *join(join(a,b), join(c,e)), option)
            return d
        m = len(w)//2
        for (a,(p,u)), (b,(q,v)) in product(solve(w[:m]).items(), solve(w[m:]).items()):
            add(d, *join((a,p),(b,q)), u+v)
        return d
    return min(solve(word).values())
