"""Collect contradictions, then compile an experiment schedule on unnamed bits.

FRAME: readout
OFF-FRAME: binary response reconstruction on archived software experiments
CARRIER: software_orbit
REPRO: bash kinetic.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a transferable experimental policy from contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: black-box queries, supplied grammar and symbolic offline check
"""
from collections import defaultdict, Counter
from itertools import combinations
from random import Random


def bits(x):
    while x:
        yield x & -x
        x &= x-1


def pairs(x):
    for i, j in combinations(bits(x), 2):
        yield i | j


def explore(width, sensor, seed, arm, advisor=None):
    """Only the calibration port is accessible. A null hypothesis is label 0."""
    rng = Random(seed+1000)
    singles = list(bits((1 << width)-1))
    labels = dict.fromkeys(pairs((1 << width)-1), 0)
    graph = arm == 'graph'
    history, train = [], []
    stable, frozen = 0, None
    while frozen is None or len(history) < frozen+6:
        t = len(history)
        xs = [rng.getrandbits(width) for _ in range(4)]
        features = {}

        def describe(x):
            if x not in features:
                root = sensor(x)
                changed = sum(sensor(x ^ i) ^ root for i in singles)
                features[x] = [root, changed/width, x.bit_count()/width]
            return features[x]

        k, scores = 0, []
        if frozen is None:
            if arm == 'positive':
                k = next((i for i, x in enumerate(xs) if sensor(x)), 0)
            if advisor and advisor.ready:
                scores = advisor.predict([describe(x) for x in xs])
                k = max(range(4), key=scores.__getitem__)
        x = xs[k]
        f = describe(x)
        y = {i: sensor(x ^ i) for i in singles}
        missed = defaultdict(Counter)
        positives, measured = [], 0
        missed[0][0] = 1  # Include the identically zero operator.
        for pair, pred in labels.items():
            if graph and pred:
                continue
            i = pair & -pair
            reply = f[0] ^ y[i] ^ y[pair ^ i] ^ sensor(x ^ pair)
            measured += 1
            missed[pred][reply] += 1
            if reply:
                positives.append(pair)
                labels[pair] = 1 if graph else pred | (1 << t)
        broken = sum(c[0]*c[1] for c in missed.values())
        if graph:
            # Positive edges have left the null class forever.
            broken = len(positives) * missed[0][0]
        stable = 0 if broken else stable+1
        history.append(dict(x=x, choice=k, features=f, scores=scores,
                            measured=measured, positives=positives, broken=broken))
        if advisor and not advisor.ready:
            p = len(positives)/measured
            train.append((f, 4*p*(1-p)))
            if len(train) == 20:
                advisor.fit(train)
        if frozen is None and ((len(history) >= 20 and stable >= 8) or len(history) == 48):
            frozen = len(history)
            snapshot = labels.copy()
    return snapshot, history, all(r['broken'] == 0 for r in history[frozen:])


def compile_plan(width, labels, mode='lift'):
    """Close pair relations under products, including zero and repeated bits."""
    forbidden = {1 << i: 1 << i for i in range(width)}
    equiv = defaultdict(list)
    for p, tag in labels.items():
        if not tag:
            for i in bits(p):
                forbidden[i] |= p
        else:
            equiv[tag].append(p)

    def blocked(x):
        ans = 0
        for i in bits(x):
            ans |= forbidden[i]
        return ans

    program, layer = [[0]], {0}
    while layer:
        next_layer = set()
        for x in layer:
            banned = blocked(x)
            for i in forbidden:
                if not i & banned:
                    next_layer.add(x | i)
        # In particular a zero inferred by a substitution must propagate
        # even if a different surviving parent generated the same child.
        layer = {x for x in next_layer if all((x ^ i) in layer for i in bits(x))}
        groups = defaultdict(list)
        if mode == 'graph':
            for x in layer:
                groups[blocked(x)].append(x)
        elif mode == 'remove' and layer and next(iter(layer)).bit_count() > 2:
            groups = {x: [x] for x in layer}
        else:
            # Connected components under substitution. A rewrite to a
            # repeated index or known zero kills the whole component.
            unseen = set(layer)
            while unseen:
                seed = unseen.pop()
                component = [seed]
                dead = False
                for x in component:
                    for p in pairs(x):
                        rest = x ^ p
                        for q in equiv[labels[p]]:
                            y = rest | q
                            if rest & q or y not in layer:
                                dead = True
                            elif y in unseen:
                                unseen.remove(y)
                                component.append(y)
                if not dead:
                    groups[seed] = component
        layer = {x for group in groups.values() for x in group}
        program.extend(sorted(sorted(group) for group in groups.values()))
    return program


def execute(program, ask):
    terms = set()
    for group in program:
        m = group[0]
        coefficient = ask(m)
        a = m
        while a:
            a = (a-1) & m
            coefficient ^= int(a in terms)
        if coefficient:
            terms.update(group)
    return terms
