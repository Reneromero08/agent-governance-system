"""Compose possible tests from learned word positions alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_skeleton.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transferring a language of tests without choosing a metric or coefficients
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
from itertools import product
from echo import ZERO, ONE, apply, dot, Stop

ALPHABET = '0123'


class Language:
    def __init__(self, *books):
        # Retain no values, origin labels, preferred book or numerical solver.
        self.choices = {k: tuple(sorted({w for book in books for w in book[k]},
                                       key=lambda w: (len(w), w))) for k in ALPHABET}

    def tests(self, terms):
        for term in terms:
            for path in product(*(self.choices[a] for a in reversed(term))):
                yield ''.join(path)

    def learn(self, lamp, deny=lambda p: False):
        cache, events, edges = {}, [], {}
        prep, tests, inverse = [''], [''], [[ONE]]
        stats = dict(ops=0, generated=0, unique=0, denied=0, predictions=0)

        def ask(w):
            if w not in cache:
                if len(w) > 128 or len(cache) >= 25000 or stats['ops']+2*len(w) > 2000000:
                    raise Stop('lamp cap')
                cache[w] = lamp(w)
                stats['ops'] += 2*len(w)
            return cache[w]

        status = 'open'
        try:
            if ask('') != ONE:
                raise Stop('source')
            for j, parent in enumerate(prep):
                for a in ALPHABET:
                    p = parent+a
                    c = apply(inverse, [ask(p+t) for t in tests])
                    active = [(s, x) for s, x in zip(prep, c) if x]
                    tried = set(tests)
                    for q in self.tests([p]+[s for s, x in active]):
                        if stats['generated'] == 100000:
                            raise Stop('language cap')
                        stats['generated'] += 1
                        if q in tried:
                            continue
                        tried.add(q)
                        stats['unique'] += 1
                        forecast = sum((x*ask(s+q) for s, x in active), ZERO)
                        actual = ask(p+q)
                        stats['predictions'] += 1
                        delta = actual-forecast
                        if not delta:
                            continue
                        if deny(p):
                            stats['denied'] += 1
                            break
                        row = [ask(s+q) for s in prep]
                        v = [dot(row, col)/delta for col in zip(*inverse)]
                        inverse = [[t+x*y for t, y in zip(old, v)]+[-x/delta]
                                   for old, x in zip(inverse, c)]+[[-y for y in v]+[ONE/delta]]
                        events.append(dict(p=p, q=q, parent=j, c=c, actual=actual,
                                           forecast=forecast, reads=len(cache), ops=stats['ops']))
                        edges[j, a] = [ZERO]*len(prep)+[ONE]
                        prep.append(p)
                        tests.append(q)
                        break
                    else:
                        edges[j, a] = c
            if len(edges) == len(prep)*len(ALPHABET):
                status = 'certified'
        except Stop as error:
            status = str(error)
        for col in edges.values():
            col.extend([ZERO]*(len(prep)-len(col)))
        return dict(status=status, cache=cache, edges=edges, prep=prep, tests=tests,
                    inverse=inverse, events=events, stats=stats)
