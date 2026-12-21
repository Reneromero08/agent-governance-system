"""An executable model can criticize the next model's proposed equivalences.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_dialect.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing transfer of learned experiments across real text recognizers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software calibration on Python text parsers, no hardware claim
"""
from collections import Counter
from dataclasses import dataclass

ALPHABET = '012+-.e_j/ '
CAP = 768
LIMIT = 10
INDEX = {a: i for i, a in enumerate(ALPHABET)}


@dataclass(frozen=True)
class Machine:
    prefixes: tuple
    suffixes: tuple
    finals: tuple
    edges: tuple

    def predict(self, word):
        q = 0
        for a in word:
            q = self.edges[q][INDEX[a]]
        return self.finals[q]


class Incomplete(Exception):
    pass


def learn(call, teachers, rotate=False):
    """The only external interface is call(word). All teachers are local."""
    stats = Counter()
    seen = {}
    votes = {}
    changes = []
    suffixes = ['']
    prefixes = ['']
    last = None
    pending = None

    def read(w):
        stats['lookups'] += 1
        if w not in seen:
            if len(w) > LIMIT:
                raise Incomplete('length')
            if len(seen) == CAP:
                raise Incomplete('calls')
            seen[w] = call(w)
        return seen[w]

    def signature(x):
        return tuple(read(x + s) for s in suffixes)

    def close():
        ids = {signature(x): i for i, x in enumerate(prefixes)}
        assert len(ids) == len(prefixes)
        edges = []
        # Appending extends this traversal until all new states have edges.
        for p in prefixes:
            row = []
            for a in ALPHABET:
                x = p + a
                key = signature(x)
                if key not in ids:
                    ids[key] = len(prefixes)
                    prefixes.append(x)
                row.append(ids[key])
            edges.append(tuple(row))
        return Machine(tuple(prefixes), tuple(suffixes),
                       tuple(read(p) for p in prefixes), tuple(edges))

    def predictions(w):
        if w not in votes:
            translated = (''.join(ALPHABET[(INDEX[a]+1) % len(ALPHABET)] for a in w)
                          if rotate else w)
            votes[w] = sum(int(t.predict(translated)) << i
                           for i, t in enumerate(teachers))
            stats['critic_steps'] += len(teachers) * len(w)
        return votes[w]

    def choose(m):
        tests = []
        for q, p in enumerate(m.prefixes):
            for j, a in enumerate(ALPHABET):
                x = p + a
                y = m.prefixes[m.edges[q][j]]
                if x == y:
                    continue
                for b in ALPHABET:
                    for e in m.suffixes:
                        s = b + e
                        if s in m.suffixes or len(x+s) > LIMIT:
                            continue
                        assert y+s in seen
                        if x+s in seen and seen[x+s] == seen[y+s]:
                            continue
                        stats['proposals'] += 1
                        v = (predictions(x+s) ^ predictions(y+s)).bit_count() if teachers else 0
                        tests.append((-v, len(x+s), x, y, s))
        stats['peak_tests'] = max(stats['peak_tests'], len(tests))
        tests.sort()
        for neg, _, x, y, s in tests:
            fresh = x+s not in seen
            if read(x+s) != seen[y+s]:
                return dict(x=x, y=y, s=s, votes=-neg, fresh=fresh, at=len(seen))
            stats['failed_probes'] += 1
        return None

    try:
        while True:
            candidate = close()
            if pending is not None:
                assert len(candidate.edges) > len(last.edges)
                changes.append(pending)
                pending = None
            last = candidate
            pending = choose(last)
            if pending is None:
                stop = 'local'
                break
            suffixes.append(pending['s'])
    except Incomplete as exc:
        stop = str(exc)
    assert last is not None
    stats.update(teacher_words=len(votes), calls=len(seen),
                 bill=sum(1+len(w) for w in seen),
                 contradictions=sum(last.predict(w) != bit for w, bit in seen.items()))
    return last, dict(stats=dict(stats), changes=changes, pending=pending, stop=stop,
                      observations=list(seen.items()))
