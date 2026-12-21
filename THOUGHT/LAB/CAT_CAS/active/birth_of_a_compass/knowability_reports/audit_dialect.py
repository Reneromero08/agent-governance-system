"""Sealed black boxes, unexposed long inputs, and isolated teacher interventions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_dialect.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing transfer of learned experiments across real text recognizers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software calibration on Python text parsers, no hardware claim
"""
from collections import Counter, deque
from dataclasses import asdict
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from hashlib import sha256
from ipaddress import IPv4Address
import json
from pathlib import Path
from random import Random
import resource
import sys
from time import perf_counter, process_time

from dialect import ALPHABET, LIMIT, CAP, learn

FILE = Path(__file__).with_name('dialect_stream.jsonl')
ORDER = list(range(9))
Random(753921).shuffle(ORDER)
NAMES = ('int', 'float', 'complex', 'Fraction', 'Decimal', 'json', 'binary', 'identifier', 'IPv4')
MODES = ('live', 'direct', 'last', 'sham')
DIRTY = bytes(range(123, 123+LIMIT))
DIGEST = sha256(DIRTY).digest()


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'))


def digest(x):
    return sha256(encode(x).encode()).hexdigest()


def oversized(i, w):
    # Fraction can allocate an integer exponentially larger than the text.
    return i == 3 and 'e' in w and sum(a.isdigit() for a in w.split('e')[-1]) > 4


def accepts(i, w):
    assert not oversized(i, w), 'oversized exponent, stop without a synthetic label'

    if i == 7:
        return w.isidentifier()
    try:
        if i == 4:
            with localcontext() as c:
                c.traps[InvalidOperation] = True
                Decimal(w)
        elif i == 6:
            int(w, 2)
        else:
            (int, float, complex, Fraction, None, json.loads, None, None, IPv4Address)[i](w)
        return True
    except (ValueError, InvalidOperation, ZeroDivisionError):
        return False


def workload(i):
    """Only used by the evaluator. Each negative differs by a single edit."""
    rng = Random(754000+i)
    pick = rng.choice
    def digits(n, alphabet='012'):
        return ''.join(pick(alphabet) for _ in range(n))
    def numeral():
        return pick('12') + digits(rng.randrange(5, 10))
    def real():
        return pick(('', '-')) + numeral() + '.' + digits(5) + pick(('', 'e+1', 'e-2'))
    def candidate():
        if i in (0, 6):
            s = digits(14, '01' if i == 6 else '012')
            if rng.randrange(2):
                s = s[:5] + '_' + s[5:]
            return pick(('', '-', '+', ' ')) + s + pick(('', ' '))
        if i == 7:
            return pick('ej_') + digits(14, '012ej_')
        if i == 8:
            return '.'.join(pick('12') + digits(2) for _ in range(4))
        if i == 2:
            return real() + pick(('', 'j', '+12j', '-1.0j'))
        if i == 3 and rng.randrange(2):
            return numeral() + '/' + numeral()
        return real()
    yes, no = {}, {}
    for _ in range(100000):
        w = candidate()
        if len(w) <= LIMIT or w in yes or not accepts(i, w):
            continue
        k = rng.randrange(len(w))
        a = pick(ALPHABET)
        z = pick((w[:k]+a+w[k+1:], w[:k]+a+w[k:], w[:k]+w[k+1:]))
        if len(z) <= LIMIT or z in no or oversized(i, z) or accepts(i, z):
            continue
        assert set(w+z) <= set(ALPHABET)
        yes[w] = True
        no[z] = False
        if len(yes) == 256:
            return list(yes.items()) + list(no.items())
    raise AssertionError('insufficient cases')


def acquire(mode, j, history):
    box = ORDER[j]
    tape = bytearray(DIRTY)
    log = []

    def read(word):
        assert len(log) < CAP and len(word) <= LIMIT and set(word) <= set(ALPHABET)
        n = len(word)
        tape[:n] = word.encode()
        try:
            bit = accepts(box, tape[:n].decode())
            log.append((word, bit))
            return bit
        finally:
            tape[:n] = DIRTY[:n]
            assert sha256(tape).digest() == DIGEST and tape == DIRTY

    teachers = [] if mode == 'direct' else history[-1:] if mode == 'last' else history
    machine, r = learn(read, teachers, mode == 'sham')
    assert log == r['observations'] and len(dict(log)) == len(log)
    assert r['stats']['bill'] == sum(len(w)+1 for w, _ in log)
    # Check closure independently from the ledger.
    d = dict(log)
    sig = lambda p: tuple(d[p+s] for s in machine.suffixes)
    states = {sig(p): k for k, p in enumerate(machine.prefixes)}
    assert len(states) == len(machine.edges) == len(machine.prefixes)
    for k, p in enumerate(machine.prefixes):
        assert machine.finals[k] == d[p]
        for h, a in enumerate(ALPHABET):
            assert machine.edges[k][h] == states[sig(p+a)]
    es = ['']
    for t in r['changes'] + ([r['pending']] if r['pending'] else []):
        x, y, s = (t[f] for f in ('x', 'y', 's'))
        assert all(d[x+e] == d[y+e] for e in es)
        assert s[1:] in es and d[x+s] != d[y+s]
        es.append(s)
    assert tuple(es[:1+len(r['changes'])]) == machine.suffixes
    r.update(mode=mode, index=j, parser=NAMES[box], machine=asdict(machine))
    return machine, r


def grade(m, r, test):
    gold = [bit for _, bit in test]
    out = [m.predict(w) for w, _ in test]
    r.update(test=digest(test), correct=sum(a == b for a, b in zip(gold, out)),
             true_positive=sum(out[:256]), true_negative=256-sum(out[256:]),
             direct_bill=sum(len(w)+1 for w, _ in test), prediction=digest(out))


def interventions(mode, ms, records, tests):
    # Earlier effects must pass through the most recently changed critic.
    queue = deque(((i,), None) for i in range(len(ms)-1))
    count = 0
    while queue:
        path, alternate = queue.popleft()
        i = path[-1]
        for j in range(i+1, len(ms)):
            if count == 512:
                yield dict(mode=mode, truncated=True)
                return
            history = ms[:j]
            # Models and training data stay in ms and records. Mask only the vote.
            history[i:i+1] = [] if alternate is None else [alternate]
            m, r = acquire(mode, j, history)
            grade(m, r, tests[j])
            actual = records[j]
            gain = actual['correct'] - r['correct']
            added = sorted(set(ms[j].suffixes) - set(m.suffixes))
            a, b = actual['observations'], r['observations']
            first = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]),
                         min(len(a), len(b)) if a != b else None)
            survives = bool(gain >= 6 and added and first is not None)
            r.update(path=path+(j,), gain=gain, added=added, first=first, survives=survives)
            count += 1
            yield r
            if survives and j+1 < len(ms):
                queue.append((path+(j,), m))


def run():
    raw = {}
    for mode in MODES:
        ms, records = [], []
        for j in range(len(ORDER)):
            m, r = acquire(mode, j, ms)
            ms.append(m)
            records.append(r)
        raw[mode] = ms, records
    tests = [workload(i) for i in ORDER]
    for mode in MODES:
        ms, records = raw[mode]
        for j, (m, r) in enumerate(zip(ms, records)):
            grade(m, r, tests[j])
            yield r
        print(mode, *(sum(r['correct'] for r in records), sum(r['stats']['bill'] for r in records)),
              [r['correct'] for r in records])
    for mode in ('live', 'sham'):
        links = Counter()
        for r in interventions(mode, *raw[mode], tests):
            if r.get('survives'):
                links[len(r['path'])-1] += 1
            yield r
        print(mode, 'paths', dict(links))


def replay(action):
    assert __debug__ and action in ('record', 'check')
    then, cpu = perf_counter(), process_time()
    lines = [encode(r)+'\n' for r in run()]
    payload = ''.join(lines).encode()
    if action == 'record':
        with FILE.open('xb') as f:
            f.write(payload)
    else:
        assert payload == FILE.read_bytes()
    print(len(lines), sha256(payload).hexdigest(), 'wall', perf_counter()-then,
          'cpu', process_time()-cpu, 'peak KiB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    replay(sys.argv[1])
