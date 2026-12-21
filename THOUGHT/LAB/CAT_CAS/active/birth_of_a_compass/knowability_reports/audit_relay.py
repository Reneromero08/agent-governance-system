"""Trace interventions, their untried alternatives and the boundaries of closure.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_relay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering reusable interventions through conditional measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
"""
from functools import lru_cache
import json
from random import Random
from resource import getrusage, RUSAGE_SELF
import sys
from time import perf_counter, process_time

from audit_loom import ALPHABET, FreshMeter, HERE, gain, transitions
from loom import FULL, O, Z, vector, normalize
from relay import Relay, choose, PAIRS, PHASE


def devices():
    rng = Random(918100)
    twists = []
    for i in range(4):
        x, y = rng.randrange(4), rng.randrange(4)
        twists.append((0, x, y, (i-x-y) % 4))
    order = list(range(4))*12
    rng.shuffle(order)
    used = set()
    for i in order:
        while True:
            cells = tuple(rng.choice(ALPHABET) for _ in range(rng.randint(2, 15)))
            if cells not in used:
                used.add(cells)
                yield twists[i], cells
                break


def probe(p, k):
    return tuple(''.join(PHASE[PHASE.index(s)*j % 4] for s in p) for j in range(k))


@lru_cache(None)
def local(c, d, rows):
    return gain(c, d, rows)


def oracle(cells, d, recipe):
    n = sum(map(len, cells))
    if len(recipe) % n:
        return Z
    v, j = O, 0
    for _ in range(len(recipe)//n):
        for c in cells:
            v *= local(c, d, recipe[j:j+len(c)])
            j += len(c)
            if not v:
                return Z
    return v


def options(cells, d):
    n = sum(map(len, cells))
    return frozenset(p for p in FULL if oracle(cells, d, probe(p, n)))


def verify_events(m, row):
    for j, e in enumerate(row['events']):
        w, i, index = e['w'], e['i'], e['parent']
        if index is None:
            assert w == row['word'] and e['depth'] == 1
        else:
            assert index < j
            pred = row['events'][index]
            k, v = pred['i'], pred['w']
            assert i == k+1 and e['depth'] == pred['depth']+1
            assert w[:k] == v[:k] and w[k+2:] == v[k+2:] and v != w
            assert w[k:k+2] in dict(pred['table'])
        assert m.log[tuple(w)]
        t = {a: m.log[tuple(w[:i]+a+w[i+2:])] for a in PAIRS}
        assert normalize(t) == e['table']


class Grader:
    def __init__(self, arm):
        self.agent = Relay(arm)
        self.indices = []
        self.depths = {}

    def run(self, cells, d, truth, i):
        records = self.agent.records.copy()
        meter = FreshMeter(transitions(cells, d))
        row = self.agent.encounter(meter.read, i)
        assert len(set(row['plan'])) == 4
        assert row['winner'] == next((p for p in row['plan'] if p in truth), None)
        for recipe, signal in meter.log.items():
            assert oracle(cells, d, recipe) == signal
        if row['winner']:
            assert len(row['word']) == sum(map(len, cells)) and meter.log[tuple(row['word'])]
            if 'events' in row:
                verify_events(meter, row)
                assert set(row['predicted']) >= truth
                if self.agent.arm == 'live':
                    assert not row['capped'] and not row['conflict']
                    assert set(row['predicted']) == truth
            lost = []
            if self.agent.arm in ('live', 'flat', 'recent'):
                assert len(self.indices) == len(records)
                for j, parent in enumerate(self.indices):
                    alt, _ = choose(records[:j]+records[j+1:], i, self.agent.arm)
                    if truth.isdisjoint(alt):
                        lost.append((parent, alt))
                self.indices.append(i)
            self.depths[i] = 1+max((self.depths[j] for j, _ in lost), default=0)
            row.update(lost=lost, depth=self.depths[i])
        row.update(reads=len(meter.log), ops=meter.ops, additions=6*meter.slots,
                   weights=8*meter.slots, max_bits=meter.bits,
                   digest=meter.digest.hexdigest(),
                   mixed=sum(any(len(r) > 1 for r in p) for p in meter.log))
        return row


def alien():
    # Single-use length-three devices, ordinary coefficients indexed by
    # the repeated letter. Two additional disjoint routes can cancel.
    def value(weights, recipe):
        if len(recipe) != 3:
            return Z
        a, b, c = map(vector, recipe)
        return sum((a[j]*b[j]*c[j]*n for j, n in enumerate(weights)), Z)
    history = []
    initial = choose([], 0, 'live')[0][0]
    r = vector(initial)
    # Retain the failed, unadjusted construction. For any first program
    # rephase the extra paths so their initial weighted gains are +1,-1.
    adjusted = (2, O/(r[1]*r[1]*r[1]), -O/(r[2]*r[2]*r[2]))
    for weights in ((2, 0, 0), (2, 1, -1), adjusted):
        log = {}
        def read(p):
            log[p] = value(weights, p)
            return log[p]
        r = Relay('live').encounter(read, 0)
        assert r['word'] == '000' and len(r['predicted']) == 64
        history.append(log)
    assert list(history[0]) == list(history[1])
    unequal = [(p, v, history[1][p]) for p, v in history[0].items() if history[1][p] != v]
    assert len(unequal) == 1 and unequal[0][0] == probe(initial, 3)
    witness = probe('+-++', 3)
    gains = [value(w, witness) for w in ((2, 0, 0), (2, 1, -1))]
    assert gains == [2*O, Z]
    assert list(history[0].items()) == list(history[2].items())
    altered = initial[0]+PHASE[(PHASE.index(initial[1])+2) % 4]+initial[2:]
    other = probe(altered, 3)
    assert other not in history[0]
    response = [value(w, other) for w in ((2, 0, 0), adjusted)]
    assert response == [2*O, Z]
    return dict(initial_failure=unequal, original_witness=witness, original_gains=gains,
                adjusted=adjusted, identical_reads=len(history[0]), witness=other, gains=response)


def census():
    graders = {arm: Grader(arm) for arm in ('live', 'flat', 'recent', 'cold', 'fixed')}
    for i, (d, cells) in enumerate(devices()):
        truth = options(cells, d)
        arms = {a: g.run(cells, d, truth, i) for a, g in graders.items()}
        yield dict(index=i, offsets=d, cells=cells, truth=sorted(truth), arms=arms)
    yield dict(alien=alien())


def main(write):
    start, cpu = perf_counter(), process_time()
    path = HERE/'relay_stream.jsonl'
    old = path.read_text().splitlines(keepends=True) if path.exists() else []
    with path.open('a' if write else 'r') as f:
        for i, row in enumerate(census()):
            line = json.dumps(row, sort_keys=True, default=str, separators=(',', ':'))+'\n'
            if i < len(old):
                assert old[i] == line
            else:
                assert write
                f.write(line)
                f.flush()
            if 'arms' in row:
                print(i, ''.join('+' if v['winner'] else '-' for v in row['arms'].values()),
                      row['arms']['live'].get('depth'), flush=True)
        assert i == 48 and len(old) <= 49
    print('elapsed cpu KiB', perf_counter()-start, process_time()-cpu,
          getrusage(RUSAGE_SELF).ru_maxrss, local.cache_info())


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
