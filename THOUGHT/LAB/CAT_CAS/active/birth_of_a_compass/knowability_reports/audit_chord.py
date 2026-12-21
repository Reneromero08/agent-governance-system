"""Independent sparse plants, weighted return checks and anonymous rule audits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_chord.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inducing shared constraints from incomplete experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
"""
from copy import deepcopy
from functools import lru_cache
from itertools import product
import json
from random import Random
from resource import getrusage, RUSAGE_SELF
import sys
from time import perf_counter, process_time

from audit_loom import HERE, FreshMeter, transitions, root
from audit_relay import probe
from pulse import O
from chord import (Chord, Theory, KEYS, SLOTS, ALL, UNIVERSE, FULL, Z, vector,
                   admissible, matches, unrestricted_faces)


def devices(mixed):
    rng = Random(919100+mixed)
    twists = []
    for tag in range(4):
        x, y = rng.randrange(4), rng.randrange(4)
        twists.append((0, x, y, (tag-x-y) % 4))
    order = list(range(4))*18
    rng.shuffle(order)
    seen = set()
    for tag in order:
        while True:
            subset = rng.sample(KEYS, rng.randint(3, 5))
            cells = subset+[rng.choice(subset) for _ in range(rng.randint(1, 6))]
            rng.shuffle(cells)
            if tuple(cells) not in seen:
                seen.add(tuple(cells))
                yield cells, twists[tag], 0 if mixed and tag == 3 else 2
                break


def signature(d, sign):
    return tuple((sign+d[int(a)]-d[int(b)]) % 4 for a, b in KEYS)


def family(sign):
    return {signature((0,)+d, sign) for d in product(range(4), repeat=3)}


def mask(points):
    return sum(1 << i for i, p in enumerate(ALL) if p in points)


def hardware(cells, d, sign):
    edges = transitions(cells, d)
    if sign == 0:
        for i, pair in enumerate(cells):
            slot = edges[3*i+2]
            k, (a, b) = slot[pair[0]]
            slot[pair[0]] = k, (-a, -b)
    return edges


@lru_cache(None)
def gain(c, d, sign, u, v):
    a, b = map(int, c)
    x, y = vector(u), vector(v)
    return x[a]*y[b]*root(d[b])+x[b]*y[a]*root(sign+d[a])


def expected(cells, d, sign, recipe):
    if len(recipe) % (2*len(cells)):
        return Z
    value = O
    for j in range(0, len(recipe), 2):
        value *= gain(cells[j//2 % len(cells)], d, sign, recipe[j], recipe[j+1])
        if not value:
            break
    return value


def direct(theory):
    # Same irreducibility rule, using observed projections without filling
    # by affine combinations. Compare to the actual active theory.
    out = UNIVERSE
    for s, points in theory.data.items():
        if len(points) < 4**len(s) and unrestricted_faces(points, len(s)):
            accept = 0
            for t in points:
                accept |= matches(dict(zip(s, t)))
            out &= accept
    return out


def compare(theory, target):
    raw = direct(theory)
    space = theory.space
    return dict(size=space.bit_count(), omitted=(target & ~space).bit_count(),
                outside=(space & ~target).bit_count(), raw_size=raw.bit_count(),
                raw_diff=(raw ^ space).bit_count(), raw_error=(raw ^ target).bit_count())


class Audit:
    def __init__(self, arm, target):
        self.policy = Chord(arm)
        self.target = target
        self.erase, self.depth, self.previous = {}, {}, []

    def run(self, index, device, solutions):
        cells, d, sign = device
        record = dict(enumerate(signature(d, sign)))
        meter = FreshMeter(hardware(*device))
        policy = self.policy
        live = policy.arm == 'live'
        before = deepcopy(policy) if live else None
        row = policy.encounter(meter.read, index)
        assert len(set(row['plan'])) == 4
        assert row['winner'] == next((p for p in row['plan'] if p in solutions), None)
        for p, value in meter.log.items():
            assert expected(*device, p) == value
        if row['winner']:
            assert len(row['word']) == 2*len(cells) and meter.log[tuple(row['word'])]
        row.update(reads=len(meter.log), ops=meter.ops, adds=6*meter.slots,
                   products=8*meter.slots, bits=meter.bits, digest=meter.digest.hexdigest(),
                   mixed=sum(any(len(s) > 1 for s in p) for p in meter.log))
        if 'row' in row:
            assert row['row'] == {j: record[j] for j in SLOTS if KEYS[j] in cells}
            assert admissible(row['row']) == solutions
        if live:
            assert len(self.previous) == len(row['inference'])
            for pred, old in zip(row['inference'], self.previous):
                pred['wrong'] = sorted(k for k, v in pred['extra'].items() if old[k] != v)
            if row['winner']:
                lost = []
                for j, other in self.erase.items():
                    alt, _, _ = other.plans(index)
                    if solutions.isdisjoint(alt):
                        lost.append((j, alt))
                    other.memory.append((row['winner'], row['row']))
                    other.theory.observe(row['row'])
                self.erase[index] = before
                self.depth[index] = 1+max((self.depth[j] for j, _ in lost), default=0)
                row.update(lost=lost, depth=self.depth[index], comparison=compare(policy.theory, self.target))
                self.previous.append(record)
        return row


def put_all(t, points):
    for x in sorted(points):
        for skip in SLOTS:
            t.observe({j: x[j] for j in SLOTS if j != skip})


def algebra():
    t = Theory()
    negative, positive = family(2), family(0)
    assert len(negative) == len(positive) == 64 and not negative & positive
    put_all(t, negative)
    result = dict(first=compare(t, mask(negative)), first_rules=t.summary())
    assert all(not (matches(dict(enumerate(x))) & ~t.space) for x in negative)
    # Keep an independent exact copy for the anomalous measurement.
    other = deepcopy(t)
    anomaly = dict(enumerate(signature((0, 0, 0, 0), 2)))
    anomaly[0] = 0
    del anomaly[5]
    before = other.infer(anomaly)
    broken = other.observe(anomaly)
    result.update(anomaly=anomaly, before=before, broken=broken,
                  after=other.infer(anomaly), change=compare(other, mask(negative)))
    put_all(t, positive)
    result.update(both=compare(t, mask(negative | positive)), both_rules=t.summary())
    return result


def historical():
    data = [json.loads(s) for s in (HERE/'relay_stream.jsonl').read_text().splitlines()]
    t = Theory()
    reports = []
    for r in data[:48]:
        x = r['arms']['live']
        if x['winner']:
            row = {}
            for e in x['events']:
                if e['parent'] is None and len(e['table']) == 2:
                    (a, _), (b, v) = e['table']
                    assert a == b[::-1]
                    row[KEYS.index(a)] = {'1': 0, 'I': 1, '-1': 2, '-I': 3}[v]
            t.observe(row)
            reports.append((r['index'], compare(t, mask(family(2)))))
    return reports


def stream():
    for mixed in range(2):
        target = mask(family(2) | (family(0) if mixed else set()))
        arms = {arm: Audit(arm, target) for arm in ('live', 'measured', 'recent', 'cold')}
        for i, device in enumerate(devices(mixed)):
            cells, d, sign = device
            truth = {p for p in FULL if expected(*device, probe(p, 2*len(cells)))}
            yield dict(stream=mixed, index=i, cells=cells, d=d, sign=sign, truth=sorted(truth),
                       arms={a: g.run(i, device, truth) for a, g in arms.items()})
    yield dict(control=algebra(), history=historical())


def main(write):
    start, cpu = perf_counter(), process_time()
    path = HERE/'chord_stream.jsonl'
    old = path.read_text().splitlines(keepends=True) if path.exists() else []
    with path.open('a' if write else 'r') as f:
        for i, row in enumerate(stream()):
            line = json.dumps(row, sort_keys=True, default=str, separators=(',', ':'))+'\n'
            if i < len(old):
                assert old[i] == line, i
            else:
                assert write
                f.write(line)
                f.flush()
            if 'arms' in row and i % 8 == 0:
                print(i, row['arms']['live'].get('comparison'), flush=True)
            if 'control' in row:
                print(row['control'])
        assert i == 144 and len(old) <= 145
    print('elapsed cpu KiB', perf_counter()-start, process_time()-cpu,
          getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
