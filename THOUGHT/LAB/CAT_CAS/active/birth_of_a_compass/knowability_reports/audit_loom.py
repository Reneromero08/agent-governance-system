"""Blind phase conventions, hidden cuts, sensor costs and independent determinants.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_loom.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing portable interventions from inferred response factors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
"""
import json
from hashlib import sha256
from itertools import combinations, permutations, product
from math import comb
from random import Random
from resource import getrusage, RUSAGE_SELF
import sys
from time import perf_counter, process_time

from audit_cuts import HERE, ep, det
from audit_pulse import run, QQ_I
from loom import Loom, extend, attempt, FULL, ONES, LETTERS, vector, O, Z

ALPHABET = [''.join(s) for k in (2, 3, 4) for s in combinations(LETTERS, k)]
ROOT = ((1, 0), (0, 1), (-1, 0), (0, -1))
RAMP = tuple(''.join('+i-j'[(a*j) % 4] for a in range(4)) for j in range(4))


def stream(index):
    rng = Random(917002+index)
    offsets = [rng.randrange(4) for _ in LETTERS] if index else [0]*4
    tasks = []
    for s in ALPHABET:
        cells = [s, rng.choice(ALPHABET[:6])]
        rng.shuffle(cells)
        tasks.append(cells)
    rng.shuffle(tasks)
    fresh = [[rng.choice(ALPHABET) for _ in range(n)] for n in range(8, 30, 3)]
    return offsets, tasks, fresh


def transitions(cells, offsets):
    n = sum(2**len(c)-1 for c in cells)
    edges = [dict() for _ in range(n)]
    base = 0
    for c in cells:
        full = 2**len(c)-1
        for mask in range(full):
            for j, a in enumerate(c):
                if mask >> j & 1:
                    continue
                phase = (2*(mask >> (j+1)).bit_count()+mask.bit_count()*offsets[int(a)]) % 4
                edges[base+mask][a] = ((base+(mask | (1 << j))) % n, ROOT[phase])
        base += full
    assert base == n
    return edges


def plant(cells, offsets):
    edges = transitions(cells, offsets)
    m = [[[ep.Z]*len(edges) for _ in edges] for _ in LETTERS]
    for j, row in enumerate(edges):
        for a, (i, v) in row.items():
            m[int(a)][i][j] = v
    return ep.Plant(m, None)


def root(k):
    return QQ_I(*ROOT[k % 4])


def law(c, offsets):
    # Independent word formula using inversions of the emitted letters.
    pairs = []
    for p in permutations(c):
        inv = sum(a > b for i, a in enumerate(p) for b in p[i+1:])
        phase = 2*inv+sum(j*offsets[int(a)] for j, a in enumerate(p))
        pairs.append((''.join(p), root(phase)))
    return tuple((w, v/pairs[0][1]) for w, v in pairs)


def gain(c, offsets, rows):
    assert len(c) == len(rows)
    return det([[vector(r)[int(a)]*root(j*offsets[int(a)]) for a in c]
                for j, r in enumerate(rows)])


def lap(cells, offsets, recipe):
    v, j = O, 0
    for c in cells:
        v *= gain(c, offsets, recipe[j:j+len(c)])
        j += len(c)
    assert j == len(recipe)
    return v


def coverage(offsets, cycle):
    return [c for c in ALPHABET if cycle and all(
        gain(c, offsets, extend(cycle, len(c), i)) for i in range(len(cycle)))]


def calibrate(index, offsets, tasks):
    agent = Loom()
    for i, cells in enumerate(tasks):
        w = plant(cells, offsets)
        prior = agent.cycle
        row = run(w, w.n, i, 'live', agent)
        anchor, ranks, laws = agent.latest
        size = sum(map(len, cells))
        if row['status'] == 'certified':
            assert len(anchor) == size and w.vector(anchor)[0]
            assert ranks == [comb(len(c), j) for c in cells for j in range(len(c))]+[1]
            assert laws == [law(c, offsets) for c in cells]
        supported = coverage(offsets, agent.cycle)
        learned = [c for c in ALPHABET if law(c, offsets) in agent.laws]
        assert len(learned) == len(agent.laws)
        assert not agent.cycle or set(learned) <= set(supported)
        first = [d for d in row['designs'] if d['rank'] == 1 and len(d['recipe']) == size]
        if first and prior:
            assert first[0]['recipe'] == extend(prior, size)
            assert lap(cells, offsets, first[0]['recipe']) == first[0]['delta']
        yield dict(stream=index, index=i, cells=cells, offsets=offsets, prior=prior,
                   cycle=agent.cycle, covered=supported, learned=learned,
                   checks=agent.checks, ranks=ranks, anchor=anchor, result=row,
                   first=first[0]['delta'] if first else None)


COEFF = dict(zip('+i-j', ROOT))
ROWS = {r: [(a, COEFF[s]) for a, s in zip(LETTERS, r)] for r in FULL}
ROWS.update({a: [(a, ep.U)] for a in LETTERS})


def sparse_step(edges, state, r):
    out = {}
    for a, (u, v) in ROWS[r]:
        for j, (x, y) in state.items():
            if a in edges[j]:
                k, (p, q) = edges[j][a]
                h, z = p*u-q*v, p*v+q*u
                t, b = out.get(k, ep.Z)
                out[k] = t+h*x-z*y, b+h*y+z*x
    return {k: val for k, val in out.items() if val != ep.Z}


class FreshMeter:
    def __init__(self, edges):
        self.edges = edges
        self.log = {}
        self.ops = self.slots = self.bits = 0
        self.digest = sha256()

    def read(self, p):
        assert p not in self.log and len(p) <= 128 and len(self.log) < 25000
        self.ops += 2*sum(map(len, p))
        self.slots += sum(len(s) > 1 for s in p)
        assert self.ops <= 2000000
        tape = [{0: ep.U}]
        for r in p:
            tape.append(sparse_step(self.edges, tape[-1], r))
        signal = tape[-1].get(0, ep.Z)
        for r in reversed(p):
            last = tape.pop()
            assert last == sparse_step(self.edges, tape[-1], r)
        assert tape == [{0: ep.U}]
        self.bits = max(self.bits, *(x.bit_length() for x in signal))
        self.log[p] = QQ_I(*signal)
        self.digest.update((repr(p)+'='+str(signal)+'\n').encode())
        return self.log[p]


def grade(i, cells, offsets, arm, cycle):
    meter = FreshMeter(transitions(cells, offsets))
    rng = Random(917004+i)
    def propose(k):
        if arm in ('random', 'direct'):
            return tuple(rng.choice(FULL if arm == 'random' else LETTERS) for _ in range(k))
        return extend(cycle, k) if cycle else ()
    word, recipe, steps = attempt(meter.read, propose)
    length = sum(map(len, cells))
    if word:
        assert len(word) % length == 0 and meter.log[tuple(word)]
        assert len(meter.log) <= len(word)-1+3*len(steps)+1
    comparisons = 0
    for p, value in meter.log.items():
        if len(p) % length:
            assert not value
        else:
            expected = O
            for j in range(0, len(p), length):
                expected *= lap(cells, offsets, p[j:j+length])
                comparisons += 1
            assert expected == value
    assert word or len(meter.log) in (0, 127)
    return dict(word=word, recipe=recipe, steps=steps, reads=len(meter.log),
                bits=meter.bits, ops=meter.ops, additions=meter.slots*6,
                weight_products=meter.slots*8, digest=meter.digest.hexdigest(),
                mixed=sum(any(len(a) > 1 for a in p) for p in meter.log),
                lap_checks=comparisons)


def incompatible():
    counts = [0]*4
    for a, b in product(FULL, repeat=2):
        missing = [j for j in range(4) if not gain('01', [0, j, 0, 0], [a, b])]
        assert len(missing) == 1
        counts[missing[0]] += 1
    assert counts == [1024]*4
    return counts


def census():
    cycles = []
    for index in range(2):
        offsets, tasks, _ = stream(index)
        for row in calibrate(index, offsets, tasks):
            yield row
        cycles.append(row['cycle'])
    for index in range(2):
        offsets, _, fresh = stream(index)
        arms = dict(live=cycles[index], random=None, direct=None, ramp=RAMP,
                    equal=(ONES,), swapped=cycles[1-index])
        for i, cells in enumerate(fresh):
            yield dict(stream=index, index=i, offsets=offsets, cells=cells,
                       arms={a: grade(i, cells, offsets, a, c) for a, c in arms.items()})
    yield dict(incompatible=incompatible())


def main(write):
    start, cpu = perf_counter(), process_time()
    path = HERE/'loom_stream.jsonl'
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
            if 'result' in row:
                print(i, row['result']['status'], row['first'], len(row['learned']),
                      len(row['covered']), row['cycle'], flush=True)
            elif 'arms' in row:
                print(i, [a for a, x in row['arms'].items() if x['word']], flush=True)
        assert i == 38 and len(old) <= 39
    print('elapsed cpu KiB', perf_counter()-start, process_time()-cpu, getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
