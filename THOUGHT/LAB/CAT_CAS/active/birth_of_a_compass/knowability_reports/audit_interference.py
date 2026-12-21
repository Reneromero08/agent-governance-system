"""Blind rig generator, independent physical certificates and counterfactuals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_interference.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-calibrated interference and transfer across invisible transitions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
import json
import sys
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from resource import RUSAGE_SELF, getrusage
from time import perf_counter, process_time
from sympy import QQ_I

import echo
import echo_plant as plant
from audit_echo import inner, mix, span, charge
from interference import learn, Z, O, I

HERE = Path(__file__).resolve().parent
SETTINGS = [(3, O, O+I), (7, O+O, O-I-I), (1, O+I, O+O+I), (9, O+O-I, -O+I+I)]


def snapshot(memory):
    # Gaussian rationals cannot be deepcopied. Programs and settings are read-only.
    return {name: state.copy() for name, state in memory.items()}


def cases():
    ring, zero = plant.violation()
    yield 0, 'previous-ring', ring
    yield 0, 'previous-zero', zero
    sink = plant.Plant([[[plant.Z, plant.Z], [plant.U, plant.U]]]*4, None)
    labels, dense = Random(811301), Random(811302)
    silent = {}
    for n in range(4, 8):
        for rig in (1, 2, 3):
            matrices = []
            for _ in range(4):
                m = [[plant.Z]*n for _ in range(n)]
                m[1][0] = plant.U
                for i in range(1, n):
                    for j in range(1, n):
                        m[i][j] = (dense.randrange(3)-1, dense.randrange(3)-1)
                matrices.append(m)
            silent[rig, n] = plant.Plant(matrices, None)
    for rig, n in enumerate((6, 11, 17), 1):
        yield rig, 'sink', sink
        yield rig, 'ring', ring
        matrices = [[[plant.Z]*n for _ in range(n)] for _ in range(4)]
        for i in range(n):
            matrices[labels.randrange(4)][(i+1) % n][i] = (0, 1) if i == n-1 else plant.U
        yield rig, 'signal', plant.Plant(matrices, None)
        for d in range(4, 8):
            yield rig, 'silent', silent[rig, d]
        yield rig, 'again', ring


def actual(setting, mute):
    c, l, r = setting
    z = Z if mute else echo.flip(l)*r
    return QQ_I(c), echo.flip(l)*l, echo.flip(r)*r, QQ_I(2*z.x), QQ_I(-2*z.y)


class Instrument:
    def __init__(self, w, setting, mute=False):
        self.w, self.setting, self.mute = w, setting, mute
        self.unknown = list(QQ_I(*u) for u in w.mixture())
        self.unknown[0] += I
        self.seen, self.digest = {}, sha256()
        self.cost = self.lamp = self.pairs = self.probes = self.probe_ops = 0

    def get(self, p):
        if p is None:
            return (Z,)*self.w.n
        if p == '?':
            return tuple(self.unknown)
        assert len(p) <= 128
        tape = [self.w.source]
        for a in p:
            tape.append(plant.act(self.w.ops[a], tape[-1]))
        signal = tuple(QQ_I(*v) for v in tape[-1])
        for a in reversed(p):
            old = tape.pop()
            assert old == plant.act(self.w.ops[a], tape[-1])
        assert tape == [self.w.source]
        self.cost += 2*len(p)
        return signal

    def note(self, key, value):
        assert key not in self.seen and self.cost <= 2000000 and len(self.seen) < 25000
        self.seen[key] = value
        self.digest.update((repr(key)+'='+str(value)+'\n').encode())
        return value

    def read(self, word):
        assert word not in (None, '?')
        self.lamp += 1
        return self.note((word,), self.get(word)[0])

    def measure(self, p, q):
        c, l, r = self.setting
        before = self.cost
        x, y = self.get(p), self.get(q)
        if '?' in (p, q):
            self.probes += 1
            self.probe_ops += self.cost-before
        self.pairs += 1
        u, v = [l*z for z in x], [r*z for z in y]
        if self.mute:
            signal = inner(u, u)+inner(v, v)
        else:
            joint = [a+b for a, b in zip(u, v)]
            signal = inner(joint, joint)
        assert not signal.y
        return self.note((p, q), QQ_I(c)+signal)


def certify(m, r, rig):
    assert m.seen == r['cache'] and m.cost == r['stats']['ops']
    settings = actual(m.setting, m.mute)
    for known, value in zip(rig['settings'], settings):
        assert known is None or known == value
    # A quadratic identity on the five features, tested on a determining set.
    examples = [(Z, Z), (O, Z), (Z, O), (O, O), (O, I)]
    c, a, b, s, t = settings
    for field in ('real', 'complex'):
        if not rig.get(field):
            continue
        for x, y in examples:
            args = [Z, x, y]
            total = Z
            for weight, (u, v) in zip(rig[field], product(args, repeat=2), strict=True):
                z = echo.flip(u)*v
                total += weight*(c+a*echo.flip(u)*u+b*echo.flip(v)*v+s*QQ_I(z.x)+t*QQ_I(z.y))
            z = echo.flip(x)*y
            assert total == (z if field == 'complex' else QQ_I(z.x))
    if r['status'] != 'certified':
        assert r['mixture'] is None
        return
    P = [m.w.vector(p) for p in r['prep']]
    real = r['field'] == 'real'
    assert P[0] == m.w.vector('') and span([flatten(p, real) for p in P]) == len(P)
    for j, p in enumerate(r['prep']):
        assert r['cache'][p,] == P[j][0]
        for a in '0123':
            co = r['edges'][j, a]
            assert not real or all(not z.y for z in co)
            assert mix(P, co) == m.w.vector(p+a)
        column = [inner(t, P[j]) for t in P]
        if real:
            column = [QQ_I(v.x) for v in column]
        assert mix(tuple(zip(*r['inverse'])), column) == tuple(O if i == j else Z for i in range(len(P)))
    assert real == (r['mixture'] is None)
    if not real:
        assert mix(P, r['mixture']) == tuple(m.unknown)


def flatten(x, real):
    return tuple(QQ_I(t) for z in x for t in (z.x, z.y)) if real else x


def receipt(m, r):
    return dict(status=r['status'], field=r['field'], rank=len(r['prep']),
                lamp=m.lamp, paired=m.pairs, probe_reads=m.probes, probe_ops=m.probe_ops,
                digest=m.digest.hexdigest(), witness=r['witness'],
                mixture=None if r['mixture'] is None else list(map(str, r['mixture'])), **r['stats'])


def chain(m, r, name, prior):
    w = m.w
    real = r['field'] == 'real'

    @lru_cache(None)
    def direction(p):
        x = w.vector(p)
        t = next((v for v in x if v), None)
        return tuple(v/t for v in x) if t else ()

    levels = [[w.vector('')]]
    P = [w.vector(p) for p in r['prep']]
    events, cuts, accepted = [], {}, {0: 0}
    for i, step in enumerate(r['log'], 1):
        p, j = step['p'], step['parent']
        k = len(p)
        assert p[:-1] == r['prep'][j] and i > j and p == r['prep'][i]
        residual = tuple(x-y for x, y in zip(P[i], mix(P[:i], step['c'])))
        z = flatten(residual, real)
        assert inner(z, z) == step['delta'] and step['delta']
        assert all(not inner(flatten(t, real), z) for t in P[:i])
        while len(levels) < k:
            prev = levels[-1]
            nxt = prev.copy()
            rows = [flatten(t, real) for t in prev]
            for t in prev:
                for op in w.ops.values():
                    u = tuple(sum((QQ_I(b, c)*t[h] for h, b, c in row), Z) for row in op)
                    v = flatten(u, real)
                    if span(rows+[v]) > len(rows):
                        nxt.append(u)
                        rows.append(v)
            levels.append(nxt)
        assert all(not inner(flatten(t, real), z) for t in levels[k-1])
        necessary = True
        if j:
            if j not in cuts:
                blocked = direction(r['prep'][j])
                other = Instrument(w, m.setting)
                memory = snapshot(prior)
                alt = learn(other.read, other.measure, name, memory, deny=lambda q: direction(q) == blocked)
                certify(other, alt, memory[name])
                assert all(direction(q) != blocked for q in alt['prep'])
                cuts[j] = dict(**receipt(other, alt), prep=alt['prep'])
            alt = cuts[j]
            necessary = alt['status'] == 'open' and all(
                not inner(w.vector(q), residual) for q in alt['prep'])
        if necessary and accepted.get(j) == k-1:
            accepted[i] = k
        events.append(dict(p=p, parent=j, strict=i in accepted, delta=str(step['delta']),
                           c=list(map(str, step['c'])), reads=step['reads'], ops=step['ops']))
    return dict(events=events, cuts=cuts, strict=max(accepted.values()))


def legacy(w):
    # Give the previous solver a fresh prior. Exhaust the reachable paired
    # span of physical and predicted states to test every future output.
    meter = plant.Meter(w)
    model = echo.learn(meter.read, 'old', {})
    record = charge(meter, model)
    if model['status'] != 'certified':
        return record
    outputs = [model['cache'][p] for p in model['prep']]
    queue = [('', w.vector(''), (O,)+(Z,)*(len(outputs)-1))]
    rows = []
    for p, x, c in queue:
        if x[0] != echo.dot(outputs, c):
            return dict(**record, valid=False, counterexample=p)
        if span(rows+[x+c]) == len(rows):
            continue
        rows.append(x+c)
        for a in '0123':
            nxt = mix([model['edges'][j, a] for j in range(len(c))], c)
            queue.append((p+a, w.vector(p+a), nxt))
    return dict(**record, valid=True)


def direct(w):
    m = plant.Meter(w)
    words = [''.join(p) for k in range(3) for p in product('0123', repeat=k)]
    words += [a*k for k in range(3, 129) for a in '0123']
    hits = [p for p in words if m.read(p).y]
    return dict(lamp=len(m.seen), ops=m.cost, hits=hits, digest=m.digest.hexdigest())


def census():
    memories = {key: {} for key in ('live', 'erased', 'unoriented', 'muted', 'oracle')}
    for tick, (index, kind, w) in enumerate(cases()):
        name = 'ABCD'[index]
        setting = SETTINGS[index]
        arms = {}
        for arm, memory in memories.items():
            if arm == 'erased':
                memory.clear()
            if arm == 'oracle':
                memory.setdefault(name, dict(settings=actual(setting, False)))
            prior = snapshot(memory)
            m = Instrument(w, setting, arm == 'muted')
            r = learn(m.read, m.measure, name, memory, orient=arm != 'unoriented')
            rig = memory[name]
            certify(m, r, rig)
            z = receipt(m, r)
            if arm == 'live':
                z.update(prep=r['prep'], before=prior.get(name), after=rig)
                if r['status'] == 'certified':
                    z.update(chain(m, r, name, prior))
            arms[arm] = z
        yield dict(tick=tick, rig=name, case=kind, dimension=w.n, arms=arms,
                   echo=legacy(w), direct=direct(w))


def main(write):
    path = HERE/'interference_stream.jsonl'
    start, cpu = perf_counter(), process_time()
    prior = path.read_text().splitlines(keepends=True) if path.exists() else []
    with path.open('a' if write else 'r') as f:
        for i, row in enumerate(census()):
            line = json.dumps(row, default=str, sort_keys=True, separators=(',', ':'))+'\n'
            if i < len(prior):
                assert line == prior[i], i
            else:
                assert write
                f.write(line)
                f.flush()
            z = row['arms']['live']
            print(i, row['rig'], row['case'], z['status'], z['field'], z.get('strict'), flush=True)
        assert i == 25 and len(prior) <= 26
    print('elapsed cpu peak KiB', perf_counter()-start, process_time()-cpu,
          getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
