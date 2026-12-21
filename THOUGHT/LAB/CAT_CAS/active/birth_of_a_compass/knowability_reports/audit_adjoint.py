"""Blind plants, exact physical identities and all-continuation checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_adjoint.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning reproducible instruments from action identities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
import json
import sys
from itertools import product
from pathlib import Path
from random import Random
from resource import getrusage, RUSAGE_SELF
from time import perf_counter, process_time

import echo
import echo_plant as ep
import interference
from adjoint import Memory, Virtual, synthesize, Q, LETTERS, QQ_I, Z, O
from audit_echo import mix, inner, span
from audit_interference import Instrument, SETTINGS

HERE = Path(__file__).resolve().parent


def unitary(rng, n, size):
    ids = list(range(n))
    rng.shuffle(ids)
    a = ep.identity(n)
    units = (ep.U, (0, 1), (-1, 0), (0, -1))
    for first in range(0, n-size+1, size):
        cycle = ids[first:first+size]
        angles = [rng.randrange(4) for _ in range(size-1)]
        angles.append(-sum(angles))
        for i, j, theta in zip(cycle, cycle[1:]+cycle[:1], angles):
            a[i][i], a[j][i] = ep.Z, units[theta % 4]
    return a


def hermitian(rng, n):
    a = ep.identity(n)
    for i in range(n):
        for j in range(i, n):
            x = rng.randrange(3)-1
            y = rng.randrange(3)-1 if i != j else 0
            a[i][j], a[j][i] = (x, y), (x, -y)
    return a


def combine(a, b, sign):
    return [[(x+sign*u, y+sign*v) for (x, y), (u, v) in zip(r, s)] for r, s in zip(a, b)]


def worlds():
    rng = Random(824019)
    for n in (1, 5, 4, 7, 9, 6, 8, 10):
        for name in 'JLR':
            u, v = unitary(rng, n, 3), unitary(rng, n, 4)
            h, k = hermitian(rng, n), hermitian(rng, n)
            if name == 'J':
                a = [u, v, h, k]
            elif name == 'L':
                a = [combine(u, v, j) for j in (1, -1)]+[h, k]
            else:
                a = [combine(x, y, j) for j in (1, -1) for x, y in ((u, h), (v, k))]
            yield name, n in (1, 4, 7, 9), False, ep.Plant(a, None)
            if n in (6, 8, 10):
                mirror = [[[(x, -y) for x, y in row] for row in m] for m in a]
                yield name, False, True, ep.Plant(mirror, None)


def analytic(name):
    # Independent algebraic identities from the privileged generator.
    def add(p, q, sign):
        return {w: p.get(w, 0)+sign*q.get(w, 0) for w in sorted(p.keys() | q.keys())
                if p.get(w, 0)+sign*q.get(w, 0)}

    def split(a, b, sign):
        return {a: Q(1, 2), b: Q(sign, 2)}

    def power(p, n):
        out = {}
        for letters in product(p, repeat=n):
            t = Q(1)
            for k in letters:
                t *= p[k]
            out[''.join(letters)] = t
        return out

    h, k = {'2': Q(1)}, {'3': Q(1)}
    if name == 'J':
        return {'0': {'00': Q(1)}, '1': {'111': Q(1)}, '2': h, '3': k}
    if name == 'L':
        u, v = power(split('0', '1', 1), 2), power(split('0', '1', -1), 3)
        return {'0': add(u, v, 1), '1': add(u, v, -1), '2': h, '3': k}
    u, v = power(split('0', '2', 1), 2), power(split('1', '3', 1), 3)
    h, k = split('0', '2', -1), split('1', '3', -1)
    return {'0': add(u, h, 1), '1': add(v, k, 1), '2': add(u, h, -1), '3': add(v, k, -1)}


def evaluate(w, vec, recipe):
    out = [Z]*w.n
    for p, coeff in recipe.items():
        x = vec
        for a in p:
            x = ep.act(w.ops[a], x)
        for i, (u, v) in enumerate(x):
            out[i] += QQ_I(coeff*u, coeff*v)
    return tuple(out)


def laws(w, programs, training=None):
    good = []
    for k, recipe in programs.items():
        if training is not None:
            P = [w.vector(p) for p in training]
            for p in training:
                q = w.source
                for a in p:
                    q = ep.act(w.ops[a], q)
                y = evaluate(w, q, recipe)
                dual = tuple(QQ_I(*v) for v in ep.act(w.reverse[k], q))
                assert all(inner(x, y) == inner(x, dual) for x in P)
        if all(evaluate(w, v, recipe) == tuple(QQ_I(*t) for t in ep.act(w.reverse[k], v))
               for v in ep.identity(w.n)):
            good.append(k)
    return ''.join(sorted(good))


def future(w, r, old=False):
    if r['status'] != 'certified':
        return dict(status=r['status'])
    P = [w.vector(p) for p in r['prep']]
    n = len(P)
    outputs = [r['cache'][p if old else (p,)] for p in r['prep']]
    assert outputs == [x[0] for x in P]
    if all(mix(P, r['edges'][j, a]) == w.vector(p+a)
           for j, p in enumerate(r['prep']) for a in LETTERS):
        return dict(status='exact', proof='images')
    # A wrong hidden realization might still have correct observable outputs.
    queue = [('', w.vector(''), (O,)+(Z,)*(n-1))]
    basis = []
    for p, x, c in queue:
        if echo.dot(outputs, c) != x[0]:
            return dict(status='wrong', witness=p)
        if span(basis+[x+c]) == len(basis):
            continue
        basis.append(x+c)
        for a in LETTERS:
            co = mix([r['edges'][j, a] for j in range(n)], c)
            queue.append((p+a, w.vector(p+a), co))
    return dict(status='exact', proof='joint')


def physical(m, model):
    assert m.seen == model['cache'] and m.cost == model['stats']['ops']
    return dict(**future(m.w, model), rank=len(model['prep']), lamp=m.lamp, pairs=m.pairs,
                ops=m.cost, digest=m.digest.hexdigest(), templates=model['stats']['templates'])


def deploy(w, programs):
    lamp = ep.Meter(w)
    virtual = Virtual(lamp.read, programs)
    r = virtual.run()
    assert lamp.cost == virtual.cost and lamp.seen == set(virtual.seen)
    score = future(w, r)
    valid = laws(w, programs)
    if valid == LETTERS:
        assert score['status'] in ('exact', 'physical cap', 'expression cap', 'cap')
    return dict(**score, laws=valid, rank=len(r['prep']), lamp=len(lamp.seen), ops=lamp.cost,
                pairs=0, virtual=virtual.pairs, products=virtual.inner_calls,
                terms=virtual.terms, used=''.join(sorted(virtual.used)),
                digest=lamp.digest.hexdigest(), prep=r['prep'])


def previous(w, mode):
    m = ep.Meter(w)
    r = echo.learn(m.read, 'old', {}, mode=mode)
    return dict(**future(w, r, True), rank=len(r['prep']), lamp=len(m.seen), pairs=0,
                ops=m.cost, digest=m.digest.hexdigest())


def census():
    memory, retained, powers = Memory(), {}, {}
    for name, training, mirror, w in worlds():
        row = dict(name=name, n=w.n, training=training, mirror=mirror)
        setting = SETTINGS['JLR'.index(name)+1]
        assert laws(w, analytic(name)) == LETTERS
        m = Instrument(w, setting)
        if training:
            before = memory.rules.get(name, {})
            model, programs, stats = memory.study(name, m.read, m.measure)
            row['physical'] = physical(m, model)
            if model['status'] == 'certified':
                retained.setdefault(name, []).append((w, model['prep']))
                powers[name], row['power_stats'] = synthesize(memory.examples[name], True)
                for other, p in retained[name]:
                    laws(other, programs, p)
                    laws(other, powers[name], p)
                row.update(stats=stats, rules=programs, powers=powers[name],
                           before=laws(w, before), after=laws(w, programs))
            yield row
            continue
        model = interference.learn(m.read, m.measure, name, {}, orient=False)
        row['physical'] = physical(m, model)
        programs = memory.rules.get(name, {})
        arms = dict(live=deploy(w, programs), powers=deploy(w, powers.get(name, {})),
                    erased=deploy(w, {}), oracle=deploy(w, analytic(name)),
                    echo=previous(w, 'live'), broad=previous(w, 'broad'))
        if w.n != 5 and not mirror:
            for k in LETTERS:
                arms['cut'+k] = deploy(w, {j: p for j, p in programs.items() if j != k})
        yield dict(**row, arms=arms)


def boundaries():
    ring, zero = ep.violation()
    sink = ep.Plant([[[ep.Z, ep.Z], [ep.U, ep.U]]]*4, None)
    result = {}
    for tag, w in [('sink', sink), ('zero', zero)]:
        meter = Instrument(w, SETTINGS[1])
        model, rules, stats = Memory().study(tag, meter.read, meter.measure)
        assert laws(w, rules, model['prep']) == (LETTERS if tag == 'zero' else '')
        result[tag] = dict(physical=physical(meter, model), rules=rules, stats=stats,
                           ring=deploy(ring, rules))
    assert result['zero']['ring']['status'] == 'wrong'
    return result


def main(write):
    path = HERE/'adjoint_stream.jsonl'
    previous_rows = path.read_text().splitlines(keepends=True) if path.exists() else []
    start, cpu = perf_counter(), process_time()
    with path.open('a' if write else 'r') as f:
        def emit(i, row):
            line = json.dumps(row, sort_keys=True, default=str, separators=(',', ':'))+'\n'
            if i < len(previous_rows):
                assert previous_rows[i] == line, i
            else:
                assert write
                f.write(line)
                f.flush()

        for i, row in enumerate(census()):
            emit(i, row)
            print(i, row['name'], row['n'], row.get('stats', row.get('arms', {}).get('live', {}).get('status')), flush=True)
        assert i == 32 and len(previous_rows) <= 34
        emit(33, boundaries())
    print('elapsed cpu peak KiB', perf_counter()-start, process_time()-cpu,
          getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
