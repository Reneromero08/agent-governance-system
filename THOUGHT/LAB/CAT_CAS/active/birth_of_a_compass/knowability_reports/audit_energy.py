"""Check energy identities symbolically and replay all registered deployments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_energy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving primitive actions and a closure test from measured operator identities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
import json
import sys
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from resource import getrusage, RUSAGE_SELF
from time import perf_counter, process_time

from adjoint_identity import normal, proof, STAR, EXPAND
from audit_adjoint import (worlds, combine, hermitian, unitary, ep, Instrument, SETTINGS,
                           Memory, physical, evaluate, mix, span, echo, future, LETTERS,
                           QQ_I, Z, O)
from audit_echo import inner
from energy import Solver, short_sum, invent, Stop

HERE = Path(__file__).resolve().parent
GATE = HERE.parents[3]/'_research/gates/compass-counterfactual'
CASES = [('split825801', 'L', 825801, (5, 7, 9)),
         ('mixed825802', 'R', 825802, (5, 7, 9)),
         ('narrow825803', 'R', 825803, (4, 5, 6))]


def dumps(row):
    return json.dumps(row, default=str, sort_keys=True, separators=(',', ':'))


def symbolic(name, rules, total):
    if proof(name, json.loads(dumps(rules))) != LETTERS or total is None:
        return False
    alphabet = EXPAND[name]
    expected = normal((x+STAR[y.upper()], -1 if y.islower() else 1)
                      for a in alphabet for x, y in product(a, repeat=2))
    observed = normal((''.join(t), str(weight)) for w, weight in total.items()
                      for t in product(*(alphabet[int(k)] for k in w)))
    return expected == observed


def prepare():
    memory = Memory()
    ledger = {'L': [], 'R': []}
    old = [json.loads(line) for line in (HERE/'adjoint_stream.jsonl').read_text().splitlines()]
    for i, (name, training, _, w) in enumerate(worlds()):
        if not training or name not in ledger:
            continue
        m = Instrument(w, SETTINGS['JLR'.index(name)+1])
        r, rules, stats = memory.study(name, m.read, m.measure)
        record = physical(m, r)
        assert record == old[i]['physical'] and json.loads(dumps(rules)) == old[i]['rules']
        ledger[name].append(dict(**record, n=w.n, stats=stats,
                                 longest=max(len(p or '') for ps in m.seen for p in ps)))
    bank = {}
    for name, charges in ledger.items():
        rules = memory.rules[name]
        total, stats = short_sum(memory.examples[name])
        bank[name] = dict(rules=rules, energy=total, directions=invent(rules),
                          identity=symbolic(name, rules, total), training=charges, fit=stats)
    return bank


def devices(key, name, seed, dimensions):
    rng = Random(seed)
    for n in dimensions:
        u, v = unitary(rng, n, 3), unitary(rng, n, 4)
        h, k = hermitian(rng, n), hermitian(rng, n)
        if key.startswith('narrow'):
            for a in (h, k):
                for i in range(n):
                    for j in range(n):
                        if i != j:
                            a[i][j] = ep.Z
        if name == 'L':
            a = [combine(u, v, j) for j in (1, -1)]+[h, k]
        else:
            a = [combine(x, y, j) for j in (1, -1) for x, y in ((u, h), (v, k))]
        conjugate = [[[(b, -c) for b, c in row] for row in matrix] for matrix in a]
        yield ep.Plant(a, None), ep.Plant(conjugate, None)


def verify(w, solver):
    # Hidden vectors never enter the controller. Check primal and dual
    # preparations separately, including every prefix before a refusal.
    P = [evaluate(w, w.source, f) for f, _ in solver.basis]
    if span(P) != len(P):
        return False
    for j, (_, q) in enumerate(solver.basis):
        dual = tuple(echo.flip(evaluate(w, e, q)[0]) for e in ep.identity(w.n))
        if dual != P[j]:
            return False
        if j:
            step = solver.events[j-1]
            if not inner(P[j], P[j]) or step['j'] >= j:
                return False
    if not hasattr(solver, 'outputs'):
        return True
    if solver.outputs != [x[0] for x in P] or P[0] != w.vector(''):
        return False
    for j, v in enumerate(P):
        for a in LETTERS:
            image = tuple(sum((QQ_I(b, c)*v[i] for i, b, c in op), Z)
                          for op in w.ops[a])
            if image != mix(P, solver.edges[j, a]):
                return False
    return True


def bill(m):
    return dict(lamp=len(m.seen), pairs=0, longest=max(map(len, m.seen), default=0),
                ops=m.cost, digest=m.digest.hexdigest())


def run(w, bank, mode):
    m = ep.Meter(w)
    if mode == 'direct':
        r = echo.learn(m.read, 'direct', {}, mode='broad')
        return dict(**bill(m), **future(w, r, True), rank=len(r['prep']))
    s = Solver(m.read, bank['rules'], bank['energy'], mode)
    try:
        s.run()
        status = 'exact'
    except Stop as exc:
        status = str(exc)
    if not verify(w, s):
        status = 'wrong'
    assert s.ops == m.cost and set(s.cache) == m.seen
    return dict(**bill(m), status=status, terms=s.terms, tests=s.tests, defects=s.defects,
                norms=s.norms, rank=len(s.basis), events=s.events, recipes=s.basis)


def budget(records):
    reads = [s['lamp']+s['pairs'] for s in records]
    ops = [s['ops'] for s in records]
    return {'value': sum(reads)+sum(ops),
            'costs': {'max reads': max(reads), 'max applications': max(ops),
                      'max word': max(s['longest'] for s in records)}}


def compare(bank, rows):
    costs, valid = {}, {}
    for arm in rows[0]['arms']:
        observed = [row['arms'][arm] for row in rows]
        costs[arm] = budget(observed+([] if arm == 'direct' else bank['training']))
        valid[arm] = all(z['status'] == 'exact' for z in observed)
    def signature(r):
        return tuple(r[k] for k in ('status', 'lamp', 'ops', 'longest', 'terms', 'recipes'))
    noise = sum(signature(row['arms']['live']) != signature(row['arms']['mirror']) for row in rows)
    best = min(('direct', 'ordinary'), key=lambda a: (not valid[a], costs[a]['value']))
    signal = max(0, costs['ordinary']['value']-costs['live']['value']) if valid['ordinary'] else 0
    correct = bank['identity'] and valid['live'] and valid['mirror'] and valid[best]
    return dict(candidate=costs['live'], baseline=costs[best], valid=correct,
                uncertainty=0, signal=signal, noise=noise), dict(best=best, costs=costs, exact=valid)


def main(write):
    start, cpu = perf_counter(), process_time()
    path = HERE/'energy_stream.jsonl'
    prior = path.read_text().splitlines(keepends=True) if path.exists() else []
    with path.open('a' if write else 'r') as f:
        def emit(row):
            line = dumps(row)+'\n'
            if prior:
                assert line == prior.pop(0)
            else:
                assert write
                f.write(line)
                f.flush()
        libraries = prepare()
        emit(libraries)
        results = {}
        for key, name, seed, dimensions in CASES:
            bank = libraries[name]
            print(key, 'identity', bank['identity'], dumps(bank['energy']), flush=True)
            rows = []
            for w, mirror in devices(key, name, seed, dimensions):
                arms = {k: run(w, bank, k) for k in ('live', 'ordinary', 'direct', 'sealed', 'individual')}
                arms['mirror'] = run(mirror, bank, 'live')
                row = dict(key=key, n=w.n, arms=arms)
                emit(row)
                rows.append(row)
                print(key, w.n, [(k, a['status'], a['lamp']) for k, a in arms.items()], flush=True)
            results[key], audit = compare(bank, rows)
            emit(dict(key=key, audit=audit))
        assert not prior
    digest = sha256((GATE/'004.plan.json').read_bytes()).hexdigest()
    pairs = dict(plan_sha256=digest, trials=['energy-and-cancellation'], rows=results)
    target = HERE/'energy_pairs.json'
    content = json.dumps(pairs, sort_keys=True, indent=2)+'\n'
    if write and not target.exists():
        with target.open('x') as f:
            f.write(content)
    assert target.read_text() == content
    print('elapsed cpu peak KiB', perf_counter()-start, process_time()-cpu, getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
