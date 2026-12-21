"""Audit every rank certificate against the prefix of the actual observation log.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_cuts.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, growing predictive rank from every cut of an internally detected error
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
from hashlib import sha256
import json
from random import Random
from resource import getrusage, RUSAGE_SELF
import sys
from time import perf_counter, process_time

from audit_skeleton import HERE, cases, Language, solve, previous, future, ep, span
from cuts import Job, Learner, LETTERS, O, Z


def ring(word, closing=ep.U):
    n = len(word)
    matrices = [[[ep.Z]*n for _ in range(n)] for _ in LETTERS]
    for j, k in enumerate(word):
        matrices[int(k)][(j+1) % n][j] = ep.U if j < n-1 else closing
    return ep.Plant(matrices, None)


def devices():
    rng = Random(915617)
    def draw(n):
        return ''.join(str(rng.randrange(4)) for _ in range(n))

    strings = [draw(n) for n in (5, 6, 7)]
    for t in strings:
        yield 'ring', ring(t), 7, t
    for n in (5, 6, 7):
        matrices = [[[(rng.randrange(3)-1, rng.randrange(3)-1) for _ in range(n)]
                     for _ in range(n)] for _ in LETTERS]
        yield 'dense', ep.Plant(matrices, None), 7, None
    for t, z in zip(reversed(strings), [(0, 1), (-1, 0), (0, -1)]):
        yield 'repeat', ring(t, z), 7, t
    for n in (4, 5, 6):
        matrices = []
        for _ in LETTERS:
            order = list(range(n))
            rng.shuffle(order)
            matrices.append([[ep.U if i == j else ep.Z for j in order] for i in range(n)])
        yield 'permutation', ep.Plant(matrices, None), 7, None
    cycle, zero = ep.violation()
    yield 'zero', zero, 7, None
    yield 'uniform', cycle, 7, None
    t = '33'+draw(8)
    yield 'long', ring(t), 10, t
    yield 'long-repeat', ring(t, (0, 1)), 10, t


def det(rows):
    m = [list(row) for row in rows]
    d = O
    for i in range(len(m)):
        k = next((j for j in range(i, len(m)) if m[j][i]), None)
        if k is None:
            return Z
        if k != i:
            m[i], m[k] = m[k], m[i]
            d = -d
        d *= m[i][i]
        for j in range(i+1, len(m)):
            if m[j][i]:
                ratio = m[j][i]/m[i][i]
                m[j] = [x-ratio*y for x, y in zip(m[j], m[i])]
    return d


def depends(w, a, b, dual):
    # A prescribed parent and child must each occupy a single physical
    # coordinate. Cut that parent everywhere and allow all alternative paths.
    def site(p):
        nonzero = [i for i, x in enumerate(w.vector(p, dual)) if x]
        return nonzero[0] if len(nonzero) == 1 else None
    cut, target = site(a), site(b)
    if cut in (0, None) or target in (cut, 0, None):
        return False
    reached = [0]
    for v in reached:
        for mat in (w.reverse if dual else w.ops).values():
            for i, row in enumerate(mat):
                if i != cut and i not in reached and any(j == v for j, _, _ in row):
                    reached.append(i)
    return target not in reached


def check_events(w, job):
    when = {t: i for i, t in enumerate(job.cache, 1)}
    def determinant(P, Q, time):
        rows = [[job.cache[p+q] if when.get(p+q, time+1) <= time else None
                 for p in P] for q in Q]
        assert all(None not in row for row in rows[:-1])
        # A sparse bisection only needs active entries in the new row.
        # Check every unobserved coefficient has a zero cofactor.
        for i, entry in enumerate(rows[-1]):
            if entry is None:
                assert i < len(P)-1
                assert not det([row[:i]+row[i+1:] for row in rows[:-1]])
                rows[-1][i] = Z
        return det(rows)
    depths, owners, checked = [], {}, []
    for number, event in enumerate(job.events):
        n = event['before']
        P, Q = job.P[:n], job.Q[:n]
        time, cuts = event['pivot_reads'], event['cuts']
        base = determinant(P, Q, time)
        assert base
        if event['method'] == 'triangle':
            assert time == event['reads']
            assert len(cuts) == (1 if job.single else len(event['word'])-1)
        for i, (p, q, delta) in enumerate(cuts):
            assert p == job.P[n+i] and q == job.Q[n+i]
            for h in range(i, len(cuts)):
                x = determinant(P+[p], Q+[cuts[h][1]], time)/base
                if i == h:
                    assert x and str(x) == delta
                else:
                    assert not x
        # The physical state check is separate from evidence available to the learner.
        upto = n+len(cuts)
        assert span([w.vector(p) for p in job.P[:upto]]) == upto
        assert span([w.vector(q, True) for q in job.Q[:upto]]) == upto
        parents = []
        if event['method'] == 'triangle':
            j, k = event['outer']
            parents = [(j, P[j], cuts[0][0], False), (k, Q[k], cuts[-1][1], True)]
        else:
            p = cuts[0][0]
            parents = [(P.index(p[:-1]), p[:-1], p, False)]
        links = [owners[index] for index, a, b, dual in parents
                 if index in owners and depends(w, a, b, dual)]
        depths.append(1+max((depths[i] for i in links), default=0))
        for idx in range(n, upto):
            owners[idx] = number
        checked.append(dict(**event, verified_parents=links, depth=depths[-1]))
    return checked


def record(w, m, job, old=None):
    cache = old['cache'] if old else {}
    assert set(job.cache) == m.seen | cache.keys() and not (m.seen & cache.keys())
    assert job.ops == m.cost+2*sum(map(len, cache))
    audit = check_events(w, job)
    grade = {}
    if job.status != 'cap':
        model = dict(status='certified', prep=job.P, cache=job.cache, edges=job.edges)
        grade = future(w, model, True)
        if job.status == 'certified' and w.n <= job.goal:
            assert grade['status'] == 'exact'
    return dict(status=job.status, grade=grade, prep=job.P, tests=job.Q, rank=len(job.P),
                bound=job.bound, events=audit, fits=job.fits, cache_checks=job.cache_checks,
                bridge_checks=job.bridge_checks, depth=max((e['depth'] for e in audit), default=0),
                prior=job.prior, reads=len(job.cache), ops=job.ops, added=m.cost,
                added_reads=len(m.seen), digest=m.digest.hexdigest())


def archive():
    with (HERE/'energy_stream.jsonl').open() as f:
        books = {k: Language(info['rules']) for k, info in json.loads(next(f)).items()}
    rows = [json.loads(line) for line in (HERE/'skeleton_stream.jsonl').read_text().splitlines()]
    hybrid = ep.Plant(list(cases())[13][2], None)
    cycle, zero = ep.violation()
    union = Language(*[lang.choices for lang in books.values()])
    out = {}
    for key, w, language, previous_record in [
            (k, hybrid, lang, rows[14]['original']['arms'][k]) for k, lang in books.items()]+[
            ('ring', cycle, union, rows[-1]['ring']['arms']['live']),
            ('zero', zero, union, rows[-1]['zero']['arms']['live'])]:
        old, receipt = solve(w, language)
        assert receipt == previous_record
        m = ep.Meter(w)
        learner = Job(m.read, None, old=old)
        learner.run()
        out[key] = dict(original=receipt, revised=record(w, m, learner, old))
    return out


def census():
    yield dict(archive=archive())
    persistent = Learner()
    for i, (kind, w, goal, t) in enumerate(devices()):
        def run(agent, single=False, seed=None):
            m = ep.Meter(w)
            job = agent.encounter(m.read, goal, single, seed)
            return record(w, m, job)
        incoming = list(persistent.memory)
        arms = dict(live=run(persistent), cold=run(Learner()), one=run(Learner(), single=True),
                    direct=previous(w, 'broad'))
        if kind == 'repeat':
            control = Learner()
            control.memory = [p for p in incoming if p != t]
            arms['erased'] = run(control)
        if kind == 'long-repeat':
            arms['seeded'] = run(Learner(), seed=t)
        yield dict(index=i, kind=kind, word=t, dimension=w.n, goal=goal, arms=arms)


def main(write):
    path = HERE/'cuts_stream.jsonl'
    old = path.read_text().splitlines(keepends=True) if path.exists() else []
    start, cpu = perf_counter(), process_time()
    with path.open('a' if write else 'r') as f:
        for i, row in enumerate(census()):
            line = json.dumps(row, sort_keys=True, separators=(',', ':'))+'\n'
            if i < len(old):
                assert line == old[i]
            else:
                assert write
                f.write(line)
                f.flush()
            if i:
                z = row['arms']['live']
                print(i, row['kind'], z['status'], z['rank'], z['bound'], z['reads'], flush=True)
            else:
                print('archive', [(k, v['revised']['grade']) for k, v in row['archive'].items()], flush=True)
        assert i == 16 and len(old) <= 17
    print('elapsed cpu peak KiB', perf_counter()-start, process_time()-cpu, getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
