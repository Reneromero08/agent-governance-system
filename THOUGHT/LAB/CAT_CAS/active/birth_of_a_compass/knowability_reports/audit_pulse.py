"""Phase mixer, hidden-state replay, blindness witnesses and resource ledger.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_pulse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, designing interventions by constructing an undetected response
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
from hashlib import sha256
import json
from random import Random
from resource import getrusage, RUSAGE_SELF
import sys
from time import perf_counter, process_time

from audit_cuts import HERE, devices as old_stream, ring, check_events, future, previous, ep
from pulse import Compass, LETTERS, vector, dot, O, Z, QQ_I, Stop
from cuts import Job, apply, unit


def antisymmetric(pairs, gain=ep.U):
    b = len(pairs)
    n = 3*b
    actions = [[[ep.Z]*n for _ in range(n)] for _ in LETTERS]
    for j, (x, y) in enumerate(pairs):
        u, v = b+2*j, b+2*j+1
        actions[x][u][j] = actions[y][v][j] = ep.U
        target = (j+1) % b
        a, c = gain if target == 0 else ep.U
        actions[y][target][u] = a, c
        actions[x][target][v] = -a, -c
    return ep.Plant(actions, None)


def stream():
    for _, w, n, t in list(old_stream())[-2:]:
        yield 'previous', w, n, t
    rng = Random(916310)
    for n in (12, 16, 20, 24):
        t = ''.join(str(rng.randrange(4)) for _ in range(n))
        yield 'fresh', ring(t), n, t
    for b in (1, 2, 3, 4, 6):
        pairs = []
        for _ in range(b):
            letters = list(range(4))
            rng.shuffle(letters)
            pairs.append(letters[:2])
        if b == 4:
            repeated = pairs
        yield 'opposed', antisymmetric(pairs), 3*b, pairs
    yield 'repeat', antisymmetric(repeated, (0, 1)), 12, repeated
    yield 'zero', ep.violation()[1], 10, None


def step(w, x, s):
    if len(s) == 1:
        return ep.act(w.ops[s], x)
    re, im = [0]*w.n, [0]*w.n
    for k, weight in zip(LETTERS, s, strict=True):
        for j, (a, b) in enumerate(ep.act(w.ops[k], x)):
            if weight == 'i':
                a, b = -b, a
            elif weight == 'j':
                a, b = b, -a
            elif weight == '-':
                a, b = -a, -b
            else:
                assert weight == '+'
            re[j] += a
            im[j] += b
    return tuple(zip(re, im))


class Meter:
    def __init__(self, w):
        self.w = w
        self.log = {}
        self.ops = self.adds = self.bits = self.mixed = self.weights = 0
        self.digest = sha256()

    def read(self, recipe):
        assert recipe not in self.log
        cost = 2*sum(map(len, recipe))
        if len(recipe) > 128 or self.ops+cost > 2000000 or len(self.log) >= 25000:
            raise Stop('cap')
        mixtures = sum(len(s) > 1 for s in recipe)
        self.mixed += int(mixtures > 0)
        self.ops += cost
        self.adds += 6*mixtures
        self.weights += 8*mixtures
        tape = [self.w.source]
        for s in recipe:
            tape.append(step(self.w, tape[-1], s))
        signal = tape[-1][0]
        for s in reversed(recipe):
            x = tape.pop()
            assert x == step(self.w, tape[-1], s)
        assert tape == [self.w.source]
        self.log[recipe] = QQ_I(*signal)
        self.bits = max(self.bits, *(x.bit_length() for x in signal))
        self.digest.update((repr(recipe)+'='+str(signal)+'\n').encode())
        return self.log[recipe]


def verify_designs(job, m):
    groups = {}
    for p in m.log:
        groups.setdefault(len(p), []).append(p)
    verified = 0
    for test in job.designs:
        t, x = test['recipe'], test['witness']
        prior = test['prior']
        assert groups[len(t)][prior] == t
        if x is not None:
            for old in groups[len(t)][:prior]:
                assert any(not dot(vector(a), b) for a, b in zip(old, x, strict=True))
            assert all(dot(vector(a), b) for a, b in zip(t, x, strict=True))
            verified += 1
    return verified


def verify_isolation(job, m):
    # Recreate each pre-revision model using its measured ordinary table.
    for event in job.errors:
        n = event['rank']
        model = Job(job.cache.__getitem__, n)
        model.P, model.Q = job.P[:n], job.Q[:n]
        model.fit()
        recipe = event['recipe']
        state = unit(n, 0)
        for s in recipe:
            columns = [apply(model.steps[k], state) for k in LETTERS]
            state = [dot(vector(s), x) for x in zip(*columns)]
        delta = m.log[recipe]-dot(model.H[0], state)
        assert delta and str(delta) == event['delta']
        word = event['word']
        diff = m.log[tuple(word)]-model.predict(0, word, 0)
        assert diff and str(diff) == event['steps'][-1][2]
        assert event['end']-event['at'] <= 3*len(event['steps'])+1


def run(w, target, index, arm, agent):
    m = Meter(w)
    job = agent.encounter(m.read, target, index, arm)
    assert m.log == {**{tuple(k): v for k, v in job.cache.items()}, **job.mixed}
    events = check_events(w, job)
    witnesses = verify_designs(job, m)
    verify_isolation(job, m)
    grade = {}
    if job.status != 'cap':
        model = dict(status='certified', prep=job.P, cache=job.cache, edges=job.edges)
        grade = future(w, model, True)
        if job.status == 'certified':
            assert w.n <= target and grade['status'] == 'exact'
    return dict(status=job.status, grade=grade, rank=len(job.P), prep=job.P, tests=job.Q,
                reads=len(m.log), mixed=m.mixed, ops=m.ops, additions=m.adds,
                weight_products=m.weights, max_bits=m.bits, digest=m.digest.hexdigest(),
                events=events, depth=max((e['depth'] for e in events), default=0),
                prior=job.prior, designs=job.designs, errors=job.errors, skipped=job.skips,
                reused=job.reuses, blind_proofs=witnesses)


def census():
    agent = Compass()
    for index, (kind, w, target, task) in enumerate(stream()):
        arms = {'live': run(w, target, index, 'live', agent)}
        for arm in ('cold', 'constant', 'random', 'ones'):
            arms[arm] = run(w, target, index, arm, Compass())
        arms['direct'] = previous(w, 'broad')
        yield dict(index=index, kind=kind, dimension=w.n, target=target, task=task, arms=arms)


def main(write):
    start, cpu = perf_counter(), process_time()
    path = HERE/'pulse_stream.jsonl'
    prior = path.read_text().splitlines(keepends=True) if path.exists() else []
    with path.open('a' if write else 'r') as f:
        for i, row in enumerate(census()):
            line = json.dumps(row, sort_keys=True, default=str, separators=(',', ':'))+'\n'
            if i < len(prior):
                assert prior[i] == line, i
            else:
                assert write
                f.write(line)
                f.flush()
            live = row['arms']['live']
            print(i, row['kind'], row['dimension'], live['status'], live['rank'], live['reads'],
                  live['ops'], live['depth'], flush=True)
        assert i == 12 and len(prior) <= 13
    print('elapsed cpu peak KiB', perf_counter()-start, process_time()-cpu, getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
