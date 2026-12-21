"""Independent route exponents and structural audit of blind questions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_residual.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning a failed transfer into new source measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
from resource import getrusage, RUSAGE_SELF
import sys
from time import perf_counter, process_time

from residual import Compass, Plan

HERE = Path(__file__).resolve().parent
FAN = ((0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (1, 2))


def connected(n, edges):
    reached = {0}
    while True:
        step = reached | {i for e in edges if reached.intersection(e) for i in e}
        if step == reached:
            return len(step) == n
        reached = step


def graph(n, edges):
    if n > 6:
        # Triangle and n-3 additional leaves at a common hub.
        degree = sorted(Counter(x for e in edges for x in e).values())
        assert degree == [1]*(n-3)+[2, 2, n-1]
        return 'needs_composition'
    bipartite = direct = False
    for b in product((0, 1), repeat=n-1):
        color = (0,)+b
        cross = [e for e in edges if color[e[0]] != color[e[1]]]
        if len(cross) == len(edges):
            bipartite = True
        if sum(color) == n//2 and connected(n, cross):
            direct = True
            break
    return 'direct' if direct else 'impossible' if bipartite else 'needs_composition'


def routes(edges, d, sign, flipped):
    # Each sorted cell receives the phase of the second letter. The
    # alternative route also receives the hidden orientation gain.
    return sum(d[a]+sign if (a, b) in flipped else d[b] for a, b in edges) % len(d)


class Source:
    def __init__(self, edges, d, sign):
        self.edges, self.d, self.sign = edges, d, sign
        self.ref = routes(edges, d, sign, ())
        self.log = {}

    def read(self, q):
        assert q not in self.log and len(set(q)) == len(q) and set(q) <= set(self.edges)
        forward = routes(self.edges, self.d, self.sign, q)
        value = (forward-self.ref) % len(self.d)
        assert routes(self.edges, self.d, self.sign, ()) == self.ref
        self.log[q] = value
        return value


def failures(layout, d, sign, p):
    m = len(d)
    dead = []
    for j, (a, b) in enumerate(layout):
        forward = d[b]+2*j*p[a]+(2*j+1)*p[b]
        reverse = sign+d[a]+2*j*p[b]+(2*j+1)*p[a]
        if (forward-reverse) % m == m//2:
            dead.append((a, b))
    return dead


def check_alignment(a, alignment):
    m = a.m
    # Independently reconstruct the hidden orbit from all pair values.
    # Any translate changes the effect exactly by the actuator matrix.
    for (u, v), row in a.action.items():
        assert row == tuple((int(j == u)-int(j == v)) % m for j in range(1, m))
    z, p = alignment.blind, alignment.program
    assert not failures(a.edges, (0,)*m, 0, p)
    good = []
    for c in (0, m//2):
        d = (0,)+tuple((c-z[0, j]) % m for j in range(1, m))
        if all((c+d[i]-d[j]) % m == v for (i, j), v in z.items()):
            assert not failures(a.edges, d, c, p)
            good.append(c)
    assert len(good) == 1
    return good[0]


def check_plan(alignment, plan, edges):
    m = plan.m
    assert len(plan.queries) == m-1
    for q, row in zip(plan.queries, plan.matrix, strict=True):
        assert set(q) <= set(edges) and not sum(alignment.blind[e] for e in q) % m
        assert row == tuple(sum(int(a == j)-int(b == j) for a, b in q) % m for j in range(1, m))
    for i, r in enumerate(plan.matrix):
        for j, c in enumerate(zip(*plan.inv)):
            assert sum(x*y for x, y in zip(r, c)) % m == int(i == j)


def lift_examples(rng):
    yield 6, FAN, (0,)*6, 3, 'obstruction'
    for edges in combinations(combinations(range(6), 2), 6):
        if connected(6, edges):
            yield 6, edges, (0,)+tuple(rng.randrange(6) for _ in range(5)), rng.choice((0, 3)), 'census'
    for m in (8, 10, 16, 32, 64):
        for _ in range(8):
            labels = list(range(m))
            rng.shuffle(labels)
            edges = [(labels[0], v) for v in labels[1:]]+[tuple(labels[1:3])]
            edges = tuple(sorted(tuple(sorted(e)) for e in edges))
            d = (0,)+tuple(rng.randrange(m) for _ in range(m-1))
            yield m, edges, d, rng.choice((0, m//2)), 'lift'
    for sign in (0, 3):
        yield 6, FAN, (0,)*6, sign, 'return'


def freeze_case(agent, cold, m, edges, d, s, kind, rng):
    a, alignment = agent.setup(m)
    orbit = check_alignment(a, alignment)
    layout = list(a.edges)
    rng.shuffle(layout)
    source = Source(edges, d, s)
    def lamp(p):
        return not failures(layout, d, s, p)
    plan, p, status = agent.encounter(m, edges, source.read, lamp)
    category = graph(m, edges)
    if plan.ready:
        check_plan(alignment, plan, edges)
        if s == 0 or orbit == s:
            assert status == 'hit'
        assert len(source.log) >= m-1 and (status == 'hit') == lamp(p)
        assert not (category == 'impossible' and orbit)
        if category == 'needs_composition' and orbit:
            assert plan.direct_rank < m-1
    else:
        assert status == 'withheld' and not source.log
    aa, bare = cold.setup(m)
    direct = Plan(aa, bare, edges)
    assert direct.ready and direct.direct_rank == m-1
    control = Source(edges, d, s)
    cp = direct.send(control.read)
    assert lamp(cp) == (s == 0)
    row = dict(kind=kind, m=m, edges=edges, d=d, sign=s, orbit=orbit,
               category=category, status=status, rank=plan.direct_rank,
               examined=plan.examined, questions=plan.queries, program=p, cold=lamp(cp),
               reads=len(source.log)+1, extra=len(source.log)-(m-1 if plan.ready else 0),
               replies=list(source.log.values()), order=alignment.order, tests=alignment.tests,
               layout_hash=sha256(repr(layout).encode()).hexdigest())
    return row


def exhaustive(agent):
    a, alignment = agent.setup(6)
    plan = Plan(a, alignment, FAN)
    check_plan(alignment, plan, FAN)
    groups = {}
    digest = sha256()
    for rest in product(range(6), repeat=5):
        for s in (0, 3):
            d = (0,)+rest
            src = Source(FAN, d, s)
            p = plan.send(src.read)
            assert not failures(a.edges, d, s, p)
            key = tuple(src.log.values())
            assert groups.setdefault(key, p) == p
            digest.update(bytes(key+p))
    assert len(groups) == 6**5
    # A single unseen pair can break universal transfer outside the learned family.
    p = plan.send(Source(FAN, (0,)*6, 0).read)
    e = next(x for x in a.edges if x not in FAN)
    anomaly = (3-p[e[0]]+p[e[1]]) % 6
    assert anomaly and (anomaly+p[e[0]]-p[e[1]]) % 6 == 3
    return dict(settings=2*len(groups), digest=digest.hexdigest(), questions=plan.queries,
                order=alignment.order, program=alignment.program,
                translation=alignment.translation, off_family=(e, anomaly))


def census():
    agent, cold = Compass(), Compass()
    rng = Random(921001)
    for i, case in enumerate(lift_examples(rng)):
        yield freeze_case(agent, cold, *case, rng)
    yield dict(audits=agent.audits, full=exhaustive(agent))


def main(write):
    start, cpu = perf_counter(), process_time()
    path = HERE/'residual_stream.jsonl'
    old = path.read_text().splitlines(keepends=True) if path.exists() else []
    with path.open('a' if write else 'r') as f:
        for i, row in enumerate(census()):
            line = json.dumps(row, sort_keys=True, separators=(',', ':'))+'\n'
            if i < len(old):
                assert old[i] == line, i
            else:
                assert write
                f.write(line)
                f.flush()
            if not i or i % 750 == 0 or 'full' in row:
                print(i, row.get('status'), row.get('full'), flush=True)
        assert 'full' in row and len(old) <= i+1
    print('elapsed cpu KiB', perf_counter()-start, process_time()-cpu, getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
