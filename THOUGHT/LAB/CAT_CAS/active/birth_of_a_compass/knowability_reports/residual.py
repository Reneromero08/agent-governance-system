"""Learn missing comparison orbits and compile questions preserving safe ambiguity.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_residual.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning a failed transfer into new source measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim
"""
from fractions import Fraction
from itertools import combinations
from math import gcd, lcm


def dot(a, b, m):
    return sum(x*y for x, y in zip(a, b, strict=True)) % m


def apply(matrix, x, m):
    return tuple(dot(row, x, m) for row in matrix)


def identity(n):
    return [tuple(int(i == j) for j in range(n)) for i in range(n)]


def inverse(matrix, m):
    n = len(matrix)
    aug = [list(a)+list(b) for a, b in zip(matrix, identity(n), strict=True)]
    for j in range(n):
        k = next(i for i in range(j, n) if gcd(aug[i][j], m) == 1)
        aug[j], aug[k] = aug[k], aug[j]
        inv = pow(aug[j][j], -1, m)
        aug[j] = [(x*inv) % m for x in aug[j]]
        for i in range(n):
            if i != j and aug[i][j]:
                aug[i] = [(x-aug[i][j]*y) % m for x, y in zip(aug[i], aug[j])]
    result = [tuple(row[n:]) for row in aug]
    assert [apply(result, x, m) for x in zip(*matrix)] == identity(n)
    assert [apply(matrix, x, m) for x in zip(*result)] == identity(n)
    return result


class Independent:
    def __init__(self, m):
        self.m, self.basis = m, {}

    def add(self, row):
        m = self.m
        for i, b in self.basis.items():
            if row[i]:
                row = tuple((x-row[i]*y) % m for x, y in zip(row, b))
        i = next((j for j, v in enumerate(row) if gcd(v, m) == 1), None)
        if i is None:
            return False
        inv = pow(row[i], -1, m)
        self.basis[i] = tuple(x*inv % m for x in row)
        return True


class Actuator:
    def __init__(self, m):
        self.m = m
        self.edges = tuple(combinations(range(m), 2))
        # The instrument applies phase p[a] times slot number to letter a.
        def phase(pair, p):
            return sum(t*p[a] for t, a in enumerate(pair))
        units = [(0,)+u for u in identity(m-1)]
        self.action = {e: tuple((phase(e[::-1], p)-phase(e, p)) % m for p in units)
                       for e in self.edges}
        basis = Independent(m)
        self.pivots = []
        for e in self.edges:
            if basis.add(self.action[e]):
                self.pivots.append(e)
            if len(self.pivots) == m-1:
                break
        self.inv = inverse([self.action[e] for e in self.pivots], m)
        # Find elementary permutations that preserve the chosen basis.
        self.swaps = []
        fixed = set(self.pivots)
        for i in range(m-1):
            p = list(range(m))
            p[i], p[i+1] = p[i+1], p[i]
            if {tuple(sorted((p[a], p[b]))) for a, b in fixed} == fixed:
                self.swaps.append(p)

    def complete(self, samples):
        values = {e: 0 for e in self.pivots}
        queue = list(samples.items())
        for e, z in queue:
            if e in values:
                if values[e] != z:
                    return None
                continue
            values[e] = z
            for p in self.swaps:
                a, b = p[e[0]], p[e[1]]
                queue.append(((a, b), z) if a < b else ((b, a), -z % self.m))
        return values if len(values) == len(self.edges) else None

    def extract(self, observed):
        if not all(e in observed for e in self.pivots):
            return None
        v = apply(self.inv, [observed[e] for e in self.pivots], self.m)
        raw = {e: (z-dot(self.action[e], v, self.m)) % self.m for e, z in observed.items()}
        return self.complete(raw)


class Alignment:
    def __init__(self, actuator, residual):
        self.m = m = actuator.m
        self.order = lcm(*(m//gcd(m, z) for z in residual.values()))
        shifts = range(0, m, m//self.order)
        self.tests = 0
        # Assign receiver and relative shift together. Only already
        # assigned letters can constrain the next choice.
        def extend(p, v):
            j = len(p)
            if j == m:
                return p, v
            for x in range(m):
                for y in shifts:
                    self.tests += 1
                    for i in range(j):
                        effect = (p[i]-x) % m
                        alt = (residual[i, j]+v[i]-y+effect) % m
                        if effect == m//2 or alt == m//2:
                            break
                    else:
                        answer = extend(p+(x,), v+(y,))
                        if answer is not None:
                            return answer
            return None
        pair = extend((0,), (0,))
        if pair is None:
            raise ValueError('no common aligned action')
        self.program, self.translation = pair
        self.blind = {e: (z+dot(actuator.action[e], self.translation[1:], m)) % m
                      for e, z in residual.items()}
        for e, r in self.blind.items():
            u = dot(actuator.action[e], self.program[1:], m)
            assert u != m//2 and (r+u) % m != m//2


class Plan:
    def __init__(self, actuator, alignment, edges):
        m = actuator.m
        self.m, self.program = m, alignment.program
        self.queries, self.matrix = [], []
        self.examined = 0
        basis = Independent(m)
        for size in range(1, min(len(edges), alignment.order)+1):
            for q in combinations(edges, size):
                self.examined += 1
                if sum(alignment.blind[e] for e in q) % m:
                    continue
                row = tuple(sum(col) % m for col in zip(*(actuator.action[e] for e in q)))
                if basis.add(row):
                    self.queries.append(q)
                    self.matrix.append(row)
                    if len(self.queries) == m-1:
                        break
            if size == 1:
                self.direct_rank = len(self.queries)
            if len(self.queries) == m-1:
                break
        self.ready = len(self.queries) == m-1
        if self.ready:
            # Over a composite modulus a different pivot sequence need
            # not offer a unit in each column. Replay the accepted order.
            order = list(basis.basis)
            pivoted = [tuple(row[j] for j in order) for row in self.matrix]
            undo = inverse(pivoted, m)
            self.inv = [undo[order.index(j)] for j in range(m-1)]

    def send(self, ask):
        assert self.ready
        y = tuple(ask(q) for q in self.queries)
        adjust = (0,)+apply(self.inv, y, self.m)
        return tuple((a-b) % self.m for a, b in zip(self.program, adjust))


class Compass:
    def __init__(self):
        self.actuators = {}
        self.alignments = {}
        self.memory = {}
        self.audits = 0

    def setup(self, m):
        if m not in self.actuators:
            self.actuators[m] = Actuator(m)
        a = self.actuators[m]
        if m not in self.alignments:
            known = {e: v*m for e, v in self.memory.items() if max(e) < m}
            if any(v.denominator != 1 for v in known.values()):
                return a, None
            r = a.complete({e: int(v) for e, v in known.items()}) if self.memory else dict.fromkeys(a.edges, 0)
            if r is None:
                return a, None
            self.alignments[m] = Alignment(a, r)
        return a, self.alignments[m]

    def encounter(self, m, edges, read, receive):
        a, alignment = self.setup(m)
        if alignment is None:
            return None, None, 'missing'
        plan = Plan(a, alignment, edges)
        if not plan.ready:
            return plan, None, 'withheld'
        cache = {}
        def ask(q):
            if q not in cache:
                cache[q] = read(q)
            return cache[q]
        program = plan.send(ask)
        if receive(program):
            return plan, program, 'hit'
        self.audits += 1
        found = a.extract({e: ask((e,)) for e in edges})
        if found is None:
            return plan, program, 'unexplained'
        update = {e: Fraction(v, m) for e, v in found.items()}
        if self.memory and any(self.memory.get(e, v) != v for e, v in update.items()):
            return plan, program, 'conflict'
        self.memory.update(update)
        self.alignments.clear()
        return plan, program, 'miss'
