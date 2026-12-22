"""Endpoint certificates, run powering and direct alternatives.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: folded_endpoint
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error endpoint_check.py --verify
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

if not __debug__:
    raise RuntimeError('require assertions')
HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]/'c_wall_2_multitape/moonshot_core'
sys.path.insert(0, str(CORE))
import core_wall2_harness as core
S = core.S5
INV = tuple(S.mul[g].index(S.id_elem) for g in (S.gR0, S.gR1))


def fold(state, bit, group=S, inverse=INV):
    # Each pair of heads emits the source bit for the next trip.
    initial = bit
    out = []
    for i in range(0, len(state), 2):
        left, right = state[i:i+2]
        left, mid = group.step_lr(left, bit)
        bit = mid ^ group.nlR[right]
        right = group.mul[right][inverse[mid]]
        out.extend((left, right))
    if bit == initial:
        return tuple(out)


def starts(trips):
    return [(0, 0)] if trips == 1 else [(0, z, z, 0) for z in range(120)]


def diagonal(state):
    return state[::2] == state[1::2]


def count(trips):
    layer = Counter(starts(trips))
    sizes, returns, unfinished = [], [], []
    edges = {}
    expansions = 0
    for _ in range(128):
        if len(layer) > 100000 or expansions+len(layer) > 2000000:
            break
        expansions += len(layer)
        following = Counter()
        for u, ways in layer.items():
            if u not in edges:
                edges[u] = [v for b in (0, 1) if (v := fold(u, b)) is not None]
            for v in edges[u]:
                following[v] += ways
        layer = following
        sizes.append(len(layer))
        returns.append(sum(n for v, n in layer.items() if diagonal(v)))
        unfinished.append(sum(layer.values()))
    closed = all(v in edges for adj in edges.values() for v in adj)
    # Remove dead ends, then test if any cycle can reach an accepting state.
    productive = None
    cycle = None
    if closed:
        rev = defaultdict(list)
        for u, adj in edges.items():
            for v in adj:
                rev[v].append(u)
        good = {v for v in edges if diagonal(v)}
        queue = list(good)
        while queue:
            for u in rev[queue.pop()]:
                if u not in good:
                    good.add(u)
                    queue.append(u)
        productive = len(good)
        degree = {u: sum(v in good for v in edges[u]) for u in good}
        queue = [u for u in good if not degree[u]]
        while queue:
            for u in rev[queue.pop()]:
                if u in degree:
                    degree[u] -= 1
                    if degree[u] == 0:
                        queue.append(u)
        cycle = any(degree.values())
    return dict(trips=trips, widths=len(sizes), states=len(edges), closed=closed,
                productive=productive, productive_cycle=cycle, expansions=expansions,
                layer_sizes=sizes, returns=returns, before_turn_test=unfinished)


def certificate_cases(trips, counts):
    totals = Counter()
    for w in range(1, 11):
        matched = 0
        for x in product(range(2), repeat=w):
            active = starts(trips)
            for b in x:
                active = [v for u in active if (v := fold(u, b)) is not None]
            accepted = sum(map(diagonal, active))
            truth = core.oracle_balanced_s5_pingpong(x, 2*trips) == (0, x)
            assert accepted == int(truth)
            totals.update(words=1, matches=accepted, false_without_turn=int(bool(active) and not truth))
            matched += accepted
        assert counts['returns'][w-1] == matched
    return dict(totals)

from candidates import cand_s5_endpoint as alg


class Identity:
    id_elem = 0
    gL0 = gL1 = gR0 = gR1 = 0
    nlL = nlR = [0]
    mul = [[0]]
    index = {(2, 0, 1, 3, 4): 0, (0, 4, 1, 2, 3): 0}

    def step_lr(self, head, bit):
        return head, bit


def check_four(x, bank):
    # Verify just the census witnesses. Supply neither the middle state nor
    # a table of successful inputs. Stop at the first complete certificate.
    tests = probes = changes = products = 0
    for pair in range(60):
        for side in (0, 1):
            z = 2*pair+(side if bank is None else side ^ bank[0])
            tests += 1
            a, b, c, d = 0, z, z, 0
            for u in x:
                probes += 1
                a, v = S.step_lr(a, u)
                if bank is None:
                    mid = v ^ S.nlR[b]
                else:
                    bank[0] ^= S.nlR[b]
                    mid = v ^ bank[0] ^ (z & 1) ^ side
                b = S.mul[b][INV[v]]
                c, y = S.step_lr(c, mid)
                if bank is not None:
                    bank[0] ^= v ^ mid
                    changes += 2*(v != mid)
                products += 3
                if y ^ S.nlR[d] != u:
                    break
                d = S.mul[d][INV[y]]
                products += 1
            else:
                if a == b and c == d:
                    return dict(z=z, trials=tests, probes=probes,
                                predicates=4*probes, products=products,
                                dirty_changes=changes)


def finish_four(x, bank):
    certificate = check_four(x, bank)
    if certificate is None:
        return None
    w = len(x)
    # The word is immutable. Only a nonempty remainder needs workspace.
    tape = [x[i] for i in range(w)] if w%4 else None
    q = 0
    for r in range(w%4):
        step = S.step_lr if r%2 == 0 else S.step_rl
        for i in range(w) if r%2 == 0 else reversed(range(w)):
            q, tape[i] = step(q, tape[i])
    answer = (q, tuple(tape) if tape is not None else tuple(x[i] for i in range(w)))
    return answer, certificate


def witnesses():
    layer = {u: '' for u in starts(2)}
    records = []
    for w in range(1, 129):
        layer = {v: text+str(b) for u, text in layer.items() for b in (0, 1)
                 if (v := fold(u, b)) is not None}
        for u, text in layer.items():
            if not diagonal(u):
                continue
            x = tuple(map(int, text))
            checks = []
            for seed in (0, 1):
                d = [seed]
                answer, result = finish_four(x, d)
                assert answer == core.oracle_balanced_s5_pingpong(x, w)
                assert result and d == [seed]
                assert result['z'] == core.oracle_balanced_s5_pingpong(x, 2)[0]
                checks.append(result)
            assert core.oracle_balanced_s5_pingpong(x, 4) == (0, x)
            assert core.oracle_balanced_s5_pingpong(x, w%4) == core.oracle_balanced_s5_pingpong(x, w)
            direct_answer, direct = finish_four(x, None)
            assert direct_answer == answer
            records.append(dict(width=w, word=text, remainder=w%4, checks=checks, direct=direct))
    return records


def global_test():
    rows = [count(k) for k in (1, 2)]
    for r in rows:
        r['small'] = certificate_cases(r['trips'], r)
        assert r['small']['false_without_turn']
    words = witnesses()
    assert len(words) == sum(rows[1]['returns'])
    for w in (4, 8, 16, 32, 64, 128):
        x = tuple(i%2 for i in range(w))
        m = core.SpaceMeter()
        bank = [1]
        assert alg.evaluate(x, w, Identity(), bank, m) == (0, x)
        m.assert_balanced()
        assert m.peak_total_bits == alg.overhead(w, w)+1 and bank == [1]
    return dict(folded=rows, witnesses=words, identity_hits=6)


def runs():
    totals = Counter()
    for stride, b, q, n, seed in product((1, -1), range(2), range(120), range(1, 13), range(2)):
        step = S.step_lr if stride == 1 else S.step_rl
        first = 0 if stride == 1 else n-1
        h = q
        out = [b]*n
        for j in range(n):
            h, out[first+stride*j] = step(h, b)
        for fault in (None, 'period', 'repair'):
            tape, d = [b]*n, [seed]
            got = alg.power(tape, first, stride, n, b, q, S, d, fault)
            if not fault:
                assert (got, tape, d) == (h, out, [seed])
                totals.update(cases=1)
            else:
                totals[fault+'_wrong'] += int((got, tape) != (h, out))
                totals[fault+'_damaged'] += int(d != [seed])
        tape = [b]*n
        assert alg.power(tape, first, stride, n, b, q, S, None) == h and tape == out
    assert totals['period_wrong'] and totals['repair_damaged']
    return dict(totals)

class Access:
    def __init__(self, arr):
        self.arr = arr
        self.reads = self.writes = 0

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        self.reads += 1
        return self.arr[i]

    def __setitem__(self, i, value):
        self.writes += 1
        self.arr[i] = value


class Instrument:
    def __init__(self):
        self.mul = [Access(row) for row in S.mul]
        self.nlL, self.nlR = Access(S.nlL), Access(S.nlR)

    def __getattr__(self, attr):
        return getattr(S, attr)


def measure(x, seed, screen, group):
    src = Access(x)
    w = len(x)
    meter = core.SpaceMeter()
    bank = None if seed is None else Access([seed])
    stats = Counter()
    prior = sum(row.reads for row in group.mul)
    nl = group.nlL.reads+group.nlR.reads

    def audit(r, i, n, b, q, tape):
        p = ((5, 2), (3, 4))[r%2][b]
        stats['runs'] += 1
        stats['repeated_cells'] += max(n-p, 0)
        stats['cycle_returns'] += int(n >= p)
        stats['phases'] += min(max(n-p, 0), p)
        stats['broadcast_cells'] += min(max(n-p, 0), p)+max(n-p, 0)

    result = alg.evaluate(src, w, group, bank, meter, screen, audit)
    meter.assert_balanced()
    assert result == core.oracle_balanced_s5_pingpong(x, w)
    if bank is not None:
        assert bank.arr == [seed] and bank.writes == 2*stats['phases']
        assert bank.reads == 2*(stats['broadcast_cells']+stats['phases'])
    # No nonempty fixed points. The scanner only visits the fallback.
    assert stats['runs'] >= w and src.writes == 0
    assert meter.peak_total_bits == w+alg.overhead(w, w)+int(bank is not None)
    stats.update(products=sum(row.reads for row in group.mul)-prior,
                 predicates=group.nlL.reads+group.nlR.reads-nl,
                 source=src.reads, clean=meter.peak_total_bits-int(bank is not None))
    return dict(stats)


def compare(x, group):
    a = measure(x, 0, True, group)
    assert a == measure(x, 1, True, group) == measure(x, None, True, group)
    d = measure(x, None, False, group)
    w = len(x)
    assert d['predicates'] == w*w-a['repeated_cells']
    assert d['products'] == d['predicates']-a['cycle_returns']
    assert a['predicates']-d['predicates'] == 2*(a['source']-w)
    cells, phases = a['broadcast_cells'], a['phases']
    a.update(run_only_products=d['products'], run_only_predicates=d['predicates'],
             dirty_reads=2*(cells+phases), dirty_writes=2*phases,
             tape_reads=w*w+a['runs']-w + 2*cells+phases + w,
             tape_writes=w+w*w+cells, direct_tape_reads=w*w+a['runs'],
             direct_tape_writes=w+w*w, raw_clean=w+6*w.bit_length()+22)
    return a


def small():
    total = Counter()
    group = Instrument()
    for w in range(1, 11):
        for x in product(range(2), repeat=w):
            row = compare(x, group)
            total.update(inputs=1, seeded=2, restored=2, runs=row['runs'],
                         skipped=row['repeated_cells'], phases=row['phases'])
    return dict(total)


def transfer():
    rows = []
    rng = Random(22124303)
    group = Instrument()
    for w in (8, 16, 32, 64, 128):
        for i in range(8):
            x = tuple(rng.randrange(2) for _ in range(w))
            rows.append(dict(w=w, case=i, **compare(x, group)))
        for label, x in [('zero', (0,)*w), ('one', (1,)*w), ('alternating', (0, 1)*(w//2))]:
            rows.append(dict(w=w, case=label, **compare(x, group)))
    return rows


def harness():
    results = {}
    for name, solver in [('raw', core._baseline_direct_s5),
                         ('adaptive', alg.solve_balanced_s5_pingpong)]:
        r = core.evaluate_balanced_s5_solver(solver)
        for row in r['records']:
            row.pop('tracemalloc_peak_bytes')
        results[name] = r
    return results


def main():
    files = [Path(__file__), Path(core.__file__), Path(alg.__file__), HERE/'ENDPOINT.md']
    result = dict(sources={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                  certificates=global_test(), runs=runs(), small=small(),
                  transfer=transfer(), harness=harness())
    data = json.dumps(result, sort_keys=True, indent=2)+'\n'
    path = HERE/'endpoint_receipt.json'
    if sys.argv[1:] == ['--record']:
        with path.open('x') as f:
            f.write(data)
    elif sys.argv[1:] == ['--verify']:
        if path.read_text() != data:
            raise ValueError("receipt changed")
    else:
        raise SystemExit("use --record or --verify")
    print(path.name, sha256(data.encode()).hexdigest())


if __name__ == '__main__':
    main()
