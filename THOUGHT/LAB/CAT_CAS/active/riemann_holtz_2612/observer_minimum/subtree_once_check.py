"""Single-entry checks. Snapshots, counters and reference run outside solver.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: adaptive_single_entry
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error subtree_once_check.py --verify
"""
from collections import Counter
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]/'c_wall_2_multitape/moonshot_core'
sys.path.insert(0, str(CORE))
import core_wall2_harness as core
from candidates import cand_treeeval_single_entry as algo

assert __debug__
NODE = core._tree_node_fn


def restored(tape, seed):
    return tape == [seed] and sha256(bytes(tape)).digest() == sha256(bytes([seed])).digest()


def packed(src, b, node):
    # Stack holds b bits per completed first child. A fixed array or
    # shift register uses the address to infer live length.
    st = 0
    for i, value in enumerate(src):
        addr, level = i, 0
        while addr & 1:
            level += 1
            addr >>= 1
            value = node(level, addr, st & ((1 << b)-1), value, b)
            st >>= b
        if i < len(src)-1:
            st = (st << b) | value
    return value


class Reader:
    def __init__(self, data):
        self.data = data
        self.calls = []

    def __getitem__(self, i):
        self.calls.append(i)
        return self.data[i]


def visit(src, b, h, node, seed, stats):
    tape = [seed]
    original = packed(src, b, node)
    log = []
    reads = Reader(src)
    calls = set()

    def gate(level, pos, x, y, width):
        assert (level, pos) not in calls
        calls.add((level, pos))
        return node(level, pos, x, y, width)

    def audit(event, level, pos, bit):
        if event == 'enter':
            if log and log[-1][2] != bit:
                stats['changed_entries'] += 1
            log.append((level, pos, bit))
        else:
            assert log.pop() == (level, pos, bit)
            stats['returns'] += 1

    result = algo.tree(reads, h, b, gate, tape, audit)
    assert not log and result == original and restored(tape, seed)
    assert sorted(reads.calls) == list(range(1 << h))
    assert len(calls) == (1 << h)-1
    stats['runs'] += 1
    stats['probes'] += len(reads.calls)
    stats['nodes'] += len(calls)
    tape = [seed]
    answer = algo.tree(src, h, b, node, tape, fault='omit')
    stats['omit_bad_tape'] += not restored(tape, seed)
    stats['omit_correct_bad_tape'] += (answer == original and tape != [seed])
    tape = [seed]
    answer = algo.tree(src, h, b, node, tape, fault='erase')
    assert restored(tape, seed)
    stats['erase_wrong'] += answer != original
    return reads.calls


def first():
    rng = Random(220148)
    rows = []
    for b, h, cases in [(1, 1, 16), (3, 1, 1), (1, 2, 1), (1, 3, 1)]+[
            (3, j, 1) for j in (4, 6, 8, 10, 12)]:
        stats = Counter()
        for gate in range(cases):
            def boolean(level, pos, l, r, width):
                return (gate >> (2*l+r)) & 1
            node = boolean if cases == 16 else NODE
            vectors = (product(range(1 << b), repeat=1 << h) if h == 1 or b == 1 else
                       [tuple(rng.randrange(8) for _ in range(1 << h)) for _ in range(4)])
            for x in vectors:
                orders = [visit(x, b, h, node, d, stats) for d in (0, 1)]
                assert orders[0] != orders[1]
        assert stats['changed_entries'] and stats['omit_bad_tape'] and stats['erase_wrong']
        rows.append(dict(h=h, b=b, **stats))
    return rows


def latin(rng):
    # Each unused row-column symbol graph is regular and has a matching.
    table = []
    for _ in range(8):
        row = []
        def match(j):
            if j == 8:
                return True
            choices = [k for k in range(8) if k not in row and all(t[j] != k for t in table)]
            rng.shuffle(choices)
            for k in choices:
                row.append(k)
                if match(j+1):
                    return True
                row.pop()
            return False
        assert match(0)
        table.append(row)
    return table


def rigid(t):
    # Every possible row permutation and image of column zero.
    # Column zero forces the symbol permutation, row zero the other columns.
    r = range(8)
    for row in list(t)+list(zip(*t)):
        assert sorted(row) == list(r)
    for a in permutations(r):
        for j in r:
            g = [0]*8
            for i in r:
                g[t[i][0]] = t[a[i]][j]
            c = [t[a[0]].index(g[x]) for x in t[0]]
            if a == tuple(r) and j == 0:
                assert c == g == list(r)
                continue
            if all(t[a[i]][c[k]] == g[t[i][k]] for i in range(1, 8) for k in range(1, 8)):
                return False
    return True


def chains(h, mask):
    # 0 = all leaves seen, 1 = unary, 2 = unread leaf or split
    if h == 0:
        return (0 if mask else 2), 0
    half = 1 << (h-1)
    l, x = chains(h-1, mask & ((1 << half)-1))
    r, y = chains(h-1, mask >> half)
    if not (l or r):
        return 0, 0
    if l and r:
        return 2, x+y
    return 1, x+y+int((l or r) != 1)


def cuts():
    rows = []
    for h in range(1, 5):
        n = 1 << h
        j = sum(1 << k for k in range(0, h, 2))
        counts = Counter()
        for mask in range(1 << n):
            size = mask.bit_count()
            k = chains(h, mask)[1]
            if size < n:
                runs = (size & ~(size >> 1)).bit_count()
                assert runs <= 2*k
            if size == j:
                counts[k] += 1
        assert min(counts) >= (h+3)//4
        rows.append(dict(h=h, seen=j, masks=1 << n, histogram=sorted([k, v] for k, v in counts.items())))
    return rows


def residuals(table):
    rows = []
    for mask in range(16):
        seen = [i for i in range(4) if mask >> i & 1]
        other = [i for i in range(4) if i not in seen]
        groups = Counter()
        for x in product(range(8), repeat=len(seen)):
            v = [0]*4
            for i, a in zip(seen, x):
                v[i] = a
            outputs = bytearray()
            for y in product(range(8), repeat=len(other)):
                for i, a in zip(other, y):
                    v[i] = a
                outputs.append(table[table[v[0]][v[1]]][table[v[2]][v[3]]])
            groups[bytes(outputs)] += 1
        k = chains(2, mask)[1]
        rows.append(dict(mask=mask, chains=k, classes=len(groups), largest=max(groups.values()),
                         bound=8**(len(seen)-k)))
    return rows


def second():
    rng = Random(220149)
    for trial in range(1, 65):
        t = latin(rng)
        if rigid(t):
            break
    else:
        raise AssertionError('No certified gate in frozen budget')
    positive = residuals(t)
    negative = residuals([[i ^ j for j in range(8)] for i in range(8)])
    assert all(x['largest'] <= x['bound'] for x in positive)
    assert any(x['largest'] > x['bound'] for x in negative)
    return dict(latin=t, trial=trial, cuts=cuts(), rigid=positive, xor=negative)


def direct(src, h, b, node, meter):
    n = len(src)
    # Two frontiers, left, right, result, lane and two addresses, level and PC.
    cost = 2*n*b + 3*b + 3*(n-1).bit_length() + h.bit_length() + 5
    meter.alloc_reg(cost)
    cur = src
    for level in range(1, h+1):
        nxt = [0]*n
        for i in range(n//2):
            x, y = cur[2*i], cur[2*i+1]
            nxt[i] = node(level, i, x, y, b)
            j = i+n//2
            nxt[j] = node(level, j, x, y, b)
        cur = nxt
    meter.free_reg(cost)
    return cur[0]


def inplace(src, h, b, node, meter):
    n = len(src)
    # One frontier, two operands plus result, three indices, level and PC.
    cost = n*b + 3*b + 3*(n-1).bit_length() + h.bit_length() + 5
    meter.alloc_reg(cost)
    a = list(src)
    def dest(i):
        return (i >> 1) + (i & 1)*(n//2)
    for level in range(1, h+1):
        for i in range(n//2):
            x, y = a[2*i], a[2*i+1]
            a[2*i] = node(level, i, x, y, b)
            j = i+n//2
            a[2*i+1] = node(level, j, x, y, b)
        # Scatter interleaved parents into natural order one cycle at a time.
        for i in range(n):
            j = dest(i)
            while j > i:
                j = dest(j)
            if j < i or dest(i) == i:
                continue
            j, x = i, a[i]
            while True:
                j = dest(j)
                a[j], x = x, a[j]
                if i == j:
                    break
    meter.free_reg(cost)
    return a[0]


def third():
    evaluate = core.evaluate_tall_treeeval_solver
    baseline = evaluate(algo.solve_tall_skinny_treeeval)
    assert baseline['verdict'] in ('CANDIDATE_CROSSING', 'PRUNED_LINEAR_HEIGHT_STACK')
    cases = []
    for seed in (0, 1):
        def wrapped(src, h, b, node, meter):
            tape = [seed]
            calls = []
            def observed(level, i, l, r, width):
                calls.append((level, i))
                return node(level, i, l, r, width)
            result = algo.layers(src, h, b, observed, meter, tape)
            assert restored(tape, seed)
            assert len(calls) == len(set(calls)) == h*len(src)
            cases.append(dict(h=h, seed=seed, root=result, nodes=len(calls)))
            return result
        assert evaluate(wrapped) == baseline
    refs = {}
    for method in [direct, inplace]:
        def instrument(src, h, b, node, meter):
            calls = []
            def count(level, i, l, r, width):
                calls.append((level, i))
                return node(level, i, l, r, width)
            answer = method(src, h, b, count, meter)
            assert len(calls) == len(set(calls)) == h*len(src)
            return answer
        result = evaluate(instrument)
        assert len(result['records']) == 5
        refs[method.__name__] = result
    assert len(cases) == 20
    return dict(adaptive=baseline, controls=refs, runs=cases)


if __name__ == '__main__':
    a, b, c = first(), second(), third()
    data = json.dumps(dict(unwrapped=a, challenge=b, transfer=c), indent=2)+'\n'
    path = HERE/'subtree_once_receipt.json'
    if sys.argv[1:] == ['--record']:
        with path.open('x') as handle:
            handle.write(data)
    elif sys.argv[1:] == ['--verify']:
        assert path.read_text() == data
    else:
        raise SystemExit('Use --verify')
    print('Unwrapped', {k:sum(x[k] for x in a) for k in a[0] if k not in ('h', 'b')})
    print('Gate', b['trial'], 'masks', sum(x['masks'] for x in b['cuts']))
    for k, value in dict(adaptive=c['adaptive'], **c['controls']).items():
        print(k, value['verdict'], [x['peak_bits'] for x in value['records']])
