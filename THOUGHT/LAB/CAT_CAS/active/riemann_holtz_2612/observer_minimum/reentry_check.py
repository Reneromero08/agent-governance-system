"""Frozen selective reentry census and adversarial controls.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: selective_reentry
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error reentry_check.py --verify
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]/'c_wall_2_multitape/moonshot_core'
sys.path.insert(0, str(CORE))
import core_wall2_harness as core
from candidates import cand_treeeval_reentry as alg
from subtree_once_check import packed, direct, inplace, restored

assert __debug__
G = json.loads((HERE/'subtree_once_receipt.json').read_text())['challenge']['latin']


def latin(h, i, x, y, b):
    return G[x][y]


def projection(h, i, x, y, b):
    return x if h == 1 else x ^ y


LAWS = {'core': core._tree_node_fn, 'latin': latin, 'projection': projection}


class Source:
    def __init__(self, data):
        self.data = data
        self.reads = Counter()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        self.reads[i] += 1
        return self.data[i]


def measure(data, h, op, seed, expected, stats):
    src, stack = Source(data), []
    tape = None if seed is None else [seed]
    before = stats['replay_words']
    def count(*args):
        stats['gate_calls'] += 1
        return op(*args)
    def audit(event, depth, cell):
        bit = None if cell is None else cell[0]
        if event == 'enter':
            stack.append((depth, bit))
        elif event == 'return':
            assert stack.pop() == (depth, bit)
            stats['returns'] += 1
        else:
            stats[['skip', 'half', 'full'][event]] += 1
            stats['replay_words'] += event * (1 << (depth-2))
    out = alg.visit(src, 3, count, h, 0, h, tape, audit)
    assert not stack and out == expected and len(src.reads) == len(data)
    assert seed is None or restored(tape, seed)
    assert sum(src.reads.values()) == len(data)+stats['replay_words']-before
    stats['runs'] += 1
    stats['distinct_repeated'] += sum(v > 1 for v in src.reads.values())
    stats['total_reads'] += sum(src.reads.values())
    stats['ordinary_reads'] += len(data)
    stats['ordinary_gates'] += len(data)-1


def cohort(law, h, vectors, nulls=False):
    op = LAWS[law]
    adaptive, fixed, faults = Counter(), Counter(), Counter()
    for data in vectors:
        expected = packed(data, 3, op)
        measure(data, h, op, None, expected, fixed)
        for d in (0, 1):
            measure(data, h, op, d, expected, adaptive)
            if nulls:
                tape = [d]
                out = alg.visit(data, 3, op, h, 0, h, tape, fault='omit')
                faults['bad_restore'] += not restored(tape, d)
                faults['correct_but_damaged'] += out == expected and tape != [d]
                tape = [d]
                out = alg.visit(data, 3, op, h, 0, h, tape, fault='erase')
                faults['bad_answer'] += out != expected
                assert restored(tape, d)
    for st in [adaptive, fixed]:
        assert st['skip']+st['half']+st['full'] == st['runs']*((1 << (h-1))-1)
        if law == 'latin':
            assert st['skip'] == st['half'] == 0
            assert st['total_reads'] == (1 << h)*(h+1)*st['runs']//2
    if nulls:
        assert faults['bad_restore'] and faults['bad_answer']
    return dict(law=law, h=h, adaptive=dict(adaptive), fixed=dict(fixed), nulls=dict(faults))


def first():
    results = [cohort(name, 2, product(range(8), repeat=4), True) for name in LAWS]
    assert results[-1]['adaptive']['half']
    return results


def cylinders():
    # At fixed suffix and state, patterns are: output and return seed,
    # or read either word then choose those answers or finish both reads.
    # Repeated queries to the same word convey no additional information.
    inputs = [(x, y, d) for x, y, d in product(range(4), range(4), range(2))]
    truth = [(x ^ y)*2 + d for x, y, d in inputs]
    hist = Counter()
    for guess in range(8):
        hist[truth.count(guess)] += 1
    for side in (0, 1):
        for answers in product(range(9), repeat=4):
            # 8 = leave the partial transcript and reread the whole pair.
            wins = sum(answers[t[side]] == v for t, v in zip(inputs, truth))
            hist[wins] += 1
    assert sum(hist.values()) == 8+2*9**4 and max(hist) == 4
    assert max(hist)*8 == len(inputs)  # b=2 and d=1
    return {str(k): hist[k] for k in sorted(hist)}


def signature(rows):
    def pair(u, v):
        p = dict(zip(u, v))
        lengths = []
        while p:
            j = next(iter(p))
            length = 0
            while j in p:
                j = p.pop(j)
                length += 1
            lengths.append(length)
        return tuple(sorted(lengths))
    profiles = [sorted(pair(u, v) for v in rows) for u in rows]
    return [i for i in range(8) if profiles.count(profiles[i]) == 1]


def distances():
    for r in G+list(zip(*G)):
        assert sorted(r) == list(range(8))
    rows = signature(G)
    cols = signature(list(zip(*G)))
    assert {G[i][j] for i in rows for j in cols} == set(range(8))
    cuts = []
    for mask in range(16):
        seen = [i for i in range(4) if mask >> i & 1]
        future = [i for i in range(4) if i not in seen]
        classes = Counter()
        for fixed in product(range(8), repeat=len(seen)):
            x = [0]*4
            for i, v in zip(seen, fixed):
                x[i] = v
            outputs = bytearray()
            for suffix in product(range(8), repeat=len(future)):
                for i, v in zip(future, suffix):
                    x[i] = v
                outputs.append(G[G[x[0]][x[1]]][G[x[2]][x[3]]])
            classes[bytes(outputs)] += 1
        size = 8**len(future)
        distinct = list(classes)
        smallest = min((sum(a != b for a, b in zip(u, v))
                        for j, u in enumerate(distinct) for v in distinct[:j]), default=None)
        assert smallest is None or 48*smallest >= size
        cuts.append(dict(mask=mask, classes=len(classes), unequal=smallest, size=size))
    return cuts


def second():
    return dict(partial_by_coverage=cylinders(), residual_distance=distances())


def third():
    rng = Random(220202)
    runs = []
    for h in (3, 5, 7, 9, 11):
        data = [tuple(rng.randrange(8) for _ in range(1 << h)) for _ in range(4)]
        for law in ('core', 'latin'):
            runs.append(cohort(law, h, data))
    evaluate = core.evaluate_tall_treeeval_solver
    official = evaluate(alg.solve_tall_skinny_treeeval)
    assert len(official['records']) == 5
    costs = []
    for d in (0, 1):
        def instrument(src, h, b, node, meter):
            tape = [d]
            count = 0
            def observed(*args):
                nonlocal count
                count += 1
                return node(*args)
            answer = alg.layers(src, h, b, observed, meter, tape)
            assert restored(tape, d)
            costs.append(dict(h=h, seed=d, root=answer, calls=count, rolling_calls=len(src)*h))
            return answer
        assert evaluate(instrument) == official
    assert len(costs) == 20
    controls = {f.__name__: evaluate(f) for f in (direct, inplace)}
    previous = json.loads((HERE/'subtree_once_receipt.json').read_text())['transfer']['controls']
    assert controls == previous
    return dict(runs=runs, costs=costs, official=official, controls=controls)


if __name__ == '__main__':
    a, b, c = first(), second(), third()
    path = HERE/'reentry_receipt.json'
    contents = json.dumps(dict(single=a, bounds=b, transfer=c), indent=2)+'\n'
    if sys.argv[1:] == ['--record']:
        with path.open('x') as f:
            f.write(contents)
    elif sys.argv[1:] == ['--verify']:
        assert path.read_text() == contents
    else:
        raise SystemExit('Use --verify')
    print('Four-leaf adaptive', sum(x['adaptive']['runs'] for x in a))
    print('Partial controls', b['partial_by_coverage'])
    print('Height 11', c['runs'][-2:])
    print('Harness', c['official']['verdict'])
