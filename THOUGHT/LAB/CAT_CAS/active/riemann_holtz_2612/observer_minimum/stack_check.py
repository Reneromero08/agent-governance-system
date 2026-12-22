"""External checks for adaptive predicate reuse. No solver access to audits.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: nested_predicate_reuse
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: PRUNED
REPRO: python3 -B stack_check.py --verify
"""
import hashlib
import json
from pathlib import Path
from itertools import product
from random import Random
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]/'c_wall_2_multitape/moonshot_core'
sys.path.insert(0, str(CORE))
import core_wall2_harness as core
from candidates import cand_treeeval_nested_predicate as algo

assert __debug__
NODE = core._tree_node_fn
SEEDS = tuple(product(range(2), repeat=2))


def restored(cells, seed):
    actual = bytes(cells[:2])
    return (actual == bytes(seed) and
            hashlib.sha256(actual).digest() == hashlib.sha256(bytes(seed)).digest())


def single():
    # Round 1. Each output predicate is tested separately, including
    # XOR into an already-set target.
    rows = []
    for b in (1, 3):
        checks = fixed_wrong = omit_dirty = omit_wrong = 0
        schedules = set()
        for gate in range(16 if b == 1 else 1):
            def binary(h, i, l, r, width):
                return (gate >> (2*l+r)) & 1
            fn = binary if b == 1 else NODE
            for x, y in product(range(1 << b), repeat=2):
                for bit, d, t in product(range(b), SEEDS, range(2)):
                    want = t ^ ((fn(1, 0, x, y, b) >> bit) & 1)
                    args = ((x, y), b, fn, 1, 1, 0, bit)
                    cells = [*d, t]
                    path = []
                    algo.toggle(*args, cells, lambda e, *a: path.append(e))
                    assert cells[2] == want and restored(cells, d)
                    schedules.add(tuple(path))
                    checks += 1
                    cells = [*d, t]
                    algo.toggle(*args, cells, fault='always')
                    assert restored(cells, d)
                    fixed_wrong += cells[2] != want
                    cells = [*d, t]
                    algo.toggle(*args, cells, fault='omit')
                    omit_dirty += not restored(cells, d)
                    omit_wrong += cells[2] != want
        assert fixed_wrong and omit_dirty and len(schedules) > 1
        rows.append(dict(b=b, checks=checks, traces=len(schedules),
                         fixed_wrong=fixed_wrong, omit_dirty=omit_dirty, omit_wrong=omit_wrong))
    return rows


def direct(leaves, b, h, i=0):
    if h == 0:
        return leaves[i]
    return NODE(h, i, direct(leaves, b, h-1, 2*i), direct(leaves, b, h-1, 2*i+1), b)


def packed(leaves, b, h):
    # One integer with a leading 1 and one b-bit saved value per pending
    # left child. Carry the binary leaf address and count completed pairs.
    st = 1
    for i, value in enumerate(leaves):
        address, level = i, 0
        while address & 1:
            address >>= 1
            level += 1
            value = NODE(level, address, st & ((1 << b)-1), value, b)
            st >>= b
        if level < h:
            st = (st << b) | value
    assert level == h and st == 1
    return value


def nested():
    # Round 2. Validation uses snapshots outside the candidate, never
    # a continuation, saved value or restoration input to the solver.
    rng = Random(220136)
    rows = []
    for b, h in [(b, h) for b in (1, 2, 3) for h in (1, 2, 3)]+[(2, 4)]:
        vectors = (product(range(2), repeat=1 << h) if b == 1 else
                   [tuple(rng.randrange(1 << b) for _ in range(1 << h))])
        reads, work, calls = [], [], []
        checks = changes = 0
        for leaves in vectors:
            expect = direct(leaves, b, h)
            assert packed(leaves, b, h) == expect
            for seed in SEEDS:
                pending = []
                def audit(event, level, pos, target, cells):
                    nonlocal changes, checks
                    if event in ('right', 'left'):
                        pending.append((tuple(cells), target, level))
                        count[2] += 1
                    elif event == 'exit' and pending:
                        before, parent, lev = pending.pop()
                        assert lev == level+1
                        assert all(x == y for k, (x, y) in enumerate(zip(cells, before))
                                   if k != target)
                        checks += 1
                        if (target != parent and target < 2 and cells[target] != before[target]
                                and any(t == target for _, t, _ in pending)):
                            changes += 1
                    elif event == 'probe':
                        count[0] += 1
                    elif event == 'node':
                        count[1] += 1
                count = [0, 0, 0]
                cells = [*seed, 0]
                result = 0
                for bit in range(b):
                    cells[2] = 0
                    algo.toggle(leaves, b, NODE, h, h, 0, bit, cells, audit)
                    assert not pending and restored(cells, seed)
                    result |= cells[2] << bit
                assert result == expect
                assert b*(2 << b)**h <= count[0] <= b*(4 << b)**h
                reads.append(count[0])
                work.append(count[1])
                calls.append(count[2])
        if h >= 3:
            assert changes
        assert sum(calls) == checks
        rows.append(dict(b=b, h=h, runs=len(reads), probes=[min(reads), max(reads)],
                         node_evals=[min(work), max(work)], calls=[min(calls), max(calls)],
                         checks=checks, ancestor_changes=changes,
                         direct_probes=1 << h, direct_nodes=(1 << h)-1,
                         packed_payload=b*h, continuation_bits=(b+4)*h))
    return rows


def rolling(src, h, b):
    n = len(src)
    cur = list(src)
    for level in range(1, h+1):
        nxt = [0]*n
        for i in range(n):
            nxt[i] = NODE(level, i, cur[2*i % n], cur[(2*i+1) % n], b)
        cur = nxt
    # Two frontiers, arguments/result, level, lane, child index and PC.
    bits = 2*n*b + 3*b + (h+1).bit_length() + 2*(n-1).bit_length() + 5
    return cur[0], bits


def transfer():
    # Round 3. Original solver hook first, then every dirty assignment
    # on the very same immutable inputs through the same evaluator.
    canonical = core.evaluate_tall_treeeval_solver(algo.solve_tall_skinny_treeeval)
    assert canonical['verdict'] == 'PRUNED_LINEAR_HEIGHT_STACK'
    runs = []
    for seed in SEEDS:
        def replay(src, height, b, node_fn, meter):
            cells = [*seed, 0]
            expected, bits = rolling(src, height, b)
            evaluations = 0
            def observed(*args):
                nonlocal evaluations
                evaluations += 1
                return node_fn(*args)
            answer = algo.blocked(src, height, b, observed, meter, cells)
            assert answer == expected and restored(cells, seed)
            assert meter.peak_depth == 2
            assert meter.peak_total_bits == algo.budget(len(src), height, b, 2)+2*(b+4)
            runs.append(dict(seed=list(seed), H=height, root=answer,
                             calls=meter.total_calls, nodes=evaluations,
                             direct_bits=bits, direct_nodes=height*len(src)))
            return answer
        assert core.evaluate_tall_treeeval_solver(replay) == canonical
    assert len(runs) == 40
    return dict(oracle=canonical, runs=runs)


def main():
    data = dict(single=single(), nested=nested(), transfer=transfer())
    rows = data['nested']
    print('single', data['single'])
    print('unwrapped', sum(x['runs'] for x in rows), 'nested checks',
          sum(x['checks'] for x in rows), 'ancestor changes',
          sum(x['ancestor_changes'] for x in rows))
    print('wrapped', data['transfer']['oracle'])
    print('held-out', rows[-1])
    path = HERE/'stack_receipt.json'
    contents = json.dumps(data, indent=2)+'\n'
    if sys.argv[1:] == ['--record']:
        with path.open('x') as f:
            f.write(contents)
    elif sys.argv[1:] == ['--verify']:
        assert path.read_text() == contents
    else:
        raise SystemExit('Use --verify')


if __name__ == '__main__':
    main()
