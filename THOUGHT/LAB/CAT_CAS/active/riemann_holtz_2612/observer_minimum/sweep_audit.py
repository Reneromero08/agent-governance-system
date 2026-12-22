"""Audit the sweep theorem by local transitions and the skips by literal replay.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: relative_sweep_return
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error sweep_audit.py
"""
from itertools import product
import json
from pathlib import Path
from random import Random
from endpoint_audit import P, E, step, RIGHT

R = json.loads(Path(__file__).with_name('sweep_receipt.json').read_text())
TABLE = {(q,b,s):step(q,b,s) for q in P for b in (0,1) for s in (0,1)}


def compose(g, p):
    return tuple(g[i] for i in p)


def closure():
    for name in ('next', 'forever'):
        total = 0
        for g in P:
            shifts = [g]
            if name == 'forever':
                while shifts[-1] != E:
                    shifts.append(compose(g, shifts[-1]))
            reached = {(E,g)}
            pending = [(E,g)]
            for a, b in pending:
                for x in (0,1):
                    l, mid = step(a,x,0)
                    r, final = RIGHT[b,mid]
                    if final != x:
                        continue
                    if any(step(compose(h,a),x,0)[1] != mid or
                           step(compose(h,r),mid,1)[1] != x for h in shifts):
                        continue
                    assert l != r, "positive length acceptance"
                    if (l,r) not in reached:
                        reached.add((l,r))
                        pending.append((l,r))
            total += len(reached)
        row = R['graph'][name]
        assert row['states'] == total and row['productive'] == 1
        assert not row['cyclic'] and row['counts'] == [0]*128


def sweep(q, tape, side):
    for j in reversed(range(len(tape))) if side else range(len(tape)):
        q, tape[j] = TABLE[q,tape[j],side]
    return q


def identical(x, g, length):
    # Two live rows in the independent audit only. Compare every write.
    a, b = list(x), list(x)
    p, q = E, g
    for i in range(length):
        p = sweep(p,a,i%2)
        q = sweep(q,b,i%2)
        if a != b:
            return False
    return True


def check(x):
    tape, q = list(x), E
    w = len(x)
    returns = skipped = cycle = 0
    for i in range(1,w+1):
        q = sweep(q,tape,(i-1)%2)
        if i%2 or 2*i > w or tuple(tape) != x:
            continue
        if q == E and not cycle:
            cycle = i*((w-i)//i)
        if skipped:
            continue
        returns += 1
        h = q
        for _ in range((w-i)//i):
            if not identical(x,h,i):
                break
            skipped += i
            h = compose(q,h)
    return returns, skipped, cycle


def validate(row, result):
    for name in ('clean','seed0','seed1'):
        a = row[name]
        assert (a.get('returns',0),a.get('skipped',0)) == result[:2]
        assert a['products'] == a['cells']+a.get('comparisons',0)+a.get('powers',0)
        assert a['predicates'] == a['cells']+2*a.get('comparisons',0)
    assert row['cycle'].get('skipped',0) == result[-1]


def replay():
    assert [r['w'] for r in R['small']] == list(range(1,15))
    for row in R['small']:
        w = row['w']
        total = [0,0,0]
        words = []
        for x in product((0,1),repeat=w):
            values = check(x)
            total = [a+b for a,b in zip(total,values)]
            if values[1]:
                words.append(''.join(map(str,x)))
        assert words == [a['word'] for a in row['skips']]
        validate(row['runs'],tuple(total))
    rng = Random(22132817)
    held = iter(R['held'])
    for w in (8,16,32,64,128):
        for label in [*range(8),'zero','one','alternating']:
            row = next(held)
            assert row['w'] == w and row['case'] == label
            if isinstance(label,int):
                x = tuple(map(int,format(rng.getrandbits(w),f'0{w}b')[::-1]))
            else:
                x = tuple(map(int,{'zero':'0'*w,'one':'1'*w,'alternating':'01'*(w//2)}[label]))
            validate(row['runs'],check(x))
    assert next(held,None) is None


if __name__ == '__main__':
    closure()
    replay()
    print('PASS both closures, 32766 small words and 55 transfer cases by literal replay')
