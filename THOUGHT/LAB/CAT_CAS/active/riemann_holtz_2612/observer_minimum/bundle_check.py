"""Exact discovery, shared-state census and transfer on balanced ping-pong.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: shared_return_heads
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error bundle_check.py --verify
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

if not __debug__:
    raise RuntimeError("require assertions")
HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]/'c_wall_2_multitape/moonshot_core'
sys.path.insert(0, str(CORE))
import core_wall2_harness as core
from candidates import cand_s5_bundle as alg
S = core.S5


def direct(x, t, q=0):
    tape = list(x)
    turns = []
    for r in range(t):
        op = S.step_rl if r%2 else S.step_lr
        for i in reversed(range(len(x))) if r%2 else range(len(x)):
            q, tape[i] = op(q,tape[i])
        if r%2:
            turns.append(q)
    return (q,tuple(tape)),tuple(turns)


def joint(x, t, q=0):
    turns, scans, setup = [],[],[]
    meter = core.SpaceMeter()
    def record(key, v):
        {'seed':turns,'scan':scans,'setup':setup}[key].append(v)
    result = alg.evaluate(x,t,S,meter,q,record)
    meter.assert_balanced()
    assert scans == list(range(t//2+1)) and len(setup) == 1
    return result, tuple(turns), meter.peak_total_bits, setup[0]


def control(x, t, q, correct, fault):
    meter = core.SpaceMeter()
    try:
        value = alg.evaluate(x,t,S,meter,q,fault=fault)
    except ValueError as exc:
        assert str(exc) == 'inconsistent turn'
        return 'rejected'
    finally:
        meter.assert_balanced()
    return 'wrong' if value != correct else 'unchanged'


def law():
    rows = []
    for w in range(1,9):
        order,flip = Counter(), Counter()
        for x in product(range(2),repeat=w):
            for q in range(120):
                expected,turns = direct(x,2,q)
                got,seeds,_,_ = joint(x,2,q)
                assert seeds == turns and got == expected
                order[control(x,2,q,expected,'order')] += 1
                flip[control(x,2,q,expected,'flip')] += 1
        rows.append(dict(w=w, cases=120<<w, order=order, flip=flip))
    return rows


def cut_counts(w, outputs):
    # Lexicographic input order. Each consecutive group has a fixed prefix.
    counts = []
    for k in range(1,w+1):
        block = 1 << (w-k)
        counts.append(max(len({v >> (w-k) for v in outputs[i:i+block]})
                          for i in range(0,1 << w,block)))
    return counts


def integer(bits):
    n = 0
    for b in bits:
        n = 2*n+b
    return n


def shift(x, m):
    tape = list(x)
    q = 0
    for _ in range(m):
        for i in reversed(range(len(x))):
            tape[i],q = q,tape[i]
    return tuple(tape)


def census(w):
    m = w//2
    turns, outputs, rotations = [],[],[]
    damaged = Counter()
    digest = sha256()
    for x in product((0,1),repeat=w):
        expected,path = direct(x,w)
        if w <= 12:
            got,seeds,_,_ = joint(x,w)
            assert got == expected and seeds == path
            if m:
                damaged[control(x,w,0,expected,'seed')] += 1
        turns.append(bytes(path))
        outputs.append(integer(expected[1]))
        digest.update(bytes([expected[0]])+bytes(expected[1])+bytes(path))
        rotated = shift(x,m)
        assert rotated == ((x+(0,))[m:]+x[:m-1] if m else x)
        rotations.append(integer(rotated))
    assert not m or w > 12 or damaged == {'rejected':1 << w}
    prefixes = [len({s[:k] for s in turns}) for k in range(m+1)]
    control_cuts = cut_counts(w,rotations)
    assert max(control_cuts) == 1 << m
    assert cut_counts(w,list(range(1 << w))) == [1]*w
    return dict(w=w, patterns=prefixes, cuts=cut_counts(w,outputs),
                rotation=control_cuts, seed_fault=damaged, sha256=digest.hexdigest())


def transfer():
    rng = Random(22041120)
    prior = json.loads((HERE/'pull_receipt.json').read_text())
    records = []
    for w,old in zip((8,16,32,64,128),prior['transfer'],strict=True):
        m = w//2
        assert old['w'] == w
        digest = sha256()
        for x in [*[tuple(v >> j & 1 for j in range(w)) for v in
                    (rng.getrandbits(w) for _ in range(8))],
                  (0,)*w, (1,)*w, (0,1)*(w//2)]:
            expected,path = direct(x,w)
            got,seeds,peak,setup = joint(x,w)
            assert got == expected and seeds == path
            meter = core.SpaceMeter()
            assert core._baseline_direct_s5(x,w,S,meter) == got
            meter.assert_balanced()
            assert meter.peak_total_bits == w+7
            digest.update(bytes(x)+bytes([got[0]])+bytes(got[1])+bytes(seeds))
        known = sum(range(m+1))
        records.append(dict(w=w, cases=11, sha256=digest.hexdigest(),
                            joint=dict(peak=peak, inverse_checks=setup, reads=w*(m+1),
                                       checks=known, scans=m+1, seeds=m, pair_cells=w*known,
                                       products=2*w*(known+m)+m, predicates=w*(2*known+m)),
                            direct=dict(bare=w+7, peak=old['direct']['peak'], products=w*w,
                                        predicates=w*w, reads=w),
                            literal=old['projected']))
    return records


def main():
    files = [Path(__file__),Path(alg.__file__),Path(core.__file__),HERE/'BUNDLE.md',
             HERE/'pull_receipt.json']
    result = dict(sources={p.name:sha256(p.read_bytes()).hexdigest() for p in files},
                  law=law(), census=[census(w) for w in (*range(1,13),14,16)],
                  transfer=transfer())
    harness = core.evaluate_balanced_s5_solver(alg.solve_balanced_s5_pingpong)
    for row in harness['records']:
        row.pop('tracemalloc_peak_bytes')
    result['harness'] = harness
    data = json.dumps(result, sort_keys=True, indent=2)+'\n'
    path = HERE/'bundle_receipt.json'
    if sys.argv[1:] == ['--record']:
        with path.open('x') as f:
            f.write(data)
    elif sys.argv[1:] == ['--verify']:
        if path.read_text() != data:
            raise ValueError('receipt mismatch')
    else:
        raise SystemExit("use --record or --verify")
    print(path.name, sha256(data.encode()).hexdigest())


if __name__ == '__main__':
    main()
