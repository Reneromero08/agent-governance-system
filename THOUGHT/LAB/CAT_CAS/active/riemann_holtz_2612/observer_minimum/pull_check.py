"""Frozen three-round coordinate pullback tests, with no learned tables.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: recursive_observables
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error pull_check.py --verify
"""
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys

if not __debug__:
    raise RuntimeError("assertions required")
HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]/'c_wall_2_multitape/moonshot_core'
sys.path.insert(0, str(CORE))
import core_wall2_harness as core
from candidates import cand_s5_pull as alg
S = core.S5


def word(v, w):
    return tuple((v >> j) & 1 for j in range(w))


def algebra():
    predicates = [[q >> i & 1 for q in range(120)] for i in range(7)]+[S.nlL, S.nlR]
    result = []
    for f in predicates:
        wrong = 0
        distinct = {tuple(f[S.mul[p][h]] for p in range(120)) for h in range(120)}
        for p in range(120):
            for g in (S.gL0, S.gL1, S.gR0, S.gR1):
                for h in range(120):
                    expected = f[S.mul[S.mul[p][g]][h]]
                    assert f[S.mul[p][S.mul[g][h]]] == expected
                    wrong += f[S.mul[p][S.mul[h][g]]] != expected
        result.append(dict(translates=len(distinct), reverse_errors=wrong, cases=120*120*4))
    return result


def measure(rows):
    pivots = {}
    for v in rows:
        while v:
            k = v.bit_length()
            if k not in pivots:
                pivots[k] = v
                break
            v ^= pivots[k]
    return [len(pivots), len(set(rows))]


def rank_data(w):
    n = 1 << (w//2)
    # Rows are first-half assignments, columns are second-half assignments.
    data = [[[0]*n for j in range(w+7)] for r in range(w)]
    identity, equality = [0]*n, [0]*n
    for v in range(1 << w):
        a, b = v % n, v//n
        col = 1 << b
        x = word(v, w)
        tape = list(x)
        identity[a] |= col*x[0]
        same = True
        for j in range(w//2):
            same &= x[j] == x[j+w//2]
        assert same == (a == b)
        equality[a] |= col*same
        q = 0
        for r in range(w):
            op = S.step_rl if r%2 else S.step_lr
            for i in reversed(range(w)) if r%2 else range(w):
                q, tape[i] = op(q,tape[i])
                if tape[i]:
                    data[r][i][a] |= col
            for k in range(7):
                if q >> k & 1:
                    data[r][w+k][a] |= col
    assert measure(identity) == [1,2] and measure(equality) == [n,n]
    return dict(w=w, identity=measure(identity), equality=measure(equality),
                depth=[[measure(rows) for rows in layer] for layer in data])


def predict(w):
    # Costs of a tape question at depth t. Each entry is (leaves, frames).
    # A head continuation consumes every column in all lower rows.
    previous = [(1,0)]*w
    history = [0,0]
    for t in range(1,w+1):
        totals = [sum(z[k] for z in previous) for k in (0,1)]
        end = [history[0]+totals[0], 1+history[1]+totals[1]]
        running = [history[0], 1+history[1]]
        now = [None]*w
        for i in range(w) if t%2 else reversed(range(w)):
            for k in (0,1):
                running[k] += previous[i][k]
            now[i] = tuple(running)
        assert tuple(running) == tuple(end)
        previous = now
        history = [history[k]+totals[k] for k in (0,1)]
    leaves, frames = [7*end[k]+sum(z[k] for z in previous) for k in (0,1)]
    base, frame = alg.widths(w,w)
    return dict(reads=leaves, calls=frames, products=2*frames+leaves-(w+7),
                predicates=frames-7, peak=base+w*frame, depth=w, head_reads=end[0])


def run(x, mode, answer):
    w = len(x)
    meter = core.SpaceMeter()
    stats = [0,0,0]
    assert alg.evaluate(x, w, S, meter, mode, stats) == answer
    meter.assert_balanced()
    prefix = {'literal':0, 'hybrid':w-1, 'direct':w}[mode]
    return dict(reads=stats[0], calls=meter.total_calls, products=stats[1]+prefix*w,
                predicates=stats[2]+prefix*w, peak=meter.peak_total_bits,
                depth=meter.peak_depth)


def exhaustive():
    rows = []
    for w in range(1,7):
        estimate = predict(w)
        faults = dict(reverse=0, omit=0)
        for v in range(1 << w):
            x = word(v,w)
            answer = core.oracle_balanced_s5_pingpong(x,w)
            actual = run(x, 'literal', answer)
            assert all(estimate[k] == val for k,val in actual.items())
            for f in faults:
                meter = core.SpaceMeter()
                got = alg.evaluate(x,w,S,meter,fault=f)
                meter.assert_balanced()
                faults[f] += got != answer
        rows.append(dict(w=w, words=1 << w, literal=estimate, wrong=faults))
    return rows


def transfer():
    rng = Random(22135944)
    rows = []
    for w in (8,16,32,64,128):
        digest = sha256()
        observations = []
        for x in [*[word(rng.getrandbits(w),w) for _ in range(8)],
                  (0,)*w, (1,)*w, (0,1)*(w//2)]:
            answer = core.oracle_balanced_s5_pingpong(x,w)
            bare = core.SpaceMeter()
            assert core._baseline_direct_s5(x, w, S, bare) == answer
            bare.assert_balanced()
            assert bare.peak_total_bits == w+7
            digest.update(bytes(x)+bytes([answer[0]])+bytes(answer[1]))
            observations.append({key:run(x,key,answer) for key in ('hybrid','direct')})
        assert all(row == observations[0] for row in observations)
        rows.append(dict(w=w, bare=w+7, projected=predict(w), cases=len(observations),
                         sha256=digest.hexdigest(), **observations[0]))
    return rows


def main():
    files = [Path(__file__), Path(core.__file__), Path(alg.__file__), HERE/'PULL.md']
    result = dict(sources={p.name:sha256(p.read_bytes()).hexdigest() for p in files},
                  algebra=algebra(), ranks=[rank_data(w) for w in range(4,17,2)],
                  small=exhaustive(), transfer=transfer())
    harness = core.evaluate_balanced_s5_solver(alg.solve_balanced_s5_pingpong)
    for row in harness['records']:
        row.pop('tracemalloc_peak_bytes')
    result['harness'] = harness
    data = json.dumps(result, sort_keys=True, indent=1)+'\n'
    path = HERE/'pull_receipt.json'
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
