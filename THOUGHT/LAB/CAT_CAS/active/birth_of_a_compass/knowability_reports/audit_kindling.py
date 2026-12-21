"""Frozen conditional-controller census on rootless switchboards.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_kindling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive control from conditional actions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim
"""
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from resource import getrusage, RUSAGE_SELF
import sys
from time import perf_counter, process_time

from audit_contrast import Trip
from audit_switchyard import reach
from kindling import Closure, recover
from kindling_proof import Proof
from switchyard import Direct, LIMIT, WORD, grid


def boards():
    yield 'sanity', [1,2,4,8], [(0,[1],1),(1,[2,3],6),(2,[1],2),(3,[0],2)]
    rng = Random(921173)
    for n in (4, 6, 8):
        for regime in ('affine', 'mixed', 'dense'):
            for _ in range(8):
                gates = []
                for i in range(n):
                    inputs = [j for j in range(n) if i != j]
                    if regime == 'dense':
                        terms = []
                        while not any(t.bit_count() == 2 for t in terms):
                            terms = [k for k in grid(n) if not k >> i & 1 and rng.randrange(2)]
                        gates.append((i, terms, None))
                    else:
                        args = rng.sample(inputs, 2)
                        options = [3, 5, 6, 9, 10, 12] if regime == 'affine' else [
                            1,2,4,6,7,8,9,11,13,14]
                        gates.append((i, args, rng.choice(options)))
                image, basis = [0], []
                while len(basis) < n:
                    v = rng.randrange(1, 1 << n)
                    if v not in image:
                        image += [x ^ v for x in image]
                        basis.append(v)
                rng.shuffle(gates)
                yield regime, basis, gates


def plant(dirs, gates):
    image, table = [0], []
    for v in dirs:
        image += [x ^ v for x in image]
    for p, args, lut in gates:
        col = [0]*len(image)
        for x, y in enumerate(image):
            if lut is None:
                b = sum(x & k == k for k in args) & 1
            else:
                key = sum(((x >> k) & 1) << j for j,k in enumerate(args))
                b = (lut >> key) & 1
            col[y] = image[x ^ (b << p)]
        assert {x ^ y for x,y in enumerate(col)} == {0, dirs[p]}
        assert all(col[y] == x for x,y in enumerate(col))
        table.append(col)
    return table


def train(table, seed):
    n = len(table)
    meter, obs, rng = Trip(table), Direct(n), Random(seed)
    for k in range(LIMIT):
        p = rng.randrange(n)
        if obs.accept(meter.x, p, meter.step(p)):
            break
    paid = meter.finish()
    ranks = [len(t) for t in obs.tables]
    paid.update(ranks=ranks, required=len(obs.tests), features=len(obs.features),
                complete=min(ranks) == len(obs.tests), seen=len(obs.seen))
    return paid, obs


def exercise(table, meter_cost, model, proof, dirs):
    money = LIMIT-meter_cost
    issued, withheld = [], []
    for p in sorted(model.outputs, key=lambda j: (model.birth[j], j)):
        w = model.outputs[p]
        if w is None or len(w) > WORD:
            withheld.append((p, 'length'))
            continue
        proof.verify(p, w, dirs[p])
        if len(w) > money:
            withheld.append((p, 'validation'))
            continue
        trial = Trip(table)
        for q in w:
            trial.step(q)
        assert trial.x == dirs[p]
        money -= len(w)
        issued.append(dict(p=p, v=dirs[p], word=w, depth=model.birth[p], test=trial.finish()))
    return issued, withheld


def score(index, case):
    kind, dirs, gates = case
    table = plant(dirs, gates)
    n = len(dirs)
    start = process_time()
    paid, obs = train(table, 921174+index)
    read = process_time()
    row = dict(i=index, regime=kind, n=n, calibration=paid, basis=dirs, gates=gates,
               reach=len(reach(table)[0]))
    timing = [read-start, process_time()-read]
    if not paid['complete']:
        return row, timing+[0.0]*8
    start = process_time()
    shifts, image, guards = recover(obs)
    proof = Proof(table, shifts, image, guards)
    row.update(shifts=shifts, guards=guards)
    timing.append(process_time()-start)
    for mode in ('primitive','feedback','recursive'):
        start = process_time()
        model = Closure(guards, mode).run()
        mid = process_time()
        witnesses = proof.verify_closure(model)
        issued, withheld = exercise(table, paid['reads'], model, proof, shifts)
        row[mode] = dict(words=issued, withheld=withheld, cost=dict(model.cost),
                         birth=sorted(model.birth.items()), obstruction=witnesses,
                         ranks=[[len(s) for s in t] for t in model.snapshots],
                         snapshot_digest=sha256(repr(model.snapshots).encode()).hexdigest())
        timing.extend([mid-start, process_time()-mid])
    start = process_time()
    row['deadlines'] = proof.deadlines(model, [v['p'] for v in issued])
    timing.append(process_time()-start)
    assert {p for p, _ in row['primitive']['birth']} <= {p for p, _ in row['feedback']['birth']} <= set(model.birth)
    return row, timing


def main(write):
    path = Path(__file__).with_name('kindling_stream.jsonl')
    old = path.read_text().splitlines(True) if path.exists() else []
    start, cpu = perf_counter(), process_time()
    totals = [0.0]*10
    with path.open('a' if write else 'r') as f:
        for i, board in enumerate(boards()):
            row, timing = score(i, board)
            totals = [a+b for a, b in zip(totals, timing, strict=True)]
            line = json.dumps(row, sort_keys=True, separators=(',', ':'))+'\n'
            if i < len(old):
                assert line == old[i], i
            else:
                assert write
                f.write(line)
                f.flush()
            count = [len(row[mode]['words']) for mode in ('primitive','feedback','recursive')] if 'recursive' in row else []
            print(i, row['regime'], row['reach'], row['calibration']['reads'], count,
                  (row.get('deadlines') or {}).get('operator'), flush=True)
        assert i == 72 and len(old) <= i+1
    print('elapsed cpu peakKiB and CPU breakdown', perf_counter()-start, process_time()-cpu,
          getrusage(RUSAGE_SELF).ru_maxrss, totals)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
