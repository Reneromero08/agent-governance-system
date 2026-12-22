"""Incident-value replay games and temporal slab verification.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: local_replay_width
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error pebble_check.py --verify
"""
from collections import Counter, defaultdict, deque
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
S = core.S5


def implications(op):
    rows = [(a,h,b,v) for a,b in product(range(120),range(2)) for h,v in [op(a,b)]]
    counts = []
    for mask in range(16):
        groups = defaultdict(list)
        for row in rows:
            groups[tuple(x for j,x in enumerate(row) if mask >> j & 1)].append(row)
        counts.append([sum(len(g) for g in groups.values() if len({z[j] for z in g}) == 1)
                       if not mask >> j & 1 else None for j in range(4)])
    return counts


def game(w, mode):
    # Each internal horizontal seam and each written bit has one bit in a set.
    def h(r,i):
        return 0 if i in (0,w) else 1 << (r*(w-1)+i-1)
    def v(r,i):
        return 0 if r == 0 else 1 << (w*(w-1)+(r-1)*w+i)
    moves = set()
    for r,i in product(range(w),repeat=2):
        l,d,a,b = h(r,i),h(r,i+1),v(r,i),v(r+1,i)
        cell = l|d|a|b
        for pair in (l|a,l|b,d|a,d|b,l|d):
            moves.add((cell,pair))
        if mode == 'unary':
            moves.add((b,d if r%2 else l))
        if mode == 'no_head':
            moves.add((cell,a))
        if mode == 'no_bit':
            moves.add((cell,l))
            moves.add((cell,d))
    root = h(w-1,w//2)
    # Regress a demand set through its last useful move. All incidental
    # demands produced by that same move may be retired together.
    attempts = []
    for cap in range(1,w+2):
        queue = deque([root])
        seen = {root}
        while queue and 0 not in seen:
            required = queue.popleft()
            for emits,needs in moves:
                if not required & emits & ~needs:
                    continue
                nxt = (required & ~emits) | needs
                if nxt not in seen and nxt.bit_count() <= cap:
                    queue.append(nxt)
                    seen.add(nxt)
        if 0 in seen:
            return dict(slots=cap, closed_below=attempts)
        attempts.append(len(seen))
    raise AssertionError("no winning strategy")


def games():
    return [dict(w=w,**{mode:game(w,mode) for mode in ('pairs','unary','no_head','no_bit')})
            for w in range(2,6)]


from candidates import cand_s5_pebble as alg, cand_s5_regen as prior


def cost(w,t,nested,cold):
    b,driver,frame = alg.widths(w,t)
    m = t//2
    layers = [min(b,m-k) for k in range(0,m,b)]
    mult = 1
    passes = pairs = build = raw = frames = 0
    for i in reversed(range(len(layers))):
        size = layers[i]
        length = size+1-int(cold and i == len(layers)-1)
        frames += mult
        passes += mult*length
        build += mult*size
        pairs += mult*length*(length-1)//2
        if not i:
            raw = mult*length
        if nested:
            mult *= length
    spill = not nested and m > b
    stack = len(layers) if nested else int(m>0)
    peak = driver + w*spill + frame*stack + 21*(m if nested else min(b,m))
    return dict(block=b, peak=peak, stack=stack, frames=frames, row=w*spill,
                source=w*(raw+int(t==1)), row_reads=w*(passes-raw) if spill else 0,
                row_writes=w*(len(layers)-1) if spill else 0,
                products=w*(2*pairs+2*build+t%2)+build, checks=pairs,
                flips=w*(2*pairs+build+t%2), inverse_checks=68,
                events=dict(passes=passes,pairs=pairs,build=build,raw=raw))


def run(x,t,nested,cold,expected):
    meter = core.SpaceMeter()
    events = Counter()
    got = alg.evaluate(x,t,S,meter,nested=nested,stats=events,head_only=cold)
    meter.assert_balanced()
    rec = cost(len(x),t,nested,cold)
    assert got == expected and events == Counter(rec['events'])
    assert meter.peak_total_bits == rec['peak']
    assert meter.total_calls == rec['frames'] and meter.peak_depth == rec['stack']
    return rec


def small():
    rows = []
    for w in range(1,11):
        bad = Counter()
        digest = sha256()
        for x in product((0,1),repeat=w):
            expected = core.oracle_balanced_s5_pingpong(x,w)
            digest.update(bytes([expected[0]])+bytes(expected[1]))
            for nested in (False,True):
                run(x,w,nested,False,expected)
                for j in range(1,w//2+1):
                    q,_ = core.oracle_balanced_s5_pingpong(x,2*j)
                    run(x,2*j,nested,True,(q,()))
                if w//2 > alg.widths(w,w)[0]:
                    meter = core.SpaceMeter()
                    got = alg.evaluate(x,w,S,meter,nested=nested,fault=True)
                    meter.assert_balanced()
                    bad['nested' if nested else 'row'] += got != expected
        rows.append(dict(w=w,words=1<<w,requests=(1<<w)*(w//2),sha256=digest.hexdigest(),
                         broken=bad, nested=cost(w,w,True,False),row=cost(w,w,False,False)))
    return rows


def transfer():
    data = json.loads((HERE/'regen_receipt.json').read_text())
    rng = Random(22043625)
    rows = []
    for w,old in zip((8,16,32,64,128),data['transfer'],strict=True):
        assert w == old['w']
        digest = sha256()
        for i in range(11):
            if i < 8:
                v = rng.getrandbits(w)
                x = tuple(v>>j&1 for j in range(w))
            else:
                x = ((0,)*w,(1,)*w,(0,1)*(w//2))[i-8]
            expected = core.oracle_balanced_s5_pingpong(x,w)
            digest.update(bytes(x)+bytes([expected[0]])+bytes(expected[1]))
            for fn,peak in ((core._baseline_direct_s5,w+7),
                            (prior.solve_balanced_s5_pingpong,old['full']['peak'])):
                meter = core.SpaceMeter()
                assert fn(x,w,S,meter) == expected
                meter.assert_balanced()
                assert meter.peak_total_bits == peak
            for nested in (False,True):
                if not nested or w <= 32:
                    run(x,w,nested,False,expected)
                    run(x,w,nested,True,(expected[0],()))
        rows.append(dict(w=w, cases=11, sha256=digest.hexdigest(), direct=old['direct'],
                         cursor=old['full'], nested_executed=w<=32,
                         nested=cost(w,w,True,False),row=cost(w,w,False,False),
                         nested_cold=cost(w,w,True,True),row_cold=cost(w,w,False,True)))
    return rows


def main():
    files = [Path(__file__),Path(core.__file__),Path(alg.__file__),Path(prior.__file__),
             HERE/'PEBBLE.md',HERE/'regen_receipt.json']
    assert 2+sum(S.mul[g].index(0) for g in (S.gR0,S.gR1)) == 68
    result = dict(sources={p.name:sha256(p.read_bytes()).hexdigest() for p in files},
                  cell=[implications(op) for op in (S.step_lr,S.step_rl)],
                  games=games(), small=small(), transfer=transfer())
    harness = core.evaluate_balanced_s5_solver(alg.solve_balanced_s5_pingpong)
    for row in harness['records']:
        row.pop('tracemalloc_peak_bytes')
    result['harness'] = harness
    data = json.dumps(result, sort_keys=True, indent=2)+'\n'
    path = HERE/'pebble_receipt.json'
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
