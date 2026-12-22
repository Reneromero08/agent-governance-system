"""Independent tuple sweeps, oriented-edge certificates and write times.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: adaptive_output_retirement
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error retire_audit.py
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import comb
from pathlib import Path
from random import Random

from endpoint_audit import P, E, step

if not __debug__:
    raise RuntimeError('assertions required')
R = json.loads(Path(__file__).with_name('retire_receipt.json').read_text())


def word(z,w):
    return tuple(map(int,format(z,f'0{w}b')[::-1]))


def direct(x):
    a = list(x)
    p = E
    for side in range(len(a)):
        for i in (reversed(range(len(a))) if side%2 else range(len(a))):
            p,a[i] = step(p,a[i],side%2)
    return tuple(a)+word(P.index(p),7)


def check_edges():
    for key,rows in R['cuts']['s5'].items():
        w = int(key)
        values = [int(''.join(map(str,direct(word(z,w)))),2) for z in range(2**w)]
        # No restriction with a free bit can merge if parallel edges
        # parallel to that bit already have distinct signed masks.
        for i in range(w):
            signatures = set()
            for z,a in enumerate(values):
                if z>>i&1:
                    continue
                b = values[z+(1<<i)]
                assert a!=b
                signatures.add((a&~b,b&~a))
            assert len(signatures)==2**(w-1)
        for r,row in enumerate(rows,1):
            size = 2**(w-r)
            assert row == dict(r=r,groups={'1':size*comb(w,r)},worst={'1':2**w},
                               states=size,prefix=size,lower_bits=w-r)
    for key in ('identity','parity'):
        for row in R['cuts'][key]:
            expected = 1 if key=='identity' else 2**(8-row['r'])
            assert row['states']==expected


def replay(row,words,small):
    w = row['w']
    digest = sha256()
    hist = Counter()
    stats = Counter()
    for x in words:
        outputs = {pair:direct(x[:-2]+pair) for pair in product(range(2),repeat=2)}
        digest.update(bytes(x+outputs[x[-2:]]))
        live = sum(len(set(col))>1 for col in zip(*outputs.values()))
        def diff(axis,j):
            a,b = [v for u,v in outputs.items() if u[axis]==j]
            return sum(y!=z for y,z in zip(a,b))
        axis = min((0,1),key=lambda i:max(diff(i,0),diff(i,1)))
        fixed = diff(0,x[-2])
        late = diff(axis,x[axis-2])
        assert late>0
        first = w+7-live
        hist[(axis,first,late,fixed)] += 1
        stats.update(dict(cases=1,early=first,middle=live-late,late=late,fixed_late=fixed,
                          switched=axis,better=int(fixed>late),worse=int(fixed<late),
                          ties=int(fixed==late)))
        if small:
            stats.update(dict(wrong=1,damaged=2*x[-1-axis],sink_flips=2*(w+7-late)))
    assert digest.hexdigest()==row['digest']
    assert stats==row['counts'] and row['distribution']==[[*k,v] for k,v in sorted(hist.items())]
    d = row['cost']
    assert d['last_cut']==49+8*(w+7).bit_length()+2*(w+7)
    assert d['after_build']==d['last_cut']+2*(w+7)
    assert d['dirty']==d['clean']+1==d['after_build']+2*w-2
    assert d['gates']==4*d['direct_gates']==4*w*w


def main():
    check_edges()
    for row in R['small']:
        replay(row,product((0,1),repeat=row['w']),True)
    rng = Random(22053505)
    for row,h in zip(R['transfer'],R['harness']['records'],strict=True):
        w = row['w']
        words = [word(rng.getrandbits(w),w) for _ in range(8)]
        replay(row,words+[(0,)*w,(1,)*w,(0,1)*(w//2)],False)
        assert row['cost']['dirty']==h['peak_bits']
    print('PASS oriented edges, tuple answers, adaptive schedule, controls and peak')


if __name__ == '__main__':
    main()
