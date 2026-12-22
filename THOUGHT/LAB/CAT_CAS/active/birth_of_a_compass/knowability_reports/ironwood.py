"""Produce legal null commands, deletion witnesses and a calibration audit.

FRAME: readout
OFF-FRAME: sign identification in the learned adapter coordinates with exact and approximate actuation
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error ironwood.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generate a falsification experiment from a learned calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: mathematical certification on a finite grid only, no hardware or deployment claim
"""
from fractions import Fraction as F
from hashlib import sha256
from math import isqrt, sqrt
import json
from pathlib import Path
from time import process_time


def emit(n, levels):
    # Literals are signed, one-based indices of response ordinates.
    rows = [(i+1, -((i+1) % n + 1)) for i in range(n)]
    prior = {levels[0]: 1}
    cost = 0
    for k, level in enumerate(levels[1:], 1):
        # Factor an existing comparison into two balanced endpoints and
        # a walk through unused slots. Find the offset by cancellation.
        for index, row in enumerate(rows):
            if len(row) != 2:
                continue
            left, right = sorted(row, reverse=True)
            shift = level - levels[(left-1)//n]
            cost += 1
            if shift not in prior:
                continue
            shared = next(j for j in range(n)
                          if j not in ((left-1) % n, (-right-1) % n))
            extra = prior[shift]+shared
            path = [n*k+1+(v-1) % n for v in (-right,left)]
            path[1:1] = [v for v in range(n*k+1, n*(k+1)+1) if v not in path]
            walk = [(u,-v) for u,v in zip(path, path[1:])]
            chain = [(left, extra, -path[0]), *walk, (path[-1], -extra, right)]
            yield rows, index, chain, cost
            rows = rows[:index]+chain+rows[index+1:]
            prior[level] = n*k+1
            break
        else:
            raise ValueError("no lift")
    yield rows, None, None, cost


def require_witness(rows):
    # A W = N I - 11^T, W[0,:] = 0. With the nominal solution this
    # certifies rank, every single omission and every reversed bit.
    size = len(rows)
    a = [[0]*(2*size) for _ in range(size)]
    a[0][0] = 1
    for i, row in enumerate(rows[1:], 1):
        for j in row:
            a[i][abs(j)-1] = 1 if j>0 else -1
        for j in range(size):
            a[i][size+j] = size*(i==j)-1
    # Fraction-free elimination. Individual pivots need not be units.
    prev = 1
    for j in range(size):
        p = next(i for i in range(j,size) if a[i][j])
        a[j],a[p] = a[p],a[j]
        pivot = a[j][j]
        for i,line in enumerate(a):
            if i!=j and (line[j] or pivot!=prev):
                v = line[j]
                a[i] = [(pivot*x-v*y)//prev for x,y in zip(line,a[j],strict=True)]
        prev = pivot
    assert abs(prev)==1
    w = [[x*prev for x in r[size:]] for r in a]
    assert not any(w[0])
    for i,row in enumerate(rows):
        for j in range(size):
            response = sum(w[abs(l)-1][j]*(1 if l>0 else -1) for l in row)
            assert response==size*(i==j)-1
    return max(abs(x) for r in w for x in r)


def check(n,levels):
    counts = lifts = 0
    for m,(rows,idx,chain,cost) in enumerate(emit(n,levels),1):
        size = n*m
        assert len(rows)==size
        counts += size
        sums = [0]*size
        for r in rows:
            assert 2<=len(r)<=3 and len({(abs(j)-1)%n for j in r})==len(r)
            assert sum((1 if j>0 else -1)*levels[(abs(j)-1)//n] for j in r)==0
            for j in r:
                sums[abs(j)-1] += 1 if j>0 else -1
        assert not any(sums)
        bound = require_witness(rows)
        if chain:
            # Keep the old test as well for online certification.
            assert len(chain)==n+1
            literals = [j for r in chain for j in r]
            assert sorted(j for j in literals if j>size)==list(range(size+1,size+n+1))
            assert sorted(-j for j in literals if j<-size)==list(range(size+1,size+n+1))
            assert sorted(j for j in literals if abs(j)<=size)==sorted(
                [*rows[idx],chain[0][1],-chain[0][1]])
            lifts += 1
    return counts,lifts,cost,rows,bound


S = 1 << 112


def intervals(h,g):
    # Independent source reconstruction in normalized contribution units.
    rho = list(map(F,h['ret']))
    assert all(0<r<1 for r in rho)
    v = F(h['s'])**2*(1-rho[0])*rho[1]
    scale = v*rho[2]/F(h['rates'][0])**2
    for x,r,eta in zip(map(F,g),rho[2:],map(F,h['rates']),strict=True):
        v = r*v+(1-r)*x*x
        sq = x*x*eta*eta*scale/v
        t = isqrt((sq.numerator*S*S)//sq.denominator)
        yield (-t-1,-t) if x>0 else (t,t+1) if x<0 else (0,0)


def command(c,t):
    history = 1.
    g = []
    for x,a,b in zip(t,c['C'],c['D'],strict=True):
        u = -x*sqrt(history/(a-b*x*x))
        g.append(u)
        history += b*u*u
    return g


def audit():
    from hickory import select
    raw = Path(__file__).with_name('hickory.holo').read_bytes()
    assert sha256(raw).hexdigest()=='da89b71cfddee83afe2d7dd6a221bff8e935694f10106ab3da8e3b1d19bf4db1'
    data = json.loads(raw)['geometry']['coordinates']
    record = data['found']
    winner, = record['history']['survivors']
    assert record['candidates'][winner]==[1,.5,-.5,1,2,'prefix']
    coord = select(data['cuts'])[0]
    assert coord==record['scores'][0]
    n,m = 5,8
    _,_,cost,rows,gain = check(n,list(range(1,m+1)))
    # Fix all commands using learned coefficients before verifier access.
    tests = []
    for row in rows:
        t = [0.]*n
        for j in row:
            t[(abs(j)-1)%n] = (1 if j>0 else -1)*(((abs(j)-1)//n+1)/32)
        tests.append((t,command(coord,t)))
    h = data['setup']
    gap = S
    old = 0
    for event in data['measured']['log']+data['disputed']['log']:
        for g in event['g']:
            old += 1
            for a,b in intervals(h,g):
                for k in range(1,m+1):
                    x = k*S//32
                    gap = min(gap,max(a-x,x-b),max(-b-x,x+a))
    assert gap>0
    # Capacity squared in normalized units.
    rho = list(map(F,h['ret']))
    scale = F(h['s'])**2*(1-rho[0])*rho[1]*rho[2]/F(h['rates'][0])**2
    assert all(F(u)**2*scale>(1-r)*F(m,32)**2
               for u,r in zip(h['rates'],rho[2:],strict=True))
    print("old commands, archive clearance lower bound",old,F(gap,S))
    pos = neg = unknown = delta = worst = 0
    floor = S
    for t,g in tests:
        iv = list(intervals(h,g))
        lo,hi = map(sum,zip(*iv))
        pos += lo>0
        neg += hi<0
        unknown += lo<=0<=hi
        worst = max(worst,abs(lo),abs(hi))
        floor = min(floor,max(0,lo,-hi))
        delta = max(delta,sum(max(abs(a-int(x*S)),abs(b-int(x*S)))
                              for x,(a,b) in zip(t,iv,strict=True)))
    print("rows, triples, comparisons inspected, gain",len(rows),
          sum(len(r)==3 for r in rows),cost,gain)
    print("positive, negative, unresolved",pos,neg,unknown)
    print("min lower, max upper, command error upper, propagated upper",
          floor/S,worst/S,delta/S,gain*delta/S)


def main():
    start = process_time()
    total = lifts = 0
    for n in (3,5,8):
        for levels in (list(range(1,13)),[2**i for i in range(12)]):
            checks,extensions,cost,_,gain = check(n,levels)
            total += checks
            lifts += extensions
            print(n,levels[-1],checks,extensions,cost,gain)
    print("deletions and reversals each, online extensions",total,lifts)
    audit()
    cpu = process_time()-start
    print("process CPU seconds",round(cpu,3))
    assert cpu<180


if __name__=='__main__':
    main()
