"""Post-run test of unique pulse timing. No policy edits or new optimization.

FRAME: readout
OFF-FRAME: active identification and control of a hidden linear plant
CARRIER: catalytic_tape
REPRO: python3 -B audit_wake.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing predictive coordinates from a single trajectory
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software control, no hardware claim
"""
from fractions import Fraction as Q
import json
import sys

from audit_vantage import ROOT,digest,pack
from audit_graft import seal
from wake_check import BOUNDS,devices,acquire,independent

LEDGER = '01bddc818eaf536bae3f7bc6208cc2dc82c7364b63c47d0c49fc6c1e0b96fd2e'


def fit(feats,target):
    # Solve a possibly wide full row rank system by independent columns.
    n = len(feats)
    if not n:
        return []
    mat = [list(map(Q,row))+[Q(rhs)] for row,rhs in zip(feats,target,strict=True)]
    pivots = []
    for j in range(len(feats[0])):
        i = len(pivots)
        t = next((t for t in range(i,n) if mat[t][j]),None)
        if t is None:
            continue
        mat[t],mat[i] = mat[i],mat[t]
        mat[i] = [v/mat[i][j] for v in mat[i]]
        for h in range(n):
            if h!=i and mat[h][j]:
                mat[h] = [x-mat[h][j]*y for x,y in zip(mat[h],mat[i])]
        pivots.append(j)
    assert len(pivots)==n
    out = [Q(0)]*len(feats[0])
    for row,j in zip(mat,pivots):
        out[j] = row[-1]
    return [int(v) if v.denominator==1 else v for v in out]


def orbit(coeff,initial,n):
    y = list(initial)
    for _ in range(n-len(y)):
        i = len(y)-len(coeff)
        y.append(sum(v*y[i+j] for j,v in enumerate(coeff) if v))
    return y


def clock(d,f):
    basis = []
    k = 0
    while k<d and independent(f[k:k+d],basis):
        k += 1
    tau = d+k-1
    # The first k windows of width k are independent for a response
    # of minimal order k. The companion recurrence extends indefinitely.
    coeff = fit([f[i:i+k] for i in range(k)],f[k:2*k])
    assert orbit(coeff,f[:k],len(f))==f
    a = [0]*(d-k)+coeff
    base = f[:d]
    assert orbit(a,base,len(f))==f
    # A rival free evolution first differing exactly at tau.
    if k:
        alt = fit([f[i:i+d] for i in range(k)],f[d:tau]+[f[tau]+1])
        other = orbit(alt,base,len(f))
    else:
        alt = [0]*d
        other = orbit(alt,[0]*(d-1)+[1],len(f))
    assert other[:tau]==f[:tau] and other[tau]==f[tau]+1
    # A pulse at t<tau cancels each free orbit exactly by choosing
    # b=-A^(t+1)x0. Its isolated responses are minus the two tails.
    # Late pair: characteristic F z^(d-k) and F (z^(d-k)-1).
    shifted = list(a)
    if k<d:
        for j,c in enumerate(coeff):
            shifted[j] -= c
        shifted[k] += 1
        assert orbit(shifted,base,len(f))==f
    impulse = [0]*(d-1)+[1]
    left = orbit(a,impulse,5*d)
    right = orbit(shifted,impulse if k<d else [0]*d,5*d)
    lag = 2*d-k
    assert left[:lag-1]==right[:lag-1] and left[lag-1]!=right[lag-1]
    assert lag+tau==3*d-1
    early,late = 0,0
    for t in range(3*d):
        if t<tau:
            z = [-v for v in f[t+1:t+1+d]]
            w = [-v for v in other[t+1:t+1+d]]
            first = orbit(a,z,3*d-1-t)
            second = orbit(alt,w,3*d-1-t)
            assert all(x+y==0 for x,y in zip(first,f[t+1:3*d],strict=True))
            assert all(x+y==0 for x,y in zip(second,other[t+1:3*d],strict=True))
            assert first[tau-t-1]!=second[tau-t-1]
            early += 1
        elif t>tau:
            paid = 3*d-1-t
            assert left[:paid]==right[:paid] and paid<lag
            late += 1
    return dict(order=k,time=tau,early=early,late=late,lag=lag)


def main(record):
    raw = (ROOT/'wake_stream.jsonl').read_bytes()
    assert digest(raw)==LEDGER
    observed,artificial = [],[]
    for case,(d,name,plant) in zip(map(json.loads,raw.splitlines()),devices(),strict=True):
        assert (case['d'],case['name'])==(d,name)
        _,free = acquire(plant,[0]*(5*d-1))
        result = clock(d,free)
        for arm in ('live','direct','cold'):
            seq = case[arm]['inputs']
            assert seq.count(1)==1 and seq.index(1)==result['time']
        observed.append(result)
    for d in BOUNDS:
        for k in range(d+1):
            f = [int(i==k-1) for i in range(5*d)]
            result = clock(d,f)
            assert result['order']==k
            artificial.append(result)
    for group in (observed,artificial):
        print(len(group),'early',sum(x['early'] for x in group),
              'late including no input',sum(x['late'] for x in group))
    seal('wake_clock.json',pack(dict(observed=observed,all_orders=artificial))+b'\n',record)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['check'],['record'])
    main(sys.argv[1]=='record')
