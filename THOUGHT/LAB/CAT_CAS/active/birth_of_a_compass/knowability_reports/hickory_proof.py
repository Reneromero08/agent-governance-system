"""Check all feasibility decisions by exact enclosures and audit the interventions.

FRAME: readout
OFF-FRAME: terminal signs on controlled Eigen Buddy adapter updates with changing optimizer schedules
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error hickory_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, convert a failed learned instrument into measurements of an unknown transition law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: scalar software control only, no language quality or deployment claim
"""
from fractions import Fraction as F
from math import isqrt
import json
from hashlib import sha256
import base64
import zlib
import numpy as np
from hickory import expression
from climb_proof import ROOT, extract_locked_skeleton, verify_repair_preserves_lock, certify_lean_source


def proof():
    src = (ROOT/'Hickory.lean').read_text()
    frozen,key = extract_locked_skeleton(src)
    assert key=='0c494a9ea69a401d1ae1a1c587f3cfea4668179fe14c9c0635702af7f836453d'
    assert frozen.count('<PROOF_SLOT:')==7
    bad = src.replace('(c-d*t*t)','(c+d*t*t)')
    assert bad!=src and not verify_repair_preserves_lock(frozen,bad)[0]
    result = certify_lean_source(src,original_locked_source=frozen)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Hickory.")==7 and 'sorry' not in result.compiler_output
    print(result.status,result.certificate_sha256,result.compiler_output)


def bracket(coef,v):
    # Enclose coef/sqrt(v) in multiples of 2^-112.
    value = coef**2/v
    r = isqrt((value.numerator<<224)//value.denominator)
    return (r,r+1) if coef>=0 else (-r-1,-r)


def bounds(h,g):
    rho = list(map(F,h['ret']))
    eta = list(map(F,h['rates']))
    gain = [(1-r if r<1 else F(1)) for r in rho]
    v = F(h['s'])**2*gain[0]*rho[1]
    lo = hi = 0
    for i,x in enumerate(map(F,g)):
        v = v*rho[i+2]+x*x*gain[i+2]
        if x:
            a,b = bracket(eta[i]*x,v)
            lo+=a
            hi+=b
    return lo,hi,v


def decide(h,prefix,pulse):
    lo,hi,v = bounds(h,prefix)
    r = F(h['ret'][-1])
    a = 1-r if r<1 else F(1)
    b = F(h['rates'][-1])
    small = 0 if lo<=0<=hi else min(abs(lo),abs(hi))
    large = max(abs(lo),abs(hi))
    low = b*b-a*F(large**2,1<<224)
    high = b*b-a*F(small**2,1<<224)
    assert low>0 or high<0
    x = F(pulse)
    t,u = bracket(b*x,r*v+a*x*x)
    residual = F(max(abs(lo+t),abs(hi+u)),1000<<112)
    if low>0:
        assert residual<F(1,10**8)
    return low>0,float(min(abs(low),abs(high))),float(residual)


def signs(h,log):
    total = fail = ties = 0
    for line in log:
        for g,y in zip(line['g'],line['y'],strict=True):
            lo,hi,_ = bounds(h,g)
            total+=1
            ties+=int(lo<=0<=hi)
            fail+=int((lo>0 and y==1) or (hi<0 and y==0))
    return np.array([total,fail,ties])


def discriminate(d):
    a = d['found']
    events = a['history']['events']
    c = a['scores'][0]
    assert a['history']['survivors']==[2] and len(a['candidates'])==6
    rng = np.random.default_rng(89650)
    X = rng.normal(size=(4096,5))*2**rng.uniform(-2,2,size=(4096,5))
    rows = [expression(X,c,p) for p in a['candidates']]
    replies = np.array([s/t for s,t in rows]).T
    idx = [q['index'] for q in events]
    assert X[idx].tolist()==[q['word'] for q in events]
    M = (replies[idx]>0).T
    assert [int(b) for b in M[2]]==[q['answer'] for q in events]
    print('paired histories removed in order')
    for i in range(3):
        cols = [k for k in range(3) if k!=i]
        print(i,np.flatnonzero((M[:,cols]==M[2,cols]).all(axis=1)))
    # Post-score counterexample to the necessity of adaptive selection here.
    for fixed in ([3958,2341,917],[1477]):
        z = (replies[fixed]>0).T
        assert abs(replies[fixed]).min()>.018
        assert (len(set(map(tuple,z)))==6 if len(fixed)==3
                else (z==z[2]).all(axis=1).sum()==1)
    print('fixed word sets verified inside the six-form grammar')


def read(name,pin):
    raw = (ROOT/name).read_bytes()
    assert sha256(raw).hexdigest()==pin
    return raw


def unpack(line):
    row = json.loads(line)
    data = zlib.decompress(base64.b64decode(row['data']))
    assert sha256(data).hexdigest()==row['sha']
    return json.loads(data)


def ledger():
    d = json.loads(read('hickory.holo','da89b71cfddee83afe2d7dd6a221bff8e935694f10106ab3da8e3b1d19bf4db1'))['geometry']['coordinates']
    calls = read('hickory_calls.jsonl','528399069530844bb17ac936ee04dd174a83706865cb7c03d15565b90349a9c4')
    outcomes = read('hickory_outcomes.jsonl','229b36e6950dc80e3ac8cb3d52e199c9295391a9a9b1b799056e600f19c96e83')
    rows = json.loads(read('hickory_test.json','635a8974a1cded1c683d4c574e14436203dc32dd46f931596a1b5277579dd445'))['rows']
    discriminate(d)
    stats = signs(d['setup'],d['measured']['log']+d['disputed']['log'])
    for twin in d['twins']:
        stats+=signs(twin['setup'],twin['old']['log']+twin['new']['log'])
    print('development sign count / mismatches / unresolved',stats)
    stats = np.zeros(3,dtype=int)
    oks,gaps,residuals = [],[],[]
    for b,t,result in zip(calls.splitlines(),outcomes.splitlines(),rows,strict=True):
        o,r = unpack(b),unpack(t)
        assert o['seed']==r['seed']==result['seed']
        h = o['setup']
        stats+=signs(h,o['station']['log'])
        prefix = o['prefix']
        live = o['arms']['live']
        for p,g,y in zip(prefix,live['pulse'],live['ok'],strict=True):
            ok,gap,resid = decide(h,p,g)
            assert ok==y
            oks.append(ok)
            gaps.append(gap)
            if ok:
                residuals.append(resid)
        for tag,e in zip([*o['arms'],'oracle'],r['calls']['log'],strict=True):
            if tag!='oracle':
                arm = o['arms'][tag]
                assert e['g']==[p+[u] for p,u in zip(prefix,arm['pulse'],strict=True)]
                good = [abs(x)<=1e-8 for x in e['weight']]
                assert sum(c==y and (not c or hit)
                           for c,y,hit in zip(live['ok'],arm['ok'],good,strict=True))==result['arms'][tag][0]
                if tag in ('recent','none','shuffle'):
                    assert not any(good)
    assert len(oks)==1024 and sum(oks)==549
    print('transfer sign count / mismatches / unresolved',stats)
    print('attainable',sum(oks),'minimum square gap',min(gaps),'largest residual',max(residuals))


if __name__=='__main__':
    assert __debug__
    ledger()
    proof()
