"""Check the archived sign bits using exact integer powers and audit every decision.

FRAME: readout
OFF-FRAME: signed loss interventions on isolated Eigen Buddy adapter readouts with warm optimizer state
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error beech_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, can discovered experimental programs force a feedback loop against every fixed plan
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled training dynamics on software copies, no semantic or deployed model claim
"""
from fractions import Fraction as F
from hashlib import sha256
import json
from climb_proof import ROOT, extract_locked_skeleton, verify_repair_preserves_lock, certify_lean_source
from beech import compile_rule


def proof():
    src = (ROOT/'Beech.lean').read_text()
    frozen,key = extract_locked_skeleton(src)
    assert key=='3d4b13a2718a5c10f7f583f5196568541376538035cf185008483e1808f6a0cf'
    assert frozen.count('<PROOF_SLOT:')==8
    bad = src.replace('l+r=2*cap','l+r=3*cap')
    assert bad!=src and not verify_repair_preserves_lock(frozen,bad)[0]
    result = certify_lean_source(src,original_locked_source=frozen)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Beech.")==8 and 'sorry' not in result.compiler_output
    print(result.status,result.certificate_sha256,result.compiler_output)


def boundary(bank):
    # Square of the relative amplitude at which the final output vanishes.
    if bank in ('adagrad','rms'):
        rho = F(1) if bank=='adagrad' else F(99,100)
        return (4/(4-rho)-1)/rho**2
    beta = F(1,2)
    rho = F(7,8) if bank=='dev' else F(999,1000)
    ratio = ((F(99999,100000)*(1-beta**4)/(1-beta**3)/(2-beta))**2
             *(1-rho**3)/(1-rho**4))
    return (4*ratio/(1-rho*ratio)-1)/(rho**2+rho*beta**2)


def signs(station):
    r = boundary(station['bank'])
    assert r>0
    num,den = r.numerator**64,r.denominator**64
    bits = steps = 0
    for q in station['log']:
        w = q['w']
        for j,t,y in zip(station['j'],q['t'],q['y'],strict=True):
            if w==[1,-2]:
                p = 2*(j-t)
                assert p==int(p)
                f = (den<<max(0,int(p)))-(num<<max(0,-int(p)))
                assert f!=0 and y==int(f>0)
            elif len(w)==1:
                assert y==int(w[0]<0)
            else:
                # Earlier development attempts all start positive and the
                # negative second pulse, if present, is too small to reverse.
                assert w in ([1,1],[1,2],[1,-1]) and not y
                if w==[1,-1]:
                    assert station['bank']=='dev'
                    assert (F(99999,100000)*F(15,14))**2*F(7,8)*(1-F(7,8)**3)/(1-F(7,8)**4)>F(1,4)
            bits+=1
            steps+=len(w)
    return bits,steps,2*len(station['j'])


def tree(o):
    bank = o['bank']
    assert o['target']['bank']==bank==o['grid']['bank']
    assert o['grid']['j']==list(range(-256,257))
    assert o['target']['j']==list(range(-1023,1024,2))
    bits = o['grid']['log'][0]['y']
    assert bits==sorted(bits) and o['L']==bits.count(0)-256-.5
    calls = o['target']['log']
    assert len(calls)==10
    swaps = 0
    for i,c in enumerate(calls):
        row = o['trace']['tape'][i]
        assert c['y']==row['bits'] and c['w']==[1,-2]
        size = 1024>>i
        for start in range(0,1024,size):
            center = 2*start-1024+size
            expected = [0]*(size//2)+[1]*(size//2)
            assert c['t'][start:start+size]==[center-o['L']]*size
            assert c['y'][start:start+size]==expected
            if not i:
                continue
            other = start^size
            assert abs(c['t'][other]-c['t'][start])==2*size
            # The sibling threshold is outside this whole interval.
            j = o['target']['j']
            assert (j[start]>2*other-1024+size or j[start+size-1]<2*other-1024+size)
            # Even changing every remaining experiment cannot identify all.
            assert 2**(9-i)<size
            swaps+=1
    assert swaps==1022 and o['trace']['out']==o['target']['j']
    return swaps


def ledger():
    def load(name,pin):
        contents = (ROOT/name).read_bytes()
        assert sha256(contents).hexdigest()==pin
        return contents
    d = json.loads(load('beech.holo','8388eb3eb6ecd0dd854c6bb6dc33c164031cc56e37452d1699e626df1c1d936d'))['geometry']['coordinates']
    lines = load('beech_calls.jsonl','ede372567a0f8ffdb59a29c7397e525fe720e00c8bec6d3fb2380ec332b42982')
    rows = json.loads(load('beech_test.json','354c30f6f5ed9081cfc6bb1bcd568fc1e7577b3c31011a2d4e2ca74d0f565e42'))['rows']
    ends,grid,student = d['logs']
    log = student['log']
    assert len(log)==51
    raw = dict(attempts=[[e['w'],e['y']] for e in ends['log']],
               references=grid['log'][0]['y'],
               tables=[[e['y'] for e in log[i:i+17]] for i in (0,17,34)])
    assert raw==d['raw'] and compile_rule(raw)==d['rule']
    assert d['rule']['program']==dict(first=[-1,1,-.5,.5,.5],count=1)
    assert d['rule']['sham']['count']==0
    print('development bits, pulses, warming',list(map(sum,zip(*map(signs,d['logs'])))))
    total = 0
    for line,row in zip(lines.splitlines(),rows,strict=True):
        o = json.loads(line)
        assert o['bank']==row['bank'] and row['hits']==1024 and row['flip']==0
        assert F(row['evidence']['root_squared'])==boundary(o['bank'])
        assert row['evidence']['fixed']==11
        total+=tree(o)
        print(o['bank'],'reference',signs(o['grid']),'transfer',signs(o['target']))
    assert total==3066
    # Smallest gradient charge consistent with the batch bound.
    def cost(h):
        return next(g for g in range(10,1034) if (h+g-10)**h>=1024*h**h)
    print('gradient lower bounds at h=1..10',list(map(cost,range(1,11))))
    assert 45*44<2*1023<=46*45


if __name__=='__main__':
    assert __debug__
    ledger()
    proof()
