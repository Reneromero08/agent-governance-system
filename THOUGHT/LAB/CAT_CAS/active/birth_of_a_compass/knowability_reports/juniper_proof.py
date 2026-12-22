"""Replay the frozen cover from old signs and check it by affine elimination.

FRAME: readout
OFF-FRAME: finite sign consequences of the learned accumulator under monotone readout ambiguity
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error juniper_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use learned coordinates to synthesize contradictions in competing history laws
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact mathematical source and archived software signs only
"""
from fractions import Fraction as F
from collections import Counter
from pathlib import Path
from hashlib import sha256
from time import process_time
import json

from juniper import build

ROOT = Path(__file__).parent


def read(name,pin):
    raw = (ROOT/name).read_bytes()
    assert sha256(raw).hexdigest()==pin
    return json.loads(raw)['geometry']['coordinates']


def recompile(data):
    from beech import compile_rule
    from hickory import layout,measure,discover
    ancestor = read('beech.holo','8388eb3eb6ecd0dd854c6bb6dc33c164031cc56e37452d1699e626df1c1d936d')
    rule = compile_rule(ancestor['raw'])
    old = []
    seen = iter(data['measured']['log']+data['disputed']['log'])
    def sign(query):
        entry = next(seen)
        assert entry['g']==query.tolist()
        old.extend(zip(map(tuple,entry['g']),entry['y'],strict=True))
        return entry['y']
    cuts = [measure(rule,5,layout(5,True),k,sign) for k in range(2)]
    learned = discover(rule,cuts,sign)
    assert next(seen,None) is None
    assert learned['history']['survivors']==[2]
    coord = learned['scores'][0]
    records = [(tuple(map(F,g)),y) for g,y in old]
    assert len(records)==2019
    c,d = tuple(map(F,coord['C'])),tuple(map(F,coord['D']))
    result,remaining,_,_ = build(records,c,d,process_time())
    blob = json.dumps([result,remaining],default=str,separators=(',',':')).encode()
    assert sha256(blob).hexdigest()=='6428786a1d5ead72e685900783a3f97c4f8bf18f08a34f9c57b7dee3d1f8acca'
    assert not remaining
    return result,records,d


def physical(setup,i,j,u,v):
    # Raw RMSprop square state with zero gradients between the two pulses.
    rho = list(map(F,setup['ret']))
    accum = (1-rho[0])*F(setup['s'])**2*rho[1]
    terms = []
    for k,r in enumerate(rho[2:]):
        g2 = {i:u,j:v}.get(k,0)
        accum = r*accum+(1-r)*g2
        if g2:
            terms.append(g2*F(setup['rates'][k])**2/accum)
    assert len(terms)==2 and terms[0]!=terms[1]
    return int(terms[1]>terms[0])


def cover(ledger,records,d,setup):
    # Project all lower/upper pairs onto the same r0 interval. Test
    # endpoint extrema after that projection. Ignore internal node labels.
    previous = F(0)
    survivors = 0
    queries = {}
    leaves = set()
    for path,status,commands in ledger:
        for a,b,i,j,u,v,bit in commands:
            key = i,j,u,v
            answer = physical(setup,*key)
            assert answer==bit
            queries[key] = answer
        if status=='split':
            continue
        left = F(int('0'+path,2)*2,2**len(path))
        right = left+F(2,2**len(path))
        assert left==previous
        previous = right
        limits = {i:[[(0,F(0))],[(0,F(2))]] for i in (1,2,3)}
        for a,b,i,j,u,v,bit in commands:
            leaves.add((i,j,u,v))
            g,p = records[a]
            h,q = records[b]
            assert p==bit and p+q==1
            assert g[0]==h[0]>0 and g[i]<0 and h[j]<0 and 0<i<j<5
            assert sum(bool(x) for x in g)==sum(bool(x) for x in h)==2
            for edge in (left,right):
                anchor = g[i]**2/(1+edge*g[0]**2)
                assert (u>=anchor if bit else u<=anchor)
            # (1+r_i*u) h[j]^2 versus v(1+r0*h[0]^2).
            m = v*h[0]**2/(u*h[j]**2)
            t = (v-h[j]**2)/(u*h[j]**2)
            limits[i][bit].append((m,t))
        for lowers,uppers in limits.values():
            for m,t in lowers:
                for n,s in uppers:
                    if m>n:
                        right = min(right,(s-t)/(m-n))
                    elif m<n:
                        left = max(left,(s-t)/(m-n))
                    elif t>s:
                        left,right = F(3),F(-1)
        if left>right:
            continue
        survivors += 1
        for x in (left,right):
            assert abs(x-d[0])<=F(1,128)
        for i,(low,high) in limits.items():
            assert max(m*left+t for m,t in low)>=d[i]-F(1,128)
            assert min(m*right+t for m,t in high)<=d[i]+F(1,128)
    assert previous==2 and survivors
    print("leaf partition complete, nonempty cells",survivors)
    print("distinct and used on leaves",len(queries),len(leaves))
    print("by pair and bit",sorted(Counter((i,j,b) for (i,j,u,v),b in queries.items()).items()))


if __name__=='__main__':
    assert __debug__
    data = read('hickory.holo','da89b71cfddee83afe2d7dd6a221bff8e935694f10106ab3da8e3b1d19bf4db1')
    cover(*recompile(data),data['setup'])
