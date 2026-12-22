"""Check sealed outcomes, paired evidence and the locked algebraic lemmas.

FRAME: readout
OFF-FRAME: cached key interventions on isolated Eigen Buddy attention modules
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error banyan_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, compile an obstruction into a new experiment and bound necessary adaptive depth
BRANCH_STATUS: OPEN
OFF_MOONSHOT: operator theory and finite projection checks only, no language or hardware claim
"""
import json
from fractions import Fraction as F
from hashlib import sha256

import numpy as np
from numpy.linalg import norm
from climb_proof import ROOT, extract_locked_skeleton, verify_repair_preserves_lock, certify_lean_source


def read(name,pin):
    buf = (ROOT/name).read_bytes()
    assert sha256(buf).hexdigest()==pin
    return buf


def ledger():
    policy = read('banyan.holo','5c3139da0f094246e5ab7040ad2b8f866a089b29f1876aaa52fe07df19ecf6f7')
    assert [f['rules'] for f in json.loads(policy)['geometry']['coordinates']['facts']]==[
        [[4,4,1]],[],[[2,4,1]]]
    certs = json.loads(read('banyan_exact.json','09289289c30bb54b3bf8f23280b2d37754f44f3d45b6f9e0b04d3ec3f8057d51'))
    assert [(d,r) for d,r,*_ in certs]==[(d,r) for d in (9,16,25,36) for r in range(d//3)]
    for d,r,n,size,cost in certs:
        assert n==r+1 and int(size)==(2*d)**2*n and F(cost)>0
    assert len(certs)==28 and sum(x[2] for x in certs)==135
    raw = read('banyan_native.jsonl','54f1e97ee7fb845a5da4cc9acc8ce114d5e02f9a47b3034bbb99548b81641dfd')
    models = list(map(json.loads,raw.splitlines()))
    assert [m['seed'] for m in models]==[87400,87401,87500,87501]
    total = paid = 0
    b = np.ones(32)/np.sqrt(32)
    for model in models:
        total += sum(model['calls'])
        expected = [None] if model['seed']%2 else [0,1,3,6,9]
        assert [t['depth'] for t in model['tests']]==expected
        for case in model['tests']:
            r = case['depth']
            n = len(case['logs'])
            assert case['passed'] and case['paid']==[n,n]
            paid += 2*n
            v,w,x,y = [np.array([t[k] for t in case['logs']]) for k in ('v','w','x','y')]
            assert norm(x@x.T-np.eye(n))<1e-9
            assert norm(v@y.T-w@x.T)/max(1,norm(v))<1e-10
            assert norm(w-(w@x.T)@x)/norm(w)<1e-10
            # All prefix queries used only the then available span.
            for i in range(n):
                assert norm(w[i]-(w[i]@x[:i+1].T)@x[:i+1])/norm(w[i])<1e-9
            edit = np.array(case['edit'])
            assert norm(edit-(edit@x.T)@x)/norm(edit)<1e-9
            assert norm((edit@x.T)@y-b)<1e-7
            assert case['error']<=1e-7 and case['distance']<=1e-6
            if r is not None:
                assert n==r+1 and case['gap']<1e-6
                assert abs(norm(edit)/(64*np.sqrt(n))-1)<1e-6
                # Independent checks using observations only. Each positive
                # question annihilates the entire earlier measured image.
                assert v.min()>0 and norm(v@b-np.ones(n))<1e-9
                assert norm(np.tril(v@y.T,-1))<1e-9
                assert norm(64*w-x)<1e-8
                assert norm(64*x.sum(axis=0)-edit)<1e-6
                assert norm(y.sum(axis=0)-b/64)<1e-9
            print(model['seed'],r,n,'residual',case['error'],'direct question difference',case['angles'])
    print('native interface',paid,'including audit',total)
    assert paid==224 and total==974


def formal():
    src = (ROOT/'Banyan.lean').read_text()
    frozen,key = extract_locked_skeleton(src)
    assert key=='582c4b9fd6e8e349b784170a51845d44d60217be4f145952f61cca11cc1f7cfa'
    assert frozen.count('<PROOF_SLOT:')==8
    bad = src.replace('2*r+2 \u2264 pulls+pushes','2*r+3 \u2264 pulls+pushes')
    assert bad!=src and not verify_repair_preserves_lock(frozen,bad)[0]
    result = certify_lean_source(src,original_locked_source=frozen)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Banyan.")==8 and 'sorry' not in result.compiler_output
    print(result.status,result.certificate_sha256,result.compiler_output)


if __name__=='__main__':
    assert __debug__
    ledger()
    formal()
