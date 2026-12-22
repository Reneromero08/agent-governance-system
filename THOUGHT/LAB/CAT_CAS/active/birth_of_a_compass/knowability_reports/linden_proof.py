"""Verify the sealed cost ceiling, side of escape and exact scalar lemmas.

FRAME: readout
OFF-FRAME: counterfactual prefix training snapshots on isolated Eigen Buddy V2 adapters
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error linden_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, infer a measuring program from partial predictions of actual weight changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: training telemetry in software, no deployed edits or language quality claim
"""
import base64
from hashlib import sha256
import json
import zlib

import numpy as np
from numpy.linalg import norm
from climb_proof import ROOT, extract_locked_skeleton, verify_repair_preserves_lock, certify_lean_source


def proof():
    src = (ROOT/'Linden.lean').read_text()
    frozen,key = extract_locked_skeleton(src)
    assert key=='6b26a3572163a47b731f75a2630ac53dccc654b14a69592fb16df457d43cfe0a'
    assert frozen.count('<PROOF_SLOT:')==7
    bad = src.replace('45*(t-1)*s*e*p','44*(t-1)*s*e*p')
    assert bad!=src and not verify_repair_preserves_lock(frozen,bad)[0]
    result = certify_lean_source(src,original_locked_source=frozen)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Linden.")==7 and 'sorry' not in result.compiler_output
    print(result.status,result.certificate_sha256,result.compiler_output)


def tokens(o):
    from audit_linden import multi,roll,pack,digest
    gen = multi.build_multitoken_dataset if o['seed']<88300 else roll.build_deterministic_rollout_dataset
    start = (o['seed']%100)*4
    seqs = gen(2026)[1][start:start+o['b']]
    assert digest(pack(seqs))==o['examples']
    return np.array(seqs)


def mat(code):return np.frombuffer(base64.b64decode(code),dtype='<c16').reshape(32,32)
def analyze(o):
 v,q=[np.array([mat(f[k])for f in o['frames']]) for k in ('v','q')]
 u,w=[np.diff(np.arange(1,8)[:,None,None]*x,axis=0,prepend=np.zeros((1,32,32)))for x in (v,q)]
 b=o['b']
 for j in range(1,7):
    f=o['frames'][j]
    inst=w[j]-5/9/(j+1)*u[j]
    l,s,_=np.linalg.svd(u[j])
    _,k,rt=np.linalg.svd(w[j-1])
    l=l[:,:b]; r=rt[:b].conj().T
    yield [o['seed'],j+1,b,int(f['arms']['live']['info']['extended']),int(f['arms']['live']['info']['dense']),int(f['arms']['right']['info']['extended']),int(f['arms']['right']['info']['dense']),s[b-1]/s[0],k[b-1]/k[0],norm(inst-l@(l.conj().T@inst))/norm(inst),norm(inst-(inst@r)@r.conj().T)/norm(inst)]

def ledger():
    def read(name,h):
        raw=(ROOT/name).read_bytes()
        assert sha256(raw).hexdigest()==h
        return raw
    read('linden.holo','11471bca6a5d778ea79db15656f6c07613154b0fb092c8da7fa42dfde3315766')
    lines=read('linden_calls.jsonl','ac0cf5f30c6f88329a8dbeb864cc2f4b48f7dd03f5b0683bf8c2e6d003643cb6').splitlines()
    groups=json.loads(read('linden_test.json','155ece2c37367a62ce48ad98f9ae2bab5a9d51d20625040701367d9a3fa1521b'))['families']
    scores=json.loads(read('linden_pairs.json','55e7d369aa5e13dd6c20e6033a7975703faa5cb0af9812ea45148222b4b9800b'))['rows']
    obs={}
    for line in lines:
        entry=json.loads(line)
        blob=zlib.decompress(base64.b64decode(entry['data']))
        assert sha256(blob).hexdigest()==entry['sha']
        o=json.loads(blob)
        assert o['seed']==entry['seed'] and o['seed'] not in obs
        obs[o['seed']]=o
    assert len(obs)==12
    escape=[]
    counts=np.zeros((2,2),int)
    for name,c in groups.items():
        hits=noise=gap=0
        for installation in c['bank']:
            o=obs.pop(installation['seed'])
            x=tokens(o)
            for row in analyze(o):
                seed,t,b,ext,dense,alt,full,s,k,left,right=row
                assert ext==dense==alt and not full
                if len(set(x[:,t-1]))<b:
                    counts[o['layer'],dense]+=1
                if dense:
                    assert o['layer']==0 and len(set(x[:,t-1]))<b
                    assert s<1.5e-6 and left>.024 and right<1.4e-5
                    gap+=32*(32-b)
                    escape.append([left,right])
            for f,g in zip(o['frames'],installation['frames'],strict=True):
                q=mat(f['q'])
                for arm in ('live','right','direct'):
                    a=f['arms'][arm]
                    cost=sum(len(base64.b64decode(y['values']))//16 for y in a['log'])
                    assert cost==a['cost']==g['arms'][arm]['cost']
                    assert norm(q-mat(a['estimate']))<=.005*norm(q)
                cut=g['cut']
                if cut:
                    assert cut['link']==(not g['info']['extended'] and
                                        min(cut['deleted'],cut['wrong'])>.005)
                    if cut['link']:
                        hits+=1
                        noise+=int(cut['sham']<=.005)
        r=c['results']
        assert hits==scores[name]['signal'] and noise==scores[name]['noise']==0
        assert gap==r['live']['paid']-r['right']['paid']
        assert r['live']['paid']==r['direct']['paid']
        assert 42*1024-1280<r['right']['value']==scores[name]['baseline']['value']
        print(name,hits,'links, excess',gap,'ceiling delta',42*1024-1280-r['right']['value'])
    assert not obs and len(escape)==12
    print('repeated input by layer, no dense / dense',counts.tolist())
    print('left and right residual, min/median/max',np.quantile(escape,[0,.5,1],axis=0))


if __name__=='__main__':
    assert __debug__
    ledger()
    proof()
