"""Audit the fixed record and the limits of testing a change of line.

FRAME: readout
OFF-FRAME: cached key interventions on isolated Eigen Buddy attention modules
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error sorrel_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn which failure to turn into a new controllable direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic key edits at existing projections, no training or language performance claim
"""
import base64
from collections import Counter
from hashlib import sha256
import json
import zlib

import numpy as np
from numpy.linalg import norm
from climb_proof import ROOT, extract_locked_skeleton, verify_repair_preserves_lock, certify_lean_source


def proof():
    src = (ROOT/'Sorrel.lean').read_text()
    frozen,key = extract_locked_skeleton(src)
    assert key=='260661a03ffb719dbeb2b2acbc0cdba226c78187015d5fa2996df4c10095187c'
    assert frozen.count('<PROOF_SLOT:')==9
    bad = src.replace('mass=d-2+r','mass=d-1+r')
    assert bad!=src and not verify_repair_preserves_lock(frozen,bad)[0]
    result = certify_lean_source(src,original_locked_source=frozen)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Sorrel.")==9 and 'sorry' not in result.compiler_output
    print(result.status,result.certificate_sha256,result.compiler_output)


def depth(links):
    n = best = 0
    for q in links:
        n = n+1 if q['certified'] else 0
        best = max(best,n)
    return best


def leverage(rows):
    # Initial request rule, evaluated with stored observations only.
    signs = []
    for i in range(1,len(rows)):
        v = np.array([r['v'] for r in rows[:i]]).T
        y = np.array([r['y'] for r in rows[:i]]).T
        assert norm(y[:,:-1]-v@(v.T@y[:,:-1]))<1e-10
        z = y[:,-1]-v@(v.T@y[:,-1])
        assert norm(z)>1e-9
        e = z/norm(z)
        assert norm(e-rows[i]['v'])<1e-9
        # A different orthogonal map fixing V can send e to any unit f
        # in the complement. No new observations enter the score.
        j = np.argmin((v*v).sum(axis=1)+e*e)
        f = np.eye(len(e))[j]-v@v[j]-e*e[j]
        f /= norm(f)
        h = np.eye(len(e))-np.outer(e-f,e-f)
        assert norm(h@v-v)<1e-9 and norm(h@e-f)<1e-9 and abs(f@e)<1e-9
        signs.append(float(norm(z)))
    return min(signs)


def ledger():
    calls = (ROOT/'sorrel_calls.jsonl').read_bytes()
    raw = (ROOT/'sorrel_test.json').read_bytes()
    assert sha256(raw).hexdigest()=='2a63e0f848de254f70548e1c1724f1d3d382573c1349face6c52bb107d0be95f'
    data = json.loads(raw)
    assert data['journal']==sha256(calls).hexdigest()
    assert data['holo']==sha256((ROOT/'sorrel.holo').read_bytes()).hexdigest()
    it = iter(calls.splitlines())
    for label,g in data['families'].items():
        ts = g['tests']
        print(label,len(ts),'audit',sum(sum(t['audit']) for t in ts))
        assert len(ts)==32 and all(t['scores']['sham']<.8 for t in ts)
        for mode in ('live','gram.25','initial','solve','dual'):
            k = mode if mode=='live' else mode+'6'
            z = [depth(t['chains'][mode]['links'][:5]) for t in ts]
            ok = [t['scores'][k]>=.8 for t in ts]
            mean = sum(t['scores'][k] for t in ts)/32
            assert abs(mean-g['means'][k])<1e-12
            print(mode,round(mean,6),Counter(z),'hits',sum(ok),'qualified',
                  sum(o and n>=3 for o,n in zip(ok,z,strict=True)),
                  'wins over live',sum(t['scores'][k]>t['scores']['live']+1e-5 for t in ts))
        print('seven-round comparator qualified',sum(t['scores']['gram.257']>=.8 and
              t['chains']['gram.25']['depth']>=3 for t in ts))
        gaps = []
        for t in ts:
            line = json.loads(next(it))
            blob = zlib.decompress(base64.b64decode(line['zlib64']))
            assert sha256(blob).hexdigest()==line['sha']
            session = json.loads(blob)
            assert session['seed']==t['seed']
            gaps.append(leverage(session['arms']['initial']))
            assert 0<=t['upper']/t['lower']-1+1e-13<1e-10
            assert abs(t['scores']['initial6']-t['scores']['solve6'])<1e-9
            for arm in ('live','initial','gram.25'):
                for q in t['chains'][arm]['links']:
                    if q['certified']:
                        assert q['error']<1e-8 and q['sine']>.05 and q['cut']<.8 and q['gain']>.001
                        assert min(q['pull_change'],q['push_change'])>1e-7
        print('smallest initial residual',min(gaps))
    assert next(it,None) is None


if __name__=='__main__':
    assert __debug__
    ledger()
    proof()
