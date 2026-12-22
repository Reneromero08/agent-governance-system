"""Read sealed observations only. No station, new session or control changes.

FRAME: readout
OFF-FRAME: blind transport across phase trajectories from isolated Eigen Buddy token encoders
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error larch_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn unpredictable residuals into new physical measurements without a stage schedule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: native fields drive simulated gauge changes, no deployment or semantic accuracy claim
"""
from collections import Counter
from hashlib import sha256
import json

import numpy as np
from numpy.linalg import norm

from climb_proof import ROOT, extract_locked_skeleton, verify_repair_preserves_lock, certify_lean_source
from heron_proof import certificate, score
from larch import MODES, BOUND, measure, promote, wrap


def read(name, sha):
    buf = (ROOT/name).read_bytes()
    assert sha256(buf).hexdigest()==sha
    return buf


def reconstruct(anchors):
    """Only full-calibration timestamps and 576-bit tails. No fast decisions."""
    bank, values = [], {}
    for t,bits in anchors:
        assert len(bits)==576
        it = iter(bits)
        values[t] = measure(lambda *args:next(it)=='1',18)
        assert next(it,None) is None
    assert list(values)[:2]==[0,1]
    speed = wrap(values[1]-values[0])
    j = 1
    for t in list(values)[2:]:
        d = wrap(values[t]-values[j]-(t-j)*speed)
        assert abs(d).max()<1.92
        item = promote(bank,d)
        assert item['row'] is not None
        yield t,item
        speed = speed+d/(t-j)
        j = t


def reflect(p,y,u,bits):
    # This is a retrospective analytic symmetry, outside the registered
    # witness menu. The new field has no claimed encoder provenance.
    twin = 2*p-y
    twin[0] = y[0]
    q = certificate(np.exp(1j*p))+[1j*u*np.exp(1j*p)]
    vals = np.array([[score(w,np.exp(1j*x)) for w in q] for x in (y,twin)])
    assert ''.join('1' if v>0 else '0' for v in vals[0])==bits
    assert np.max(abs(vals[0,:3]-vals[1,:3]))<1e-13 and abs(vals).min()>1e-6
    assert vals[0,-1]>.024 and vals[1,-1]<-.023
    distance = max(abs(np.exp(1j*y)-np.exp(1j*twin)))
    assert distance>.024
    return distance


def audit():
    lines = read('larch_calls.jsonl','62c9857d7acd605c302324adfd183a9120604522455f193b01db05583cbdb447')
    data = read('larch_prefix.holo','bdb628897b12b37aecb73b408db5ca0a1ea0b8db1aca9940a3003f5200273929')
    out = read('larch_prefix_test.jsonl','67378c180a36ad6c112f004975997227c28c0d2c42d14c1f39b32707c0a564c0')
    scores = list(map(json.loads,out.splitlines()))
    end = scores.pop()
    assert len(scores)==47 and end['interrupted'] and end['complete_bits']==118636
    assert end['partial_bits']==21 and 0<end['guard']['native_margin']<1e-11
    streams = json.loads(data)['geometry']['coordinates']['streams']
    rows = {(r['seed'],r['t']):r['bits'] for r in map(json.loads,lines.splitlines())
            if r['mode']=='live'}
    assert all(g['witness'] is None and not g['grades']['sham']['success'] for g in scores)
    for m in MODES:
        fs = [a['arms'][m] for s in streams for a in s['frames']]
        assert len(fs)==47 and all(g['grades'][m]['success'] for g in scores)
        print(m,sum(f['n'] for f in fs),sum(f['fallback'] for f in fs))
    errors, distances, counts = [], [], Counter()
    for s in streams:
        seed = s['seed']
        fs = [a['arms']['live'] for a in s['frames']]
        times = [t for t,f in enumerate(fs) if f['fallback']]
        assert len(times)==5
        for t,item in reconstruct([(t,rows[seed,t][-576:]) for t in times]):
            f = fs[t]['birth']
            assert abs(item['norm']-f['norm'])<1e-12
            errors.append(norm(np.array(item['row'])-f['row']))
        grades = [g for g in scores if g['seed']==seed]
        assert [g['t'] for g in grades]==list(range(len(fs)))
        h = np.array([f['angles'] for f in fs])
        v = np.array([i['truth'] for i in grades])
        a = wrap(np.diff(v,axis=0,n=2))
        e = wrap(h-v)
        assert np.max(abs(np.diff(e,axis=0,n=2)+a))<.15
        b = np.vstack([np.zeros((2,32)),a.cumsum(0).cumsum(0)])
        _,sv,right = np.linalg.svd(a,full_matrices=False)
        top = right[0]
        assert sv[1]<BOUND<sv[0]
        print(seed,'top two singular values',sv[:2], 'calls',sum(f['n'] for f in fs))
        bank = []
        i,j = 0,1
        for t,f in enumerate(fs[2:],2):
            if not f['fallback']:
                k = len(f['corrections'])
                assert k>0 and len(grades[t]['prefixes'])==k
                assert grades[t]['prefixes'][0]['cost']==579 and f['n']==3+19*k
                counts[k] += 1
                distances.append(reflect(wrap(2*h[t-1]-h[t-2]),v[t],bank[0],rows[seed,t][:4]))
                continue
            p = np.eye(32)-sum(np.outer(u,u) for u in bank)
            def sec(x):
                return p@(x[t]-x[j]-(t-j)/(j-i)*(x[j]-x[i]))
            slow = p@a[t-2]
            feedback = p@(e[t]-2*e[t-1]+e[t-2])
            total = slow+feedback
            inc = f['birth']
            u = np.array(inc['row'])
            assert norm(total-inc['norm']*u)<1e-12
            assert norm(sec(b+e)-total)<1e-12
            other = sec(b-np.outer(b@top,top))
            assert norm(other)+norm(sec(e))<BOUND
            assert norm(total)>BOUND
            if bank:
                assert norm(slow)<BOUND and norm(feedback)>norm(slow)
            else:
                assert abs(u@top)>.99998
                print('alignment',abs(u@top))
            print('t instant feedback anchor-truth anchor-error remainder total',t,
                  *(round(norm(w)*1e6,2) for w in (slow,feedback,sec(b),sec(e),other,total)))
            bank.append(u)
            i,j = j,t
    assert len(errors)==9 and max(errors)<5e-11
    assert counts=={1:17,2:7,3:8} and len(distances)==32
    print('max row error',max(errors),'fast',counts,'min reflected chord',min(distances))


def proof():
    src = (ROOT/'Larch.lean').read_text()
    frozen, key = extract_locked_skeleton(src)
    assert key=='4869a9c4ba87404119d0aac9b37df130ec2eb4daebea3c3d68c85ed23c38534e'
    assert frozen.count('<PROOF_SLOT:')==5
    bad = src.replace('c-2*b+a','c-3*b+a')
    assert bad != src and not verify_repair_preserves_lock(frozen,bad)[0]
    result = certify_lean_source(src,original_locked_source=frozen)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Larch.")==5 and 'sorry' not in result.compiler_output
    print(result.status,result.certificate_sha256,result.compiler_output)


if __name__=='__main__':
    assert __debug__
    audit()
    proof()
