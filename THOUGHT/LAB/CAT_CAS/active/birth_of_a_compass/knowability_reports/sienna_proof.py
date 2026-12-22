"""Verify the patch and try to bypass it using only the original reference strip.

FRAME: readout
OFF-FRAME: learned measurement programs for changing inputs on isolated NativeEigenCore instances
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error sienna_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn model-generated observations into a physical experiment on a new context
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated rounding and Gaussian contexts with fixed weights, no deployment claim
"""
from itertools import combinations_with_replacement
import json

import numpy as np
from scipy.linalg import eigvals, qr

from audit_graft import ROOT, open_record, digest
from audit_sienna import KIND, evaluate, late_commands
from sienna import Book, ROWS, alternating, complete, features, patches, predict
from climb_proof import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock


def infer_level(strip):
    scale = np.max(abs(strip))
    x = strip/scale
    w = x[:,1:]-x[:,:1]
    u = x[:,1:]**2-x[:,:1]**2
    r = w.shape[1]
    pairs = list(combinations_with_replacement(range(r), 2))
    p0 = np.column_stack([features(w,2), x[:,0]])
    p1 = np.column_stack([np.zeros(len(x)), u,
                          *[u[:,i]*w[:,j]+u[:,j]*w[:,i] for i,j in pairs], x[:,0]**2])
    p2 = np.column_stack([np.zeros(len(x)), np.zeros_like(w),
                          *[u[:,i]*u[:,j] for i,j in pairs], np.zeros(len(x))])
    norm = np.linalg.norm(np.vstack((p0,p1,p2)),axis=0)
    if np.any(norm==0):
        return None
    p = [a/norm for a in (p0,p1,p2)]
    n = p0.shape[1]
    rows = qr(np.hstack(p).T, pivoting=True, mode='economic')[2][:n]
    a,b,c = (z[rows] for z in p)
    zero, eye = np.zeros_like(a), np.eye(n)
    roots = eigvals(np.block([[-b,-a],[eye,zero]]),np.block([[c,zero],[zero,eye]]))
    candidates = []
    for t in roots:
        if not np.isfinite(t) or abs(t.imag)>=1e-7 or t.real<=0 or 1+2*t.real*x.min()<=0:
            continue
        z = x+t.real*x**2
        f = features(z[:,1:]-z[:,:1],2)
        v = np.linalg.lstsq(f,z[:,0],rcond=1e-11)[0]
        error = np.linalg.norm(f@v-z[:,0])/np.linalg.norm(z[:,0])
        candidates.append((float(error),float(scale/(2*t.real))))
    return min(candidates)[1] if candidates else None


def counterfactual(plan,live):
    # Hide all composition probes. No rows selected via the new level enter infer_level.
    evidence = {tuple(k):value for k,value in live['log'] if np.count_nonzero(k[1:]) <= 1}
    assert len(evidence) == len(live['log'])-2
    book = Book(lambda cmd:evidence[cmd],280)
    cols = plan['cols']
    strip = book.table(range(len(ROWS)), [0]+cols)
    assert len(book.data) == 36*(1+len(cols))
    b = infer_level(strip)
    if b is None:
        return None,None
    _, model = complete(book,cols,2*b,plan['rank'],plan['degree'],live['meta']['rows'])
    assert book.data == evidence
    return b,model


def replay():
    pins = {
        'sienna.holo':'d56f4bee385cddf0067ca87c27d5a09df648f741819edde623a8bc4b9db83ab1',
        'sienna_decisions.json':'28b84c934285a0797e515d5139816a170db1e9727f4e065e7abc50b455977b8f',
        'sienna_test.json':'efbb2457740f631572a65916a2e67dc79d57d3addf6cb5a6feda018a3d93d8a7',
        'sienna_pairs.json':'20454f5bf354c9fb93ab5a37dc90207bdcff49000ed7dde72845effb1d1df5a6',
    }
    blobs = {name:(ROOT/name).read_bytes() for name in pins}
    assert all(digest(blobs[name]) == pin for name,pin in pins.items())
    training = open_record(blobs['sienna.holo'],pins['sienna.holo'],KIND)['families']
    decisions = json.loads(blobs['sienna_decisions.json'])['families']
    grades = json.loads(blobs['sienna_test.json'])['families']
    results = []
    for label,dev in training.items():
        plans = {}
        for d in dev:
            live = d['live']
            plan = plans[d['seed']] = live['plan']
            assert len(live['log']) == 217 and max(np.count_nonzero(k) for k,_ in live['log']) == 2
            assert len(plan['comparison']) == 1 and plan['comparison'][0]['survivors'] == ['sum']
            assert plan['op'] == 'sum' and plan['degree'] == 2 and plan['rank'] in (2,4)
            assert [(q['order'],q['nullity']) for q in plan['trials']] == [(1,0),(2,0),(3,1)]
            assert plan['measured_patches'] == 0 and plan['rule'] == alternating()
        for c,t in zip(decisions[label],grades[label],strict=True):
            seed = c['seed']
            plan = plans[seed]
            arms = c['arms']
            live = arms['live']
            assert live['output'] == arms['direct_rule']['output']
            assert t['results']['live']['success'] and t['results']['fresh']['success']
            assert not t['results']['stale']['success']
            if seed == 75200:
                direct = arms['direct']
                assert direct['meta']['failure'] == 'degenerate patch'
                table = {tuple(k):v for k,v in direct['log']}
                raw = [table[k] for k in patches([5,1,1,0,0,0,0,0])]
                assert raw[:4] == raw[4:]
            b,model = counterfactual(plan,live)
            assert model is not None
            commands = late_commands(seed,c['index'])
            out = predict(model,commands,plan['op'])
            score = evaluate(dict(output=out.tolist()),np.array(t['truth']))
            assert score['success']
            results.append((abs(b/t['original']-1),score['error']))
    assert len(results) == 32
    print('Strip bypass',len(results),'cases. Max relative level and response errors',np.max(results,axis=0))


def proof():
    src = (ROOT/'Sienna.lean').read_text()
    lock, key = extract_locked_skeleton(src)
    assert key == 'a14366708202189f368883991d231856b228f6b0fb41007d89a76e1b8396f77c'
    assert lock.count('<PROOF_SLOT:') == 4
    bad = src.replace('numerator + 2*level', 'numerator + 3*level')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Sienna.") == 4 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


if __name__ == '__main__':
    assert __debug__
    replay()
    proof()
