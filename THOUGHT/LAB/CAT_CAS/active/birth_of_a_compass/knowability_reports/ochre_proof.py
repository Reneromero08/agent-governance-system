"""Post-score phase obstruction and ideal scalar counterexamples.

FRAME: readout
OFF-FRAME: phase-only weight steering under an absolute exposure cap, isolated NativeEigenCore CPU models
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error ochre_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn a detector's scaling and synthesize a reusable experiment with it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated threshold feedback, no deployment or semantic benchmark
"""
import json
from fractions import Fraction as F

import numpy as np

from audit_graft import ROOT, digest, open_record
from audit_ochre import KIND, PIN
from ochre import B, T
from parallax import decode
from climb_proof import extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock


def nodes(tree):
    if 'children' in tree:
        yield tree
        for child in tree['children'].values():
            yield from nodes(child)


def route(tree,h0,hj,upper):
    node = tree
    while 'children' in node:
        r,s,a = node['r'],node['s'],node['angle']
        x,y = r*np.sqrt(T/upper),s*np.sqrt(T/B)*np.exp(1j*a)
        value = float(abs(x*h0+y*hj)**2/T)
        assert np.hypot(x,abs(y))<=1 and value<=8
        if any(abs(value-k)<=1e-8 for k in range(1,8)):
            return None
        key = str(min(7,int(value)))
        if key not in node['children']:
            return None
        node = node['children'][key]
    return np.exp(1j*node['phase'])


def challengers(tree,h0,m,upper):
    cuts = {0.,2*np.pi}
    for n in nodes(tree):
        a = n['r']*h0/np.sqrt(upper)
        b = n['s']*m/np.sqrt(B)
        assert n['r']+n['s'] <= np.sqrt(8) and 4*a*b<1
        for k in range(1,8):
            cosine = (k-a*a-b*b)/(2*a*b)
            if abs(cosine)<=1:
                angle = np.arccos(cosine)
                cuts.update((t-n['angle'])%(2*np.pi) for t in [angle,-angle])
    sorted_cuts = sorted(cuts)
    for x,y in zip(sorted_cuts,sorted_cuts[1:]):
        for fraction in [.001,.5,.999]:
            hj = m*np.exp(1j*(x+(y-x)*fraction))
            action = route(tree,h0,hj,upper)
            if action is not None:
                yield hj,action


def check(tree,item,test):
    m = abs(decode(test['row']))
    p = [F(float(x)) for x in m]
    q = sum(i*i for i in p[1:])/sum(p)**2
    first = p[0]/sum(p)
    c = F(37,40)
    bound = (first+c*(1-first))**2+(1-c*c)*q
    assert first<=F(1,6) and q<=F(1,6) and max(m[1:])<1 and bound<F(24,25)
    upper = item['arms']['live']['gains'][0][1]
    assert upper>=m[0]**2
    partial = m[0]
    row = [m[0]]
    for a in m[1:]:
        hj,action = min(challengers(tree,m[0],a,upper),
                        key=lambda pair:abs(partial+pair[0]*pair[1])**2)
        partial += hj*action
        row.append(hj)
    chosen = [1]+[route(tree,row[0],z,upper) for z in row[1:]]
    assert abs(np.dot(row,chosen)-partial)<1e-10
    power = float((abs(partial)/m.sum())**2)
    print(item['seed'],float(bound),power)
    return power


def replay():
    pins = {
        'ochre.holo':'13632aaa71fe922e1fcb5db0bd7742dd07918432edd22f0b3dfb30832e6e6b2d',
        'ochre_decisions.json':'0432a076c4314bee5b426f7b7a2bf8f799440908d96474bb8aa16fcb04c8decb',
        'ochre_test.json':'d13948810b5107d3991f67e31f69fd8aefe7c157afd80c18a7ff2985466357c1',
        'ochre_pairs.json':'b99308bdb5cdd78be08c0f62bf3b5e80e637ffee9c090b149f54e737e1b9ef91',
    }
    blobs = {f:(ROOT/f).read_bytes() for f in pins}
    assert all(digest(blobs[f])==h for f,h in pins.items())
    seal = open_record(blobs['ochre.holo'],pins['ochre.holo'],KIND)
    assert seal['plan']==PIN
    data = json.loads(blobs['ochre_decisions.json'])
    audit = json.loads(blobs['ochre_test.json'])
    assert audit['decisions']==pins['ochre_decisions.json'] and data['seal']==pins['ochre.holo']
    values = []
    for label,items in data['families'].items():
        for item,t in zip(items,audit['families'][label],strict=True):
            assert item['same'] and t['signal']
            values.append(check(seal['tree'],item,t))
    print('challenged',len(values),'below target',sum(x<.96 for x in values))


def proof():
    src = (ROOT/'Ochre.lean').read_text()
    lock, key = extract_locked_skeleton(src)
    assert key == '2ce34b33ca6344ca755b5c31d558aacbbcd7b4c4e3d75235bbeedfff980c4b37'
    assert lock.count('<PROOF_SLOT:') == 4
    bad = src.replace('24/25', '22/25')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Ochre.") == 4 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


if __name__ == '__main__':
    assert __debug__
    replay()
    proof()
