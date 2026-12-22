"""Check necessary and sufficient ideal observation rounds and archived costs.

FRAME: readout
OFF-FRAME: uncalibrated transient weight edits on isolated NativeEigenCore CPU instances
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error halite_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, certify necessary rounds of safe learning over all initial interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated absolute detector on fresh Gaussian inputs with a known gain ceiling
"""
from collections import Counter
from fractions import Fraction as F
import json

import numpy as np

from audit_graft import ROOT,digest,open_record
from audit_halite import KIND,PIN
from parallax import decode
from climb_proof import extract_locked_skeleton,certify_lean_source,verify_repair_preserves_lock


def depth(item,arm):
    # Logical schedule without changing the serial execution or coalescing calls.
    # Split into independent axes, followed by parallel groups in each tree level.
    policy = item['arms'][arm]
    stops = [0]+[c['end'] for c in policy['starts']]
    initial = max(b-a for a,b in zip(stops,stops[1:]))
    if arm.startswith('star'):
        # All phase probes depend solely on the initial calibration.
        return initial+1
    cost = initial
    for level in policy['levels']:
        cost += max(u['end']-u['start'] for u in level)
    return cost


def bound(c):
    g = F(c['gain'])
    n = c['certificate']['minimum']
    assert F(4,8**n) < g < F(4,8**(n-1))
    # After n-1 entirely dark batches, a 0.999 covering fraction gives
    # U <= 4/(8*0.999)^(n-1). A hit in the next batch is guaranteed.
    u = 4*(F(1000,7992)**(n-1))
    assert F(999,1000)*g > u/8 and u/8 > F(1,2**66)
    assert F(101,100)**210 > 8
    row = decode(c['row'])
    other = decode(c['certificate']['orthogonal']['row'])
    assert abs(float((row.conj()@row).real)/float(g)-1) < 1e-10
    assert abs(np.linalg.norm(other)**2/float(g)-1) < 1e-8
    assert abs(row.conj()@other)/float(g)<1e-8
    return n


def coverage(d,g,r):
    # Round the necessary probe count up for a uniform performance
    # guarantee, from the union bound on the deterministic silent path.
    ratio = F(4,8**r)/g
    assert 0 < ratio < 1
    bound = (1-F(1,25)**(d-1))/(1-ratio)**(d-1)
    return -(-bound.numerator//bound.denominator)


def replay():
    pins = {
        'halite.holo':'0d339e8d5e80eb1817a0cd1c3bf5262b1d1d11461849fc13eb6c8b61a6204b70',
        'halite_decisions.json':'f99d236bd7156a4506295b4a523ddf3f71d54682410535541438da04b4d05411',
        'halite_test.json':'96deb56c48d81dadcf9c322e91f86f0319b4c0eb181f5ec92d08a92afa98f6ca',
        'halite_pairs.json':'1d5c5ebc504a417b86dadf2c141c469de7904616ac3fa43a4bdba8ab6aea04f3',
    }
    blobs = {f:(ROOT/f).read_bytes() for f in pins}
    assert all(digest(blobs[f])==h for f,h in pins.items())
    seal = open_record(blobs['halite.holo'],pins['halite.holo'],KIND)
    assert seal['plan']==PIN and seal['decisions']==pins['halite_decisions.json']
    data = json.loads(blobs['halite_decisions.json'])['families']
    audit = json.loads(blobs['halite_test.json'])
    assert audit['seal']==pins['halite.holo']
    rounds = Counter()
    hazard = 0
    for label,items in data.items():
        costs = Counter()
        for item,t in zip(items,audit['families'][label],strict=True):
            n = bound(t)
            rounds[n] += 1
            live = item['arms']['live']
            star = item['arms']['star2']
            shared = live['starts'][-1]['end']
            assert star['trace'][:shared] == live['trace'][:shared]
            assert all(v['success'] for v in t['grade'].values())
            costs['initial'] += shared
            costs['new'] += sum(e['kind']=='gain' for e in live['trace'][shared:])
            costs['design'] += sum(e['kind']=='design' for e in live['trace'])
            costs['direct'] += len(star['trace'])-shared
            for witness in t['certificate']['missing']:
                u = witness['units']
                assert witness['hazard'] and 8<u[-1] and 1<u[-2]<8 and all(p<1 for p in u[:-2])
                hazard += 1
            d = len(t['row'])
            g = F(t['gain'])
            required = coverage(d,g,n)
            conservative = coverage(d,g*F(1000001,1000000),n)
            print(item['seed'],n,depth(item,'live'),depth(item,'star2'),required,conservative)
        assert costs['direct']-costs['design'] < 6
        print(label,costs)
    assert rounds=={1:1,2:3,3:4,4:4} and hazard==41
    print('rounds',rounds,'witnesses',hazard)


def proof():
    src = (ROOT/'Halite.lean').read_text()
    lock, key = extract_locked_skeleton(src)
    assert key == 'ca20d06cae9960a1ce4b7e2a25a834491dae993f28949968d4cacfc500a0368e'
    assert lock.count('<PROOF_SLOT:') == 5
    bad = src.replace('1000*best', '1001*best')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Halite.") == 5 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


if __name__ == '__main__':
    assert __debug__
    replay()
    proof()
