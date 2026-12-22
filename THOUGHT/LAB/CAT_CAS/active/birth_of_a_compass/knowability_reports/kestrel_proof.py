"""Independent replay, finite support audit and conditional Lean checks.

FRAME: readout
OFF-FRAME: sparse phase changes in isolated Eigen Buddy R3 models with a one-bit projection monitor
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error kestrel_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discover a measurement from an ambiguity and transport a later adapter
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated maintenance interface and compensated model copies, no production edits
"""
from cmath import phase, exp
from itertools import combinations
from math import pi, tau, sqrt, cos, asin, ceil
import json

from climb_proof import ROOT, extract_locked_skeleton, verify_repair_preserves_lock, certify_lean_source
from audit_graft import digest, open_record


def proof():
    src = (ROOT/'Kestrel.lean').read_text()
    frozen, key = extract_locked_skeleton(src)
    assert key == 'fa54e6140adb837b1fe457279508645cf3282b0547a8da08db6c5ecd409434b0'
    assert frozen.count('<PROOF_SLOT:') == 5
    bad = src.replace('hi - lo < 1/3', 'hi - lo < 1/4')
    assert bad != src and not verify_repair_preserves_lock(frozen, bad)[0]
    result = certify_lean_source(src, original_locked_source=frozen)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Kestrel.") == 5 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


def reading(q, angles):
    js, a, difference, answer = q
    s = sum(cos(angles[j]-a) for j in js)
    if difference:
        s -= len(js)*cos(angles[0]-a)
    s /= sqrt(len(js)+int(difference)*len(js)**2)
    assert abs(s-1e-7) > 1e-9 and (s > 1e-7) == answer


def verify(item, grade):
    trials = item['trials']
    angles = grade['angles']
    live = trials['live']
    assert max(item['shifts']) < 1e-10
    reading(live['calls'][0], grade['twin'])
    assert max(abs(exp(1j*x)-exp(1j*y)) for x,y in zip(angles, grade['twin'], strict=True)) > 1.99
    for name, arm in trials.items():
        for q in arm['calls']:
            reading(q, angles)
        d = max(abs(exp(1j*x)-exp(1j*y)) for x,y in zip(angles, arm['angles'], strict=True))
        g = grade['results'][name]
        assert abs(d-g['chord']) < 1e-12 and (d <= .001 and g['error'] <= .01) == g['success']
    assert live['first'] == 3 and all(not t['feasible'] for t in live['fit'][:2])
    assert live['support'] == grade['truth']
    for mode in ('freeze','algebra'):
        assert trials[mode]['angles'] == live['angles']
        assert trials[mode]['log'] == live['log']
    # Independently enclose the reference interval using the physical cuts.
    lo, hi = 0., tau
    for js, a, sub, answer in live['calls'][:3]:
        assert js == [0] and not sub
        cut = a-pi/2
        if answer:
            lo = cut
        else:
            hi = cut
    radius = (hi-lo)/2+2e-7
    deviation = abs(phase(exp(1j*(live['fit'][2]['angle']-(hi+lo)/2-pi))))
    margin = cos(radius+deviation+pi/3)/sqrt(31*32)
    assert radius < .126*pi and margin > .004
    # Count every compatible support afresh, without the learner's bit masks.
    possible = list(combinations(range(1, 32), item['k']))
    distinct = 0
    for trial in live['log']:
        old = len(possible)
        assert old == trial['before']
        free = [j for j in range(1, 32) if 0 < sum(j in t for t in possible) < old]
        freq = {j:sum(j in t for t in possible) for j in free}
        ordered = sorted(free, key=lambda j:(-freq[j],j))
        pool = set(trial['pool'])
        distinct += pool != set(ordered[:len(pool)]) and len(pool) > 1
        possible = [s for s in possible if bool(pool.intersection(s)) == trial['yes']]
        assert len(possible) == trial['after'] < old
    assert possible == [tuple(grade['truth'])]
    assert grade['results']['live']['success']
    assert not grade['results']['cut']['success'] and not grade['results']['sham']['success']
    return distinct


def audit():
    names = ['kestrel.holo','kestrel_test.json','kestrel_pairs.json']
    a,b,c = [(ROOT/p).read_bytes() for p in names]
    assert digest(b) == 'bfc4e71dc6a31731347857bf503df25d94ea239a2454b2cef28917fe62c71cff'
    assert digest(c) == '42a0f6d2637531f59b469b54d60d25ee273283d9b412fff66620f91677104c84'
    record, pairs = json.loads(b), json.loads(c)
    inputs = open_record(a, record['holo'], 'compass.kestrel.v1')
    assert inputs['plan'] == pairs['plan_sha256'] == '13afcc263afb8bf22ed26d6d069c916d70d11c6e6c31d7dbc74fdfe886be8a12'
    assert 2*asin(.001) < .002001 and ceil(tau/(2*asin(.001))) == 3142
    assert (55+1)**2*.002001 < 6.28
    for family, items in inputs['families'].items():
        rows = record['families'][family]
        assert len(items) == len(rows['items']) == 4
        distinct = sum(verify(i,g) for i,g in zip(items, rows['items'], strict=True))
        scores = {name:sum((401-len(i['trials'][name]['calls']))*int(g['results'][name]['success'])
                           for i,g in zip(items, rows['items'], strict=True)) for name in rows['scores']}
        assert scores == rows['scores']
        row = pairs['rows'][family]
        assert scores['live'] == row['candidate']['value']
        assert max(v for n,v in scores.items() if n not in ('live','freeze','algebra')) == row['baseline']['value']
        assert row['signal'] == 4 and row['noise'] == 0
        print(family, 'verified', len(items), 'nonprefix nonsingletons', distinct)


if __name__ == '__main__':
    assert __debug__
    proof()
    audit()
