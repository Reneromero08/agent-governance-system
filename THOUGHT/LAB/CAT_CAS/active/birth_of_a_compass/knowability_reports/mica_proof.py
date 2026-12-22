"""Exact wiring checks on the recovered directions and the post-score decision audit.

FRAME: readout
OFF-FRAME: black-box interventions on isolated NativeEigenCore value and merge weights
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error mica_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discover transformations from failed changes and use them to study rounding
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated fixed-point rounding of fresh weights, no hardware or language benchmark
"""
from collections import Counter
from math import gcd
import json
import numpy as np

from audit_graft import ROOT, digest, open_record
from climb_proof import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock


def structure(seed, born, power, evidence):
    n = 24 if born else 16
    rng = np.random.default_rng(seed+20000)
    perm = rng.permutation(n)
    sign = rng.choice([-1, 1], size=n)
    assert evidence['valid'] and evidence['same_span'] and evidence['signal']
    assert min(evidence['singletons']) > 1e-9
    assert len(evidence['generators']) == 8+power == n-evidence['rank']
    seen = set()
    for j, item in enumerate(evidence['generators']):
        assert item['test_error'] <= 1e-9 < item['deletion'] and item['effect'] > 1e-8
        vec = np.array(item['command'])
        assert np.array_equal(vec, vec.astype(int))
        physical = np.zeros(n, dtype=int)
        physical[perm] = sign*vec
        # Born conjugates every V path. Concat multiplies it without conjugation.
        turns = physical[-8:]+(-1 if born else 1)*physical[:-8].reshape(-1, 8)
        assert np.all(turns == turns[0, 0])
        if j < 8:
            assert not turns.any()
            support = np.flatnonzero(physical)
            assert len(support) == n//8 and len(set(support % 8)) == 1
            assert max(abs(physical)) == 1
            seen.add(int(support[0] % 8))
            assert item['test_complex'] <= 1e-9
        else:
            assert power and item['test_complex'] > 1e-9
            assert abs(turns[0, 0]) == (1 if born else 2)
            assert 4//gcd(4, int(turns[0, 0])) == (4 if born else 2)
    assert seen == set(range(8))


def verify():
    pin = '092557a6f50470abe6deb39378afb0cd14b4f3dfcdc59b0dbe971ee2609977ab'
    stencil = open_record((ROOT/'mica.holo').read_bytes(), pin, 'compass.mica.v1')['trials'][-1]
    assert stencil['weights'] == [.5, -.5] and stencil['subset'] == [2, 3]
    raw = (ROOT/'mica_decisions.json').read_bytes()
    grade = (ROOT/'mica_test.json').read_bytes()
    assert digest(raw) == 'a167950d5da77ee5b5473e7ce9d47f20960ee667f2295248471fbc897f592725'
    assert digest(grade) == '226c662dbc18b8f79b3b1ff91fffde498a214466b41f590703318fa25a3d9f83'
    data, tests = json.loads(raw), json.loads(grade)
    assert data['seal'] == pin and tests['decisions'] == digest(raw[:-1])
    tally, calls = Counter(), Counter()
    for name, cases in data['families'].items():
        born, power = 'born' in name, 'power' in name
        base = int(name.split('-')[-1])
        assert [c['seed'] for c in cases] == list(range(base, base+8))
        for c, test in zip(cases, tests['families'][name], strict=True):
            assert c['seed'] == test['seed']
            structure(c['seed'], born, power, test['evidence'])
            tally['generators'] += len(c['evidence']['generators'])
            calls.update(c['cost'])
            calls.update(test['test_cost'])
            live, simple = (c['arms'][a] for a in ('live', 'same_basis'))
            assert all(a['test_guard'] <= 1e-9 for a in test['arms'].values())
            assert len(live['history']) == len(simple['history']) == 64
            for arm in c['arms'].values():
                assert arm['max_guard'] < 1e-9 and len(arm['history']) <= 64
                assert arm['calibration'] == min(entry[1] for entry in arm['history'])
            tally['predictions'] += live['predictions']
            tally['held_improved'] += test['arms']['live']['gain'] > 0
            if not power:
                assert live['order'] == 0 and live['history'] == simple['history']
                assert live['losses'][0] < 4e-30
                continue
            assert live['history'][:44] == simple['history'][:44]
            assert live['losses'][live['order']] < live['losses'][0]
            tally['pair'] += live['order'] == 2
            tally['offset'] += live['order'] == 1
            tally['validation_global'] += sum(s[-1] != '0' for s, *_ in live['history'][36:44])
            for key, arm in [('live', live), ('same', simple)]:
                tally[key+'_global'] += sum(s[-1] != '0' for s, *_ in arm['history'][44:])
                tally[key+'_final_global'] += int(arm['winner'][-1] != 0)
            tally['missed_simple'] += ''.join(map(str, simple['winner'])) not in [
                row[0] for row in live['history']]
            tally['worse_dev'] += live['calibration'] > simple['calibration']
            tally['worse_test'] += test['arms']['live']['test'] > test['arms']['same_basis']['test']
    print(dict(tally))
    print(dict(calls))
    assert tally['generators'] == 272 and tally['held_improved'] == 31
    assert (tally['live_global'], tally['same_global'], tally['validation_global']) == (151, 15, 93)
    assert tally['missed_simple'] == tally['worse_dev'] == 13


def proof():
    src = (ROOT/'Mica.lean').read_text()
    lock, key = extract_locked_skeleton(src)
    assert key == '3cd3cb5b35d88d0217beca464b061d0994fcc3499e049797292fa9f7b1168971'
    assert lock.count('<PROOF_SLOT:') == 4
    bad = src.replace('2*(x*u+y*v)', '2*(x*u-y*v)')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Mica.") == 4 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


if __name__ == '__main__':
    assert __debug__
    verify()
    proof()
