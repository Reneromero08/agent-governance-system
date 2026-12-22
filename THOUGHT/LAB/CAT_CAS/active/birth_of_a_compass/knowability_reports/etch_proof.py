"""Bind the discovered coefficient rows to the cancellation lemma and ledger.

FRAME: readout
OFF-FRAME: terminal complex projection on isolated CPU instances of NativeEigenCore
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error etch_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, induce the equations for a reusable edit from observed consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software interventions on fresh initializations, no pretrained model or semantic claim
"""
from fractions import Fraction as F
import json

import numpy as np

from audit_graft import ROOT, digest, open_record
from climb_proof import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock


def verify():
    pin = '39fa65db9ac4840ae8f2cb0a12cce89c58054f1599321ef160298db67ff57839'
    law = open_record((ROOT/'etch.holo').read_bytes(), pin, 'compass.etch.v1')
    winner = law['learned']['winner']
    assert winner['probes'] == [0, 1, 2, 3] and winner['kind'] == 'implicit'
    assert all(not a['passed'] for a in law['learned']['attempts'] if a['kind'] == 'affine')
    assert all(r['success'] and r['calls'] <= 282 for r in law['records'])
    assert law['calls'] == sum(r['calls'] for r in law['records'])
    assert [[2*F(v) for v in row] for row in winner['rules'][:2]] == [
        [1, 1, -1, 0, 0, 2, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, -1, 0, 0, 0, 0, 0, 2, 0, 0]]
    raw = (ROOT/'etch_ledger.json').read_bytes()
    assert digest(raw) == 'cccfec125da54cbf50718861ca4c2bc4f2983b88454e99460c4a5787dd746dad'
    ledger = json.loads(raw)
    assert ledger['seal'] == pin
    cases = ledger['sessions']
    assert [s['seed'] for s in cases] == list(range(70100, 70112))+list(range(70200, 70212))
    powers, errors, merged = [], [], []
    for s in cases:
        m = s['width']
        assert m == 6+4*((s['seed'] % 100)//4)
        for arm in ('discard', 'flip', 'swap'):
            r = s['arms'][arm]
            assert r['reason'] == 'basis violation' and r['history'][0]['leak'] > 1e-6
        for arm in ('live', 'direct'):
            r = s['arms'][arm]
            assert r['reason'] == 'no direction' and r['writes'] == len(r['history']) == m
            assert r['ranks'] == list(range(1, m+1))+[m]
            assert r['calls'] == m*(3*m-1)//2
            weights = np.array(r['before'])
            for i, row in enumerate(r['history']):
                weights += np.array(row['command'])
                assert row['pivot'] == np.argmax(row['pure'])
                assert max(row['drift'], row['miss'], row['leak']) <= 1e-6
                if arm != 'live':
                    continue
                errors.append([row[k] for k in ('drift', 'miss', 'leak')])
                assert len(row['merges']) == m-i-1
                for merge in row['merges']:
                    pu, pv, pm, pi = map(F, merge['powers'])
                    assert pv > 0 and float(pv) == max(row['pure'])
                    # Check the solve used the two coefficient rows of the theorem.
                    xy = [float((v-pu-pv)/(2*pv)) for v in (pm, pi)]
                    assert xy == merge['coefficient']
                    assert merge['cold_error'] < 1e-6 and merge['raw_change'] > 1e-6
                    merged.append(merge['cold_error'])
                    powers.append(merge['raw_change'])
            assert np.array_equal(weights, np.array(r['after']))
    print(len(errors), 'writes, maximum drift/miss/leak', np.max(errors, axis=0))
    print(len(merged), 'merges, maximum recompile discrepancy', max(merged),
          'smallest uncombined change', min(powers))
    print('largest initial norm', max(np.linalg.norm(s['arms']['live']['before']) for s in cases))
    for mode in ('concat', 'born'):
        for width in (6, 10, 14):
            rows = [(s['seed'], h) for s in cases if s['family'] == mode and s['width'] == width
                    for h in s['arms']['live']['history']]
            norms = [(np.linalg.norm(h['command']), seed, len(h['pure'])) for seed, h in rows]
            floor = [(1/sum(h['pure'])**0.5, seed, len(h['pure'])) for seed, h in rows]
            assert max(norms)[1:] == max(floor)[1:] and max(floor)[2] == 1
            assert abs(max(norms)[0]-max(floor)[0]) < 1e-8
            print(mode, width, 'peak', max(norms), 'minimum peak', max(floor))


def proof():
    src = (ROOT/'Etch.lean').read_text()
    lock, key = extract_locked_skeleton(src)
    assert key == '1a262430741f53c3fc552b265a7c32856e6847bac0b82b24791f32aeb413bf06'
    assert lock.count('<PROOF_SLOT:') == 3
    bad = src.replace('2*a*power', '3*a*power')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Etch.") == 3 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


if __name__ == '__main__':
    assert __debug__
    verify()
    proof()
