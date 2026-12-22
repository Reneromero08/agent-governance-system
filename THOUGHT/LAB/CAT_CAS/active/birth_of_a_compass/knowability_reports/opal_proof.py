"""Post-score audit of archived commands. No search, optimization or forward passes.

FRAME: readout
OFF-FRAME: power-only commitments on isolated NativeEigenCore output weights
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error opal_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, infer a forward model from experiments and use it to accept new commitments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software edits on Gaussian contexts, no semantic or pretrained performance claim
"""
from fractions import Fraction as F
from math import gcd, lcm
import json

import numpy as np
import torch

from audit_graft import ROOT, digest, open_record
from audit_opal import fresh
from opal import Surface, decode, flatten
from climb_proof import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock


def integers(values):
    den = lcm(*(v.denominator for v in values))
    return [v.numerator*(den//v.denominator) for v in values]


def rank(rows):
    # Exact row operations, dividing only by common factors.
    pivots = {}
    for row in rows:
        for i in range(len(row)):
            x = row[i]
            if x == 0:
                continue
            if i not in pivots:
                pivots[i] = row
                break
            p = pivots[i]
            new = [p[i]*a-x*b for a, b in zip(row, p, strict=True)]
            g = gcd(*new) or 1
            row = [a//g for a in new]
    return len(pivots)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def certify(receipts, command):
    # Rational extension of the stored sensor. Omit positive row scales.
    d = len(command)//2
    w = integers(list(map(F, command)))
    phase = [-x for x in w[d:]]+w[:d]
    assert any(phase)
    gradients, complex_rows = [], []
    for r in receipts:
        p = r['pivot']
        ref = F(r['pure'][p])
        assert ref > 0
        re, im = [], []
        for k, pair in enumerate(r['mixed']):
            if k == p:
                re.append(2*ref)
                im.append(F(0))
            else:
                total = ref+F(r['pure'][k])
                re.append(total-F(pair[0]))
                im.append(total-F(pair[1]))
        real = integers(re+[-x for x in im])
        imag = [-x for x in real[d:]]+real[:d]
        complex_rows.extend([real, imag])
        u, v = dot(real, w), dot(imag, w)
        gradient = [u*a+v*b for a, b in zip(real, imag, strict=True)]
        assert dot(gradient, phase) == 0
        gradients.append(gradient)
    assert rank(gradients) == len(receipts) <= 2*d-1
    if len(receipts) >= d+2:
        assert rank(complex_rows[:2*(d+1)]) == 2*d


@torch.no_grad()
def verify():
    pin = '339ed9ebc00f0bd384ac007c8760a711ab4c28b45f89a6b839c0963ac95f76c3'
    law = open_record((ROOT/'opal.holo').read_bytes(), pin, 'compass.opal.v1')['law']
    assert law['full']['best']['terms'] == [
        ['1', [0, 0]], ['-2', [0, 2]], ['1', [1, 1]],
        ['-2', [1, 3]], ['1', [2, 2]], ['1', [3, 3]]]
    raw = (ROOT/'opal_ledger.json').read_bytes()
    assert digest(raw) == '20aa8993ed389706ca0c0f5e38b1854c4ec94b9040968df304ae3654652dc08d'
    ledger = json.loads(raw)
    assert ledger['seal'] == pin
    gaps, saturated, hits, witnesses, total = {}, [], [], 0, 0
    for label, cases in ledger['families'].items():
        mode = label.split('-')[1]
        for c in cases:
            seed, d = c['seed'], c['width']
            trace = c['traces']
            n, m = (c['counts'][a] for a in ('live', 'gauss'))
            assert n == c['counts']['bypass'] <= m
            assert c['first_phase'] == 2
            total += n
            if n >= d+2:
                assert c['witness']['rank'] == d and c['witness']['miss'] > 1e-6
                witnesses += 1
            if n == 2*d-1:
                saturated.append(seed)
            receipts = c['receipts']
            for t in trace['live'][:n]:
                assert t['reason'] == 'ok' and t['error'] <= 1e-6 and t['distance'] <= .25
            certify(receipts[:n], trace['live'][n-1]['command'])
            if n == m:
                continue
            failure = trace['live'][n]
            assert failure['reason'] == 'readback' and failure['physical_gap'] < 4e-14
            gaps[seed] = m-n
            # Recover only the initial scale and origin, without evaluating any context.
            init = fresh(mode, d, seed).weights()
            scale = np.linalg.norm(init)
            start = flatten(init)/scale
            coords = [decode(law, r)[0] for r in receipts[:m]]
            for k in range(n+1, m+1):
                t = trace['gauss'][k-1]
                assert t['reason'] == 'ok'
                cmd = np.array(t['command'])
                model = Surface(law, receipts[:k], coords[:k], scale, 'full')
                predicted = max(abs(model(cmd)[0]))
                radius = np.linalg.norm(cmd-start)
                assert abs(t['error']-predicted) < 1e-12 and predicted <= 1e-6
                assert abs(t['distance']-radius) < 1e-12 and radius <= .25
                hits.append((predicted, radius))
            print(seed, 'lost', m-n, 'failed readback', failure['error'],
                  'first feasible replacement', hits[n-m])
    assert gaps == {71006:5, 71009:10, 72000:1, 72009:9}
    assert total == 338 and witnesses == 20 and saturated == [72007]
    print(total, 'writes,', witnesses, 'witnesses, saturated', saturated)
    print(len(hits), 'feasible missed commands, max residual and radius', np.max(hits, axis=0))


def proof():
    src = (ROOT/'Opal.lean').read_text()
    lock, key = extract_locked_skeleton(src)
    assert key == 'ae2717b7c10c9d75217695be4b96d0adcf42afaa76df3c1283b48ba0482ea864'
    assert lock.count('<PROOF_SLOT:') == 3
    bad = src.replace('t*t*(u*u+v*v)', 't*(u*u+v*v)')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Opal.") == 3 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


if __name__ == '__main__':
    assert __debug__
    verify()
    proof()
