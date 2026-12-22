"""Check a sharp robust verification bound without opening any gate cases.

FRAME: readout
OFF-FRAME: compensated Eigen Buddy R3 frames and a one-bit scalar patch comparator
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error heron_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn a measured coordinate into a universal test of proposed transfers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional certificate arithmetic, no empirical gate score
"""
from fractions import Fraction as F
from itertools import product
from math import sqrt
import json
import numpy as np

from climb_proof import ROOT, extract_locked_skeleton, verify_repair_preserves_lock, certify_lean_source
from heron import synthesize, T

BETA = 1e-4
B = 31-3.4e-6


def unit(v):
    assert v.shape == (32,) and np.linalg.norm(v) > 0
    return v/np.linalg.norm(v)


def certificate(center):
    """Three normalized linear monitor rows in donor-local coordinates."""
    p = np.zeros(32,complex)
    p[0] = 1.
    contrast = np.ones(32)
    contrast[0] = -B
    return [unit(center*p*np.exp(1j*a)) for a in (np.pi/2-BETA, BETA-np.pi/2)] + [
        unit(center*contrast)]


def score(row, x):
    return float(np.vdot(row,x).real)-T


def pair(rows):
    """Normals in order root, false child, true child. Candidate is all ones."""
    rows = [unit(row) for row in rows]
    assert len(rows) == 3
    active = sorted({int(np.argmax(abs(w))) for w in rows})
    for grid in product(range(-3,4), repeat=len(active)):
        good = np.ones(32,complex)
        good[active] = np.exp(3e-5j*np.array(grid))
        if min(abs(score(w,good)) for w in rows) > 2e-11:
            break
    else:
        raise AssertionError('grid bound')
    path = [rows[0], rows[1+int(score(rows[0],good)>0)]]
    signed = np.array([w if score(w,good)>0 else -w for w in path])
    # Any nonzero tangent in the common nullspace suffices.
    mat = (signed.conj()*(1j*good)).real
    u = np.linalg.svd(mat,full_matrices=True)[2][-1]
    keep = int(abs(u).argmax())
    scale = 1-3e-6
    v = u*(sqrt(1-scale**2)/abs(u[keep]))
    bad = good*(scale+1j*v)
    for j in range(32):
        if j == keep:
            continue
        a,b = signed[:,j]
        direction = 1j*a/abs(a) if a else (b/abs(b) if b else 1.)
        if (b.conjugate()*direction).real < 0:
            direction = -direction
        proj = (bad[j].conjugate()*direction).real
        bad[j] += direction*(sqrt(max(0.,1-abs(bad[j])**2+proj**2))-proj)
    assert np.max(abs(abs(bad)-1)) < 1e-12
    assert abs(bad[keep]-1) > .001
    assert np.max(abs(np.angle(good))) <= .00009+1e-15
    for w in path:
        assert abs(score(w,bad)) > 1e-11 and (score(w,good)>0) == (score(w,bad)>0)
    return good,bad


def arithmetic():
    # Rational bounds use 3.14 < pi < 22/7 and cos r >= 1-r^2/2,
    # 1-cos r >= r^2/2-r^4/24 at these small positive angles.
    r14 = F(314,100)/2**14
    assert r14**2/2-r14**4/24 > F(18,10**9)
    assert F(22,7)/2**15+F(2,10**7) < F(1,10000)
    b = 31-F(34,10**7)
    assert F(3149,100)**2 < 31+b*b < F(315,10)**2
    # Verify the frozen LP's row with rational arithmetic and exact
    # squares of conservative score bounds. No model or test data.
    fit = synthesize(31,15)
    *w, p = map(F, fit['row'])
    c = 1-F(5,10**9)
    norm2 = sum(v*v for v in w)+p*p
    assert min(w) > 0 > p
    low = sum(w)*c+p
    high = sum(w)-min(w)*F(1,2000000)+p*c
    assert low > 0 and low*low > norm2*F(101,10**9)**2
    assert high <= 0 or high*high < norm2*F(99,10**9)**2
    print('LP width 31, pilot precision 15, rational margin above 1e-9')
    # Three fixed counterexamples, including rank deficiency and dense rows.
    eye = np.eye(32,dtype=complex)
    w = certificate(np.ones(32,complex))
    j = np.arange(32)
    for rows in ([w[0], w[2], w[1]], [eye[0]*1j]*3,
                 [np.exp(2j*np.pi*i*j/32) for i in (1,3,7)]):
        good,bad = pair(rows)
        assert all(score(row,good) > 1e-11 for row in w)
        assert any(score(row,bad) < -1e-11 for row in w)
        print('same two replies, maximum bad chord',float(max(abs(bad-1))))


def proof():
    src = (ROOT/'Heron.lean').read_text()
    frozen, key = extract_locked_skeleton(src)
    assert key == 'e5d2de96780abc0e31b1109a931d9daf7f4cde538c49710b819808d0207c282d'
    assert frozen.count('<PROOF_SLOT:') == 8
    bad = src.replace('a+b+c < 7*n', 'a+b+c < 6*n')
    assert bad != src and not verify_repair_preserves_lock(frozen, bad)[0]
    result = certify_lean_source(src, original_locked_source=frozen)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Heron.") == 8 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


def ledger():
    from hashlib import sha256
    raw = (ROOT/'heron_stop.json').read_bytes()
    assert sha256(raw).hexdigest() == '961134ea44e9ddcfa7f4f31f22f36d91e2e440e3989e53f7892c653ba4c96629'
    notes = json.loads(raw)
    rows = notes['completed_sessions']
    assert len(rows) == 9 and all(t[2] == 15 for t in rows)
    assert notes['stopped']['delivered'] == 512 and notes['graded'] == 0
    assert [sum(t[3][i] for t in rows) for i in range(7)] == [757,757,344,345,344,1443,3456]
    print('nine complete cost rows, zero grades')


if __name__ == '__main__':
    assert __debug__
    ledger()
    arithmetic()
    proof()
