"""Post-score lower bounds on raw representations and reconstruction from sealed evidence.

FRAME: readout
OFF-FRAME: offline choice among guarded four-bit edits on isolated NativeEigenCore instances
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error fresco_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, reuse discovered interventions to learn enough for decisions after disconnection
BRANCH_STATUS: OPEN
OFF_MOONSHOT: Gaussian contexts and simulated rounding, no trained performance claim
"""
from fractions import Fraction as F
import json

import numpy as np
from scipy.linalg import qr

from audit_graft import ROOT, open_record, digest
from climb_proof import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock


def inverse_bound(matrix):
    # Left half becomes I. Right half is the exact inverse over rationals.
    m = len(matrix)
    rows = [row+[F(i == j) for j in range(m)] for i, row in enumerate(matrix)]
    for j in range(m):
        pivot = next(i for i in range(j, m) if rows[i][j])
        rows[pivot], rows[j] = rows[j], rows[pivot]
        rows[j] = [a/rows[j][j] for a in rows[j]]
        for i in range(m):
            if i != j:
                rows[i] = [a-rows[i][j]*b for a,b in zip(rows[i], rows[j], strict=True)]
    for i in range(m):
        assert rows[i][:m] == [int(i == j) for j in range(m)]
    return max(sum(map(abs, row[m:])) for row in rows)


def obstruction(truth, program, rank):
    # Find a complete unmeasured rectangle. Center *inside* this rectangle
    # so the solver may memorize even arbitrary exceptions on queried cells.
    measured = {(i,j) for i,j,v in program['history']}
    rows = [i for i in range(32) if sum((i,j) in measured for j in range(32)) < 16]
    cols = [j for j in range(32) if all((i,j) not in measured for i in rows)]
    z = np.array(truth)[np.ix_(rows, cols)]
    a = z[1:,1:]+z[0,0]-z[1:,:1]-z[:1,1:]
    m = rank+1
    ci = qr(a, pivoting=True, mode='economic')[2][:m]
    ri = qr(a[:,ci].T, pivoting=True, mode='economic')[2][:m]
    I = [rows[0]]+[rows[i+1] for i in ri]
    J = [cols[0]]+[cols[j+1] for j in ci]
    assert all((i,j) not in measured for i in I for j in J)
    scale = max(abs(F(v)) for row in truth for v in row)
    def entry(i,j):
        return F(truth[i][j])/scale
    block = [[entry(i,j)-entry(i,J[0])-entry(I[0],j)+entry(I[0],J[0])
              for j in J[1:]] for i in I[1:]]
    # A uniform entry error eps induces at most 4*m*eps in infinity operator norm.
    bound = 1/(4*m*inverse_bound(block))
    # Also rule out *any* linear/quadratic change of coordinate at one rank less.
    # A common vector in the kernel of the transformed columns would give a
    # dependence in the concatenation of the linear and squared columns.
    n = len(program['left'])
    y = z/float(scale)
    def contrast(t):
        return t[1:,1:]+t[0,0]-t[1:,:1]-t[:1,1:]
    first, second = contrast(y), contrast(y*y)
    picks = []
    for _ in range(n):
        def quality(idx):
            sel = picks+[idx]
            return np.linalg.svd(np.hstack((first[:,sel], second[:,sel])), compute_uv=False)[-1]
        picks.append(max((i for i in range(first.shape[1]) if i not in picks), key=quality))
    all_cols = np.hstack((first[:,picks], second[:,picks]))
    pivots = qr(all_cols.T, pivoting=True, mode='economic')[2][:2*n]
    u = [rows[i+1] for i in pivots]
    v = [cols[j+1] for j in picks]
    matrix = [[entry(i,j)**p-entry(i,cols[0])**p-entry(rows[0],j)**p+entry(rows[0],cols[0])**p
               for p in (1,2) for j in v] for i in u]
    eps = F(1, 1000000)
    risk = inverse_bound(matrix)*4*n*eps*(3+eps)
    return bound, risk, I, J, [rows[0]]+u, [cols[0]]+v


def replay():
    pin = 'c45b37a4a9e40f22a54ad133b1f307c1695103f51d37b8092b65e1cc6eead259'
    frozen = open_record((ROOT/'fresco.holo').read_bytes(), pin, 'compass.fresco.v1')
    raw = (ROOT/'fresco_decisions.json').read_bytes()
    assert digest(raw) == frozen['decisions']
    data = (ROOT/'fresco_test.json').read_bytes()
    assert digest(data) == '8a1cf1025a943c6b91e3ce4bff088d8b74c68c216db8b7a2f2d8c03a8b44ff02'
    grades = json.loads(data)
    assert grades['seal'] == pin
    tests = {c['seed']:c for family in grades['families'].values() for c in family}
    assert len(tests) == len(frozen['instruments']) == 16
    margins, errors, offsets, risks, bounds = [], [], [], [], []
    calls = unseen = targets = changes = pivot_misses = 0
    for instrument in frozen['instruments']:
        case, p = tests[instrument['seed']], instrument['program']
        seed = case['seed']
        rms = (seed//100)%2 == 0
        r = len(p['left'])
        assert r == len(p['right']) == p['estimated_rank'] == 2*(1+seed%2)
        truth = np.array(case['truth'])
        obs = {(i,j):w for i,j,w in p['history']}
        assert len(obs) == len(p['history']) <= 365
        assert all(truth[i,j] == w for (i,j),w in obs.items())
        calls += len(obs)
        # Independently reconstruct using a square solve, with no pasted exceptions.
        a = p['coefficient']
        assert rms == (a is not None)
        if rms:
            offsets.append(abs(a/2/case['original']-1))
        def read(i,j):
            z = obs[int(i),int(j)]
            return z if a is None else z*(z+a)
        def delta(i,j):
            return read(i,j)-read(i,0)-read(0,j)+read(0,0)
        left, right = p['left'], p['right']
        mat = np.array([[delta(i,j) for j in right] for i in left])
        rows = np.array([[delta(i,j) for j in range(32)] for i in left])
        cols = np.array([[delta(i,j) for j in right] for i in range(32)])
        grid = np.array([[read(i,0)+read(0,j)-read(0,0) for j in range(32)] for i in range(32)])
        pred = grid+cols@np.linalg.solve(mat, rows)
        if rms:
            assert np.min(truth)+a/2 > 0
            pred = np.sqrt(pred+(a/2)**2)-a/2
        errors.append(float(np.max(abs(pred-truth))/np.max(abs(truth))))
        bound, risk, *coordinates = obstruction(case['truth'], p, r if rms else r-1)
        assert bound > F(1,10**6) and risk < 1
        risks.append(float(risk))
        if rms:
            bounds.append(float(bound))
        print(seed, 'raw bound', float(bound), 'quadratic risk', float(risk), coordinates)
        rng = np.random.default_rng(seed+40000)
        pairs = np.sort([rng.choice(1024, size=2, replace=False) for _ in range(512)], axis=1)
        a0, b0 = pairs.T
        expected, predicted = abs(truth.ravel()), abs(pred.ravel())
        winner = int(np.argmin(expected))
        assert winner == int(np.argmin(predicted)) == case['target']
        targets += int(divmod(winner, 32) not in obs)
        assert np.array_equal(expected[a0] <= expected[b0], predicted[a0] <= predicted[b0])
        margins.append(float(min(abs(expected[a0]-expected[b0]))))
        unseen += sum(all(divmod(int(k),32) not in obs for k in pair) for pair in pairs)
        results = case['results']
        assert all(results[key]['passed'] for key in ('live','pencil','bypass'))
        assert case['signal'] and not results['drop']['passed']
        changes += len(results['drop']['wrong'])
        pivot_misses += int(results['drop']['winner'] != winner)
    print('max direct error', max(errors), 'max offset error', max(offsets), 'min gap', min(margins))
    print('min raw bound at same rank on RMS', min(bounds), 'maximum risk', max(risks))
    print('calls, unseen pairs, unseen winners, pivot losses', calls, unseen, targets, changes, pivot_misses)
    assert max(errors) < 1e-6 and (calls, unseen, targets, changes, pivot_misses) == (3900,4821,13,197,12)


def proof():
    src = (ROOT/'Fresco.lean').read_text()
    lock, key = extract_locked_skeleton(src)
    assert key == '0d5ecad55b1d5bd737c87a1a2ff3390fa776724f2f952b8b3fcf7cc93e4f056a'
    assert lock.count('<PROOF_SLOT:') == 4
    bad = src.replace('p = 2*c*q', 'p = 3*c*q')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Fresco.") == 4 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


if __name__ == '__main__':
    assert __debug__
    replay()
    proof()
