"""Reconstruct the two-vector certificates and check their algebra with Lean.

FRAME: readout
OFF-FRAME: balanced optical contrast on paired holomorphic form predictions
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error octant_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, transfer a learned elimination update to experimental design
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software comparisons on certified complex disks
"""
from fractions import Fraction as F
from itertools import product
import json

from audit_graft import ROOT, digest, open_record
from climb_proof import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock


def verify():
    raw = (ROOT/'octant_feedback.json').read_bytes()
    assert digest(raw) == '703d796c34c37bb6d733b24e7150c50d32ee025109a7acd13333195ccfb0631e'
    data = open_record((ROOT/'octant.holo').read_bytes(),
                       '9bb69103e9262c54f1e0e147dd82fb30ac46a5170c4088e2ab5392c14b5413ca',
                       'compass.octant.v1')
    for proof, panel in zip(json.loads(raw), data['forecasts'], strict=True):
        assert proof['d'] == panel['d'] and panel['base']['tree'] == panel['live']['tree']
        # Invert the three calibration readings independently.
        points = [((a+c-b)//2, (a+b-c)//2, (b+c-a)//2) for a, b, c in panel['readings']]
        constraints = []
        for node in proof['log']:
            if not node['forced']:
                continue
            l, r, _ = node['split']
            kids = [[v['split'] for v in proof['log'] if v['mask'] == m
                     and v['depth'] == node['depth']-1] for m in (l, r)]
            actual = [(w['left'], w['right'], w['flip']) for w in node['certificates']]
            assert actual and actual == list(product(*kids, (1, -1)))
            for witness in node['certificates']:
                assert not witness['shared'] and len(witness['ids']) == 2
                values = []
                for name, s in [('left', 1), ('right', witness['flip'])]:
                    a, b, n = witness[name]
                    den = 2*(10**30+panel['e']*n)
                    for i, x in enumerate(points):
                        for j, y in enumerate(points):
                            if a & (1 << i) and b & (1 << j):
                                values.append([F(s*n*(u-v), den) for u, v in zip(x, y, strict=True)])
                alpha, beta = map(F, witness['weights'])
                assert alpha+beta == 1 and min(alpha, beta) >= 0
                x, y = [values[i] for i in witness['ids']]
                norm = sum((alpha*u+beta*v)**2 for u, v in zip(x, y, strict=True))
                assert norm <= 1
                constraints.append(norm)
        print(panel['d'], len(constraints), 'largest squared norm', float(max(constraints)))


def proof():
    src = (ROOT/'Octant.lean').read_text()
    lock, key = extract_locked_skeleton(src)
    assert key == 'bb73c6e20622e7c4ed5b926e7b854691a06416f8ad3cc24e726e1476b9e39cbe'
    assert lock.count('<PROOF_SLOT:') == 3
    bad = src.replace('s+t = 1', 's+t = 2')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Octant.") == 3 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


if __name__ == '__main__':
    assert __debug__
    verify()
    proof()
