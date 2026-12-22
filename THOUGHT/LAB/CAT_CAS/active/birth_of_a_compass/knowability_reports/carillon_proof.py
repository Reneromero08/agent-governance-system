"""Reconstruct an invisible rank-one change at each transition and check Lean lemmas.

FRAME: readout
OFF-FRAME: rational vector measurements through calibrated mixtures
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error carillon_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn an inferred measurement code into successive new inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software readout on archive-derived matrices
"""
import json

import numpy as np
from sympy import ZZ
from sympy.polys.matrices import DomainMatrix

from audit_carillon import KIND, ROOT, digest, open_record, pack
from carillon import exact, WIDTH
from carillon_measure import archive, N, BLOCKS
from climb_proof import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock


def check_lean():
    src = (ROOT/'Carillon.lean').read_text()
    lock, key = extract_locked_skeleton(src)
    assert key == '4f22a1d97a15bebcd9f6a0e38d65cce8b5b4df908835520cc79d1deb49516bef'
    assert lock.count('<PROOF_SLOT:') == 3
    bad = src.replace('q \u2265 (2*d+1)*h', 'q \u2265 (2*d+2)*h')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Carillon.") == 3 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


def witnesses(device, record, blob):
    assert digest(blob) == record['archive']
    target = np.frombuffer(blob[:N*N], dtype=np.uint8).reshape(N, N).astype(np.int64)-128
    target = target.astype(object)
    x = np.eye(N, WIDTH, dtype=object)
    inputs, commands = [], []
    for event in record['log']:
        inputs.append(x)
        batch = []
        start = 0
        for design, entry in zip(device['designs'], event['parts'], strict=True):
            launch = np.array(design['launches'], dtype=object)
            end = start+launch.shape[1]
            sent = x[:, start:end] @ launch.T
            assert digest(pack(sent.tolist())) == entry['commands']
            batch.append(sent)
            start = end
        assert start == WIDTH
        commands.append(np.column_stack(batch))
        x = target @ x
        assert digest(pack(x.tolist())) == event['next']
    assert len(inputs) == BLOCKS
    all_x = np.column_stack(inputs)
    pivots = record['pivots']
    assert len(set(pivots)) == len(pivots) == WIDTH*BLOCKS
    # Solve C^t U = [e_8, e_16, ...]. U^t/den gives the seven functionals
    # on these pivot coordinates. Everything here is integer arithmetic.
    minor = DomainMatrix.from_list(all_x[pivots, :].T.tolist(), ZZ)
    unit = np.eye(WIDTH*BLOCKS, dtype=object)[:, WIDTH::WIDTH]
    numer, den = minor.solve_den(DomainMatrix.from_list(unit.tolist(), ZZ), method='rref')
    rows = np.zeros((BLOCKS-1, N), dtype=object)
    rows[:, pivots] = np.array(numer.to_list(), dtype=object).T
    assert den and np.array_equal(rows @ all_x, unit.T*int(den))
    for j, row in enumerate(rows, 1):
        # T' = T + e_0 row / den. Only output coordinate zero can change.
        older = np.column_stack(commands[:j])
        assert np.all(row @ older == 0)
        assert row @ inputs[j][:, 0] == int(den)
    assert len(rows) == record['transitions']
    return len(rows)


def check_archive():
    raw = (ROOT/'carillon.holo').read_bytes()
    panels = open_record(raw, '1a0a604f5c9484cc95ff4ca3477ddf24890e12a851abbba96334544c1f375634', KIND)['panels']
    data = (ROOT/'carillon_ledger.json').read_bytes()
    assert digest(data) == 'a79a7a71b22301daee07aceb3317cf7df37df57e58c4796a6184b636f7640bf3'
    ledger = json.loads(data)
    source, paths = archive(6021120)
    assert ledger['design'] == digest(raw) and ledger['archive'] == digest(source) and paths == ledger['paths']
    cal = panels['control'][0]['calibration']
    assert all(row[1:] == [1, i] for i, row in enumerate(cal, 1))
    for d in range(1, WIDTH+1):
        exact(cal, [(0, 0, i) for i in range(d)], 2*d+1)
    pos = total = 0
    for name in ('control', 'carillon-three-6610', 'carillon-four-6620'):
        for device, record in zip(panels[name], ledger['panels'][name], strict=True):
            end = pos+(device['k']+1)*N*N
            total += witnesses(device, record, source[pos:end])
            pos = end
    assert pos == len(source) and total == 49
    print('6600 power designs exact for widths 1 to 8, verified', total, 'rank-one changes')


if __name__ == '__main__':
    assert __debug__
    check_archive()
    check_lean()
