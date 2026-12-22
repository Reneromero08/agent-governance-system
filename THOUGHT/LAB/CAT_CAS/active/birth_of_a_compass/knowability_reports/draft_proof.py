"""Verify the cost obstruction independently of the fitted queue.

FRAME: readout
OFF-FRAME: lossless byte retrieval by batched prefix verification
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error draft_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn an experimental search program from its own rejected branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline byte-stream verification, no inference speed or hardware claim
"""
from fractions import Fraction as F
from collections import Counter

from audit_draft import ROOT, receipt
from climb_proof import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock


def greedy(paths, k, deep=False):
    mass = Counter(p[:i] for p in paths for i in range(1, len(p)+1))
    return sorted(mass, key=lambda p: (-mass[p], p if deep else (len(p), p)))[:k]


def costs(paths, first, k, deep=False):
    bills = []
    for p in paths:
        prefix = b''
        bill = 0
        while len(prefix) < len(p):
            futures = [s[len(prefix):] for s in paths if s.startswith(prefix)]
            nodes = greedy(futures, k, deep) if prefix else first
            assert 1 <= len(nodes) <= k and all(len(q) == 1 or q[:-1] in nodes for q in nodes)
            raw, depth = receipt(p[len(prefix):], nodes)
            assert len(raw) == min(len(p)-len(prefix), 1+depth)
            prefix += raw
            bill += 1
        assert prefix == p
        bills.append(bill)
    return bills


def verify():
    k = 16
    paths = [b'A'+b'0'*(k+1)]*3+[b'B'+b*(k+1) for b in (b'0', b'1')]
    mass = greedy(paths, k)
    assert all(p.startswith(b'A') for p in mass)
    usual = costs(paths, mass, k)
    alternative = costs(paths, [b'B'], k)
    best_followup = costs(paths, mass, k, True)
    assert usual == [2, 2, 2, 3, 3] and alternative == [2]*5
    assert best_followup == [2, 2, 2, 2, 3]
    print('expected calls', F(sum(usual), 5), F(sum(best_followup), 5), F(sum(alternative), 5))


def proof():
    src = (ROOT/'Draft.lean').read_text()
    lock, key = extract_locked_skeleton(src)
    assert key == '1717fc2176592230c814c743489e0eaa45f24d75be9ae183306303c38b071e5a'
    assert lock.count('<PROOF_SLOT:') == 4
    bad = src.replace('3*2+2+2', '3*3+2+2')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Draft.") == 4 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


if __name__ == '__main__':
    assert __debug__
    verify()
    proof()
