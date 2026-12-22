"""Retrospective identification check using the preserved register packet.

FRAME: readout
OFF-FRAME: exact rational recovery of mixed vector measurements
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error thimble_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize a reusable measurement update by replaying partial histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: mathematical sensor and software decoders, no hardware claim
"""
from fractions import Fraction
from itertools import permutations
import json

from audit_thimble import ROOT, KIND, DIRECT, digest, open_record
from thimble import programs
from climb_proof import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock


def succeeds(rows, rule):
    # Closed-form two-row path. No call to the general register interpreter.
    mode, (f, t), (h, r, s), (j, u, v) = rule
    (a, c), (b, d) = [list(map(Fraction, row)) for row in rows]
    if not a:
        a, b, c, d = b, a, d, c
    if not f:
        return False
    if b and mode & 1:
        # The second row has to become e2. It cannot lose its first
        # entry later because its last update is a nonzero rescaling.
        left, right = h*a**r*b**s, j*a**u*b**v
        b, d = left*b+right*a, left*d+right*c
    if b or not d or f*d**(t+1) != 1:
        return False
    a, c = f*a**(t+1), f*a**t*c
    if c and mode & 2:
        left, right = h*d**r*c**s, j*d**u*c**v
        a, c = left*a, left*c+right*d
    return a == 1 and c == 0


def identify():
    raw = (ROOT/'thimble.holo').read_bytes()
    data = open_record(raw, '9a89dc728dceccb8fd2aab591e7a4dd7dfd46b57562021f2658578e189101563', KIND)
    receipt = (ROOT/'thimble_ledger.json').read_bytes()
    assert digest(receipt) == 'ccd173d56d37a647131c8223ec6611c184e9cdef1f50ba1b3cea03f0454ea184'
    history = json.loads(receipt)
    assert history['program'] == digest(raw)
    for logs in history['panels'].values():
        for item in logs:
            assert item['full'] == item['short'] == item['direct'] and item['full']['exact']
    memory = data['memory']
    pair = [memory[5], memory[8]]
    assert pair == [[-3, 2], [-5, 4]]
    third = data['history'][2]
    assert all([-a, b] in third['commands'] for a, b in pair)
    assert all(9*a+16*b > 0 for a, b in pair)
    library = list(programs(True))
    assert len(set(library)) == len(library) == 32076
    assert [rule for rule in library if succeeds(pair, rule)] == [DIRECT]
    live = [rule for rule in library if all(succeeds([memory[i], memory[j]], rule)
                                           for i, j in data['live'])]
    assert live == [DIRECT, (3, (1, -1), (1, 1, 0), (-1, 0, 1)),
                    (3, (1, -1), (-1, 1, 0), (1, 0, 1))]
    reverse = [memory[2], memory[3]]
    assert [p for p in live if succeeds(reverse, p)] == [DIRECT]
    scores = [sum(succeeds(pair, p) for pair in permutations(memory, 2)) for p in live]
    assert scores == [90, 40, 24]
    print('ordered pair scores', scores, 'one pair identifies the rule')


def proof():
    src = (ROOT/'Thimble.lean').read_text()
    lock, key = extract_locked_skeleton(src)
    assert key == '0f83f2e6a9388f8f5ace499d0a4a45233adbdbd75ed0bc0a62654981a0093e72'
    assert lock.count('<PROOF_SLOT:') == 4
    bad = src.replace('r = 0 \u2227 s = 0', 'r = 1 \u2227 s = 0')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Thimble.") == 4 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


if __name__ == '__main__':
    assert __debug__
    identify()
    proof()
