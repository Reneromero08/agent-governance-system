"""Connect the five Lean identities to the counterexamples and retained histories.

FRAME: readout
OFF-FRAME: sign measurements with a bounded analog input
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error vernier_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize a recursive experiment generator from rejected controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact normalized signals in software, no hardware claim
"""
import json
from fractions import Fraction

from audit_vernier import ROOT, KIND, digest, open_record, direct, pack
from vernier import caps, veto, row
from climb_proof import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock


def verify():
    packet = (ROOT/'vernier.holo').read_bytes()
    data = open_record(packet, '98a0be6c4a51887222a8550fb037c1b9805f0137b8b7fc15a9cd724863da7da9', KIND)
    raw = (ROOT/'vernier_ledger.json').read_bytes()
    assert digest(raw) == 'fd129286a23986726306e1d8d415146755b30568254a1c1899584f46a244c27b'
    ledger = json.loads(raw)
    assert ledger['program'] == digest(packet)
    full = data['full']
    # g*(c+d)-m*(bc-ad) in the twenty-column basis.
    assert full['rule'] == [int(i in (3, 4, 15))-int(i == 13) for i in range(20)]
    assert full['survivors'] == 1 and len(full['errors']) == 9
    # A single comparison tree exposes all endpoints required to simulate
    # these calibration states. Some intervals use counterfactual signs.
    t = Fraction(9, 25)
    lo, hi = (0, 1), (1, 0)
    seen = {lo, hi}
    for _ in range(3):
        menu = direct(lo+hi, 1)
        seen.update((v, u) for u, v in menu)
        key = lambda r: Fraction(r[0], sum(r))
        assert all(key(r) != t for r in seen)
        lo = max((r for r in seen if key(r) < t), key=key)
        hi = min((r for r in seen if key(r) > t), key=key)
    for correction in full['errors']:
        a, b, c, d, g, m, answer = correction['example']
        assert (a, b) in seen and (c, d) in seen and g == 1
        cone = a, b, c, d
        assert answer == int(not veto(cone, g, row(cone, m, 1)))
    # On the thinned interval the direct primitive 5x-3y is safe.
    # All integer combinations have a first coefficient divisible
    # by three. For this
    # threshold the smallest possible multiple is three, already unsafe.
    sparse = (1, 3, 2, 3)
    assert (5, 3) in direct(sparse, 1) and veto(sparse, 1, (15, 9))
    assert veto(sparse, 1, row(sparse, 2, 1))
    counts = []
    for name, logs in ledger['panels'].items():
        rounds = 0
        for log in logs:
            assert log['status'] == 'identified'
            x, y, g = log['x'], log['y'], log['g']
            state = (0, 1, 1, 0)
            for j, batch in enumerate(log['batches']):
                rounds += 1
                assert tuple(batch['state']) == state
                a, b, c, d = state
                assert b*c-a*d == 1
                assert caps(full['rule'], state, g) == (g*(c+d), g*(a+b))
                commands = direct(state, g)
                assert digest(pack(commands)) == batch['menu']
                signs = [(u*x > v*y)-(u*x < v*y) for u, v in commands]
                assert digest(pack(signs)) == batch['signs']
                assert (0 in signs) == (j+1 == len(log['batches']))
                ends = sorted([(a, b), (c, d)]+[(v, u) for u, v in commands],
                              key=lambda r: Fraction(r[0], sum(r)))
                for (i, k), (r, s) in zip(ends, ends[1:]):
                    assert k*r-i*s == 1
                if 0 not in signs:
                    [state] = [l+r for l, r in zip(ends, ends[1:])
                               if l[0]*y < l[1]*x and r[0]*y > r[1]*x]
            assert list(reversed(commands[signs.index(0)])) == log['answer']
        counts.append(rounds)
        print(name, rounds, 'menus with identical determinant-free limits')
    assert sum(counts) == 229


def proof():
    src = (ROOT/'Vernier.lean').read_text()
    lock, key = extract_locked_skeleton(src)
    assert key == '91bca9e7e5a7d2e52d98d88b8405846e28e400c7c7a6803319d81802c1cdbbcd'
    assert lock.count('<PROOF_SLOT:') == 5
    bad = src.replace('b*c-a*d = 1', 'b*c-a*d = 2')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Vernier.") == 5 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


if __name__ == '__main__':
    assert __debug__
    verify()
    proof()
