"""Independent post-score identity between the two learned representations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_energy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving primitive actions and a closure test from measured operator identities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
from fractions import Fraction
import json
import sys
from sympy import Matrix, eye, zeros
from audit_energy import HERE, LETTERS


def check(name, record):
    s = record['energy']
    assert Fraction(s['']) == 4 and all(len(k) in (0, 2) for k in s)
    c = Matrix([[Fraction(s.get(i+j, 0)) for j in LETTERS] for i in LETTERS])
    d = Matrix([[Fraction(p.get(i, 0)) for i in LETTERS] for p, _ in record['directions']])
    assert all(p == q for p, q in record['directions'])
    assert d.rank() == c.rank() == 2 and c == c.T and c*c == c
    assert d.T*(d*d.T).inv()*d == c
    # Independently check the coefficient space killed by the long terms.
    rules = record['rules']
    long_words = sorted({w for terms in rules.values() for w in terms if len(w) > 1})
    high = Matrix([[Fraction(rules[i].get(w, 0)) for i in LETTERS] for w in long_words])
    assert high.rank() == 2 and high*c == zeros(len(long_words), 4)
    print(name, 'short directions', d.tolist(), 'complement', (eye(4)-c).tolist())


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] == ['check']
    with (HERE/'energy_stream.jsonl').open() as stream:
        bank = json.loads(next(stream))
    assert set(bank) == {'L', 'R'}
    for key, row in bank.items():
        check(key, row)
    # Counterexample outside the family to inferring self-adjointness from S alone.
    a = (1, 1, 1j, 0)
    assert sum(x.conjugate()*x for x in a) == 4+a[2]**2+a[3]**2 == 3
    assert a[2].conjugate() != a[2]
