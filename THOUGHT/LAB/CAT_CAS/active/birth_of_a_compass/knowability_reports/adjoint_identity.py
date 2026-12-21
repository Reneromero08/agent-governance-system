"""Post-census symbolic proof and an explicit blind spot of shallow testing.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_adjoint.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning reproducible instruments from action identities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
import json
import sys
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

from audit_adjoint import deploy, previous, ep, Q

# In command order. U and V are unitaries, H and K are Hermitian.
EXPAND = {
    'J': ['U', 'V', 'H', 'K'],
    'L': ['UV', 'Uv', 'H', 'K'],
    'R': ['UH', 'VK', 'Uh', 'Vk'],
}
STAR = {'U': 'UU', 'V': 'VVV', 'H': 'H', 'K': 'K'}


def normal(expression):
    sums = defaultdict(Fraction)
    for word, coefficient in expression:
        sign = (-1)**sum(t.islower() for t in word)
        key = word.upper()
        while 'UUU' in key or 'VVVV' in key:
            key = key.replace('UUU', '').replace('VVVV', '')
        sums[key] += sign*Fraction(coefficient)
    return {k: v for k, v in sums.items() if v}


def proof(name, programs):
    generators = EXPAND[name]
    proven = ''
    for i, terms in enumerate(generators):
        k = str(i)
        if k not in programs:
            continue
        target = normal((STAR[t.upper()], -1 if t.islower() else 1) for t in terms)
        expanded = normal((''.join(p), value) for word, value in programs[k].items()
                          for p in product(*(generators[int(a)] for a in word)))
        if target == expanded:
            proven += k
    return proven


def main():
    rows = [json.loads(line) for line in Path(__file__).with_name('adjoint_stream.jsonl').read_text().splitlines()]
    final = {}
    for row in rows:
        if row.get('training'):
            name, n = row['name'], row['n']
            proven = proof(name, row['rules'])
            print(name, n, 'symbolic identities', proven or 'none')
            if n == 9:
                assert proven == '0123'
                final[name] = row['rules']
    # A fresh counterexample inside J. Source returns after four copies of V.
    ring = [[(int(i == (j+1) % 4), 0) for j in range(4)] for i in range(4)]
    ident = ep.identity(4)
    w = ep.Plant([ident, ring, ident, ident], None)
    rules = {k: {p: Q(Fraction(t).numerator, Fraction(t).denominator)
                 for p, t in recipe.items()} for k, recipe in final['J'].items()}
    live, broad = deploy(w, rules), previous(w, 'broad')
    assert live['status'] == 'exact' and live['laws'] == '0123'
    assert broad['status'] == 'wrong' and broad['witness'] == '1111'
    print('four-cycle', live, broad)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] == ['check']
    main()
