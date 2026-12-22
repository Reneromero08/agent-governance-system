"""Exact integer census by cyclic count polynomials and explicit permutations.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B selection_check.py
"""
from itertools import product
from math import comb
from fractions import Fraction
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json

assert __debug__
data = json.loads(Path(__file__).with_name('selection.json').read_text())


def vectors(total, width):
    if width == 1:
        yield total
        return
    for n in range(total+1):
        for vector in vectors(total-n, width-1):
            yield n + 16*vector


def census():
    # Coefficients are below 16, so integer multiplication followed
    # by reduction modulo 16^12-1 evaluates cyclic convolution exactly.
    # This time put phase zero in the message, not in the record.
    passed = defaultdict(set)
    weak = set()
    modulus = 16**12-1
    for q in (2, 3, 4, 6):
        m = 12//q
        polynomials = []
        for mask in range(1, 4096):
            if mask.bit_count() != m:
                continue
            ix = [i for i in range(12) if (mask>>i)&1]
            t = next(j for j in range(1, 13) if len({j*i%12 for i in ix}) == 1)
            polynomials.append((sum(16**i for i in ix), t))
        for x in vectors(q-1, 12):
            coeff = x+1
            support = [i for i in range(12) if (coeff>>(4*i)) & 15]
            if len(support) < 2:
                continue
            for a, t in polynomials:
                sig = (a*coeff)%modulus
                weak.add(sig)
                if any(t*i%12 for i in support):
                    passed[sig].add((m, t))
    def expand(x):
        return b''.join(bytes([i])*((x>>(4*i))&15) for i in range(12))
    laws = {expand(s): a for s, a in passed.items()}
    assert len(laws) == len(passed)
    double = sum(len({m for m, _ in choices}) > 1 for choices in laws.values())
    n = comb(23, 11)
    groups = dict(one_size=len(laws)-double, multiple_sizes=double,
                  no_moving_product=n-len(weak), return_scalar_only=len(weak)-len(laws))
    count = Counter()
    sha = sha256()
    for k, choices in sorted(laws.items()):
        for m, t in sorted(choices):
            count[f'{m}/{t}'] += 1
            sha.update(k+bytes((m, t)))
    assert data['census'] == dict(total=n, passed=len(laws), classes=groups,
                                  by_size_period=count, digest=sha.hexdigest())
    assert data['tests'] == dict(examples=len(count), identity=False, incommensurate=False,
                                  complete=[list(x) for x in sorted(laws[bytes(range(12))])])
    print('Count-polynomial census matched all', len(laws), 'survivors and the full size/period digest.')


def storage():
    for n, row in zip(range(1, 6), data['history'], strict=True):
        words = list(product((0, 1), repeat=n))
        states = list(product((0, 1), words, (0, 1)))
        def advance(x):
            flag, w, msg = x
            return (1-flag, w[1:]+w[:1] if flag else w, msg)
        assert {advance(x) for x in states} == set(states)
        for word in words:
            x = 0, word, 0
            for bit in word:
                x = advance(x)
                assert x[0] and x[1][0] == bit
                x = advance(x)
            assert x == (0, word, 0)
        n0 = sum(f == 0 for f, _, _ in states)
        assert row == dict(binary_events=n, histories=len(words), minimum_at_return=n0,
                           minimum_with_away=len(states), fits_at_return=n0 <= 12,
                           fits_with_away=len(states) <= 12)


def geometry():
    g = data['geometry']
    assert g['verified_ticks'] == 36
    for name in ('residue', 'carry'):
        h = g['frames'][name]
        step = g['moves'][name]
        def rule(a, b):
            return (1-a, (b+(a if name == 'carry' else 2))%3)
        for a, b in product(range(2), range(3)):
            x, y = rule(a, b)
            assert step[3*a+b] == 3*x+y
            assert rule(x, y) == (a, (b+1)%3)
        s = 0
        for i in range(37):
            assert list(divmod(s, 3)) == h['labels'][i%6]
            s = step[s]
        # Independent control branches are distinct shift permutations.
        rank = len({rule(a, 0)[1] for a in (0, 1)})
        assert rank == h['operator_rank']
        assert h['output_eigenvalues'] == ([0, 1] if rank == 1 else [.5, .5])
    mean = Fraction(4, 6)
    err = 2*((-1-mean)**2+5*(1-mean)**2)
    assert g['symmetry_residual_squared'] == str(err)
    assert g['biased_one_tick'] == [float(Fraction(1, 2)-Fraction(1, 10)), 0]
    print('Binary storage counts, return maps, ranks and symmetry witness matched.')


if __name__ == '__main__':
    census()
    storage()
    geometry()
