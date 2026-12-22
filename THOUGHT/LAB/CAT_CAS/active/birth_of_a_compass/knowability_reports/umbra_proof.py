"""Exact certificates for the squarefree example and the protocol lemmas.

FRAME: readout
OFF-FRAME: normalized energy of coherent polynomial filters on the visible theta return
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error umbra_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, can a measured value become necessary to construct a later distinction?
BRANCH_STATUS: OPEN
OFF_MOONSHOT: mathematical oracle with relative readout after filtering, no physical amplification claim
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, prod
from pathlib import Path

from audit_graft import pack, digest, open_record, transition, envelope
from climb_proof import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock


def alphabet(primes):
    # Nontrivial local exponents give primitive factors. Odd total
    # exponent makes the character odd. A zero exponent omits that prime.
    assert all(p > 2 and all(p % i for i in range(2, p)) for p in primes)
    q = prod(primes)
    gains = set()
    for indices in product(*(range(p-1) for p in primes)):
        if sum(indices) % 2:
            f = prod(p for i, p in zip(indices, primes, strict=True) if i)
            gains.add(F(f, q))
    assert gains == {F(f, q) for f in range(2, q+1) if q % f == 0}
    return sorted(gains)


def vanish(s):
    # Coefficients of the monic product in ascending order.
    v = [F(1)]
    for a in s:
        v = [u-a*w for u, w in zip([0]+v, v+[0], strict=True)]
    return v


def at(p, x):
    v = F(0)
    for c in reversed(p):
        v = v*x+c
    return v


def inherited():
    import thimble
    assert digest(Path(thimble.__file__).read_bytes()) == (
        '8ad9e63fe8bd8ea5ade34ef08c8b23ef7168dad02a7c11a7e39cebc2ce75d92c')
    raw = Path(__file__).with_name('thimble.holo').read_bytes()
    state = open_record(raw, '9a89dc728dceccb8fd2aab591e7a4dd7dfd46b57562021f2658578e189101563',
                        'compass.thimble.v1')['full']
    # Drop the installation and retain the published failed examples.
    old = [item['inputs'] for item in state['corrections']]
    cold = next(rule for rule in thimble.programs(True)
                if all(thimble.hit(rule, rows) for rows in old))
    assert pack(cold) == pack(state['winner'])
    print('recompiled from', len(old), 'old failures', cold)
    return thimble.execute, state['winner']


def restore(roots, execute, rule):
    if roots:
        # Impose zero response on known gains, highest coefficient one.
        matrix = [[a**j for j in range(len(roots)+1)] for a in roots]
        reduced = execute(rule, matrix)
        p = [-row[-1] for row in reduced]+[F(1)]
    else:
        p = [F(1)]
    scale = lambda a: [a.numerator, a.denominator]
    obj = dict(roots=[scale(a) for a in roots], coefficients=[scale(a) for a in p])
    kind = 'compass.umbra.v1'
    data = envelope(kind, obj, [transition({}, obj, 'project', 0)], 'freeze before next ratio')
    actual = open_record(data, digest(data), kind)
    assert pack(actual) == pack(obj)
    return [F(*row) for row in actual['coefficients']]


def verify():
    gains = alphabet([3, 5, 7, 11])
    r, n = 4, len(gains)
    spacing = min(b-a for a, b in zip(gains, gains[1:]))
    assert (n, spacing) == (15, F(2, 1155))
    tol = spacing/8
    b = spacing**r/(r+1)
    e = spacing*b*b/64
    assert 0 < e < 1 and e/(1-e) < tol*b*b
    assert n > r*2+r-1 and n >= r+2
    # Every r+1 point Lagrange denominator is at least spacing**r.
    # Products attaining the lower bound are allowed.
    for s in combinations(gains, r+1):
        assert all(prod(abs(x-y) for y in s if x != y) >= spacing**r for x in s)
    count = 0
    for s in combinations(gains, r):
        p = vanish(s)
        responses = [abs(at(p, x)) for x in gains]
        assert max(responses) <= 1
        assert all(y == 0 if x in s else y >= spacing**r
                   for x, y in zip(gains, responses, strict=True))
        count += 1
    assert count == comb(n, r) == 1365
    print('alphabet', n, 'degree', r, 'bank', count)
    print('energy ratio', e, 'last / first', float(e**r))
    # Exact constructive example. Deliberately reveal the example here.
    # Only the reading and the public alphabet enter the next filter.
    support = [F(1, d) for d in (1, 11, 3, 35, 5)]
    assert set(support) <= set(gains)
    execute, rule = inherited()
    prefix = []
    for i in range(r+1):
        p = restore(prefix, execute, rule)
        assert p == vanish(prefix)
        weight = [at(p, x)**2*e**j for j, x in enumerate(support)]
        value = sum(x*w for x, w in zip(support, weight, strict=True))/sum(weight)
        close = [x for x in gains if abs(value-x) <= 2*tol]
        assert close == [support[i]] and abs(value-support[i]) < tol
        assert all(min(gains, key=lambda x: abs(value+err-x)) == close[0]
                   for err in (-tol, tol))
        prefix.append(close[0])
    print('decoded witness', *prefix)


def proof():
    src = Path(__file__).with_name('Umbra.lean').read_text()
    lock, key = extract_locked_skeleton(src)
    assert key == '82bd9a858682ed1ba5b612cedeb49ed2cbd535a5baf57f921f5aa87c238fc278'
    assert lock.count('<PROOF_SLOT:') == 4
    bad = src.replace('a+8*tol', 'a+2*tol')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Umbra.") == 4 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


if __name__ == '__main__':
    assert __debug__
    verify()
    proof()
