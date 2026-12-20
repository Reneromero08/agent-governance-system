"""Count ordered extensions of one affine triangle, by lines and by formula.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B phase_triples.py
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, local tests versus full parity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed five-slot scalar geometry only
"""
from collections import Counter
from itertools import combinations, product


def census(poly):
    q = 1 << (poly.bit_length() - 1)

    def multiply(x, y):
        v = 0
        while y:
            if y & 1:
                v ^= x
            x <<= 1
            if x & q:
                x ^= poly
            y >>= 1
        return v

    def line(u, v):
        return {(u[0] ^ multiply(t, u[0] ^ v[0]),
                 u[1] ^ multiply(t, u[1] ^ v[1])) for t in range(q)}

    triangle = [(0, 0), (1, 0), (0, 1)]
    sides = [line(u, v) for u, v in combinations(triangle, 2)]
    fourth = set(product(range(q), repeat=2)).difference(*sides)
    counts = Counter()
    for point in fourth:
        remaining = fourth.difference(*(line(point, u) for u in triangle))
        counts[len(remaining)] += 1
    n = q*q - 3*q + 3
    b = q*q - 6*q + 11
    total = sum(k*v for k,v in counts.items())
    if counts != Counter({b: n-3*(q-2)-1, b-1: 3*(q-2), b-3: 1}):
        raise ValueError((q, counts))
    if total != n*b - 3*(q-1):
        raise ValueError((q, total))
    return total


if __name__ == '__main__':
    for polynomial, expected in [(7, 12), (11, 1140), (19, 36036), (37, None)]:
        count = census(polynomial)
        if expected is not None and count != expected:
            raise ValueError(count)
        print(1 << (polynomial.bit_length()-1), count)
