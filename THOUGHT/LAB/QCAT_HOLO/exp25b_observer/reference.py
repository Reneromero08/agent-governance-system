"""Check the same 64 signed columns by tracing out the observer and its records."""
from collections import defaultdict
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

import friend


def trace(mode, c):
    # The four possible loan basis states are maximally entangled with R.
    # Store amplitudes scaled by sqrt(8). Each environment row contributes
    # an outer product to the 16 by 16 reduced matrix of loan plus reference.
    env = defaultdict(lambda: [0] * 16)
    for q, left, right in product(range(2), repeat=3):
        (mem, l, r, port), sign = friend.column(q, c, left, right, mode)
        expected = (-1) ** (q * c)
        if mode == "coupled":
            expected *= (-1) ** (q * left)
        if mode == "sign":
            expected *= (-1) ** left
        if (mem, l, r, port, sign) != (0, left, right, q if mode == "record" else 0, expected):
            raise ValueError(("wrong column", mode, c, q, left, right))
        env[q, mem, port][4 * (2 * l + r) + 2 * left + right] += sign
    rho8 = [[sum(a[i] * a[j] for a in env.values()) for j in range(16)]
            for i in range(16)]
    if sum(rho8[i][i] for i in range(16)) != 8:
        raise ValueError("normalization")
    bell = range(0, 16, 5)
    fidelity = Fraction(sum(rho8[i][j] for i in bell for j in bell), 32)
    restored = all(rho8[i][j] == (2 if i in bell and j in bell else 0)
                   for i in range(16) for j in range(16))
    return fidelity, restored


if __name__ == "__main__":
    summary = json.loads(Path(__file__).with_name("summary.json").read_bytes())
    if summary["controls"] != friend.exact():
        raise ValueError("signed column receipt drift")
    for mode, expected in (("ideal", 1), ("record", 1), ("sign", 0), ("coupled", Fraction(1, 2))):
        for c in (0, 1):
            f, restored = trace(mode, c)
            if (f, restored) != (expected, expected == 1):
                raise ValueError(("reduced state", mode, c, f, restored))
            print(mode, c, "loan and reference fidelity", f, "exact matrix", restored)
