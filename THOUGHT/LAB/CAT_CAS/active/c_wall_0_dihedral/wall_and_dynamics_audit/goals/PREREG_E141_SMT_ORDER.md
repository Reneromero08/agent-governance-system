# PREREG E141 - the bit-vector SMT order-finder

**Status:** declared before the formal E141 run. A prototype on N=15..143 informed the
case selection; the formal run is the full table, the nulls, and the exact verification.

**Frame:** bridge. The candidate carries the family of exponents r with `a^r = 1 mod N`
and asks whether the solver reaches the minimal member in poly(log N).

**Hypothesis:** the congruence `a^r = 1 mod N` has a poly(w)-size bit-vector circuit
(square-and-multiply, w = log N), so a modern SMT solver might find the minimal r in
poly(w) time. This is outside the smooth-part, fold, and black-box families: it is a
constraint-solving encoding, not a number-theoretic observable.

**Predicted barrier:** the circuit is poly(w), but the solver's search tracks the order
r, not w. If r is small, large w is easy (N=2^31-1 has r=31); if r is large, small w is
hard (N=100003 has r=100002). The large-order cases time out; the family is not poly.

## The object

```text
N, a, w = N.bit_length()
r in [1, N), minimized
acc = 1; for i in 0..w-1:
    acc = r_i ? (acc * a^(2^i) mod N) : acc
    a^(2^(i+1)) = (a^(2^i))^2 mod N
assert acc == 1
```

The multiplication is widened to 2w bits, reduced mod N, and truncated, so the circuit
is exact for every r < N.

## Tests

```text
T1  the solver recovers r for the small cases (r <= 2000).
T2  pow(a, r, N) == 1 and the minimality over the prime divisors of r.
T3  the wrong exponent r_true + 1 is unsat.
T4  a non-subgroup target c (a^r = c) is unsat.
T5  the large-order cases time out; the small-order large-w case is solved.
T6  the cost tracks the order, not the bit length.
```
