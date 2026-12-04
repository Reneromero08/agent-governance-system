# PREREG E98 - the Jacobi-symbol lattice / character ambiguity

**Status:** declared before the formal E98 run. The construction is the four quadratic
characters mod N; the bases are the units 2..59.

**Frame:** readout, OFF-FRAME. It tests the Jacobi-symbol lattice formulation explicitly;
it is a wall measurement.

**Claim ceiling:** the solution space of the Jacobi-symbol equations on the tested bases
for N=15,21,33,35,65,77,91. No claim beyond those cases.

## The object

```text
N = p q.  chi_N(a) = (a/N) is public; chi_p(a)=(a/p), chi_q(a)=(a/q) are hidden.
The data gives chi_N(a) = chi_p(a) chi_q(a) for every base a.
The four character pairs (1,chi_N), (chi_N,1), (chi_p,chi_q), (chi_q,chi_p) all
satisfy x(a) y(a) = chi_N(a).
```

## Tests

```text
T1  chi_p chi_q = chi_N on every base.
T2  all four pairs satisfy the product.
T3  all four solutions have the same norm.
T4  the four solutions are distinct.
T5  the LLL basis preserves the rank of the four-solution space.
T6  the conductors are {1,N,p,q}; selecting p or q is factoring.
```

## Predictions

```text
P1  the Jacobi data has a fourfold character ambiguity; only the product is fixed.
P2  all four solutions have equal norm, so no shortest-vector/lattice rule selects the
    true pair.
P3  the four pairs differ in conductor; selecting the p or q conductor is equivalent to
    factoring N.
P4  no poly(log N) factorization from the Jacobi symbols alone.
```

## Falsifier

A unique character pair identifiable from the Jacobi data, or a lattice vector of
strictly smaller norm that encodes p or q.
