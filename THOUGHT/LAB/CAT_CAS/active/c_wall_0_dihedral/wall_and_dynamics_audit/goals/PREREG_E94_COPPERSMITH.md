# PREREG E94 - the Coppersmith/lattice threshold

**Status:** declared before the formal E94 run. Scratch probes at n=32..56 fixed the
lattice construction (the `X^j` column scaling) and the parameter grid; this run uses a
fixed seed and the checks below.

**Frame:** readout, OFF-FRAME. It calibrates the known-bits threshold of the Coppersmith
lattice on public data; it is a wall measurement.

**Claim ceiling:** the empirical threshold `h*(n)` for the univariate Coppersmith
partial-key lattice on balanced semiprimes at n=32,40,48, and the extrapolation to
n=2048. No claim beyond the tested lattice and parameter grid.

## The object

```text
N = p q balanced, p of n/2 bits.
p = p0 + x0, p0 = the top h bits, x0 = the low k = n/2 - h bits, X = 2^k.
f(x) = x + p0, root x0 mod p, bound |x0| < N^(1/4) = 2^(n/4).
lattice: N^(m-i) f(x)^i, x^i f(x)^m, columns scaled by X^j.
```

## Tests

```text
T1  h = n/4 + 2 succeeds at some m in {2,3,4,5,6,8}.
T2  h = n/4 fails at every m in the grid.
T3  h = n/4 - 2 fails at n=48.
T4  the empirical threshold h* is n/4+2 for n=32,40,48; the fit slope is 0.25.
T5  at n=2048 the threshold is ~514 known bits; the public data provides 0.
```

## Predictions

```text
P1  success above the Coppersmith bound, failure at and below it (finite-size
    exceptions may appear at n=32,40, not at n=48).
P2  h* = n/4 + 2 on the tested grid; slope 0.25.
P3  the public data (N, a, Jacobi symbol) has no bits of p, so the lattice has no input.
```

## Falsifier

Success with `h < n/4 - 2` at n=48, or failure with `h = n/4 + 2` at any n, or a
threshold slope outside [0.23,0.27].
