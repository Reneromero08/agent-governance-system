# PREREG E69 - the Gauss-sum closed form for the arithmetic-to-phase coefficient

**Status:** declared before the E69 computation.

**Claim ceiling:** a test of one concrete closed-form re-encoding. If it fails, the
classical route is recorded as bedrock; the quantum QPE remains the only poly(log N)
route and is not re-measured here.

## The candidate

The single-period DFT coefficient of the modular exponentiation sequence is

```text
C_k = sum_{x=0}^{r-1} exp(2 pi i (a^x mod N)/N) exp(-2 pi i k x / r)
```

which is a Gauss sum `tau(chi_k)`. If a closed form computes `C_k` in poly(log N), the
`O(r)` grating could be skipped. For N prime and `a` a primitive root, `chi_k` is a
nontrivial multiplicative character and `|tau(chi_k)| = sqrt(N)` for every `k != 0`.

## The test

```text
N = 17, a = 3 (r = 16); N = 19, a = 2 (r = 18): prime, primitive root.
N = 15, 21, 35, a = 2: composite.
For each: compute C_k for k = 0..r-1; report the nontrivial magnitudes and the count.
```

## Predictions

```text
P1  the prime cases are flat: max/min of |C_k| for k = 1..r-1 is < 1.05.
P2  the number of independent coefficients is r in every case; the closed form has r
    outputs, not poly(log N).
P3  no k-local feature reveals r without the r outputs; the repeated-grating peak at
    M/r is the repetition (E68b: M = r recovers, M = r/2 fails).
```

## Falsifier

A k-local feature in the coefficients that reveals `r` with O(log N) outputs falsifies
the bedrock claim for this candidate.
