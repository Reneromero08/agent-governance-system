# PREREG E87 - the 2048-bit sampled QFT with a chosen order

**Status:** declared before the E87 run.

**Claim ceiling:** the sampled QFT at 2048 bits with a chosen order, the order and factor,
and the phase-oracle requirement. The tape is the substrate.

## The object

```text
r        a chosen 2048-bit prime.
p, q     p=2r+1, q=4r+1 if prime; the semiprime N=pq.
a        2; the order mod p and q; r_actual=lcm; the phase c/r_actual.
sampled  the Kitaev rungs k=2^(T-1-j), T=2048, R=32; the bit; the x; recover_order.
```

## Tests

```text
T1  the sampled QFT recovers the chosen order at 2048 bits; the factor follows.
T2  the work is T*R=65536; the 2^2048 amplitudes are not materialized.
T3  the phase source is the c/r_actual; the unknown-order state is 2^2048; the
    quantum QPE remains.
```

## Predictions

```text
P1  the sampled QFT reads the 2048-bit order in T rungs; the factor follows.
P2  the 2^2048 state is never materialized; the measurement is O(T).
P3  the phase is the remaining wall; the quantum QPE is the O(T) phase source.
```

## Falsifier

An order/factor miss at 2048 bits, or a measurement that needs 2^T amplitudes.

---

## WITHDRAWN by E90

E87 did not run to completion and its construction is invalid. The three defects:

```text
1  the q loop bumped q by 2 until prime, so q was not 4r+1 and q-1 was not 4r; the
   "order" computed from the divisors of 4r was therefore wrong (4097 bits, above
   2^2048), and recover_order then scanned multiples up to N.
2  the Kitaev bits used k = 2^(T-1-j) and were assembled MSB-first, which reverses the
   binary expansion of c/r. The self-test in E90 shows the correct form is k = 2^j.
3  the convergent loop tried every multiple of every denominator up to N, an unbounded
   loop of order 2^2048.
```

The scale was also wrong. The continued-fraction lemma needs `|x/2^T - c/r| < 1/(2r^2)`;
for an r of n bits this is `T > 2 log2 r`, so a 2048-bit order needs `T = 4096`, not
`T = 2048`. The T1/P1 predictions above are withdrawn. E90 replaces them with the
2048-bit modulus, 2047-bit order construction and the T=4096 run.

