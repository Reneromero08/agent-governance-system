# PREREG E90 - the RSA-2048-shaped sampled QFT

**Status:** the predictions below were fixed in the `e90_rsa2048_qft.c` header and in the
run message before the first E90 run; this file is the written record. E87 is withdrawn
(see the withdrawal appended to `PREREG_E87_SAMPLED_QFT_2048.md`). The two controls were
added after the first main run; they test the wall, not the reconstruction claim.

**Claim ceiling:** conditional on the eigenphase `c/r`, the sampled QFT recovers a
2047-bit order and a 1024-bit factor at `T = 4096`, and the classical orbit-derived bit
stream does not. No break.

## The object

```text
R1, R2   1023-bit primes.
p, q     p = 2 R1 + 1 and q = 2 R2 + 1, both prime; N = p q is 2048 bits.
a        a base with ord_p(a) = R1 (odd) and ord_q(a) = 2 R2 (even).
r        lcm = 2 R1 R2, 2047 bits; r < N.
c        the phase numerator, gcd(c, r) = 1.
x        floor(2^T c / r), T = 4096, assembled from the Kitaev bits
         b_j = [2^j c mod r > r/2], j = 0..T-1, MSB-first.
```

## Tests

```text
T1  the continued fraction of x/2^4096 returns r; pow(a, r, N) = 1.
T2  the factor gcd(a^(r/2) - 1, N) is p or q; the cofactor is the other; both prime.
T3  control A: the same phase at T = 2048 does not return r.
T4  control B: the classical MSB stream [c 2^j mod N > N/2] at T = 4096 does not
    return r; the phase must be the eigenphase, not an orbit-derived bit stream.
T5  2^2048 is never materialized; the run stores O(2048)-bit integers.
```

## Predictions

```text
P1  T1 and T2 pass: T = 4096 carries a 2047-bit order.
P2  T3 fails to recover r: the continued-fraction lemma needs T > 2 log2 r.
P3  T4 fails to recover r: the orbit MSB stream carries no order.
```

## Falsifier

An order/factor miss at `T = 4096`, or either control recovering `r`. A pass is still
conditional: `x` is generated from the known `r`. The phase source remains the wall.
