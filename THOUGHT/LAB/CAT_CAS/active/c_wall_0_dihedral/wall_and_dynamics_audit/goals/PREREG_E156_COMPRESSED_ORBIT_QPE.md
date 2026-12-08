# PREREG E156 - the compressed orbit QPE at 2048 bits

**Status:** declared before the first E156 run. E86 showed the sampled QFT can read a
2048-bit order in T rungs, but the phase source was the 2^2048 state. E156 tests a
compressed phase source: a 2048-bit semiprime with a public base of small order `r`,
so the orbit state has `r` amplitudes, not `N`.

**Frame:** bridge. It carries the family `r = 64, 256, 1024` and the large-order null;
it also resolves the factor for each small-order instance.
**Carrier:** catalytic_tape
**Geometry:** the compressed orbit state and the 2^21-amplitude cap
**Repro:** python3 experiments/E156_compressed_orbit_qpe.py
**Hardware dependency:** none

**Hypothesis:** when the public base `a` has order `r <= 1024`, the orbit state
`|psi> = 1/sqrt(r) sum_j |j>|a^j mod N>` is an exact compression of the order-finding
state. A QPE with a control register `M = 2r` and the compressed work register `r`
recovers `r` and factors the 2048-bit `N`. The state is `M*r <= 2^21`, not `2^2048`.

**Predicted outcome:** each `r` is recovered exactly, the factor is `p` or `q`, the
orbit tape restores bit-exactly, and the compressed state is at most `2^21` amplitudes.
The large-order null is the same construction with a random base: its orbit is
`lambda(N) ~ 2^2038`, so the state is `~2^2038`, and the compression fails. This is a
conditional break of a small-order public base, not a general RSA break.

## The object

```text
N:          2048-bit semiprime, p and q 1024-bit primes with p = q = 1 mod 1024
lambda:     lcm(p-1, q-1), about 2038 bits
r:          64, 256, 1024; r divides lambda
a:          a = g^(lambda/r) mod N, exact order r, nontrivial gcd(a^(r/2) +- 1, N)
orbit:      a^j mod N for j = 0..r-1, r distinct values
QPE:        control M = 2r, work register r, state M*r amplitudes
            |0>|1> -> 1/sqrt(M) sum_x |x>|a^x mod N>, inverse QFT, peak y
recovery:   fraction y/M, denominator d; test multiples d*k for pow(a, d*k, N) == 1
factor:     gcd(a^(r/2) +- 1, N)
tape:       the orbit values as 32 64-bit chunks on a dirty tape; restore by uncompute
null:       a random base has orbit lambda ~ 2^2038; the state is ~2^2038, not 2^21
```

## Tests

```text
T1  N is 2048 bits and p, q are prime.
T2  each base has exact order r.
T3  each orbit has r distinct values.
T4  the compressed QPE state is M*r, at most 2^21 for r=1024.
T5  the QPE peak recovers the order r for each case.
T6  the factor is nontrivial for each case.
T7  the orbit tape restores bit-exactly.
T8  the large-order null state is > 2^1024; the compression is conditional on small r.
T9  the work scales with r, not N: state bits <= 21 while N is 2048 bits.
T10 the QPE peak and its reflection have the same denominator; the order route is
    fold-invariant, unlike the 50.14 orientation bit.
```

## Kill controls

The large-order null is the random-base orbit, which cannot be compressed to `r`. The
reflection null is the peak `M-y`; it has the same denominator, so the order does not
need the sign of the phase. The factor check is the standard gcd. A pass means the
state-scale QPE works for a small-order public base at 2048 bits; it does not break a
random RSA instance.
