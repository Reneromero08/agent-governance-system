# E156 - the compressed orbit QPE at 2048 bits

**Prereg:** `goals/PREREG_E156_COMPRESSED_ORBIT_QPE.md`
**Code:** `experiments/E156_compressed_orbit_qpe.py`
**Run:** `experiments/E156_run.txt`
**Data:** `experiments/E156_compressed_orbit_qpe.json`

**Frame:** bridge. It carries the small-order family `r=64/256/1024` and the
large-order null; it resolves the factor for each small-order instance.

---

## 1. Why this run exists

E86 showed the sampled QFT can read a 2048-bit order in `T=2048` rungs, but the phase
source was the `2^2048` eigenstate. E156 tests a compressed phase source. A 2048-bit
semiprime is generated with `p = q = 1 mod 1024`; a public base `a` is chosen with
order `r=64, 256, 1024`. The orbit `a^j mod N` has `r` distinct values, so the QPE
work register has `r` states, not `N`.

The QPE uses a control register `M=2r` and the orbit state
`1/sqrt(M) sum_x |x>|a^x mod N>`. The state is `M*r` amplitudes: at most `2^21` for
`r=1024`, not `2^2048`.

## 2. The measurement

```text
N                 2048 bits; p, q 1024-bit primes with p = q = 1 mod 1024
lambda            lcm(p-1, q-1), 2038 bits
r=64              orbit 64; tape 2048 cells; QPE M=128, state 8192 (14 bits)
                  peak 2 -> 1/64; order 64; factor p; tape restored
r=256             orbit 256; tape 8192 cells; QPE M=512, state 131072 (18 bits)
                  peak 128 -> 1/4; order 256; factor p; tape restored
r=1024            orbit 1024; tape 32768 cells; QPE M=2048, state 2097152 (22 bits)
                  peak 512 -> 1/4; order 1024; factor p; tape restored
```

The QPE peak is a nonzero phase peak; its fraction denominator divides `r`. The
standard order check tests the multiples of that denominator with `pow(a,d,N)==1`
and returns `r`. The reflected peak `M-y` has the same denominator, so the order route
does not need the sign of the phase.

## 3. Checks

```text
PASS  24/24
T1    N is 2048 bits and p, q are prime
T2    each base has exact order r
T3    each orbit has r distinct values
T4    the compressed state is M*r <= 2^21
T5    the QPE recovers the order r for each case
T6    the factor is nontrivial for each case
T7    the orbit tape restores bit-exactly
T8    the large-order null is 2038 bits, so the compression is conditional
T9    the work scales with r, not N: state bits <= 22 while N is 2048 bits
T10   the reflected peak has the same denominator; the order route is fold-invariant
```

## 4. What it means

The phase source is no longer the `2^2048` state for this family. When the public base
has small order, the orbit state is the exact compression, and the QPE factors the
2048-bit semiprime with a state of at most `2^21` amplitudes. The tape holds the orbit
in 2048-32768 cells and restores bit-exactly.

This is a conditional break: the base is chosen with small order, and the null is a
random base whose orbit is `lambda ~ 2^2038`. It does not break a random RSA instance.
The general case still needs the `2^2048` phase source; E156 does not cross that wall.

## 5. The wall

```text
1  a 2048-bit semiprime with a small-order public base is factored by a compressed
   orbit QPE; the state is M*r <= 2^21, not 2^2048.
2  the QPE peak denominator divides r; the order check recovers r.
3  the orbit tape restores bit-exactly.
4  the large-order null is 2038 bits; the compression is conditional.
5  the general random-base RSA case is not broken.
6  no jackpot.
```

No jackpot.

## Next step

```text
carrier: catalytic_tape
geometry: the orbit tape and the 2^20-cell capacity wall
tape-native loop: write the orbit, read the period, uncompute, SHA verify
repro: python3 experiments/E176_tape_capacity.py
hardware dependency: none
```
