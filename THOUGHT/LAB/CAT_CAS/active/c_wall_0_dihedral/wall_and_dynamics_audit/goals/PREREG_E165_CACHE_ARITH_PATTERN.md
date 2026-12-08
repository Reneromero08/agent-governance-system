# PREREG E165 - the cache/address arithmetic pattern

**Status:** declared before the formal E165 analysis. The hardware run was launched on
2026-12-02 at 18:00 on `catcas-ts` with the 5.10D cache/address topology harness. The
public arithmetic address pattern is a 64-bit exponent orbit; the null is a random
address pattern; the 5.10D same-address control is the liveness reference.

**Frame:** readout, OFF-FRAME. A physical cache/address timing test, not a forward bridge.

**Hypothesis:** a public arithmetic address pattern might produce a reproducible timing
separation above the random-address null. If it does not, the pattern is a layout
artifact (or a transparent address set), not a phase source.

**Predicted outcome:** the 5.10D same-address control remains above random; the
arithmetic pattern may separate from the random null. The positive requirement is
`arith_median > null_median` with a reproducible sign. If the arithmetic is below the
null and near the no-aggressor/compute floor, the pattern is a transparent layout, not
a phase.

## The object

```text
host:        catcas-ts, Phenom II X6 1090T
harness:     phase5_10_cache_arith.c (5.10D cache/address topology)
buffer:      64 MB, aligned, 4096-byte slots
victim:      core 2, fixed address family
aggressor:   core 3
arith:       public 64-bit exponent orbit a^j mod (2^61-1), 2048 slots
null:        random 4096-byte slots, same count
control:     none, compute-only, same_address, different_address, random_address
measure:     cycles/touch over 2000 iterations, 12 reps x 6 families
statistic:   median cycles/touch; permutation p; sign agreement across rep/family
```

## Tests

```text
T1  the 5.10D same-address control is above random (liveness).
T2  the arithmetic-vs-null difference is reproducible (permutation p < 0.01).
T3  the arithmetic median is above the null median (the positive requirement).
T4  the arithmetic is not within 2 cycles/touch of none/compute (phase-like effect).
T5  the arithmetic sign agreement is > 0.8 positive across rep/family.
T6  no jackpot, no general RSA, no poly(log N) claim.
```

## Kill controls

The random-address null has the same slot count. The same-address and random-address
controls reproduce the 5.10D carrier. The arithmetic pattern is public; the null is
random. A pass on T3-T5 would be a timing phase above the null. A failure records the
pattern as a layout artifact, not a phase source.
