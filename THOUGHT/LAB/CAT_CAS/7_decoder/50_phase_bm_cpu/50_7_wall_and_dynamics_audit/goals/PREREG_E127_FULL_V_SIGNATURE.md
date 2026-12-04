# PREREG E127 - the full-v injective signature and the physical timing probe

**Status:** declared before the formal E127 run.

**Frame:** readout, OFF-FRAME. Resolves the signature-size and timing questions.

**Claim ceiling:** the full v=a^x mod N is injective and w bits (poly(log N)); the
full-v birthday collision recovers r at O(sqrt r) with the shuffled null at chance and
exact pow; instruction timing has no significant per-value signal (F<3). The wall is the
O(sqrt r) sample count, not the signature size.

## The object

```text
full-v signature: v = a^x mod N (injective on the orbit, w bits)
sample L=4 sqrt(r) positions in [0,8r); group equal v; gcd distances; pow check.
null: shuffle the v values across positions.
timing probe: rdtsc around K=1e6 fixed-v (v*a)%N multiplications; 32 v, 8 repeats;
one-way F of the between-v vs within-v variance.
```

## Tests

```text
T1  the full-v signature is injective (unique=r).
T2  the full-v collision recovers r at L=4 sqrt(r) (>=0.80).
T3  the shuffled null is at chance (<=0.10).
T4  the exact pow verification holds.
T5  the full-v signature is w bits (poly(log N)), not Omega(r) values.
T6  instruction timing has no significant per-value signal (F<3).
```
