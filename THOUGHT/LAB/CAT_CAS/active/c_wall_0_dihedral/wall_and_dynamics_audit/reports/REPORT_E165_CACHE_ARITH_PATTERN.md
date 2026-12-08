# E165 - the cache/address arithmetic pattern

**Prereg:** `goals/PREREG_E165_CACHE_ARITH_PATTERN.md`
**Code:** `experiments/hw/cache/phase5_10_cache_arith.c`; analyzer `experiments/E165_cache_arith.py`
**Run:** `experiments/E165_run.txt`; data `experiments/E165_cache_arith.csv`

**Frame:** readout, OFF-FRAME. A physical cache/address timing test, not a forward bridge.

---

## 1. Why this run exists

E164 closed the E151 pattern carrier. E165 moves to a different hardware carrier: the
5.10D cache/address topology channel. It compares a public arithmetic address pattern
against a random-address null and the 5.10D same-address control.

The harness is the 5.10D cache/address topology probe, modified to add:

```text
arith_address   public 64-bit exponent orbit a^j mod (2^61-1), 2048 slots
arith_null      random 4096-byte slots, same count
control         none, compute, same_address, different_address, random_address
```

## 2. The measurement

```text
none               n=72  median=266.4576  mean=266.4793
compute            n=72  median=266.4588  mean=266.4849
same_address       n=72  median=411.4106  mean=425.0918
different_address  n=72  median=298.6840  mean=298.2569
random_address     n=72  median=322.0326  mean=322.1094
arith_address      n=72  median=266.8403  mean=267.3066
arith_null         n=72  median=295.6883  mean=297.1895

arith - null median   -28.8480
permutation p          4.99975e-05
pairs                  72
positive               0
sign fraction          0.000
```

The 5.10D same-address control is above random by 89.38 cycles/touch, so the carrier
is live. The arithmetic pattern is reproducibly **below** the random null by 28.85
cycles/touch, with 0/72 positive pairs.

The arithmetic median is at the no-aggressor/compute floor (266.84 vs 266.46/266.46,
`0.38` cycles/touch). This is a layout/avoidance effect: the deterministic arithmetic
address set is transparent to the victim, while the random set collides more often.

## 3. Checks

```text
PASS  3/6
PASS  the 5.10D same-address control is above random
PASS  the arithmetic-vs-null difference is reproducible (p < 0.01)
FAIL  the arithmetic median is above the null median (positive requirement)
FAIL  the arithmetic is not within 2 cycles/touch of none/compute
FAIL  the arithmetic sign agreement is > 0.8 positive
PASS  no jackpot, no general RSA, no poly(log N) claim
```

Verdict: `ARITH_ADDRESS_BELOW_NULL__LAYOUT_ARTIFACT`.

## 4. What it means

The public arithmetic address pattern does not produce a timing phase above the random
null. It is reproducibly below the null and at the no-aggressor floor. The reproducible
effect is a cache/address layout artifact, not a phase source.

The 5.10D carrier is live (same > random), but the arithmetic pattern is not a
distinguished signal. The E156 full-orbit control is software; this hardware test does
not bind it.

## 5. The wall

```text
1  the 5.10D same-address control is live (411.41 > 322.03).
2  the arithmetic pattern is reproducible but below the null (-28.85, p=5e-5).
3  the arithmetic pattern is at the no-aggressor/compute floor (0.38 cycles).
4  the sign is 0/72 positive; the positive requirement fails.
5  the effect is a layout/avoidance artifact, not a phase source.
6  no general RSA break; no poly(log N) order route.
```

No jackpot.
