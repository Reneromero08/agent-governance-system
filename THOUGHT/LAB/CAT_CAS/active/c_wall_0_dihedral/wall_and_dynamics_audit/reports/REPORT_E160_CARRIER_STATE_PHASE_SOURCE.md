# E160 - the carrier-state arithmetic phase source

**Prereg:** `goals/PREREG_E160_CARRIER_STATE_PHASE_SOURCE.md`
**Code:** `experiments/E160_carrier_state_phase_source.py`
**Run:** `experiments/E160_run.txt`
**Data:** `experiments/E160_carrier_state_phase_source.json`

**Frame:** bridge. It carries the small-order and random-base families, the random-phase
null, and the E156 full-orbit control.

---

## 1. Why this run exists

E159 showed the native E151 drive phase is sender-owned: the arithmetic phase and a
random phase null are indistinguishable at the receiver. E160 moves the phase into the
carrier state. It uses the E85 state

```text
1/sqrt(2^T) sum_x e^(2*pi*i*(a^x mod N)/N) |x>
```

so the public arithmetic phase is in the state amplitudes, not the drive. The random
phase null has the same magnitudes with random phases. The E156 full-orbit control is
the zero-phase small-order state.

## 2. The measurement

```text
E156 full orbit      M=2048, frac=1/32, rhat=1024, p_top=0.000977    PASS

T=20
  small arith        p_top=0.00716024  frac=39/256          rhat=1024
  small null         p_top=1.546e-05   (median of 5)
  random arith       p_top=1.51271e-05 frac=1048415/1048576 rhat=None
  random null        p_top=1.39459e-05 (median of 5)

T=22
  small arith        p_top=0.00716024  frac=39/256          rhat=1024
  small null         p_top=3.77201e-06 (median of 5)
  random arith       p_top=3.91624e-06 frac=2476983/4194304 rhat=None
  random null        p_top=3.87221e-06 (median of 5)
```

The small-order arithmetic state has a concentrated top peak (`~7e-3`); the random-phase
null and the random-base arithmetic state are `~1e-5` at T=20 and `~4e-6` at T=22.
The random-base arithmetic is within 2x of both nulls.

The order check alone is confounded when `2^T` is a multiple of `r`: a random top
fraction can have a denominator that is a multiple of `r`, so `pow(a,d,N)==1` passes.
The peak concentration is the discriminator, not `rhat` alone.

## 3. Checks

```text
PASS  18/18
- N is 2048 bits and p, q are prime
- the small-order base has exact order 1024
- the E156 full-orbit control recovers 1024
- T=20/22: small arithmetic p_top > 100x the small null
- T=20/22: small arithmetic p_top > 100x the random arithmetic
- T=20/22: random arithmetic p_top within 2x of its null
- T=20/22: random arithmetic p_top within 2x of the small null
- T=20/22: random arithmetic does not recover an order
- T=20/22: small arithmetic peak is concentrated (>5e-3)
- T=20/22: random arithmetic peak is not concentrated (<1e-4)
- no general RSA or poly(log N) claim
```

## 4. What it means

The public arithmetic phase in the carrier state is visible for the small-order orbit:
the small-order arithmetic state concentrates, and the random-phase null does not. But
the random-base arithmetic state is indistinguishable from the random-phase null. The
carrier-state phase does not supply the random-base phase source.

The E156 full-orbit control passes; the small-order orbit is the source. The random-base
arithmetic phase is pseudo-random in the state, and the QPE has no concentrated peak.

## 5. The wall

```text
1  the E156 full-orbit control passes.
2  the small-order carrier-state arithmetic phase concentrates (p_top ~7e-3).
3  the small-order random-phase null is ~1e-5/4e-6.
4  the random-base arithmetic state matches the random-phase null.
5  the random-base phase source is not prepared by the carrier-state phase.
6  no general RSA break; no poly(log N) order route.
```

No jackpot.
