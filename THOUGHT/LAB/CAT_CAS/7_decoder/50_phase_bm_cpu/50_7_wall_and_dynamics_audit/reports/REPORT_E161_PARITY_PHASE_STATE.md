# E161 - the parity-phase carrier state

**Prereg:** `goals/PREREG_E161_PARITY_PHASE_STATE.md`
**Code:** `experiments/E161_parity_phase_state.py`
**Run:** `experiments/E161_run.txt`
**Data:** `experiments/E161_parity_phase_state.json`

**Frame:** bridge. It carries the small-order and random-base families, the random-phase
null, and the E156 full-orbit control.

---

## 1. Why this run exists

E160 used the E85 continuous value phase. E161 uses a different public invariant: the
parity of the binary representation of `a^x mod N`.

```text
1/sqrt(2^T) sum_x (-1)^popcount(a^x mod N) |x>
```

The parity phase is a public binary invariant, independent of the continuous value
phase. The random-phase null has the same magnitudes with random phases. The E156
full-orbit control is the zero-phase small-order state.

## 2. The measurement

```text
E156 control      M=2048, frac=1/32, rhat=1024, p_top=0.000977     PASS

T=20
  small parity    p_top=0.00612512  frac=139/256          rhat=1024
  small null      p_top=1.546e-05
  random parity   p_top=3.33108e-05 frac=508301/524288    rhat=None
  random null     p_top=1.39459e-05

T=22
  small parity    p_top=0.00612512  frac=117/256          rhat=1024
  small null      p_top=3.77201e-06
  random parity   p_top=8.21527e-06 frac=16489/2097152    rhat=None
  random null     p_top=3.87221e-06

parity/value circular overlap (small T=20)   0.030530
```

The small-order parity state is concentrated: `p_top ~6.1e-3`, about 396x (T=20) and
1624x (T=22) the small-order random null. The random-base parity state is `3.3e-5`
(T=20) and `8.2e-6` (T=22), only 2.1-2.4x its null and far below a concentrated peak.
It does not recover an order.

The parity phase is not the E85 value phase: the circular overlap is `0.0305`.

## 3. Checks

```text
PASS  17/17
- N is 2048 bits and p, q are prime
- the small-order base has exact order 1024
- the E156 full-orbit control recovers 1024
- T=20/22: small parity p_top > 100x the small null
- T=20/22: small parity p_top > 100x the random parity
- T=20/22: random parity p_top < 1e-4
- T=20/22: random parity p_top < 10x the random null
- T=20/22: random parity does not recover an order
- T=20/22: small parity peak is concentrated (>5e-3)
- the parity phase is a different public invariant than the value phase
- no general RSA or poly(log N) claim
```

## 4. What it means

The parity phase is a genuine independent public invariant. It concentrates for the
small-order orbit, but the random-base parity state is not concentrated and matches the
random-phase null. The small excess (2.1-2.4x) is not a jackpot; the concentrated peak
is absent, and the order recovery is `None`.

The E156 full-orbit control passes. The parity preparation does not supply the
random-base phase source.

## 5. The wall

```text
1  the E156 full-orbit control passes.
2  the small-order parity state concentrates (p_top ~6.1e-3).
3  the random-base parity state is 2.1-2.4x its null, not concentrated.
4  the random-base parity state does not recover an order.
5  the parity phase is independent of the E85 value phase (overlap 0.0305).
6  no general RSA break; no poly(log N) order route.
```

No jackpot.
