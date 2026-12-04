# E162 - the modular inverse relation state

**Prereg:** `goals/PREREG_E162_INVERSE_RELATION_STATE.md`
**Code:** `experiments/E162_inverse_relation_state.py`
**Run:** `experiments/E162_run.txt`
**Data:** `experiments/E162_inverse_relation_state.json`

**Frame:** bridge. It carries the small-order and random-base families, the random-phase
null, and the E156 full-orbit control.

---

## 1. Why this run exists

E161 used the popcount parity. E162 uses the public modular inverse relation
`(x, a^x, a^{-x})` with `a^x * a^{-x} = 1 mod N`. Two public phases are tested:

```text
invsum   2*pi*(a^x + a^{-x} mod N)/N
invbit   0 if a^x <= a^{-x}, else pi
```

The random-phase null has the same magnitudes. The E156 full-orbit control is the
zero-phase small-order state.

## 2. The measurement

```text
E156 control      M=2048, frac=1/32, rhat=1024, p_top=0.000977    PASS

T=20, M=1048576
  small invsum    p_top=0.0058305   frac=121/512            rhat=1024
  small invbit    p_top=0.0119922   frac=481/1024           rhat=1024
  small null      p_top=1.39338e-05
  random invsum   p_top=1.181e-05   frac=26965/524288       rhat=None
  random invbit   p_top=2.29158e-05 frac=32767/32768        rhat=None
  random null     p_top=1.39338e-05

inverse-sum/value circular overlap (small)   0.010958
```

The small-order inverse-sum is 418x its null; the small-order inverse-bit is 861x.
The random-base inverse-sum is at the null (0.85x); the random-base inverse-bit is
1.64x the null, still not concentrated and no order is recovered.

The inverse relation is a different public invariant than the E85 value phase: the
circular overlap is `0.010958`.

## 3. Checks

```text
PASS  14/14
- N is 2048 bits and p, q are prime
- the small-order base has exact order 1024
- the E156 full-orbit control recovers 1024
- the small inverse-sum p_top > 100x the small null
- the small inverse-sum p_top > 100x the random inverse-sum
- the random inverse-sum p_top < 1e-4
- the random inverse-sum p_top < 10x its null
- the random inverse-sum does not recover an order
- the small inverse-sum peak is concentrated (>5e-3)
- the small inverse-bit peak is concentrated (>5e-3)
- the random inverse-bit p_top < 1e-4 and < 10x its null
- the random inverse-bit does not recover an order
- the inverse-sum phase is a different public invariant than the value phase
- no general RSA or poly(log N) claim
```

## 4. What it means

The modular inverse relation is a genuine independent public invariant. It concentrates
strongly for the small-order orbit. The random-base inverse states are not concentrated
and do not recover an order; the inverse-sum is at the null, and the inverse-bit has only
a 1.64x excess.

The E156 full-orbit control passes. The inverse relation does not supply the
random-base phase source.

## 5. The wall

```text
1  the E156 full-orbit control passes.
2  the small inverse-sum/bit concentrate (p_top 5.8e-3 / 1.2e-2).
3  the random inverse-sum is at the null; the inverse-bit is 1.64x, not concentrated.
4  the random-base inverse states do not recover an order.
5  the inverse relation is independent of the value phase (overlap 0.0110).
6  no general RSA break; no poly(log N) order route.
```

No jackpot.
