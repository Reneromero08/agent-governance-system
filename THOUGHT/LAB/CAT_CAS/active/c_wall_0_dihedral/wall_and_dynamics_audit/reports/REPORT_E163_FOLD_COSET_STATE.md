# E163 - the fold/coset relation state

**Prereg:** `goals/PREREG_E163_FOLD_COSET_STATE.md`
**Code:** `experiments/E163_fold_coset_state.py`
**Run:** `experiments/E163_run.txt`
**Data:** `experiments/E163_fold_coset_state.json`

**Frame:** bridge. It carries the small-order and random-base families, the random-phase
null, and the E156 full-orbit control.

---

## 1. Why this run exists

E162 used the modular inverse relation. E163 uses the public fold/coset relation
`{a^x, N-a^x}`. Two phases are tested:

```text
foldeven   2*pi*min(a^x, N-a^x)/N
foldbit    0 if a^x <= N-a^x, else pi
```

The fold-even is the public even projection; the fold-bit is the orientation of the
value relative to `N/2`. The random-phase null has the same magnitudes. The E156
full-orbit control is the positive control.

## 2. The measurement

```text
E156 control      M=2048, frac=1/32, rhat=1024, p_top=0.000977    PASS

T=20, M=1048576
  small foldeven  p_top=0.00481788  frac=425/512            rhat=1024
  small foldbit   p_top=0.00653379  frac=357/1024           rhat=1024
  small null      p_top=1.34504e-05
  random foldeven p_top=1.45476e-05 frac=61/1048576         rhat=None
  random foldbit  p_top=1.43726e-05 frac=1048443/1048576    rhat=None
  random null     p_top=1.34504e-05

fold-even/value circular overlap (small)   0.484653
```

The small-order fold-even is 358x its null; the fold-bit is 486x. The random-base
fold-even is 1.08x the null; the fold-bit is 1.07x; both are at the null, not
concentrated, and recover no order.

The fold-even is distinct from the E85 value phase (overlap `0.4847`), though it is the
even projection of that value.

## 3. Checks

```text
PASS  12/12
- N is 2048 bits and p, q are prime
- the small-order base has exact order 1024
- the E156 full-orbit control recovers 1024
- the small fold-even p_top > 100x the small null
- the small fold-even p_top > 100x the random fold-even
- the random fold-even p_top < 1e-4 and < 10x its null
- the small fold-even peak is concentrated (>4e-3)
- the small fold-bit peak is concentrated (>5e-3)
- the random fold-bit p_top < 1e-4 and < 10x its null
- the random fold-even and fold-bit do not recover an order
- the fold-even phase is a different public invariant than the value phase
- no general RSA or poly(log N) claim
```

## 4. What it means

The fold/coset relation is a genuine public invariant. It concentrates for the
small-order orbit, but the random-base fold states are at the null and recover no order.
The E156 full-orbit control passes.

This closes the orbit-state invariant family for the random base:

```text
E160  value phase        small-order only
E161  popcount parity    small-order only
E162  inverse relation   small-order only
E163  fold/coset         small-order only
```

Four independent public invariants, same pattern. The random-base phase source is not in
the orbit-state invariant family. The next move is a different carrier, not another
phase function on the same orbit.

## 5. The wall

```text
1  the E156 full-orbit control passes.
2  the small fold-even/bit concentrate (358x/486x the null).
3  the random fold-even/bit are at the null and recover no order.
4  the fold-even is distinct from the value phase (overlap 0.4847).
5  the orbit-state invariant family is closed for the random base.
6  no general RSA break; no poly(log N) order route.
```

No jackpot.
