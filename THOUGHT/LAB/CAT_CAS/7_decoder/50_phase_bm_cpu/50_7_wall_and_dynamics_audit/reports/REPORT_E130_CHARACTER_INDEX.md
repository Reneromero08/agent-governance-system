# E130 - the induced-character / cycle-index estimator and the phi barrier

**Prereg:** `goals/PREREG_E130_CHARACTER_INDEX.md`
**Code:** `experiments/E130_character_index.py`
**Run:** `experiments/E130_run.txt`
**Data:** `experiments/E130_character_index.json`

**Frame:** readout, OFF-FRAME. A new group-algebra observable.

---

## 1. The observable

G = (Z/N)^*, the subgroup `<a>` of order `r`, and `C = phi/r` cosets. The
multiplication-by-a permutation has `C` cycles of length `r`. The induced permutation
representation on the cosets has degree `C`, and its character at `a` is `C`. The kernel
of the representation is `<a>`, of size `r`.

## 2. The run

```text
N=77  p=7 q=11 a=2 phi=60  r=30 C=2 cycles=2 kernel=30 chi_a=2 pow=True null=0.35
N=91  p=7 q=13 a=2 phi=72  r=12 C=6 cycles=6 kernel=12 chi_a=6 pow=True null=0.35
N=119 p=7 q=17 a=2 phi=96  r=24 C=4 cycles=4 kernel=24 chi_a=4 pow=True null=0.00
N=133 p=7 q=19 a=2 phi=108 r=18 C=6 cycles=6 kernel=18 chi_a=6 pow=True null=0.40
```

Checks 6/6:

```text
PASS C1 the cycle count equals phi/r
PASS C2 the induced character at a equals C=phi/r
PASS C3 the kernel of the representation is <a>, size r
PASS C4 the random-element null is at the order-collision base rate
PASS C5 the phi barrier: r=phi/C needs phi=(p-1)(q-1)
PASS C6 the exact pow verification holds
```

The random-element null at 0.35-0.40 is the order-collision base rate of these small
groups, not a signal: the character of a random element gives *its own* order, not a's.
The character/cycle-index observable is exact, and it gives `C`, not `r`.

## 3. The barrier

The order is `r = phi/C`. The cycle-index/character route computes `C`; it does not
compute `phi(N) = (p-1)(q-1)`, which requires the factorization of `N`. The character is
blind to `r` without `phi`.

This is a different barrier from E129's first jump: the character gives the index, the
trace gives the period, and both need the group order or the full cycle traversal.
Neither is `poly(log N)`.

## 4. The next route

The factorization route: QS/ECM/GNFS (E48/E95), subexponential, not `poly(log N)`.

## 5. The wall

```text
1  the induced character gives C=phi/r, not r.
2  the kernel <a> has size r, but counting it needs the group.
3  r=phi/C needs phi=(p-1)(q-1), i.e., the factorization.
4  the next route is the factorization (QS/ECM/GNFS), subexponential.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
