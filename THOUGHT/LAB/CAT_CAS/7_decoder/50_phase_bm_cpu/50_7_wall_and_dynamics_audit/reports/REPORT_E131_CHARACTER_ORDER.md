# E131 - the character-order estimator and the character-table barrier

**Prereg:** `goals/PREREG_E131_CHARACTER_ORDER.md`
**Code:** `experiments/E131_character_order.py`
**Run:** `experiments/E131_run.txt`
**Data:** `experiments/E131_character_order.json`

**Frame:** readout, OFF-FRAME. A new group-algebra observable.

---

## 1. The observable

For a character `chi` of `G = (Z/N)^*`, the order of `chi(a)` divides `r`, and the lcm
over all characters equals `r`. That avoids `phi` and the trace prefix. The character
table is built via the CRT: `chi_{tp,tq}(a)` from the discrete logs mod `p` and `q`.

## 2. The run

```text
N=77  p=7 q=11 a=2 r=30 full=30 ok=True random(12)=1.00 jacobi=2 jac_ok=False null=0.25
N=91  p=7 q=13 a=2 r=12 full=12 ok=True random(12)=1.00 jacobi=2 jac_ok=False null=0.40
N=119 p=7 q=17 a=2 r=24 full=24 ok=True random(12)=0.98 jacobi=1 jac_ok=False null=0.10
N=133 p=7 q=19 a=2 r=18 full=18 ok=True random(12)=1.00 jacobi=2 jac_ok=False null=0.40
```

Checks 6/6:

```text
PASS C1 the full character-table lcm equals r
PASS C2 K=12 random characters recover r (>=0.90)
PASS C3 the Jacobi-only control is at most 2 (the 2-part; odd part absent)
PASS C4 the random-element null is at the order-collision base rate
PASS C5 the exact pow verification holds
PASS C6 the barrier: the full table needs the CRT/factorization
```

The full table lcm is exact, and `K=12` random characters recover `r` at 0.98-1.00. That
is `poly(log r)` samples *given the table*. The Jacobi-only control (the quadratic
characters) gives at most 2; the odd part of `r` is absent. The random-element null at
0.10-0.40 is the order-collision base rate, not a signal.

## 3. The barrier

The full character table is built from the CRT: the characters mod `p` and mod `q` need
`p` and `q`, i.e., the factorization. The only poly-computable character without
factoring is the Jacobi symbol (quadratic), which gives at most the 2-part of `r`.

So the wall is not the number of characters (`K=12`, poly(log r)); it is the character
table. The `phi` of E130 and the table here are the same barrier in two dual forms.

## 4. The next route

The factorization route: QS/ECM/GNFS (E48/E95), subexponential, not `poly(log N)`, or
the class group (E96/E97), `O(sqrt N)`.

## 5. The wall

```text
1  the character-order lcm equals r given the full table.
2  K=12 random characters recover r (poly(log r) samples).
3  the Jacobi-only (poly) control gives only the 2-part.
4  the full table needs the CRT/factorization; that is the barrier.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
