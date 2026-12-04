# PREREG E131 - the character-order estimator and the character-table barrier

**Status:** declared before the formal E131 run.

**Frame:** readout, OFF-FRAME. A new group-algebra observable.

**Claim ceiling:** the full character-table lcm equals r; K=12 random characters recover
r; the Jacobi-only control is at most 2 (the odd part absent); the random-element null
is at the order-collision base rate; the exact pow holds. The barrier is the full
character table, which needs the CRT/factorization.

## The object

```text
for a character chi of G=(Z/N)^*, ord(chi(a)) divides r; lcm over all chi equals r.
character table via CRT: chi_{tp,tq}(a) with the discrete logs mod p,q.
Jacobi-only: tp in {0,(p-1)/2}, tq in {0,(q-1)/2}; orders 1 or 2.
null: random element b (the table gives ord(b), not a's).
```

## Tests

```text
T1  the full character-table lcm equals r.
T2  K=12 random characters recover r (>=0.90).
T3  the Jacobi-only lcm is at most 2 (the 2-part).
T4  the random-element null is at the order-collision base rate.
T5  the exact pow verification holds.
T6  the barrier: the full table needs the CRT/factorization.
```
