# PREREG E132 - the bounded-order character barrier

**Status:** declared before the formal E132 run.

**Frame:** readout, OFF-FRAME. A new group-algebra observable.

**Claim ceiling:** the full character lcm equals r; the order<=B characters give the
B-bounded part (max prime powers <=B); the large cofactor is missing and pow(a,small,N)
!=1; the exact pow holds for r. The fixed-order symbols are poly via reciprocity but
only cover bounded orders; the large cofactor needs an order-Omega(r) character.

## The object

```text
p=7 (r_p=3), q with 2 a primitive root and a prime factor >B in q-1.
r = lcm(3, q-1); B=12.
full lcm over all character orders = r.
small lcm over orders <=B = product of max prime powers <=B dividing r.
cofactor = r/small; pow(a,small,N) != 1; pow(a,r,N) = 1.
null: a random exponent/element is not the order.
```

## Tests

```text
T1  the full character-table lcm equals r.
T2  the order<=B lcm equals the B-bounded part of r.
T3  the cofactor is >1 and pow(a,small,N)!=1.
T4  the exact pow holds for the full r.
T5  the bounded-order characters miss the large cofactor.
T6  the random-element null is not a signal.
```
