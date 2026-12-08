# PREREG E126 - the birthday-collision order readout and the injectivity wall

**Status:** declared before the formal E126 run.

**Frame:** readout, OFF-FRAME. Resolves the collision line.

**Claim ceiling:** injective signatures recover r at O(sqrt r) samples with the shuffled
null at chance and exact pow; non-injective signatures fail. An injective signature
needs Omega(r) values, so the O(sqrt r) samples do not remove the Omega(r) signature.

## The object

```text
signature S(v) = (popcount(v), popcount(a v), popcount(v^2), v & 255, (v>>8) & 255)
sample L = 4 sqrt(r) positions x_i in [0, 8r); S(a^{x_i} mod N)
group equal signatures; distances |x_i - x_j|; gcd -> candidate r; pow check.
null: shuffle the signature rows.
```

## Tests

```text
T1  some cases are injective and some are not.
T2  injective cases recover r at L=4 sqrt(r) (>=0.80).
T3  non-injective cases fail (<=0.20).
T4  the shuffled null is at chance (<=0.10).
T5  the injective cases have unique=r exactly.
T6  the sample cost is O(sqrt r).
```
