# PREREG E171 - the depth-2 FM public arithmetic phase

**Status:** declared before the first E171 capture. E170 passed the first sideband pair
(475/525) for supplied phases. E171 adds the second pair (450/550) and encodes a public
arithmetic phase from the E156 small-order base and a random base, not an arbitrary
supplied vector.

**Frame:** bridge. It carries the small-order, random-base, and random-phase null
families, the second sideband pair, and the pi fold.

**Hypothesis:** the second sideband pair reads `2*phi mod pi`; the first pair resolves
its branch, giving a depth-2 read of `phi mod pi`. The public arithmetic phases from the
E156 small-order base and the random base are read; the random null matches the random
base. The carrier is faithful.

**Predicted outcome:** the zero FM tone is live; the depth-2 read and inverse residual
are below 0.2 rad for the public small/large and the null patterns. No order is
computed.

## The object

```text
carrier:    500 Hz; modulation 25 Hz; beta=1
pairs:      first 475/525; second 450/550
read:       first = phi mod pi; second = 2*phi mod pi; branch by first
small:      E156 small-order base r=1024, phi_i = 2*pi*(a^i mod N)/N mod pi
large:      E156 N, base a=2, phi_i = 2*pi*(2^i mod N)/N mod pi
null:       uniform random phi in [0,pi)
```

## Tests

```text
T1  the zero FM tone is detected.
T2  the small-order depth-2 read error < 0.2 rad.
T3  the large depth-2 read error < 0.2 rad.
T4  the null depth-2 read error < 0.2 rad.
T5  the small restoration residual < 0.2 rad.
T6  the large restoration residual < 0.2 rad.
T7  the null restoration residual < 0.2 rad.
T8  the three read errors agree within 0.1 rad.
T9  no jackpot, no general RSA, no poly(log N) claim.
```
