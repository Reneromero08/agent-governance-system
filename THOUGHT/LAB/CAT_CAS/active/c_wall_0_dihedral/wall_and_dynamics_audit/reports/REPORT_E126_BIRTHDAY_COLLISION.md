# E126 - the birthday-collision order readout and the injectivity wall

**Prereg:** `goals/PREREG_E126_BIRTHDAY_COLLISION.md`
**Code:** `experiments/E126_birthday_collision.py`
**Run:** `experiments/E126_run.txt`
**Data:** `experiments/E126_birthday_collision.json`

**Frame:** readout, OFF-FRAME. Resolves the collision line.

---

## 1. The method

The E125 signature is a function of `v = a^x mod N`. E126 samples `L = 4 sqrt(r)`
positions `x_i` uniformly in `[0, 8r)`, computes the signature, groups equal signatures,
and gcds the distances `|x_i - x_j|`. If the signature is injective on the orbit, a
collision means the phases are equal, so every distance is a multiple of `r`; the gcd is
`r` and the exact check is `pow(a, r, N) = 1`. The null is the shuffled signature rows.

Two signatures:

```text
rich:   (popcount(v), popcount(a v), popcount(v^2), v & 255, (v>>8) & 255)
coarse: (popcount(v), popcount(a v), popcount(v^2))
```

## 2. The run

```text
N=47053  r=7770   L=353   rich unique 7770/7770   rec 1.00 null 0.00 | coarse 687/7770  rec 0.00
N=67591  r=2096   L=183   rich unique 2096/2096   rec 1.00 null 0.00 | coarse 488/2096  rec 0.00
N=136891 r=22692  L=603   rich unique 22692/22692 rec 1.00 null 0.00 | coarse 1180/22692 rec 0.00
N=272483 r=67860  L=1042  rich unique 67747/67860 rec 1.00 null 0.00 | coarse 1506/67860 rec 0.00
```

Checks 6/6:

```text
PASS C1 the rich signature recovers r at L=4 sqrt(r) (>=0.80)
PASS C2 the coarse signature fails on the large cases (<=0.20)
PASS C3 the coarse signature has many more collisions than the rich
PASS C4 the shuffled null is at chance (<=0.10)
PASS C5 the sample cost is O(sqrt r) (L=4 sqrt(r))
PASS C6 the rich signature is injective or near-injective (unique >= 0.99 r)
```

The rich signature is injective for the first three cases and near-injective for the
fourth (113 collisions in 67860); the few false pairs are too rare to be sampled at
`L=1042`, so the recovery stays 1.00. The coarse signature has 10-45x fewer unique
values and its collisions are mostly false; the gcd never verifies.

## 3. What it means

The birthday-collision readout is a working `O(sqrt r)` order finder on the tested
cases: `L = 4 sqrt(r)` samples, exact `pow` verification, shuffled null at 0.00. That is
a real improvement over E125's `O(r)` autocorrelation. It is not a jackpot: for RSA,
`r ~ N`, so `sqrt(r) ~ 2^1024`; the order matches the class-group/ECM `sqrt(N)` scale,
not `poly(log N)`.

The injectivity wall is the real constraint. A signature collision is a multiple of `r`
only if the signature is injective on the orbit. A compact signature has a birthday
collision count `~r^2/M_s`; the coarse 3-popcount signature has `M_s ~ (w+1)^3` and is
not injective for these `r`, so it fails. The rich signature has `M_s ~ (w+1)^3 2^16`
and stays injective up to `r ~ 10^5`; for larger `r` it will fail too, and the compressed
hash size must grow. **Correction (E127):** the `Omega(r)` is the image size, not the
description. The full value `v = a^x mod N` is injective and only `w` bits (poly(log N));
the compressed hash's collisions are a hash wall, not a fundamental signature-size wall.
The wall is the `O(sqrt r)` birthday sample count.

## 4. The wall

```text
1  the rich signature birthday readout recovers r at O(sqrt r) (exact pow, null 0.00).
2  the coarse signature fails; the injectivity wall is real.
3  the cost sqrt(r) is the class-group/ECM scale; for RSA it is 2^1024, not poly(log N).
4  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
