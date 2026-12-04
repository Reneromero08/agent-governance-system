# E137 - the small-modulus reduction period route

**Prereg:** `goals/PREREG_E137_REDUCTION_PERIOD.md` (amended in place 2026-12-02)
**Code:** `experiments/E137_reduction_period.py`
**Run:** `experiments/E137_run.txt`
**Data:** `experiments/E137_reduction_period.json`

**Frame:** bridge. CONSTRUCTION INPUTS: `N`, `a`, the small odd primes `p <= B` (not
dividing `N` or `a`), and the reduced period `d_p = ord_p(a)`. VERIFICATION INPUTS:
the lcm `L` of the `d_p`, the captured part `gcd(r,L)`, the `B`-smooth part of `r`, the
missing cofactor, the progression companion, the random-base null, and `pow(a,r,N)=1`.

---

## 1. The candidate

For small primes `p`, the sequence `s_x = (a^x mod N) mod p` has period `d_p`. The
candidate was: the lcm of the `d_p` over `poly(log N)` small primes equals `r`.

The prereg predicted the lcm would be the `(B+1)`-smooth part of `r`. **The first run
falsified that equality.** `gcd(r,L)` was 6 of 6, 4 of 8, and 60 of 5100. The prereg is
amended in place: the measured capture is `gcd(r,L)`, and it is only upper bounded by
the `B`-smooth part.

## 2. The measurement

```text
N=413   r=174  smooth_B=6    L=360  captured=6   cofactor=29  missing {29}    pprog=59
N=901   r=104  smooth_B=104  L=180  captured=4   cofactor=26  missing {2,13}  pprog=53
N=10403 r=5100 smooth_B=5100 L=360  captured=60  cofactor=85  missing {5,17}  pprog=103
positive control N=1147 r=180 L=360 captured=180
null 0.0 on all three cases
```

Checks 6/6:

```text
PASS C1 every reduced period divides p-1
PASS C2 gcd(r,L) divides the B-smooth part; every missing power has no witness
PASS C3 r does not divide L; pow(a,L,N)!=1; cofactor > 1
PASS C4 the exact pow holds for r
PASS C5 the largest missing prime needs a companion p = 1 mod P with p > B
PASS C6 the random-base null does not recover r
```

`C2` is an implementation audit of the capture rule (the lcm cannot miss a witness it
contains); the barrier is `C3` + `C5`.

## 3. The capture rule

To capture the prime power `q^e` of `r`, there must be a prime `p <= B` with

```text
q^e | p-1,   p does not divide N,   v_q(ord_p(a)) >= e.
```

The measured misses are exactly of this form:

```text
29 needs p = 1 mod 29  -> 59  > B=20
13 needs p = 1 mod 13  -> 53  > B=20
17 needs p = 1 mod 17  -> 103 > B=20
2^3 at N=901 needs 8 | p-1, i.e. p=17, but 17 divides N
```

The last row is why `N=901` captures only `4` of the `2^3`: the only small prime that
supplies the third factor of two is 17, and `17 | 901`.

The positive control `N=1147` has `r=180=2^2*3^2*5`; its prime powers have companions
`5` (for 4), `19` (for 9), and `11` (for 5), all `<= 20`, so the full `r` is captured.
That is the mechanism working. It works only while every prime power of `r` has a
companion below `B`.

## 4. The barrier

The smallest prime `p = 1 mod P` is at least `P+1`. A missing prime factor `P` of `r`
therefore needs `B >= P+1`. Since `r` can have a prime factor as large as `N`, `B` must
grow like `N`, which is exponential in `log N`. `poly(log N)` small primes cannot reach
it.

The route is a smooth-part sieve in disguise: it recovers the part of `r` whose prime
powers have small companions, and misses the large factor. It is the same shape as the
bounded-character barrier (E132) and the trace-prefix barrier (E129): a smooth part is
visible, the large cofactor is not.

## 5. The wall

```text
1  d_p = ord_p(a) divides p-1; the lcm is only upper bounded by the B-smooth part.
2  gcd(r,L) was 6/6, 4/8, 60/5100; the cofactor stayed > 1 on all cases.
3  a missing prime P needs a companion p = 1 mod P, at least P+1.
4  the positive control N=1147 is fully captured only because all its companions <= B.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
