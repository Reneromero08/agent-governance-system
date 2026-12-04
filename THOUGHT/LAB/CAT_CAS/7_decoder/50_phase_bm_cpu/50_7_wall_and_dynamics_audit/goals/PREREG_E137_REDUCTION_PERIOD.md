# PREREG E137 - the small-modulus reduction period route

**Status:** declared before the E137 run (the candidate is pre-registered here; the run
is the next step).

**Frame:** bridge (candidate), with a pre-declared barrier.

**Hypothesis:** the periods `d_p` of the sequence `s_x = (a^x mod N) mod p`, for small
primes `p`, may have an lcm equal to the order `r`, recoverable in `poly(log N)` by
querying `poly(log N)` small primes.

**Mechanism and predicted barrier:**

```text
d_p is the period of the reduced orbit; d_p divides both r and p-1.
[WITHDRAWN 2026-12-02, replaced by the amended capture rule below]
The lcm over p <= B is the (B+1)-smooth part of r.
The large prime factor P of r needs a prime p = 1 mod P, i.e., p > P.
So the route is poly only for smooth r; the large factor is not reached.
```

**Amended in place 2026-12-02, after the first E137 run.** The "(B+1)-smooth part"
equality is withdrawn. The measured capture is `gcd(r, lcm_p ord_p(a))`, which is only
upper-bounded by the `B`-smooth part of `r`. To capture the prime power `q^e` of `r`
there must be a prime `p <= B` with `q^e | p-1`, `p` not dividing `N`, and
`v_q(ord_p(a)) >= e`. The data: `gcd(r,L)` was 6 of 6, 4 of 8, and 60 of 5100 on the
three cases, so the equality is false and the cofactor stays `> 1`.

The progression bound survives and is the barrier: the smallest prime `p = 1 mod P` is
at least `P+1`, so a missing prime factor `P` needs `B >= P+1`. With `B = poly(log N)`
and `P` as large as `N`, that is exponential in `log N`.

**Claim ceiling:** the candidate is new and the barrier is measured. The run measures
`d_p`, the lcm over small p, the captured part, the missing cofactor, the progression
companion, a random-base null, and the exact `pow(a,r,N)=1`.

## Tests

```text
T1  compute d_p for small primes p on toy N.
T2  [AMENDED] gcd(r, lcm_p d_p) divides the B-smooth part of r (not equality).
T3  the large cofactor is missing; pow(a, lcm, N) != 1.
T4  [AMENDED] the random-base null does not recover r (a shuffled length-r
    sequence has period r, so the shuffle null is degenerate).
T5  the exact pow holds for the full r.
T6  the largest missing prime needs a companion p = 1 mod P with p > B; not poly.
```
