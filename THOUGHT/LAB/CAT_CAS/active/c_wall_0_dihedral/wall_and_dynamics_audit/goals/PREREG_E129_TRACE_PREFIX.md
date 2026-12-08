# PREREG E129 - the group-algebra trace prefix and the first-jump barrier

**Status:** declared before the formal E129 run.

**Frame:** readout, OFF-FRAME. A new group-algebra line.

**Claim ceiling:** the trace prefix recovers r when r <= K/2 (small-order cases); for
large-order cases the prefix is all one and blind; the shuffled null is at chance; the
exact pow holds. The barrier is the first jump min(r_p,r_q) > K, not a parameter count.

## The object

```text
t_k = gcd(a^k - 1, N), k=1..K, K=256 (poly(log N) for N~2^20)
the trace sequence has period r; the first jump is min(r_p, r_q).
prefix period d = smallest d with t_{k+d}=t_k for all k<=K-d; candidate d if pow(a,d,N)=1.
null: shuffle the trace prefix.
```

## Tests

```text
T1  small-order cases recover r from the trace prefix.
T2  large-order cases are blind: prefix all one and no valid r.
T3  the shuffled null is at chance (<=0.10).
T4  the exact pow verification holds for the recovered cases.
T5  the barrier: the first jump exceeds K for the large cases.
```
