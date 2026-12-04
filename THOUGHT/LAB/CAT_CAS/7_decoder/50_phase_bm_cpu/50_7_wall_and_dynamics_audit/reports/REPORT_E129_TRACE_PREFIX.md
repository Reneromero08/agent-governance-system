# E129 - the group-algebra trace prefix and the first-jump barrier

**Prereg:** `goals/PREREG_E129_TRACE_PREFIX.md`
**Code:** `experiments/E129_trace_prefix.py`
**Run:** `experiments/E129_run.txt`
**Data:** `experiments/E129_trace_prefix.json`

**Frame:** readout, OFF-FRAME. A new group-algebra line.

---

## 1. The observable

The multiplication-by-`a` permutation on `(Z/N)^*` has traces

```text
t_k = gcd(a^k - 1, N),   k = 1..K,   K = 256 (poly(log N) for N ~ 2^20).
```

These are the power sums of the cycle structure; the period of the trace sequence is the
order `r`. The `poly(log N)`-parameter observable is the prefix `t_1..t_K`; the prefix
period `d` is the smallest `d` with `t_{k+d}=t_k`, and the candidate passes only if
`pow(a,d,N)=1`.

## 2. The run

```text
small N=77  a=2 r=30  rp=3  rq=10  first_jump=3   period=30  cand=30  rec=True  null 0.00
small N=91  a=2 r=12  rp=3  rq=12  first_jump=3   period=12  cand=12  rec=True  null 0.00
small N=119 a=2 r=24  rp=3  rq=8   first_jump=3   period=24  cand=24  rec=True  null 0.00
large N=1022117 a=5 r=127512 rp=504 rq=1012 first_jump=504 all_one=True period=1 cand=None null 0.00
large N=1028171 a=2 r=256536 rp=504 rq=1018 first_jump=504 all_one=True period=1 cand=None null 0.00
large N=1030189 a=2 r=42840  rp=504 rq=340  first_jump=340 all_one=True period=1 cand=None null 0.00
```

Checks 5/5:

```text
PASS C1 small-order cases recover r from the trace prefix
PASS C2 large-order cases are blind: prefix all one and no valid r
PASS C3 the shuffled null is at chance (<=0.10)
PASS C4 the exact pow verification holds for the recovered cases
PASS C5 the barrier: the first jump exceeds K for the large cases
```

## 3. The barrier

The first jump of the trace sequence is `min(r_p, r_q)`, the smallest order modulo a
factor. It can be as large as `sqrt(N)`. A `poly(log N)` prefix cannot see it: for the
large cases the first jump is 340-504, above `K=256`, so the prefix is all one and the
order is invisible.

The full trace sequence to `r` is the `r-1`/`p-1` method: `O(r)` gcds, not polynomial.
The best classical structured route is the QS/ECM/GNFS (E48/E95): subexponential, still
far from `poly(log N)`.

## 4. The wall

```text
1  the trace prefix recovers r only when r <= K/2 (small-order cases).
2  the large cases have first jump > K; the prefix is all one and blind.
3  the barrier is the first jump min(r_p, r_q) ~ sqrt(N), not a parameter count.
4  the next route is the full trace/ECM/QS (E48/E95): subexponential, not poly.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
