# PREREG E63 - the adaptive cosine zoom (ACZ) re-encoding of 50.14

**Status:** declared before the E63 run. Predictions are fixed here; the run does not
tune them.

**Claim ceiling:** a conditional algorithmic re-encoding of the 50.14 fixed-point
construction on a tunable-frequency cosine oracle. Not a physical demonstration, not a
recovery of the orientation bit, not a general RSA break.

## The construction

50.14 (from `49_14_substrate.py` and the fold audit): `N = 2^n`; secret `d` in
`[1, N/2)` by the public range prior; the oracle `O(k)` returns `b = +1` with
`p = (1 + cos(2 pi k d / N))/2`, else `-1`. The public fixed score
`sum_i b_i cos(2 pi k_i x / N)` with `M ~ sqrt N` random `k_i`, plus the forward walk
`f(x) = x if accept(x) else x+1`, needs `O(N)` evaluations.

## The candidate

The same even cosine oracle; the only change is that `k` is chosen from the current
posterior, so every query is read in its monotone regime. Two stages:

```text
zoom grid    B = 256 points over the current interval; Q = 32 queries at
             k = floor(N / (2W)); update w *= (1 + b cos) / 2; keep the
             0.05%..99.95% posterior interval; re-grid; until W <= 1 or 128n queries.
local grid   81 candidates est +- 40; entropy-greedy k; up to 64 queries; MAP.
```

The work is `O(B Q log N + 81 * 64) = O(log N)`; the queries are `O(log N)`.

## Predictions

```text
P1  exact recovery of d at n = 8,10,12,14,16 is >= 95% over 50/50/50/20/10 trials.
P2  the median query count grows at most linearly in n (log-log slope <= 2) and the
    median is <= 64n.
P3  d = N/2 - 1 recovers at every n.
P4  the reflected secret d' = N - d maps to the lower reflection, not d'; the
    orientation bit is not recovered, consistent with the wall.
P5  the fixed-random MAP control at the same query budget succeeds, but its work
    (N/2) * T exceeds the ACZ work by a factor that grows with N; the single-k
    control fails at the same budget.
```

## Falsifiers

```text
P1 fails if exact recovery is < 95% at any n.
P2 fails if the median log-log slope is > 2 or the median is > 64n.
P5 fails if the fixed-random work ratio does not grow with N.
The candidate is not a crossing if it needs the exact posterior over N points, or if
the work grows with N.
```

## Controls

```text
fixed random    same query budget T = 30n, random k, exact grid MAP over N/2 points.
single k=1      same budget, k = 1 only, exact grid MAP.
construction    the 50.14 budget M = max(4*ceil(sqrt N), 48n), random k, exact grid.
orientation     the upper-half secret N-d under the lower-half prior must return the
                reflection; the orientation bit is not claimed.
edge            d = N/2 - 1.
```
