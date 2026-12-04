# V15: Catalytic, But Not Faster

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** fourteenth pass; makes the V14 phase source catalytic and
  measures restoration, reuse, and hit rate
- **Claim ceiling:** measured restoration errors, reuse counts, and hit
  rates. No claim that catalysis beats the classical `O(sqrt(N))` search;
  no `P = BQP`, no `P = NP`.

## 0. The question

V14 prepared a fresh random phase ramp for every trial and discarded it. That
is not catalytic. The lab's catalytic law is:

```text
borrow a dirty carrier
-> use it
-> restore it exactly with a public inverse
-> reuse the same carrier
```

V15 makes the phase source catalytic:

```text
carrier theta0
-> public phase shift delta
-> readout peak j
-> factor test gcd(a^j - 1, N)
-> public inverse phase shift -delta
-> verify theta == theta0
-> reuse the same carrier
```

The carrier is one Gaussian phase ramp. The phase shift is public. The inverse
is public. The carrier is restored and reused for 10,000 trials.

## 1. Restoration and reuse

```text
N    hits   frac  E[tr]  cat hit  noncat hit  restore err  reuses
15      4 0.2857   3.50   0.5033      0.5692     1.42e-14   10000
21     10 0.5000   2.00   1.0000      1.0000     1.42e-14   10000
35     15 0.4412   2.27   0.7382      0.7095     2.84e-14   10000
55     14 0.2593   3.86   0.4984      0.5262     5.68e-14   10000
77     28 0.3684   2.71   0.6760      0.6861     5.68e-14   10000
91     23 0.2556   3.91   0.5166      0.5109     5.68e-14   10000
143    21 0.1479   6.76   0.2864      0.2882     1.14e-13   10000
```

The carrier is restored to `1e-14` to `1e-13` and reused 10,000 times. The
catalytic hit rate is the same as the non-catalytic control within finite-sample
noise. The small differences come from the fixed carrier `k0` and the finite
set of phase shifts; the candidate distribution is the same random lag
distribution.

The restoration is exact in the Gaussian representation: the phase shift and
its inverse are public unitaries on the same state, not a snapshot or a reset.
The carrier is genuinely borrowed, used, restored, and reused.

## 2. Cost

```text
N    cat total  noncat total  classical O(sqrtN)
15       310.1         992.6                3.9
21       268.5       1,066.5                4.6
35       565.6       3,183.6                5.9
55     1,650.8      12,894.3                7.4
77     1,727.8      17,402.8                8.8
91     3,029.5      34,721.3                9.5
143    8,857.2     145,197.4               12.0
```

The catalytic total is `O(N^1.5 log N)` versus the non-catalytic `O(N^2.5)`.
Catalysis removes the state-preparation term. It does not change the number of
trials: the candidate is still a random lag, and the expected trials are
`~1/frac`, which is `O(sqrt(N))`.

The classical `O(sqrt(N))` sample search is still cheaper by a factor of
`N log N`. The catalytic version is better than V14, but not better than the
classical fallback.

## 3. What is catalytic and what is not

Catalytic in V15:

- one carrier, borrowed and reused;
- a public phase shift and a public inverse;
- exact restoration to machine precision;
- no snapshot, no reset, no re-preparation.

Not catalytic in V15:

- the candidate is a random lag; the readout is a measurement;
- the factor test is classical;
- the phase shift is a public scan, not a physical source correlated with `d`;
- the search over phase shifts is the classical random search.

The QEMU V1 and V11 are the quantum catalytic versions: V1 restores a
four-mode two-boson carrier with a public adjoint and reuses it; V11 restores a
96-dimensional dual-rail carrier across nine generations. V15 is the
Gaussian/classical catalytic version of the same law.

## 4. The verdict

The computation is catalytic now. The carrier is restored and reused. The
restoration error is `1e-14` to `1e-13`. The hit rate is unchanged.

Catalysis is necessary for the lab's architecture, but it is not sufficient
for the speedup. The missing resource is the phase source correlated with `d`,
not the restoration. The random phase source is a candidate generator; the
catalytic loop restores the generator, but the generator still samples random
lags.

The data-processing bound stands: if the public state is identical for `d` and
`N-d`, no channel, catalytic or not, can distinguish them. The catalytic loop
does not break that bound. It only makes the carrier reusable.

## 5. Reproduction

```text
python3 exp_v15_catalytic.py
```

NumPy only. Results in `exp_v15_catalytic_results.json`.
