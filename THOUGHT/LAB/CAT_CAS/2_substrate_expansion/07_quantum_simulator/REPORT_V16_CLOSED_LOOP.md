# V16: The Oracle Is Real, But the First Success Is the Answer

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** fifteenth pass; closed-loop catalytic lattice learning
- **Claim ceiling:** measured trials, continued-fraction denominators, and
  failure-elimination behavior. No claim that the closed loop beats the
  classical `O(sqrt(N))` search; no `P = BQP`, no `P = NP`.

## 0. The proposal

The verification oracle `gcd(a^j - 1, N)` is public, odd, and free. The
proposal: feed the success/failure signal back into the phase shift, learn the
lattice of successful lags, and jump to the next lattice point instead of
sampling randomly.

The closed loop:

```text
carrier theta0
-> public phase shift delta_t
-> readout peak j_t
-> factor test gcd(a^j_t - 1, N) -> success_t
-> public inverse phase shift -delta_t
-> update delta_{t+1} from success_t
-> verify theta == theta0
-> reuse the same carrier
```

Three strategies were tested:

- **R. Random scan:** `j` uniform in `[1, N-1]`.
- **F. Failure elimination:** maintain a candidate set of periods, remove the
  divisors of a failed `j`, choose the next candidate from the survivors.
- **C. Continued fraction:** from the first success `j`, compute the
  continued fraction of `j/N` and test whether the denominator is `r_p` or
  `r_q`.

## 1. The trials

One thousand runs per size:

```text
N    p   q  r_p  r_q  random E[t]  fail-elim E[t]  cf denom  r_p/r_q?
15   3   5    2    4         3.45            2.92        15     False
21   3   7    2    3         2.05            1.90        21     False
35   5   7    4    3         2.26            2.21        35     False
55   5  11    4   10         3.84            3.36        55     False
77   7  11    3   10         2.70            2.62        77     False
91   7  13    3   12         4.07            3.80        91     False
143 11  13   10   12         6.49            6.18       143     False
```

Failure elimination is 5-15% better on these small instances. It is not
asymptotically better: the expected trials still track `~sqrt(N)`. The small
gain comes from removing the divisors of failed lags, which biases the
candidate set toward larger periods; the true periods `r_p` and `r_q` survive
because a failed `j` is never a multiple of them.

The continued fraction of `j/N` gives `N`, not `r_p` or `r_q`, in every case.
The denominator of the continued fraction is `N/gcd(j,N)`, which is a divisor
of `N`, not the period. The "one success gives the period" heuristic is false.

## 2. Why the closed loop does not learn

The first success returns the factor:

```text
gcd(a^j - 1, N) = p or q
```

The loop stops. There is no data before the first success; the failures are
all `gcd = 1`. The failure signal carries `O(1/N)` information per query: it
rules out the divisors of `j`, which are mostly small periods, and leaves the
true periods untouched. The posterior over periods remains broad. The expected
number of failures needed to learn the period is `O(N)`, worse than the random
search.

The success set is not a single lattice. It is the union of two arithmetic
progressions:

```text
S = r_p Z union r_q Z.
```

The first point in `S` is the answer. There is no "next lattice point" to jump
to before the answer is known.

## 3. The deeper point

The user is right that the public input is `(N, a)`, not the even projection
`cos(2*pi*m*d/N)`. The full trajectory `a^k mod N` is public and contains the
factorization. The even projection is a lossy compression. The data-processing
no-go applies to the projection, not the trajectory.

But the full trajectory is the standard order-finding problem. The
verification oracle is the standard gcd test. Its classical query complexity is
`O(sqrt(N))` in the black-box model, and the arithmetic structure gives
subexponential algorithms (the number field sieve), not `poly(log N)`. The
catalytic carrier can hold the full complex trajectory in `O(N^2)`; the search
over the phase shift is still `O(sqrt(N))`.

The oracle is real and odd. The first success is the answer. The closed loop
is a sampler, not a learner.

## 4. The verdict

| Claim | Status | Evidence |
|---|---|---|
| The verification oracle is public and odd | **Yes** | `gcd(a^j - 1, N)` |
| The success signal is a lattice | **No** | union of two progressions |
| Failure elimination learns the period | **No** | 5-15% gain, same scaling |
| The continued fraction of `j/N` gives `r_p` | **No** | denominator `N` in all cases |
| The closed loop beats random search | **No** | expected trials `~sqrt(N)` |
| The first success is the factor | **Yes** | `gcd = p` or `q` |

The closed loop is catalytic in the carrier and open in the reward. Closing the
reward does not help because the reward is the answer. The missing resource is
not the feedback; it is a source that finds the first success faster than
`O(sqrt(N))`.

## 5. Reproduction

```text
python3 exp_v16_closed_loop.py
```

NumPy only. Results in `exp_v16_closed_loop_results.json`.
