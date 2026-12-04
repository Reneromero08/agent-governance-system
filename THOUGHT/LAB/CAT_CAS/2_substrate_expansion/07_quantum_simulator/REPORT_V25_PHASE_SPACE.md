# V25: The Arithmetic Phase Space

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** twenty-sixth pass; arithmetic carrier, spectral flow, cost scaling
- **Claim ceiling:** measured alignment and sample cost on 32 semiprimes up to
  N=2021. No lower bound; no `P = NP`, no `P = BQP`.

> **Correction (V29):** the `M_min ~ N^1.516` below is an artifact of the
> continued-fraction readout, which needs `M > r^2`. The autocorrelation readout
> (`IFFT(|FFT(g)|^2)`, already used by the lab in Exp 20.6) needs only
> `M ~ 1.25-3 r`; re-measured on 29/32 instances. The conclusion that the
> spectral method loses to rho and to the Exp 20.10 scanner is unchanged. See
> `REPORT_V29_REPO_VERIFY.md`.

## 0. What was run

V24 concluded that the violated-clause objective is misaligned with the factor.
V25 replaces the Tseitin multiplier with the arithmetic phase space and tests
whether the encoding was the problem.

Four measurements on 32 odd semiprimes up to `N = 2021`, base `a = 2`:

```text
A  gradient ascent on the spectrum of s(x) = a^x mod N
B  the pointwise residual J(r) = |a^r mod N - 1|_circ / N
C  the divisor comb and the cost of scanning it
D  the minimum spectral budget M_min for the order readout
```

Readout discipline: from a peak at bin `k` of an `M`-point FFT, the continued
fraction of `k/M` gives a denominator `den`, and only `den` and its first
`8` multiples are tested. Testing all multiples up to `N` was excluded,
because that is a brute-force search disguised as a readout. An earlier run of
this experiment did test all multiples and reported spuriously small budgets;
that version was discarded.

## 1. The spectral objective is aligned: no false floors

Gradient ascent on the zero-padded spectrum, budget `M = 4r^2`:

```text
hit rate: mean 0.799, min 0.053, max 1.000, n = 30
skipped (needs M > 2^20): N=1349 (r=630), N=1909 (r=902)
```

The low outliers are readout artifacts, not misalignment. A peak at bin
`j*M/r` yields `den = r/gcd(j,r)`, so recovering `r` needs `gcd(j,r)`
multiples tested. With `MAX_MULT = 8`, peaks with `gcd(j,r) > 8` fail even
though they sit exactly on `j/r`. For `N=1247`, `r=28`, a random peak is very
likely to have a large gcd, which is why that instance scores `5.3%`.

The per-instance readout settles this. Sampling the top 8 global peaks and
retrying until a candidate verifies, as Shor's readout does:

```text
top-8 peak readout hit rate: 1.0000 (30/30)
```

So the per-start figure of `79.9%` measures the gcd of whichever basin a random
start happened to land in. It is not a measure of alignment. With the standard
retry, the arithmetic spectral objective recovers the order on every instance
tested.

The structural point is what matters:

```text
number of spectral maxima:  1, 2, 5, 8, 14, 29, 43, 98, 125, 203, ...
expected (r-1)/2:           1.5, 2.5, 5.5, 9.5, 14.5, 29.5, 43.5, 98.5,
                            125.5, 197.5, ...
```

Every maximum is at `j*M/r`. There is **no spurious peak and no false floor**:
every start climbs to a true period multiple, and multiplying up recovers `r`.
At `N=851` the ascent found `203` maxima against an expected `197.5`.

This is the direct answer to the V25 prediction for this functional: the
arithmetic phase-space flow has near-solutions that are **exactly** on the
witness, not `21-40` flips away. Hamming distance is `0`.

## 2. The pointwise residual is not aligned: it has false floors

The same carrier, a different functional. `J(r) = |a^r mod N - 1|_circ / N`:

```text
N     r   local minima  on witness multiples  descent hit  steps med
15    4              3                    3       100.0%          1
21    6              6                    3        76.5%          1
35   12             10                    2        32.3%          1
77   30             25                    2        16.4%          1
143  60             46                    2        10.1%          1
437 198            143                    2         4.2%          1
851 396            282                    2         2.4%          1
```

Mean descent success `23.18%`, minimum `2.36%`. The descent terminates in
`1` step everywhere: `J` is pseudorandom in `r`, so it has no gradient
structure at all. The number of local minima grows roughly as `N/3`, and only
`2-12` of them are on witness multiples.

So the prediction **fails for this functional**. `J(r)` behaves like the SAT
clause count: rugged, full of spurious minima, and misaligned. The arithmetic
carrier does not automatically give an aligned objective.

## 3. What actually distinguishes the two

The SAT clause count and the pointwise residual are both **local**: each
evaluates one candidate and reports a number. The Fourier spectrum is
**global**: it integrates over all `x` and reports the period.

That is the real variable, not `SAT versus arithmetic`:

| Functional | Aggregation | Aligned | False floors |
|---|---|---|---|
| SAT violated-clause count | local | no | yes, `21-40` flips |
| Pointwise order residual `J(r)` | local | no | yes, `282` minima |
| Fourier spectrum of `a^x mod N` | global | yes | none |

V24 and V25B agree: local objectives are misaligned. V25A shows the fix is
global aggregation, not a change of number system.

## 4. The divisor comb is trial division

The comb formulation `theta_m = 2 pi m d / N` has alignment invariant
`gcd(d, N)`. Any test of that invariant is a gcd computation, and a scan over
`d` is trial division:

```text
N     sqrt N  candidates scanned  factor found  scanned/sqrt N
143       11                   10            11            0.91
187       13                   10            11            0.77
221       14                   12            13            0.86
323       17                   16            17            0.94
391       19                   16            17            0.84
493       22                   16            17            0.73
```

Median `11` candidates, maximum `18`. The scan stops at the smallest prime
factor `p_min`, so the cost is `p_min`, which for a balanced semiprime is
`~sqrt(N) = 2^{b/2}`. The comb is perfectly aligned and still exponential in
the bit length `b`. Alignment does not imply speed.

## 5. Cost: the aligned objective needs superlinear samples

Minimum budget for the continued-fraction readout:

```text
N      r    M_min   M/N    M/r   M/r^2
15     4       16   1.07   4.00   1.000
91    12      256   2.81  21.33   1.778
391   88     2048   5.24  23.27   0.264
851  396    32768  38.51  82.75   0.209
1909 902    65536  34.33  72.66   0.081
2021 322    32768  16.21 101.76   0.316

fit: M_min ~ N^1.516 over 32 instances
     M_min ~ r^1.543
```

`M_min ~ N^1.5` is polynomial in `N` and **exponential in the bit length**:
`N^1.5 = 2^{1.5 b}`. That is the same trap as the lab's earlier `O(sqrt N)`
claims, `2^{b/2}`.

At `N=91`: the spectral method succeeds with `256` samples; the SAT flow burns
`10,000` steps (`~22 s`) and fails. That is `39x` fewer samples and a success
instead of a failure. At `N=851`: `32,768` samples.

### 5.1 The spectral method loses to trial division

The honest baseline for factoring is not DPLL and not random search. It is
trial division, which needs `p_min` operations. Measured against it:

```text
N      p_min   trial div ops   M_min    M_min / trial
15         3               2      16              8.0
91         7               6     256             42.7
391       17              16    2048            128.0
851       23              22   32768           1489.5
1909      23              22   65536           2978.9
2021      43              42   32768            780.2

spectral more expensive than trial division: 32/32 instances
ratio range: 1.3x to 2978.9x
```

On every instance tested, the aligned arithmetic method is more expensive than
the trivial classical algorithm. Trial division is `O(N^{1/2})`; the spectral
method is `O(N^{3/2})`. The aligned objective is not a fast algorithm.

### 5.2 The lab has been using the wrong baseline

Timing against DPLL on the Tseitin CNF:

```text
N      trial div ops   spectral samples   spectral s   DPLL s   speedup
91                 6               256       0.0010   0.0846     83x
391               16              2048       0.0003   0.9055   2637x
851               22             32768       0.0042   8.4125   2009x
1909              22             65536       0.0073  46.8494   6397x
```

The spectral method beats DPLL by `83x-6397x`, and this is a real measurement.
But DPLL is a generic SAT solver applied to a factoring instance, and it is a
weak factoring algorithm. Trial division solves `N=1909` in `22` operations
while DPLL needs `46.8 s`. So the `6397x` speedup is a speedup over a bad
baseline.

This matters for the whole branch. The V19-V24 factoring line compared the
phase selector against random search and against DPLL, never against trial
division. Trial division solves every instance used in those experiments in at
most `42` operations. Any claim from that line that is stated relative to DPLL
inherits the same weak baseline.

## 6. Comparison

| | SAT flow (V24) | Pointwise residual (V25B) | Spectral flow (V25A) | Trial division |
|---|---|---|---|---|
| Aligned with the factor | no | no | yes | yes |
| Near-solutions on the witness | no, `21-40` flips | no, `282` minima | yes, distance `0` | exact |
| Gradient available | yes, false floors | no, `1`-step descent | yes, monotone | exact test |
| Success at N=91 | no | `56%` | yes | yes |
| Cost | `10,000` steps, fail | `O(N)` scan | `O(N^{3/2})` samples | `O(N^{1/2})` |

The phase selector is not "SAT-bound" in the sense the proposal suggested. The
carrier can host an aligned objective, and that objective is `30/30` reliable.
But the aligned objective is `O(N^{3/2})`, which is worse than trial division's
`O(N^{1/2})`.

## 7. Verdict

| Claim | Result |
|---|---|
| The SAT encoding was the problem for alignment | **Yes** |
| The arithmetic carrier has no false floors | **Yes for the spectrum**, no for `J(r)` |
| A gradient flow on the arithmetic objective works | **Yes for the spectrum**, `30/30` |
| Near-solutions are Hamming-close to the witness | **Yes for the spectrum**, `0` |
| The phase selector is fundamentally SAT-bound | **No**, it can host the aligned functional |
| The aligned functional gives a fast classical algorithm | **No**, dominated by trial division `32/32` |
| The comb gives a fast algorithm | **No**, trial division, `O(p_min)` |
| The wall moves | **No**, it changes shape |

**The V25 prediction is half confirmed.** The encoding was the problem for
alignment: the spectral objective has no false floors, and the top-8 readout
returns the true order on `30/30` instances. But fixing alignment exposes a
different wall: the aligned objective is global, and evaluating it classically
costs `N^{3/2}` samples, which trial division beats by up to `2979x`.

Local objectives are cheap and misaligned. The global objective is aligned and
expensive. That trade-off is exactly the space Shor's algorithm occupies:
coherent evaluation of the global transform in `O(log N)` qubits and `O(1)`
samples.

So the separation is not in the objective and not in the number system. It is
in **how many evaluations you can afford**. That is a quantum resource, and
this experiment localizes it precisely.

`P = BQP` is still not close, and now the reason is sharper: the lab can build
the aligned carrier, but not sample it cheaply.

## 8. The next test

The open question is now narrow and quantitative:

```text
can the spectral objective be evaluated without M ~ N^1.5 samples?
  - sparse FFT / Prony / MUSIC on a sublinear sample set
  - exploit that s(x) = a^x mod N is a group character, not a generic sequence
      (the period divides lambda(N); the character is multiplicative)
predict: if a sublinear-sample estimator exists, it factors in sublinear time
         in N, which would be a genuine classical break
```

The character structure is the only remaining lever. `s(x) = a^x mod N` is a
homomorphism from `Z` to `(Z/N)^*`, not an arbitrary sequence, and the spectral
estimators above assume generic sequences. Whether that structure buys a
sublinear sample estimator is the question this experiment leaves open.

## 9. Reproduction

```text
python3 v25_phase_space/exp_v25_phase_space.py
```

Results in `v25_phase_space/exp_v25_phase_space_results.json`.

Note: `M_min` in the first published run of this script was measured with an
unrestricted multiple search and was too small. The `MAX_MULT = 8` readout is
the corrected version.
