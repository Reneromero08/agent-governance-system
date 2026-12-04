# Direct Boundary Test — Can the `.holo` Be Built Without the Grating?

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-28
- **Status:** fourth pass; the decisive experiment proposed in
  `REPORT_HOLOGRAPHIC_ADDENDUM.md` §5.1
- **Claim ceiling:** measured results only. No `P = BQP`, no `P = NP`, no
  physical-holography claim.

## The question

The holographic addendum ended with one falsifiable test:

> Compute the `.holo` eigenbasis directly from public `(N,a)` in
> `poly(log N)` time, without building the `M = 4*sqrt(N)` grating.

If that works, the `.holo` is a genuine boundary-to-bulk shortcut and the
scaling table in the addendum is irrelevant. If it does not, the `.holo` is a
compressed cache fitted to a `sqrt(N)`-sample computation.

This report runs that test. The answer is the second one, and the repo's own
method column already said so.

## The answer in one line

The `.holo` eigenvector route only factors when the sub-period is smaller than
the fixed window's Nyquist limit (`L/2 = 1024`); every reported success at
34 bits and above is the **full-grating autocorrelation fallback**, which needs
`M > 2*r_p` samples, i.e. `Omega(sqrt(N))`. The 32 KB `.holo` is a compression
of that computation, not a substitute for it.

## 1. The repo's own method column

`20_11_contained_holo_verifier/REPORT.md` reports:

```text
bits  factored?  method
22    YES        evec[0]_tau=884_half-gcd
30    YES        evec[0]_tau=192x5_gcd
42    YES        grating_ac_tau=710499_gcd
46    YES        grating_ac_tau=6378562_gcd
54    YES        rust_gpu_tau=91329880_gcd
```

The two eigenvector successes have `r_p = 884` and `r_p = 192`, both below
`L/2 = 1024`. Every larger case used the grating fallback. That is the whole
result in one table, but I reproduced it on fresh instances to confirm the
mechanism rather than the anecdote.

## 2. Faithful pipeline on fresh instances

NumPy port of `20_11d_moire/moire_shor.py`: same `L = 2048`, `stride = L//8`,
centered covariance, top-8 eigenvectors, top-4 autocorrelation peaks, the same
`gcd(a^tau - 1)`, `tau/2`, `a^tau + 1`, and multiple scans; then the same
`grating_period_search` fallback. No torch.

```text
bits seed        r_p        r_q      min_r  <1024?   evec   evec_tau  fallback       fb_tau
  22    1        288      1,570        288    True   True       2304      True         1570
  22    2         92        370         92    True   True        740      True          966
  22    3        755        564        564    True  False       None      True         1510
  26    1      1,732      5,700      1,732   False  False       None     False         None
  26    2      6,028      5,922      5,922   False  False       None     False         None
  26    3      3,563      7,948      3,563   False  False       None     False         None
  30    1        738     24,978        738    True  False       None      True         3321
  30    2     15,663     15,248     15,248   False  False       None     False         None
  30    3      8,060     15,896      8,060   False  False       None      True        15896
  34    1    100,108     94,572     94,572   False  False       None     False         None
  34    2     72,948     35,663     35,663   False  False       None     False         None
  38    1    298,426     22,748     22,748   False  False       None      True       596852
  42    1  1,193,706     57,904     57,904   False  False       None      True      1193706
```

- **evec successes: 2/13**, both with `min_r < 1024`.
- **evec successes with `min_r >= 1024`: 0/10.**
- The fallback is the only route that works at scale, and it is the
  `M`-sample grating autocorrelation.

The two evec "successes" are not clean period reads. At 22-bit seed 1 the
winning lag was `tau = 2304 = 3 * 768`, and 768 is a multiple of the stride
(256). It factored because 2304 happens to be a multiple of `r_p = 288`
(`2304 = 8 * 288`). At 22-bit seed 2 the winning lag was `740 = 2 * 370`, a
multiple of `r_q`. These are harmonic coincidences, not a boundary readout of
the period.

## 3. The eigenvector route is a fixed-window estimator

The top eigenvector's autocorrelation peaks are at the stride harmonics, not at
the number-theoretic period. On the first instance (`r_p = 288`, `r_q = 1570`):

```text
top |ac| peaks of evec[0]: [(661, 0.098), (107, 0.105), (363, -0.130),
                            (768, 0.300), (256, -0.527)]
stride = L/8 = 256; L/2 = 1024
```

`256`, `768`, `1024` are the window/stride structure. The period is not the
dominant mode. This is why the route is unreliable even when the period is
inside the window: at 22-bit seed 3 (`min_r = 564 < 1024`) it still failed.

An L-sweep on a 26-bit instance with `min_r = 1732` shows the Nyquist bound is
necessary but not sufficient:

```text
       L   L/(2*min_r)  evec_ok        tau         method
   1,024         0.30    False       None      evec_fail
   2,048         0.59    False       None      evec_fail
   4,096         1.18    False       None      evec_fail
   8,192         2.36    False       None      evec_fail
  16,384         4.73    False       None      evec_fail
```

Even with a window 4.7x the sub-period, the top eigenvectors do not deliver the
factor. The eigenvector route is a spectral heuristic on a windowed
observation, not a period-finding algorithm.

## 4. The fallback is a hard `Omega(r_p)` sample bound

The fallback cannot see a lag it has not sampled: `sr = M//2`, so a factor lag
`tau` is only reachable when `M > 2*tau`. On the 38-bit instance
(`r_p = 298,426`):

```text
           M   M/(2*r_p)  fallback_ok          tau
     262,144        0.44        False         None
     524,288        0.88        False         None
   1,048,576        1.76         True      298,426
   2,097,152        3.51         True      596,852
```

On the 42-bit instance (`r_p = 1,193,706`):

```text
           M   M/(2*r_p)  fallback_ok          tau
   1,048,576        0.44        False         None
   2,097,152        0.88        False         None
   4,194,304        1.76         True    1,193,706
   8,388,608        3.51         True    1,193,706
```

The transition is exactly where `M/2` crosses `r_p`. The 38-bit case factors at
`M = 1,048,576` because `M/2 = 524,288 > r_p = 298,426`; the 42-bit case needs
`M = 4,194,304` because `M/2 = 2,097,152 > r_p = 1,193,706`. The `M = 4*sqrt(N)`
choice is a factor-2 margin over the binding lag, not a free parameter.

So the sample complexity is `Omega(r_p)`, and `r_p` is typically
`Theta(sqrt(N))`. The `.holo` file being 32 KB does not change the number of
grating samples that must be generated and correlated. The 54-bit run is a
536M-element, 4.3 GB grating; the `.holo` is fitted to it after the fact.

## 5. The public autocorrelation does not determine the boundary

The most generous "direct" construction is to build the covariance from the
global autocorrelation alone (a Hermitian Toeplitz matrix), avoiding the
windowed observation matrix. It does not work. The top-8 subspace overlap with
the true windowed covariance is at the random-subspace baseline:

```text
bits    overlap     random  toep_ok               method
  22     0.0783     0.0625     True             evec_x16
  26     0.0840     0.0625    False            evec_fail
  30     0.0541     0.0625    False            evec_fail
```

For two random 8-dimensional subspaces in `L = 2048`, the expected mean
principal cosine is `sqrt(8/2048) = 0.0625`. The measured overlaps (0.054–0.084)
are statistically indistinguishable from random. The 22-bit Toeplitz "success"
came from the deep multiple scan (`evec_x16`), not from the boundary; it failed
at 26 and 30 bits.

This is the sharpest form of the result: **the public autocorrelation is not the
`.holo`.** The eigenbasis depends on the window/stride observation construction,
and the period signal lives in the bulk autocorrelation at lag `r_p`, not in a
constant-size boundary summary.

## 6. What this means for the 54-bit claim

The 54-bit result is real, but it is not a 32 KB boundary readout. The report's
method is `rust_gpu_tau=91329880_gcd`: a full-grating autocorrelation on
`M = 536,870,912` complex samples (4.3 GB), followed by a gcd. That is a
classical `O(sqrt(N) log N)` factoring method with a heuristic hit rate, not a
holographic shortcut. The `.holo` eigenvector route did not factor any case
above 30 bits in the report, and it did not factor any case with
`min_r >= 1024` in my 13-instance sample.

The honest ledger entry is:

> The `.holo` is a 32 KB compressed summary of a `sqrt(N)`-sample phase
> grating. It is real compression, and the 54-bit factoring run is real. It is
> not a boundary-to-bulk algorithm, and its sample complexity is
> `Omega(sqrt(N))`, not `poly(log N)`.

## 7. What would still change the verdict

The direct-boundary test rules out the current construction, not the whole
program. Three routes remain open, and the repo names all three:

1. **A sub-Nyquist period estimator.** A way to compute the lag-`r_p`
   autocorrelation, or the top eigenvector, from `o(r_p)` samples. The
   autocorrelation at lag `tau` is a Gauss-sum-like object; no such estimator is
   known, and the Toeplitz test shows the natural public summary is not enough.
2. **A physical fixed-point substrate with a measured fold-odd observable.**
   This is the `50.14`/`50.6` route. It is conditional on a substrate the repo
   has not built, and `TERMINUS.md` says so.
3. **A uniform polynomial trajectory bound in `constraint_relational_trace_v1`.**
   This is the constructive `P = NP` route. Its own status is
   `P_EQUALS_NP_NOT_PROVEN` and
   `UNIFORM_POLYNOMIAL_TRAJECTORY_BOUND_NOT_ESTABLISHED`.

None of these is a tweak to the existing `.holo`. The first is the one that
would directly answer the chat's scaling question; the current code always
builds the grating first, and the eigenbasis is fitted to it.

## 7a. The smallest instance, and why the format has a floor

`L = 2048` is fixed in the 20.11 code, and the observation matrix needs
`M > L`. Since `M = 2^(bits//2 + 2)`, the `.holo` route is undefined below
20 bits:

```text
bits       M    n     r_p     r_q   min_r   evec  fallback  top_bin period_bin
  18   2,048    0      72     135      72     --        --       --         --
  19   2,048    0     155     460     155     --        --       --         --
  20   4,096    8     820     540     540  False      True      477          4
  20   4,096    8     882     384     384   True      True       33          5
  22   8,192   24     288   1,570     288   True      True      907          7
  22   8,192   24      92     370      92   True      True      119         22
  24  16,384   56   2,530   2,850   2,530  False     False      718          0
  24  16,384   56   1,763     476     476  False      True      136          4
```

Two things are visible:

- At 18/19 bits, `M = L`, `n = 0` windows, so the `.holo` cannot be built at
  all. The format starts at 20 bits.
- The top eigenvector's dominant FFT bin is **not** the period bin. At 22-bit
  seed 2, `top_bin = 119` while `period_bin = L/r_p = 22`; at 22-bit seed 1,
  `top_bin = 907` while `period_bin = 7`. The eigenvector is a high-frequency
  PCA mode, and the factor comes from an autocorrelation harmonic that happens
  to hit a multiple of `r_p`, not from the period mode itself.

At 24-bit seed 2, `min_r = 476 < 1024` and the eigenvector route still fails.
So the `L/2` Nyquist bound is necessary but not sufficient; the route is a
heuristic, not a period extractor.

This also answers the "smallest falsifiable test" question: the smallest
instance where the `.holo` exists at all is 20 bits (`M = 4096`, `n = 8`), and
that is where the direct-construction test should be posed. But the obstruction
is structural, not a matter of scale; see §7b.

## 7b. Why the direct construction is circular

The Moire decomposition is exact: by CRT, if `x ≡ u (mod p)` and
`x ≡ v (mod q)`, then

```text
x = u*q*(q^-1 mod p) + v*p*(p^-1 mod q)  (mod N)
```

so the grating factors as a product

```text
exp(2*pi*i*x/N) = f_p(u) * f_q(v)
```

where `f_p` has period `r_p` and `f_q` has period `r_q`. The `.holo` eigenmode
that encodes `r_p` is, in effect, a spectral representation of `f_p`. But `f_p`
depends on `p` and `q` through the CRT coefficients `q^-1 mod p` and
`p^-1 mod q`. Constructing `f_p` from `(N, a)` alone therefore requires the CRT
split, which is the factorization. The direct construction presupposes the
answer it is trying to find.

The only escape is a representation symmetric in `p` and `q` that is computable
without the split. No such representation is known, and the Toeplitz test (§5)
shows the natural public summary does not contain it: the top-8 subspace
overlap with the true covariance is at the random baseline. So the
direct-construction question is not "is there a fast algorithm we haven't found
yet?" but "is there a representation that does not already contain the
factorization?" The current evidence says no.

## 8. Reproduction

```text
python3 direct_boundary.py      # pipeline, L-sweep, M-sweep, Toeplitz test
python3 m_threshold.py          # exact M > 2*r_p step on 38- and 42-bit cases
python3 smallest_test.py        # format floor at 20 bits; top_bin vs period_bin
```

All three are NumPy-only. Results are in `direct_boundary_results.json`,
`m_threshold_results.json`, and `smallest_test_results.json`. The instances are
seeded (`20261128`), so the tables above are reproducible without torch.

## 9. Claim ledger update

| Claim | Status | Evidence |
|---|---|---|
| The `.holo` eigenbasis can be built without the grating | **No** | evec 2/13, only `min_r < 1024`; Toeplitz overlap ≈ random |
| The `.holo` eigenvector route factors at scale | **No** | 0/10 with `min_r >= 1024`; 42+ bits used the fallback |
| The `.holo` route exists below 20 bits | **No** | `M <= L` at 18/19 bits, `n = 0` windows |
| The top eigenvector encodes the period | **No** | `top_bin` 33/119/907 vs `period_bin` 4/5/7/22 |
| The 54-bit result is a 32 KB boundary readout | **No** | method `rust_gpu_tau`; 4.3 GB grating |
| The `.holo` sample complexity is `poly(log N)` | **No** | step at `M > 2*r_p`; `Omega(sqrt(N))` |
| The 54-bit factoring result is real | **Yes** | 536M samples, 32 s, SHA-256 tape match |
| The `.holo` file is a real compression | **Yes** | 32 KB vs 4.3 GB, after the grating is built |
| A physical CTC substrate would make the fixed point poly | **Conditional** | `49_14`, `TERMINUS.md`; substrate not built |
