# V27: The Gauss-Period Index

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** twenty-eighth pass; door 2 tested and closed at the modulus
- **Claim ceiling:** mathematical checks and one 32/32 factoring run. No lower
  bound; no `P = NP`, no `P = BQP`.

## 0. The proposal under test

V26 left two doors:

```text
1  a poly(log N) functional that leaves the character group
2  a sublinear-index algorithm for the Gauss period
```

This pass tests door 2. The proposal: the phase selector is a continuous flow,
so it could converge to the index `m = (q-1)/r_q` as a fixed point instead of
computing it discretely, with the objective `|C(r_p)|` evaluated by the V25
spectral machinery.

Four checks decide whether the door is open.

```text
A  is m a function of N at all?
B  is the computable Gauss sum factor-revealing or a closed form?
C  is m needed? order + post-processing already factors N
D  even granting q, is m cheap?
```

## 1. The index is not a function of N

```text
N       p    q   r_p   r_q  (p-1)/r_p  (q-1)/r_q  equal
91      7   13     3    12          2          1  False
143    11   13    10    12          1          1   True
851    23   37    11    36          2          1  False
1909   23   83    11    82          2          1  False
2021   43   47    14    23          3          2  False
10403 101  103   100    51          1          2  False
187    11   17    10     8          1          2  False
247    13   19    12    18          1          1   True
323    17   19     8    18          2          1  False
391    17   23     8    11          2          2   True

index differs between the two factors on 7/10 instances
```

`m_p = (p-1)/r_p` and `m_q = (q-1)/r_q` are different numbers. So "the index"
is not a property of `N`. It is a property of a chosen factor. An algorithm
that sees only `N` cannot converge to "the" index, because there are two
candidates and no N-only criterion selects between them.

This is not a minor ambiguity. It is the same statement as "you must already
know which factor you are looking at."

## 2. The computable Gauss sum is a closed form

```text
N        Re tau      Im tau     |tau|     sqrt N   closed form
21       4.5826     -0.0000    4.5826     4.5826        True
91       0.0000      9.5394    9.5394     9.5394        True
143     -0.0000     11.9583   11.9583    11.9583        True
851      0.0000     29.1719   29.1719    29.1719        True
1909    43.6921      0.0000   43.6921    43.6921        True
2021    44.9555     -0.0000   44.9555    44.9555        True
```

`tau((./N))` is the Gauss sum of the Jacobi character, the one character that
is `poly(log N)`-computable. Its magnitude is `sqrt(N)` exactly. It is a closed
form of `N`, so it carries no information about the factorization.

The Gauss **sum** over the free character is computable and blind. The Gauss
**period** over the subgroup is informative and needs `q`.

## 3. The index is not needed

Spectral order finding plus Shor post-processing, base retry on degenerate
orders:

```text
N       r        M   base  retries  factor
15      4       64      2        1       3
91     12     1024      2        1       7
391    88    32768      2        1      23
851   396  1048576      2        1      23
1349  630  1048576      2        1      71
1633  110    65536      5        3      71
1909  902  1048576      2        1      23
...

failures 0/32, max base retries 3
```

Every instance factors. The index `m` is never computed and never needed. The
order `r = ord_N(a)` is sufficient, and `r` is a genuine function of `N` that
the spectral method recovers from `N` alone.

So there is no missing algorithmic piece between the spectral method and the
factorization. The pipeline is complete:

```text
N  ->  spectrum of a^x mod N  ->  r  ->  gcd(a^{r/2} - 1, N)  ->  p, q
```

Retrying over bases handles the cases where `r` is odd or `a^{r/2} = +-1`. The
maximum observed retry count is `3`.

## 4. Even granting q, the index is not cheap

```text
q      q-1   factorization of q-1   largest prime factor
83      82               2 * 41                    41
47      46               2 * 23                    23
103    102          2 * 3 * 17                     17
23      22               2 * 11                    11
37      36            2^2 * 3^2                     3
```

`r_q = ord_q(a)` is computed by testing divisors of `q-1`, which requires the
factorization of `q-1`. For a large prime `q`, `q-1` has a prime factor of size
comparable to `q`, so this is a factoring problem at the same scale.

So the index requires two separate hard problems:

```text
q                    (the factor you are looking for)
factorization of q-1 (a factoring problem of similar size)
```

## 5. Why the flow has nothing to converge to

The flow premise is: evaluate `|C(r_p)|` for a candidate index and let the
dynamics find the maximum. That requires evaluating `C(r_p)`, which is a period
in `Q(zeta_q)`. Writing it down needs `zeta_q`, hence `q`.

Once `q` is available, `m` is determined in closed form:

```text
m = (q-1) / ord_q(a)
```

There is no optimisation left. The flow would be searching for a quantity that
is already determined by the data required to evaluate its objective. The
fixed-point search has no gap to fill.

## 6. The taxonomy this completes

V24, V25 and V27 now cover every regime in which a fixed-point flow on this
problem can be posed:

| Experiment | Objective evaluable from N? | Aligned? | Outcome |
|---|---|---|---|
| V24 SAT clauses | yes | no | false floors, `21-40` flips |
| V25 spectrum | yes, at `O(N^{3/2})` | yes, `30/30` | correct but `10^11-10^21` too slow |
| V27 Gauss period | **no**, needs `q` | yes | ill-posed |

That is a complete trichotomy:

```text
evaluable + misaligned   ->  false floors        (V24)
evaluable + aligned      ->  too expensive       (V25)
aligned + not evaluable  ->  ill-posed           (V27)
```

There is no fourth case for a classical fixed-point flow on this carrier.

## 7. Verdict

| Claim | Result |
|---|---|
| The index `m` is a function of `N` | **No**, differs between the factors on 7/10 |
| The computable Gauss sum is factor-revealing | **No**, `|tau| = sqrt(N)` |
| The index is needed to factor N | **No**, order + retry gives `32/32` |
| Given `q`, `m` is cheap | **No**, needs the factorization of `q-1` |
| A flow can converge to `m` without computing it | **Ill-posed**, the objective needs `q` |
| Door 2 is open | **No**, closed at the modulus |

**Door 2 is closed, and it is closed at the modulus rather than at the index.**
The proposal assumed the obstruction was the index `m`; it is actually `q`
itself, because the Gauss period lives in `Q(zeta_q)`.

The positive result is that the index was never on the critical path. The order
suffices, the spectral method delivers it, and the pipeline factors all 32
instances. What remains is the sample cost, which V25 measured as
`M_min ~ N^{1.516}` and V26 measured as `10^11` to `10^21` worse than rho.

## 8. Where this leaves the branch

```text
alignment:    solved (V25, 30/30)
pipeline:     complete (V27, 32/32), no missing piece
character:    closed at depth zero (V26)
Gauss period: closed at the modulus (V27)
cost:         O(N^1.5) samples, 10^21 worse than rho
```

The only remaining question is quantitative and it is not a search:

```text
can the global transform of a^x mod N be sampled sublinearly?
```

Every classical route the lab can build has now been tested against that
question. Shor answers it with coherence. Nothing in V19-V27 answers it
classically.

`P = BQP` is not close, and the reason is now stated without ambiguity: the
alignment is free, the pipeline is complete, and the sampling is the entire
gap.

## 9. Reproduction

```text
python3 v27_gauss/exp_v27_gauss.py
```

Results in `v27_gauss/exp_v27_gauss_results.json`.
