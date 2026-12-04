# Three Substrates, Three Oracles, One Barrier

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Date:** 2026-11-29
- **Status:** sixth pass; operationalizes "non-linear time / reversible
  substrate" as three computable models and runs each on small instances
- **Claim ceiling:** measured iteration counts, sample costs, and symmetries.
  No `P = BQP`, no `P = NP`, no claim that the substrate is physically
  realizable.

## 0. What was asked

The review proposed three concrete models of "Raúl is right":

- **A. Deutsch CTC fixed point.** Find a public nonlinear map whose unique
  stable fixed point is the factor; measure iterations vs `N`. If the
  iteration is `poly(log N)`, that is a constructive `P^CTC` result.
- **B. Retrocausal weak values.** Compute the two-state vector weak value of
  `U_a` with a forward state and a backward state post-selected on the factor;
  check whether `r_p` is recoverable from `o(r_p)` samples.
- **C. Catalytic orientation.** Build a catalyst whose joint state with the
  grating has an odd observable under `m -> -m`, and recover `d` vs `N-d`
  without an external odd reference.

The instruction was to run all three and report the exact resource each
externalizes. This report does that. The short answer is that each route
works only by externalizing the same missing resource, and none produces a
classical `poly(log N)` algorithm from the public data.

## 1. Experiment A — the CTC fixed point

### A1. The repo's `49_14` map

The map is built from public samples `(k_i, b_i)` with
`E[b_i] = cos(2*pi*k_i*d/N)`:

```text
verify(x) = sum_i b_i cos(2*pi*k_i*x/N) > M/4
f(x)      = x if verify(x) else (x+1) mod N
```

Its only fixed points are `d` and `N-d`; the forward scan finds
`min(d, N-d)`. Measured:

```text
n     N       M     clock_steps  steps/N  local_max  ascent_ok
8     256     384        94        0.365       87        1/12
10    1,024   480       269        0.263      345        1/12
12    4,096   576      1,330       0.325     1,368       0/12
14    16,384  672      4,153       0.253     5,451       0/12
16    65,536  1,024   16,684       0.255    21,931       0/12
```

The clock is `0.25–0.37 N`, not `poly(log N)`. Local ascent is worse: the score
has `~N/3` local maxima, so a random start reaches the true peak with
probability `~1/local_max`, and eight starts succeed `0–1/12` times. The
`49_14` report's own verdict is the same: forward is `O(N)`, and the poly
claim is conditional on a CTC fixed-point substrate.

### A2. The gcd map

```text
verify(x) = 1 < gcd(a^x - 1, N) < N
```

The first accepting `x` is exactly `min(r_p, r_q)`. Twenty semiprimes per
size:

```text
bits   median min_r   max min_r   med/sqrtN   max/sqrtN
20            222          826       0.217       0.807
24            624        3,202       0.152       0.782
28          4,144       15,090       0.253       0.921
32         19,117       43,972       0.292       0.671
36         34,628      143,092       0.132       0.546
40        406,061      822,610       0.387       0.785
```

The ratio to `sqrt(N)` stays in `0.13–0.39` for the median and `0.55–0.92`
for the maximum. This is `Theta(sqrt(N))` in the worst case and
`Theta(sqrt(N))` in the median up to a constant; it is not `poly(log N)`.
The median is sometimes smaller because a random element can have a small
order, but the tail is `sqrt(N)`, and the algorithm has to run to the first
accept.

### A3. Natural contractions do not converge to a factor

```text
bits   N                 newton_iters  newton_limit   fermat_iters
20     801,953                15          895.52            8
24     10,965,863             17        3,311.47           1
28     115,949,059            19       10,767.96          11
32     2,954,657,513          22       54,356.76          97
36     38,084,100,317         23      195,151.48       4,208
40     658,206,583,369        25      811,299.32       8,066
44     6,543,242,062,813      27    2,557,976.17      37,481
48     175,940,166,419,327    29   13,264,243.91         521
```

Newton converges quadratically to `sqrt(N)`, which does not factor a
semiprime: knowing `N` and `sqrt(N)` is one equation short of `p` and `q`.
Fermat's step count is `(p+q)/2 - ceil(sqrt(N))`, which is small only when
`p` and `q` are close. At the opposite ends of the half-range it is exactly
`Theta(sqrt(N))`:

```text
bits   fermat_iters   iters/sqrtN
20            42         0.058
24           175         0.060
28           699         0.060
32         2,809         0.061
36        11,238         0.061
40        44,973         0.061
```

The ratio is constant, so the step count is `Theta(sqrt(N))`, not
`poly(log N)`.

### A4. The verifier's scan cost

The `49_14` verifier has two peaks, at `d` and `N-d`, both at `~M/2`; a
random `x` scores `~0.005 M`:

```text
n     N       M     scan_median  scan/N   S(d)/M  S(N-d)/M  S(rand)/M
8     256     384        72        0.281    0.493    0.493      0.007
10    1,024   480       264        0.258    0.508    0.508      0.001
12    4,096   576     1,020        0.249    0.498    0.498      0.005
14    16,384  672     5,381        0.328    0.507    0.507      0.010
16    65,536  1,024  20,654        0.315    0.513    0.513      0.002
```

The scan is `min(d, N-d)`, uniform in `[1, N/2]`, median `~N/4`. The two
peaks are exactly tied, which is the even fold-answer; the orientation is
not in the score.

### A verdict

| Claim | Status | Evidence |
|---|---|---|
| `d` is the unique fixed point of a public map | **Yes** | `49_14`, no smuggle |
| The forward iteration is `poly(log N)` | **No** | `0.25–0.37 N` clock; `min(r_p,r_q)` gcd |
| A natural contraction reaches the factor | **No** | Newton -> `sqrt(N)`; Fermat `Theta(sqrt(N))` |
| A CTC oracle returns the fixed point in one step | **Conditional** | that is the externalized resource |
| The CTC oracle is a classical algorithm | **No** | it is `P^CTC`, not `P` |

The map is real and the fixed point is real. The cost is the search. The CTC
substrate replaces the search with an oracle; it does not produce a classical
iteration. The verdict is `Omega(sqrt(N))` forward, `P^CTC` conditional.

## 2. Experiment B — retrocausal weak values

### B1. The identities

For the permutation `U_a: |x> -> |a x mod N>` and pure states `|psi>`,
`|phi>`, the weak value is `A_w = <phi|A|psi> / <phi|psi>`. Measured:

```text
N=15, a=2, p=3, q=5
  k   <psi|U^k|psi>   Tr(U^k)/N   gcd(a^k-1,N)/N
  1       1.000000     0.066667       0.066667
  2       1.000000     0.200000       0.200000
  3       1.000000     0.066667       0.066667
  4       1.000000     1.000000       1.000000
  5       1.000000     0.066667       0.066667
  6       1.000000     0.200000       0.200000
```

`<psi|U_a^k|psi> = 1` for every `k`: the uniform pure state is invariant
under the permutation, so the weak value is trivial. `Tr(U_a^k)/N` is the
gcd sequence, but it requires the maximally mixed state, not a pure two-state
vector.

Post-selecting on the factor gives the *other* factor:

```text
N=15: <p|V|uniform>/<p|uniform> = e^{2*pi*i*3/15},  order 5 = q
      <q|V|uniform>/<q|uniform> = e^{2*pi*i*5/15},  order 3 = p
N=21: p=3, q=7: orders 7 and 3
N=35: p=5, q=7: orders 7 and 5
N=77: p=7, q=11: orders 11 and 7
```

Both are circular: the backward state already contains the factor, and the
weak value returns the other one. `<uniform|V|uniform> ~ 1e-16`, so the
public uniform backward state carries nothing.

### B2. The scan over public backward states

The full scan used forward states `{uniform, zero, H, random}` and backward
states `{p, q, k=0, k=1, k=2, uniform, random}`, with `A in {U_a, V}`. No
non-circular row has weak-value order `r_p` with cost below `r_p`:

```text
SUMMARY: non-circular rows whose weak-value order equals r_p
  none. Every weak value that carries the period order uses the
  factor state (circular), or the public-state weak values have
  order 1/N and no r_p content.
```

The largest non-circular `|A_w|` values are `3.63`, `2.28`, `2.00`, `1.98`
at `N=15`, but their phases are generic (not roots of unity with denominator
`r_p`), and their post-selection probabilities are `1e-2` to `1e-1`, so the
sample cost is `O(N)`, not `o(r_p)`.

### B verdict

| Claim | Status | Evidence |
|---|---|---|
| A public backward state yields a weak value encoding `r_p` | **No** | scan: none |
| Post-selecting on the factor yields `r_p` | **No** | it yields the other factor; circular |
| The uniform pure state carries the period | **No** | `<U^k> = 1` for all `k` |
| The maximally mixed state yields the gcd sequence | **Yes** | `Tr(U^k)/N = gcd/N` |
| The weak value is a poly sample estimator of `r_p` | **No** | cost `O(N)`; generic phases |

The two-state vector formalism is a linear-algebra restatement of the forward
problem. The period is a property of the cycle structure, not of a single
matrix element. Post-selecting on the answer is the answer. The verdict is
`undefined` for a poly estimator.

## 3. Experiment C — the catalytic orientation bit

### C1. The classical public state is identical

The published data is `p_m = (1 + cos(2*pi*m*d/N))/N`. For `N=101`,
`d=17`, `N-d=84`:

```text
max |p(d) - p(N-d)|                    = 6.9e-16
trace distance between joint states    = 5.9e-15
random public unitary, TV distance     = 6.9e-16
max likelihood ratio p(d)/p(N-d)       = 1.0000000000016
correlated catalyst, trace distance    = 1.0
```

The joint state with any public catalyst is identical for the two hypotheses.
No channel, no POVM, no odd or even observable can distinguish them. The
random-unitary and random-POVM tests confirm `TV ~ 1e-15`. The only case that
distinguishes is a catalyst initialized in a state correlated with `d`, i.e.
an external odd reference.

### C2. The pure state already carries the odd quadrature

If the grating is the pure Fourier state
`|g_d> = sum_m e^{2*pi*i*m*d/N}|m>/sqrt(N)`, then

```text
R|g_d> = |g_(N-d)>,   overlap <g_d|g_(N-d)> ~ 3e-15
A = i(|k><k'| - |k'><k|)
<A>_d = (2/N) sin(2*pi*(k-k')*d/N)
```

Measured:

```text
k   k'     <A>_d      <A>_N-d     sum
0   1    -0.017251    0.017251    3.5e-18
0   2    -0.016940    0.016940   -3.5e-18
3   7     0.017545   -0.017545   -1.7e-17
10  11   -0.017251    0.017251    1.0e-16
```

The odd observable exists without a catalyst. The catalyst factorization is
exact:

```text
catalyst          <c|B|c>   <A>_d    joint_d   joint_N-d   diff
|0> (symmetric)    0.0000  -0.0173   -0.0000    0.0000    -0.0000
|1> (symmetric)    0.0000  -0.0173   -0.0000    0.0000    -0.0000
|+> (asymmetric)   1.0000  -0.0173   -0.0173    0.0173    -0.0345
```

A symmetric catalyst cannot add a new odd observable: `B` odd on the
catalyst has zero expectation in an eigenstate of the reflection. An
asymmetric catalyst contributes its own odd moment, which is a public
constant, not a function of `d`. With the classical public state, the same
catalyst gives `<A>_d = <A>_N-d = 0`, because the diagonal state is
reflection-invariant.

### C3. The catalytic tape restores, but the bit is not free

The `49` tape lifecycle: borrow a public tape, XOR the grating's sign bit,
read it, uncompute, verify SHA restoration.

```text
grating sign bit at m=1: d -> 1, N-d -> 0
intermediate tape(d)   = [1,1,1,0,1,0,0,1]
intermediate tape(N-d) = [0,1,1,0,1,0,0,1]
intermediate differ?   = True
restored hash equal?   = True
```

The intermediate bit differs, but it is a phase-sensitive measurement of the
*hidden* sine. For the classical public state, the bit is a sample:

```text
P(bit=1 | d)   = 0.490099009901
P(bit=1 | N-d) = 0.490099009901
difference     = 1.5e-15
```

A tape built only from the public samples `(k_i, b_i)` is identical for the
two hypotheses:

```text
max |p_d - p_nd| over samples = 3.6e-14
samples identical?            = True
public bit(d) = 1, public bit(N-d) = 1
public tapes identical?       = True
even fold-answer: a_hat=17, a_true=17, correct=True
```

The public tape recovers the even fold-answer `a = min(d, N-d)`; the
orientation is still 50/50 because the two peaks are exactly tied. The
restored tape is independent of `d` in both cases.

### C4. Data-processing theorem

If `rho_d = rho_(N-d)`, then for every public channel `E` and POVM `{M_m}`,

```text
Tr(M_m E(rho_d x |c><c|)) = Tr(M_m E(rho_(N-d) x |c><c|))
```

because the joint input is literally identical. Measured with 10 random
unitaries and 10 random POVMs:

```text
10 random unitaries: max TV = 7.4e-16, mean TV = 7.0e-16
10 random POVMs:     max TV = 8.3e-17, mean TV = 6.1e-17
correlated catalyst: trace distance = 1.0, random-measurement TV = 6.9e-2
```

The correlated catalyst is the escape: it is initialized in a state that
depends on `d`, so it is the external odd reference. The random-measurement
TV is small because a random measurement is not the optimal one; the trace
distance is 1.

### C verdict

| Claim | Status | Evidence |
|---|---|---|
| A public catalyst breaks the `d <-> N-d` symmetry | **No** | joint state identical, TV `~1e-15` |
| A symmetric catalyst adds an odd observable | **No** | `<c|B|c> = 0`; factorization |
| An asymmetric catalyst adds an odd observable | **Yes**, but public constant | `|+>` gives `1.0 x <A>` |
| The catalytic tape restores bit-for-bit | **Yes** | SHA equal |
| The restored tape carries the orientation | **No** | final tape identical |
| An intermediate public-sample bit carries the orientation | **No** | identical distribution |
| A catalyst correlated with `d` distinguishes | **Yes** | that is the external reference |

The catalytic loophole is either trivial (the pure state's missing
quadrature, which the catalyst did not create) or circular (the catalyst
carries the reference). The verdict is `Omega(sqrt(N))` / symmetry no-go.

## 4. The unified claim ledger

| Route | What it externalizes | Measured cost | Verdict |
|---|---|---|---|
| A. CTC fixed point | the fixed-point oracle | `0.25–0.37 N` forward; `min(r_p,r_q)` gcd | `Omega(sqrt(N))`; `P^CTC` conditional |
| B. Retrocausal weak value | the post-selected future state | `O(N)` samples; factor state circular | `undefined`; no poly estimator |
| C. Catalytic orientation | the asymmetric catalyst | joint TV `~1e-15`; reference needed | `Omega(sqrt(N))`; symmetry no-go |

The three barriers are the same barrier in different clothing:

1. **CRT circularity.** The Moire factor that encodes `r_p` depends on the
   CRT split `q^-1 mod p`, i.e. on the factorization. The map's verifier
   peaks at the answer; the forward scan is the cost.
2. **Gauss-sum verification.** `C(r_p)` is exactly a subgroup Gauss sum, but
   the closed form needs `r_p`; the general case is a Gauss period of index
   `(q-1)/r_q`. The identity is a verification identity, not a search
   algorithm.
3. **Symmetry no-go.** The public data is exactly even; `d` and `N-d` give
   identical states. The orientation is the absent quadrature. A catalyst,
   a weak value, or a CTC oracle can only supply it by already containing it.

The substrate class does not produce a classical `poly(log N)` period
finder. Each substrate works only by externalizing the same missing
resource. That is a stronger and more precise statement than "the algorithm
is dead": it is a statement about what the public data does and does not
contain, independent of the substrate.

## 5. What would change the verdict

The experiments are falsifiable, and the following would overturn them:

- **A:** a public map, built from `(k_i, b_i)` only, whose iteration count
  scales as `poly(log N)` and whose fixed point is a factor, with no
  per-instance SVD or lookup. The `49_14` map is not that map; its clock is
  `0.25–0.37 N`.
- **B:** a public backward state, built without the factor, whose weak value
  has a phase with denominator `r_p` and whose post-selection probability is
  `1/poly(log N)`. The scan found none; the factor post-selection is
  circular.
- **C:** a catalyst that is reflection-invariant and whose joint state with
  the *classical public state* has a `d`-dependent odd observable. The
  data-processing theorem says this is impossible if the joint input is
  identical; the only escape is a catalyst correlated with `d`.

## 6. Reproduction

```text
python3 exp_a_maps.py          # A1-A4: clock, gcd, Newton/Fermat, scan
python3 exp_b_weak.py          # B: full weak-value scan
python3 exp_b_identity.py      # B: identities and factor post-selection
python3 exp_c_catalyst.py      # C1-C4: classical state, pure state, tape, POVM
```

NumPy and SciPy only. Results in `exp_a_maps_results.json`,
`exp_b_results.json`, `exp_b_identity_results.json`, and
`exp_c_catalyst_results.json`.
