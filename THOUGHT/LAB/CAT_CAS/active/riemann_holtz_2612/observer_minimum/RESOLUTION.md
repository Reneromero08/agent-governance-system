# The geometry an observer can resolve

FRAME: calibration
CARRIER: software_orbit
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B resolution.py --verify && python3 -B resolution_check.py && python3 -B resolution_view.py
Research-Gate: diagnostic finite observer theorem and counterexample

[Change observer settings](resolution.html) · [Frozen plan](RESOLUTION_PLAN.md) · [Ledger](resolution.json) · [Previous hierarchy](HIERARCHY.md) · [Standing goal](ENTANGLEMENT_GOAL.md)

**What the observer can resolve changes which correlations are necessary.**
At fixed total coupling one, predicting through time 0.5 to absolute error
0.1 takes exactly three-mode data in the worst case. Keep the same
dynamics and either wait until time 2 or tighten the error to 0.001.
Now some states require at least four-mode data.

**Finite time and precision alone do not guarantee a universal ceiling.**
Under the original strengths 1, 1/2, 1/3, ... the total grows without
bound. For any proposed order there are two pure singlets agreeing on
everything up to that order whose signed responses differ by more than
0.65 throughout [1.4, 1.7]. Even averaging with a common unknown time
distribution in that window preserves the separation. This is an
existence proof at enormous sizes. The small versions mostly hide the
effect.

## What is being counted?

For each known Hamiltonian, predict the signed response of one unmarked
sender and receiver at any requested time in [0,T]. Allow error ε on
a scale from −1 to 1. The observer has access to initial reduced density
matrices on groups of up to k modes, including joint measurements across
groups provided their total support fits k. Ask for the smallest k
sufficient uniformly over input singlets and system size. A pair with
identical data through k and gap greater than 2ε defeats **any** such
predictor, including nonlinear ones. The receiver itself measures one bit.

This order differs from the number of independent real coordinates, the
number of distinguishable records, and the dimension of physical space.
A detector returning a fixed number of finite-alphabet readings has
finitely many records. Which record it returns can still depend on an
arbitrarily high-order correlation. Each fixed N also retains the
[finite symmetry ceiling](HIERARCHY.md). Time here means evolution time,
with state preparation and access costs accounted for separately.

## Fixed total strength

For the finite tests use m = 1 through 6 extra couplings proportional to
1/a, normalized to W = Σ λ_a = 1. Each cell gives a lower and upper bound
on the required order. The lower bounds use sampled examples. The upper
bounds hold throughout the window for all system sizes and all positive
weights of total one.

| Horizon | ε = 0.1 | ε = 0.01 | ε = 0.001 |
|---:|---:|---:|---:|
| 0.5 | **3 exactly** | 3–5 | 4–6 |
| 2 | 4–7 | 5–8 | 6–10 |
| 2π | 5–15 | 6–17 | 8–19 |

One fixed eight-mode pair agrees on every triple. Its gap is above
0.013 at t = 0.5 and above 0.239 at t = 2. It forces the two changes
in the opening example. The six-mode pair agrees through pairs and
exceeds 0.233 at t = 0.5. [Exact arithmetic](resolution_check.py)
certifies those three lower bounds using the Pauli coefficient from
004 through degree 22, with a two-state remainder at most
2(2t)^23/23!. The other lower bounds use floating-point simulations.

[Direct replay](resolution.py) wrote and propagated both messages in
the full balanced sector. The reduced calculation used the active
marginal, one fresh complex state and both witnesses per size. Across
486 time/state entries including repeated times and 1,458 predictions
with rounded moments, maximum absolute errors were 0.022785, 0.002103
and 0.000167 respectively (rounded up). All passed. No parameter fitting.

### Why a bounded total closes the hierarchy

Use the [same exchange law and write](HIERARCHY.md),

    H = J²/2 + Σ_a λ_a S_a · J
    D(t) = −Im ⟨s| Z_j exp(−itH) Z_i |s⟩.

The written vector Z_i|s⟩ lives in spin one. There J²/2 = 1.
The rest of the spins excluding a must have spin 1/2 or 3/2 to couple
with spin 1/2 to give one. Expanding (J − S_a)² shows S_a · J has
possible eigenvalues 1 and −1/2. Thus the spectrum lies within radius
R = 3W/4 of c = 1 + W/4 even when the terms do not commute. For W > 0 set

    Q = (H − cI)/R,    μ_l = ⟨s| Z_j Q^l Z_i |s⟩.
    D_p(t) = −Im [exp(−ict) Σ_{l=0}^p (−iRt)^l μ_l / l!].

Each |μ_l| ≤ 1. By the vector recurrence of 004 every term of μ_l
touches at most l marks plus the endpoints. Taylor's integral remainder
on the real spectrum gives

    |D(t) − D_p(t)| ≤ (RT)^(p+1)/(p+1)!.

Choose a finite p making the right side at most ε/2. With
A = Σ_{l=0}^p (RT)^l/l!, rounding each real and imaginary part to
step ε/(√2 A) adds at most ε/2. This proves a uniform, finite-order,
finite-precision representation of the **whole curve** with at most
2(p+1) real entries. W = 0 is the pair law. A timing error δ adds at
most (1+W)|δ| if the intended time itself must be reconstructed.

The table uses that equal split except at T = 0.5, ε = 0.1. A sharper
post-panel certificate there uses p = 1 and complex moment error at
most 0.02 per entry. The bound is (3/8)²/2 + (11/8)·0.02 = 0.0978125.
Combined with the six-mode lower bound this fixes the order exactly.
The simulations retained the original equal split, which gave order 4.

**Cost.** The proof does not promise efficient preparation or tomography.
For one explicit finite sampling procedure, expand Q using the three-row
recurrence of 004. In each row the absolute Pauli coefficient sum per
step is at most (W/4 + W)/R = 5/3. Sample a path proportional to absolute
coefficient, combine repeated-site factors, measure the resulting Pauli
product and restore the coefficient phase and total weight. Each real
component has an unbiased estimate bounded by (5/3)^p. For component
error b and overall failure probability α, Chebyshev and a union bound
suffice with ⌈2(p+1)(5/3)^(2p)/(α b²)⌉ independent copies **per
component**. Split the permitted component error between sampling and
rounding. This can be expensive. The replay rounded calculated moments,
without simulating shot noise. Choosing sites also requires access to
the known coupling list and addresses that scale with N.

## Why the original harmonic rule escapes

The construction below is a counterexample to universal closure. Many
weak marks cooperate to act almost like a single field. Two preparations
agree on all small samples of group directions, yet one almost always
balances the field and the other almost always leaves a residual of size
two. A single receiver distinguishes the resulting rotations.

### 1 · Hide a difference from every group of k sites

Fix k ≥ 1. Put d = ⌊k/2⌋, use indices j = 0, 1, 20, 40, ..., 20d
(only 0 and 1 if d = 0), and G = 2 max j groups. Set x_j = j². Take

    w_j = 1 / ∏_{l ≠ j} (x_j − x_l).

Divide by w_0 to make the first weight one. The positive and negative
parts have equal mass. Normalize them separately to probability laws
A and B. Interpolating a polynomial of degree ≤ d on these d+2 nodes
and comparing its degree d+1 coefficient proves cancellation of all
such moments. Given j, choose either sign equally and choose a uniformly
random string of G signs with G/2 ± j plus signs. Its imbalance is
h = ±2j. Any prescribed pattern on r ≤ k groups has probability conditional
on the plus count K equal to a polynomial of degree at most r in K,
by sampling without replacement. Averaging orientations leaves a
polynomial in j² of degree ≤ d. Hence every such pattern agrees exactly.

Law A concentrates on j = 0 and B on j = 1. Relative to the first
weight the magnitude at 20i is

    [2(d!)² / ((d+i)! (d−i)!)] / (400i² − 1) ≤ 2/(399i²).

Each law has mass at most 4/399 outside its main index, since Σ 1/i² ≤ 2
by integral comparison. [Exact checks](resolution.py) covered k = 1
through 12, 32 and 64. At 64 this used 1,280 logical groups. These
were rational sign-law tests, not full quantum simulations at that size.

### 2 · Realize the signs as pure singlets

Use the original λ_a = 1/a without skipping any terms. Pair the first
P = 100G marks in consecutive singlets. Partition the subsequent marks
into G consecutive groups, ending group g at the first cumulative tail
sum of λ_a/2 reaching g. Divergence guarantees finite endpoints.
Write M for the number of tail marks used. Group strength differs from
one by at most 1/(2P), since it is the difference of two successive
rounding overshoots. Thus the field error is at most G/(2P) ≤ 0.01.

Give each tail mark an unmarked partner. A plus sign puts every mark
of that group into a set U and every partner into V. A minus sign swaps
those assignments. Add fixed unmarked padding to reach L = 10,000 M
spins per set. Couple the two fully symmetric spins L/2 into the singlet

    Ω = Σ_{b=0}^L (−1)^b |b down in U⟩ |b up in V⟩ / √(L+1),

where each ket is the normalized equal superposition. The total raising
and lowering operators cancel between neighboring terms. The endpoints
form their own singlet.

To make the two laws pure, superpose sign strings with square roots of
their probabilities. For each group attach k+1 copies of a four-spin
flag in one of two orthogonal singlets according to the sign. For
example, use a pair of singlets or two triplets coupled to zero.
All flags are unmarked. For distinct strings every k-site observable
misses at least one differing flag copy, so its cross term vanishes.
Within a string the marginal depends only on the signs of groups it
touches. Assignments elsewhere are related by permutations of the
unobserved sites. Part 1 now gives exact equality of **every**
k-site marginal, even on partners and flags. The response also has
no cross terms because its reduced operator acts on marks and endpoints
only. The full count is N = P + 2L + 4G(k+1) + 2, with m = P + M marks.

### 3 · Bound the real dynamics throughout the window

The two endpoints in a singlet give ⟨σ_j^α σ_i^γ⟩ = −δ_{αγ}. Hence
D is the imaginary part of the normalized three-dimensional trace of
exp(−itB) averaged over the marked state, by isotropy. Here B is the
vector operator of 004. This scalar read is rotation invariant and its
Hermitian observable has norm at most one.

* **Projection.** For this read we can replace Ω on the marks by the
  product with U up and V down at cost ≤ 0.02. To see it, measure the
  L−M fixed padding spins in U with the covariant measurement of all
  parallel directions. The effects are the projectors onto parallel
  products times L−M+1 with normalized sphere measure. Their integral
  is identity on the symmetric subspace by rotation symmetry and trace.
  The measured spins have maximally mixed symmetric marginal. Conditional
  on the up direction, the b = 0 component has probability
  (L−M+1)/(L+1). Every direction gives the same scalar read. The trace
  norm distance to the aligned product on the remaining spins is at most
  2√(M/(L+1)) ≤ 0.02. This measurement is a proof device.
* **Fluctuations.** Compress B to the product of the prefix singlets
  and aligned tail, leaving the vector index free. The compression is
  I + h' A_z with |h' − h| ≤ 0.01. For the projection Π onto that
  product, the squared norm of (I−Π)BΠ is at most
  (Σ_pairs (λ_a−λ_{a+1})² + Σ_tail λ_a²)/2. Excitations of different
  factors are orthogonal. Each singlet contributes the difference of
  its strengths times one spin, using Σ A_β² = 2I. Each aligned spin
  has only transverse fluctuations, with ‖A_x ± i A_y‖ = √2.
  The prefix sum is at most 1/4 + Σ_{a≥3} a^−4 < 1/3. The tail sum
  is bounded by 1/P ≤ 1/200.
* **Evolution.** Compare B with its block-diagonal part across Π.
  A single off-diagonal insertion has zero compression. Expanding the
  unitary difference twice by the integral identity for exponentials
  leaves two such factors with unitaries between them, bounded by
  t²‖(I−Π)BΠ‖²/2. The field rounding contributes at most 0.01t.
  The rare sign strings cost at most 8/399 because the read lies in
  [−1,1].

The ideal response is −sin(t)(1+2 cos(th))/3. Law A has ideal h = 0
and law B has h = ±2. For t in [1.4,1.7], |t−π/2| < 0.2, giving
sin(t) ≥ 0.98 and cos(2t) ≤ −0.92. The full error **per law** is at most

    E = 0.02 + 0.017 + (1.7²/4)(1/3 + 1/200) + 8/399 < 0.302.

Thus D_B − D_A ≥ (2/3)·0.98·1.92 − 2E ≥ 3465491/5320000 > 0.65
uniformly. [Rational check](resolution_check.py). Even with independent
uniformly random messages, the sample mean of message sign times read
sign has mean D and variance at most 1/n for n independent preparations.
For 2,000 copies the probability of error ≥ 0.1 is at most 5% by
Chebyshev. This counts repeated preparations separately from the time
window for a single evolution.

**Scale matters.** Tail length grows exponentially in G. The harmonic
sum needs roughly 2G more units, so the last index is of order P exp(2G).
The construction is deliberately conservative. It does not establish a
practical preparation or a minimum size. With consecutive indices instead
of spacing 20, one mark per group, no prefix and no padding, the exact
small sign mixtures gave these gaps. Flags are traced out analytically.

| Equal through order | Marks | Gap at 1.4 | Gap at π/2 | Gap at 1.7 |
|---:|---:|---:|---:|---:|
| 1 | 2 | 0.405147 | 0.478916 | 0.521107 |
| 2 and 3 | 4 | 0.018259 | 0.026786 | 0.033652 |
| 4 and 5 | 6 | 0.000316 | 0.000587 | 0.000867 |

All sign patterns on the required subsets were enumerated. The sector
solver matched the reduced trace at all three times for one string per
plus count and size. Removing the perturbations returned −sin(t) in
every direct control. No large-system amplitudes were extrapolated from
these compact tests.

## What follows for the observer?

A finite precision, finite time observer can experience an effectively
closed hierarchy when the available interaction strength is bounded.
With many coordinated weak interactions the same detector can still
reveal information of arbitrarily high order. The unresolved question
is what happens when preparation, total observation time across copies,
and the ability to coordinate distant groups are limited together.
OFF-FRAME for a complexity crossing. This collective model supplies
no spatial locality and makes no prediction of three physical dimensions.
