# A lost timestamp, a recoverable clock and a blind sampling schedule

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_ticks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 transfer a decision under uncertain elapsed time
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration after a regularly sampled prefix

There are three different questions. Is a particular gap identifiable?
Is the *law* of the underlying clock identifiable when there may be
many gaps? Can a deliberate change of sampling reveal a distinction
that waiting forever would miss?

## 1. One missing tick

Fix the true map, binary word x and its alignment. Here time t begins
at the first test reading, so x includes the offset of 96 training
observations. Assume exactly one missing tick before reading g,
uniform on zero-based indices 8 through 63. The mode at t is

```text
x[t]      when t < g
x[t+1]    when t ≥ g.
```

For g < h the two laws differ only on the interval from g through h−1.
They agree at every length exactly when x[t] = x[t+1] throughout
that interval. Necessity follows by inspecting one known neighboring
pair at a changed position. Its partner has probability 15/67 in one
mode and 1/67 in the other. Sufficiency follows by using identical
mode sequences with independent emissions. Every later observation
has the same law, including those arbitrarily far in the future.

If d of the 55 adjacent comparisons change, the 56 candidates split
into d+1 distinct classes. Even perfect access to all the modes
only identifies the class. With a uniform index the optimal exact
guess succeeds with probability **(d+1)/56**. Unequal class sizes
cancel because any one guess names at most one member. In contrast
all candidates have the same clock offset after the last possible
gap. The online tracker also has to infer how many gaps there were.

### Exact optimum with noisy partners

Conditional on a known chart the binary event that the two edges
meet preserves the full likelihood ratio. A high tick produces a
hit or miss with 60 or 7 tickets. A low tick uses 4 or 63. Each
group is uniform internally. The first symbols are uniform too.

Remove the common factors at the positions with no change. Each
remaining position compares one mode before the gap with the
opposite mode after the gap. Those mode changes alternate. For a
compressed record y of length d let L(k,y) be the product of ticket
counts with the first k positions unshifted and the rest shifted.
Each k = 0,...,d represents a class of candidate dates. For the
loss of naming the wrong **individual** index the optimal rule
chooses the largest individual likelihood. Averaging its probability
of success over the 56 possible dates gives

```text
sum over all y of max over k of L(k,y), divided by 56 × 67^d.
```

Class sizes would matter for the different task of guessing a whole
class. A deterministic rule picks the earliest maximizing date.

[The first calculation](location.py) tracks the ratio R between
the largest likelihood so far and the likelihood of no shift yet.
Start R at 1. For successive observed tickets a without and b with
the shift, set R to max(1, R b/a). All old split candidates get
the factor b and the new split at the end has ratio 1. Aggregate
the sum of the no-shift ticket products at each exact rational R.
At the end weight each mass by R to recover the numerator.

[The independent calculation](check_location.py) stands at each
possible winning split and compares every earlier and later split
against it. Earlier splits must score strictly less, later splits
can tie. One walk runs left and one right. Multiply their independent
survival masses and sum over winning splits. Both calculations agree
for both starting modes at all d from 0 to 55. Direct enumeration
of binary records checks both through d = 10.

### All words in the specified generator

Count binary words by their first bit, latest bit, number of ones
and number of changes in the window. When appending a bit, add
the number of times its incoming edge occurs among those 55 comparisons
if the bit differs from the previous bit. Include the closing edge.
Uniform alignment lets the window start at residue zero. A repeated
shorter word of density 4/11 must have period divisible by 11.
For lengths 22 and 33 subtract the 330 repeated 11-position words
from the corresponding shape counts. The independent rotation
test enumerates both smaller populations literally.

| Period | Primitive aligned words | Perfect mode history | Optimal with sensor noise |
|---|---:|---:|---:|
| 11 | 330 | 51.79% | 40.03% |
| 22 | 319,440 | 49.40% | 38.21% |
| 33 | 354,816,990 | 48.66% | 37.65% |
| Uniform period choice | | 49.95% | 38.63% |
| The 240 fixed clocks | | 50.39% | 38.96% |

These are expectations over gap and response randomness. The
[exact fractions](location.json) preserve all digits. The realized
ideal count was 89/240. More readings after the last possible gap
cannot improve this optimum given the true map, word and alignment.

## 2. Random missing ticks from the start

This is a separate identifiability result. Start at a uniformly
random position on a primitive binary word with p = 11m, m in
{1,2,3}, and 4m ones. Each observed interval independently advances
one tick with probability 1−q or two with probability q for an
**unknown fixed** q in [0, 1/3). Keep the known response weights,
trusted matches and target star. Assume access to exact distributions
at pairs and triples of observation times, with specified delays.

**Claim.** Two-time laws at delays 1 through 64 identify p, q and
the map. Three-time laws with each successive delay between 1 and
33 suffice in addition to recover the pattern up to rotation.
Some patterns require third order. This concerns exact distributions,
not a guarantee from a finite number of sensor readings.

### Read the latent correlations

Condition on first symbols 0. For a particular reply let I indicate
partner 1. It is always a neighbor. The conditional mean of
(67 I − 1)/14 given the current mode equals the high bit x.
Products at distinct observation times give the corresponding
latent moments by conditional independence. Set y = 11x−4 to
center the bits with integer coefficients. The observed centered
correlation at delay d is an average of the cyclic correlation of
y at delay d plus a binomial number of missed ticks.

For each p-th root of unity w set Y(w) = sum over t of y[t] w^t.
The average of w^k over the p roots is one for k divisible by p
and zero otherwise by the geometric sum. Expanding products with
this identity gives

```text
g(d) = E[y at arrival 0 × y at arrival d]
     = sum over w with Y(w) ≠ 0 of |Y(w)|² / p² × z(w)^d,
z(w) = (1−q) w + q w².
```

Each step contributes the same factor z. The constant mode is
absent since Y(1) = 0. The transformed roots are nonzero, since
1−q > q. They are distinct. Equality for two different roots would
require 1−q + q(w+v) = 0, impossible since 1−q > 2q.

### Identify the period without knowing the rate

There are at most 32 terms. Two different such sums agreeing on
delays 1,...,64 would give a zero sum on the union of at most 64
distinct nonzero bases. The matrix of the first n powers of n such
bases is invertible. Divide each column by its base and a row
dependence would give a polynomial of degree below n vanishing
at n distinct points. Thus the bases and their coefficients are
uniquely determined.

The number s of terms is the rank over the complex numbers of the
matrix of all cyclic shifts of y. To see this, multiply the matrix
with entries y[(i+j) mod p] by each geometric vector (w^j). The
result is Y(w) times the vector (w^(−i)). Both sets of vectors are
bases by the same polynomial argument.

The [previous finite field proof](../hidden_phase/RECONSTRUCTION.md#why-order-three-suffices-including-length-33)
shows that over the specified field of characteristic seven, the
transform of x is nonzero at every index not divisible by 11. The
same holds for y because 11 is invertible there and a constant
vanishes at those frequencies. The geometric vectors work in
that field as well. Hence the shift matrix has rank at least p−m
there. An integer minor nonzero after reduction is nonzero over
the complex numbers. Together with the absent constant this yields

```text
p = 11    s = 10
p = 22    20 ≤ s ≤ 21
p = 33    30 ≤ s ≤ 32.
```

The ranges are disjoint. This step does not assume that the
first Fourier harmonic is present.

### Identify the skip probability

If q = 0 all bases have modulus one. For q > 0 and w with angle θ,

```text
|z|² = 1 − 2 q (1−q) (1−cos θ).
```

Every nonconstant mode has modulus below one. The largest modulus
comes from the smallest nonzero absolute angle present. Since y
is real, missing nonreal frequencies occur in conjugate pairs.
There are at most two missing nonconstant frequencies. So the
smallest angle is either θ = 2π/p or θ = 4π/p. Select the member
of that largest pair with positive imaginary part. Its argument
lies between θ and 3θ/2. Indeed, z = w (1−q+q w) and 1−q+q w
lies on the segment from 1 to w before the midpoint. Its argument
is below θ/2, as is seen by rotating the segment by −θ/2.
The two possible angle intervals are disjoint. Thus w is known
and q = (z−w)/(w²−w). This proof only asserts the stated range.

### Undo the sampling distribution

Let W[d,r] be the probability that d observed intervals advance by
r ticks modulo p. Use d = 1,...,p and r = 0,...,p−1. Multiplying
W by the matrix of w^r gives the matrix of z(w)^d. Both power
matrices are invertible, so W is invertible. A pair statistic by
hidden lag is multiplied by W. A triple statistic indexed by two
successive hidden lags is multiplied by W on the left and W
transposed on the right, since the two sets of increments are
independent. Invert these operations. Lag zero denotes two
independent emissions one or more entire turns apart.

The [regular-clock result](../hidden_phase/RECONSTRUCTION.md)
now applies. The recovered conditional partner law at residue zero
identifies adjacency, hence the anchored chart. The binary triple
counts identify the pattern up to rotation. Conversely the earlier
examples sharing all ordinary pair laws still share them after
the same random sampling. Second order is insufficient in general.

[The executable check](gap_laws.py) propagates the latent moments
from a common middle position, then constructs W separately by the
binomial expansion. It tries 18 period and rate candidates without
knowing which generated the input. Probabilities are represented
modulo the prime 65,537, with 64 invertible. After inversion the
moments multiplied by 66 are integers from 0 to 24, so their residues
are unambiguous. It recovered the candidate and every unthinned
second and third count for each of the 240 fixed clocks at all
six grid rates. The argument above covers the continuous rate
interval. The numerical test covers the grid only.

## 3. One deliberate change of interval

Consider two 22-step words. A is high at positions 0 through 7.
B is high at 0, 2, 4, 6, 13, 15, 17 and 19. Both are primitive.
Starting uniformly and always advancing two creates **identical
observations at every length**. The even and odd positions never
meet. Leave even starting positions alone and shift odd ones by
10 modulo 22. This permutes the starts and makes every subsequent
mode of A match the corresponding mode of B.

Now present a first symbol 0 and observe partner 1. Arrange for
the next interval to be just one tick, with first symbol 0 again.
Under the original uniform starting distribution the chance of
partner 1 again is 1618/8978 for A and 246/8978 for B. These fall
on opposite sides of 1/11. This calculation conditions only on the
one previous pair. One interval exposes a difference in probability.
A single noisy reply cannot determine the word with certainty.

## Verification boundary

[Lean](Ticks.lean) checks the indistinguishable adjacent date lemma,
the case 1 witness, a maximum update identity, the permutation,
all-length alias and the single-step odds. It also checks the
alarm lemmas in [the report](README.md). The expectation calculations,
finite population count and matrix computations run in Python.
The full continuous-rate spectral argument is written mathematics.

## Next step

Let the reader pay to change a sampling interval. Measure whether
it can detect that its current experiment is blind and purchase
the intervention that separates the remaining predictions.

carrier: catalytic_tape
geometry: uncertain clock offsets and all 151200 anchored cube translations
tape-native loop: borrow, disturb with pi shifts, extract paid readings, uncompute and verify
repro: python3 -B run_ticks.py check
hardware dependency: none
