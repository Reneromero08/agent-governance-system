# Discovering a relation before naming the clock

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stride.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discover a measurement order and Q34 transfer geometry between anonymous observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two privately labeled readers on a fixed-count synthetic clock

The [learner](relations.py) works on pairs of binary masks. The
[simulator](private_stride.py) and [scorer](score_stride.py) know the
orders. The two are separated so that selecting among known stride
values cannot masquerade as finding structure. The learner does
receive a strong prior. Relabelings are bijections, mask marginals
are exchangeable, and any recovered regularity is extended uniformly
over the compatible bijections. These assumptions can fail.

## One calculation for all three orders

Consider k-subsets S of the eleven named sites and T of the other
eleven. Use the indicator that all sites of a subset are marked.
For every order from one to three accumulate the matrix of joint
indicator counts. Also accumulate the joint histogram of the two
lap weights. No cross-word alignment of phases is available.

Let L be the incidence matrix from (k−1)-sets to k-sets, with a one
for containment. P projects onto its null space. Indicators lifted
from all smaller orders lie in the row space of L. We apply P on
both sides, leaving only the new information at this order. The
[numerical implementation](relations.py) uses an ordinary linear
solve. An [independent calculation](population_stride.py) constructs P
from the intersection size j using rational numbers.

```text
P[S,T] = p(j)                  j = |S ∩ T|
p(k) = 1 − choose(11,k−1) / choose(11,k)
p(j) = −(k−j) p(j+1) / (11−2k+1+j).
```

The recurrence comes from summing a column over the k-sets that
extend a fixed (k−1)-set. We check idempotence, symmetry and
agreement with the numerical projection. Conditional on a mask
having m marks, the variance along a unit direction of P is

```text
choose(m,k) choose(11−m,k) / [choose(11,k) choose(11−k,k)].
```

To see this, the entry of the second-moment matrix for two subsets
depends only on how many sites they share. Expand this function in
the basis choose(j,t). Terms for t below k are Gram matrices of
lower incidences and vanish on P. The last term is the identity.
Its coefficient, the kth finite difference at zero, is inclusion
and exclusion for k specified marks and k specified blanks.
The same calculation applies to the latent masks below.

### Why there is a recoverable direction

Work first in the secret coordinates. Write A for the average
permutation matrix on k-sets induced by the random motion. Let e be
the difference between the probabilities of marking a high and low
site. Each probability is a binomial upper tail at three of twelve.
On a shared A lap the latent cross moment depends only on overlap
between S and the inverse image of T. Sensor noise multiplies the
top-order term on each side by eᵏ. Lower terms disappear under P.
On the complementary component the cross moment is constant in S,T.
Therefore the population matrix of projected cross moments is

```text
                e^(2k)   choose(22−2k, 8−k)
P E[X Yᵀ] P  =  ────── × ───────────────── × P A P.
                   2        choose(22,8)
```

For Free it is zero. For a uniform group, A averages within orbits
and is a symmetric projector. A commutes with P, so P A P is a
projector too. The secret names only permute its rows and columns
separately. This preserves its singular values. All nonzero singular
values are equal before sampling, up to the common positive factor.
The count histogram is needed separately because Shuffle and Free
have zero projected signal at all three orders.

At a first nonzero order, if the group is transitive on the previous
order, the projected orbit matrix is the orbit average minus the
global average. For Stride this gives two triple classes and one
direction. Triples in the smaller class are exactly those having a
middle site equally spaced from the other two modulo eleven. These
are 55 progressions, including wraparound. The other 110 triples
form one class. The learner gets neither definition. It must infer
the split independently on the two privately named panels.

### From singular directions to a family

Normalize by the geometric mean of the two empirical variances.
The [registered cutoffs](PROTOCOL.md) are heuristics. For the retained
singular vectors U,V, the polar factor U Vᵀ removes dependence on
arbitrary simultaneous signs and rotations of their bases. Compare
the normalized rows of U and V. At the first active order, depth-first
search extends a partial matching only while every completed subset
maps to a compatible class. No partial list is issued on overflow.

At a higher order, score an existing map f by summing entries
(U Vᵀ)[S,f(S)] and dividing by retained rank. A true group member
acts identically on its invariant subspace, giving one in the population.
The exact calculation checks both the thresholded subset comparisons
and these trace decisions with integers. The cutoffs on empirical
moments offer no universal consistency certificate at a specific n.

## What is invisible to smaller probes?

Compare Stride and Shuffle. The map of any two distinct positions
under uniform start and nonzero step is uniform over all 110 ordered
pairs of distinct positions. This is also true in reverse. If one
lane uses at most two distinct sites, condition on the whole latent
word in the other lane. On the same component the selected two
positions have the same joint law. On different components the
uniform complementary subset also gives the same law. Independent
noise and arbitrary repeats at those sites preserve equality.

Turn and Flip require a different argument. Given any binary word, the
number of ordered pairs 11 at displacement d equals that at −d by
reindexing. The two mixed counts agree as well, since the two site
marginals have the same sum. Thus every pair of binary types has the
same frequency in both directions, for every word. This also holds
conditioning in reverse. [The audit](audit_stride.py) checks every
binary word and displacement.

For a leaf of an adaptive query tree, fix its choices along the path.
At most five individual readings imply at most two distinct sites on
one side. Each leaf has equal probability under the two respective
laws. The argument extends to many fresh words with the same limit
per word. A full training lap pair costs 264 readings and is outside
this bound. Even many pair statistics computed together on one lap
can carry higher-order information.

Now use one reading at three sites on each lane. For Stride versus
Shuffle choose the sites 0,1,2 in both physical coordinates. For Turn
versus Flip choose 0,1,3. The chances that the moving triple lands
on precisely the fixed set, conditional on a shared component, are
1/55 versus 1/165 and 1/11 versus 1/22, respectively. For each
comparison, multiplying the difference by

```text
choose(16,5) / (2 choose(22,8)) × (28/67)^6
```

gives the observed all-hit probability difference. This is the
order-three coefficient for a single read per site. All lower
marginals agree, so the 64 cell differences alternate in sign.
The [census](population.json) integrates over all remaining high
sites for every latent assignment and independently convolves the
sensor probabilities. Total variations are about 0.0000141 and
0.0000529. Six readings suffice to separate distributions, with
little power per trial. No noiseless equality bit is supplied.

## What an intervention costs in prediction error

The new reader is given the physical rule for filling the other
component and the probability one half for each component. For
an intervention S of weight k, let Q be the learned law of f(S).
Let Uⱼ be uniform on j-site masks. The forecast is (Q + U₈₋ₖ)/2.
The independent forecast is the marginal with probability
choose(11, 8−j)/choose(22, 8) per j-site mask. The forecast target
is the entire latent high mask before sensor noise.

If T is the true conditional distribution, the reduction in expected
sum of squared probability errors from replacing baseline B by F is
‖T−B‖² − ‖T−F‖². Average this over every intervention of each size.
The main scorer counts only direct images and handles the uniform
terms algebraically. A separate audit reconstructs all 2,048 target
probabilities on an integer scale of 4,476,780 in physical names,
then compares every aggregate score exactly. It checks 40 runs,
three budgets, five forecasts and 792 interventions per forecast.

## Why a higher-order failure is possible

Use four switches that exchange sites (0,1), (2,3), (4,5) and (6,7).
Choose a uniform switch pattern of even or odd parity and add an
independent uniform rotation. For any three source sites some switch
is untouched. Toggling that switch pairs the two laws without altering
the images of those sites. This proves equality for every restriction
of order at most three, including ordered images. Counts agree too.
The [enumeration](population.json) checks 231 nonempty subsets.

The image distributions of {0,2,4,6} are disjoint on the shared
component even after the random rotation. Including the common
other-component branch gives total variation one half. This is a
limit on the **population summaries** used here. Simultaneous raw
laps or fluctuations of several sample estimates need not have the
same law. Three-site matching alone cannot certify an arbitrary motion.

## Next step

carrier: catalytic_tape
geometry: relations among small subsets of two anonymous eleven-site panels
tape-native loop: borrow, disturb by pi, extract noisy readings, reverse and verify
repro: python3 -B run_stride.py check
hardware dependency: none
