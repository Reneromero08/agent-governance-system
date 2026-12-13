# How much error breaks a reciprocal match?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B stability192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

In the [192–194 comparison](JOINT.md), two observers report
three positive zeros per state. A perfect matching now has
two distinct ways to fail. A pair can exceed the distance
limit, or a rival can become at least as close as the partner
to one of the two observers. They have different error budgets.

## Perturbation model

All numbers are integer ticks of $10^{-9}$. An adversary may
move each coordinate of every reading independently by at most
$e$ ticks. We keep a pair when the maximum absolute coordinate
difference is at most $T$ and each partner is the other's
**unique** nearest neighbor. Here $T=30{,}000{,}000$. We ask
when any existing pair can be lost. No labels or fourth zeros
are needed. A perfectly stable pairing could still be incorrect.

For an edge of length $d$ the first possible failure of its
closed distance test occurs at

$$e_{\rm gate}=1+\lfloor (T-d)/2\rfloor.$$

Every coordinate difference can grow by at most $2e$.
Moving the two endpoints apart on a longest coordinate
attains that increase.

## A rival shares one endpoint

Let $x$ name a reading, $y$ its partner and $z$ a rival on
the same side as $y$. Let $D=\lVert x-z\rVert_\infty$.
The errors on the two distances share $x$. Bounding the two
errors independently can underestimate the radius of stability.

Fix a coordinate $j$ and a sign $\sigma=\pm1$. Put
$s=\sigma(x_j-y_j)$ and $t=\sigma(y_j-z_j)$. The rival can
become as close as the signed partner gap on this coordinate
if and only if

$$s+2e\ge0,\qquad D\le s+4e,\qquad t\le 2e.$$

**Necessity.** The changed signed partner gap is at most
$s+2e$ and must dominate the nonnegative rival distance.
The latter can fall by at most $2e$. In coordinate $j$,
$\sigma(x'_j-z'_j)\le\sigma(x'_j-y'_j)$ forces
$\sigma(y'_j-z'_j)\le0$. This requires $t\le2e$.

**Sufficiency.** Move $x_j$ by $\sigma e$ and $y_j$ by
$-\sigma e$. This makes the signed partner gap $s+2e$.
Before moving the rival, its signed gap on this coordinate
is $s+t+e\le s+3e$ and its negative is at most
$D-e\le s+3e$. Move each other coordinate of $x$ toward
$z$ by up to $e$. The rival is now within $s+3e$ on every
coordinate. Moving $z$ toward the new $x$ by up to $e$
per coordinate reaches the required distance $s+2e$.

[Lean](Rival.lean) proves this equivalence in arbitrary finite
dimension for the positive direction on integer coordinates.
Negating the inputs supplies the other direction. Since one
signed coordinate attains the changed partner distance, the
least possible integer budget to lose this strict comparison is

$$e_{\rm rival}=\min_{j,\sigma}
\max\left(0,\left\lceil -s/2\right\rceil,
\left\lceil (D-s)/4\right\rceil,
\left\lceil t/2\right\rceil\right).$$

For example, on a line take $(x,y,z)=(0,0,8)$. Two ticks
suffice by moving $x$ toward $z$ and $y$ away. In contrast,
$(0,-6,-8)$ gives a distance gap of just 2. One tick suffices
to put $y$ and $z$ at the same point. In general the last
inequality matters. For $(0,-4,-8)$ the distance gap divided
by four is 1, yet 2 ticks are necessary. If $x$ moves left
with $z$ and $y$ both on its left, the two distances change
together.

## Exact effect on the stored data

Take the minimum over both orientations of every pair, every
rival and every gate. This gives the first possible loss. If
a rival reaches the partner while the partner is eligible, it
is eligible too. If the partner has already crossed the gate
there is already a loss. The proof first allows arbitrary
integer vectors. The lower bound survives restricting the
vectors to positive, increasing triples. We check that the
attaining witnesses used here also obey those restrictions.

[The audit](stability192.py) checked the Lean theorem through
FormalGen, checked the integer formula against a separate
enumeration of 756 small examples and reran the actual matching
code on the constructed witnesses. The [saved results](stability.json)
cover four methods and two populations. In the joint reader
the smallest breaking budgets, in units of the reported zeros, are

| Population | Distance cutoff | Nearest rival, ignoring cutoff |
|---|---:|---:|
| 26 candidates | .014998519 | .017221167 |
| 30 including the close pairs | .014974452 | .017221167 |

For the latter there are $2\times30\times29=1{,}740$ directed
competitions. The cutoff breaks first. Every displacement by at
most .014974451 in each reported coordinate preserves all 30
matches within this model. At .014974452 two third coordinates
become 2.525761156 and 2.495761154. Their difference .030000002
exceeds the cutoff. At .017221167 one rival distance becomes
.034442649 while the partner distance is .034442651. These
latter distances both exceed .03. They demonstrate a failure
of nearest-neighbor uniqueness or ordering in the absence of
the cutoff.

The [reference scan](x192_catalogue.json) produced a close
pair with spectral gap .0001893643. Their first-three
fingerprints differ by .775405967 in maximum norm. Conversely
the two closest wave triples among the 30 differ by .068885300
and come from states separated by .84655985 in spectral
parameter. Distance depends on what the observer can measure.
These statements concern the rounded, finite calculations.
The adversarial movements need not be realized by a physical
wave or correspond to another automorphic state.

carrier: catalytic_tape
geometry: stability of reciprocal matches in maximum norm
tape-native loop: borrow, restore, perturb stored triples, rerun both matching directions
repro: python3 -B stability192.py --check
hardware dependency: none
