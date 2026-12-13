# The one reading the other ten could not replace

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pivot216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**On one packet, after fixing the gas targets, the recorded
weight at 2 was necessary and sufficient to rule out every
passing product in a specified uncertainty set.** The other
ten recorded readings together could not do it. When the gas
targets were allowed to move, even all eleven readings together
left both answers possible.

This is a conditional result about packet 32 of the
[216–218 experiment](BAND216.md). The constraints come from
the numerical comparisons. The observer could not construct
the starting intervals from its eleven readings alone. The
result does not assign universal priority to the prime 2.

![A last-weight intervention and the contrast between one reading and ten](BAND216.png)

## Why investigate this packet?

Of the six original gas successes, packet 32 alone had no
successful product made from accurate fitted weights. The only
passing cutoff was 163. Increasing the log-height endpoint
from 1.08 to 1.16, with the same number of model constraints,
brought the weight closer to its references and lost the pass.

| Value used at 163 | Estimate | Distance from the reference, approximately | Worst error in ppm |
|---|---:|---:|---:|
| Original fit | 0.3388412 | 0.0680033 | 9.837110 |
| New estimate, earlier values held fixed | 0.2274367 | 0.0434012 | 10.463693 |
| Reference substitutions, earlier values held fixed | 0.2708379 | below $4\times10^{-11}$ | 10.219195 |
| All weights from the new fit | 0.2274367 | 0.0434012 | 10.439484 |

The first two estimates sit on opposite sides of the
reference. The required gas error is strictly below 10 parts
per million on each of seven readings on both meshes. The
weight tolerance is .03. The [single-coordinate calculation](t216_gap.json)
covers every value in the range of the three estimates at
163 padded by .03 in both directions. With earlier weights
fixed at their original fitted values, even the smallest
possible worst gas error there exceeds 10.0348 ppm.

### A lower bound on necessary error

Let $I$ be the closed interval from the smallest numerical
reference at 163 to the largest. With earlier fitted weights
fixed, define the cost of a pass to be

$$
  \inf\{\operatorname{dist}(x,I):\text{the product using }x
          \text{ passes every gas check}\}.
$$

The [registered bisection](GAP216.md) bounds this infimum
between **0.03898393 and 0.03898446**. One boundary leaf is
unresolved. The explicit passing value 0.3098223350201491
has worst error about 9.99999884 ppm. The lower bound
uses every leaf that might pass. Values outside the search
have greater cost than an already known pass. Of the other
three original successes at 163, all three allow cost zero.
The result strengthens the [previous compensation example](COMPENSATION214.md)
by measuring how far outside the accurate interval an
estimate has to go.

Also vary the earlier weights independently. The smallest
lower bound across the ten cutoffs is shown below, rounded
down. Reference ranges span the estimates at each prime.

| Allowed variation on packet 32 | Lower bound in ppm | Verdict |
|---|---:|---|
| Reference ranges | 10.20788 | All ten excluded |
| Also pad 163 by .03 | 10.02357 | All ten excluded |
| Also include original earlier fitted values | 10.02025 | All ten excluded |
| Also include earlier values of the moved design | 10.00189 | All ten excluded |

These statements retain the two fixed targets at each
site. The small margin in the last row makes the treatment
of uncertainty important.

## A different uncertainty question

Start again at the reference ranges. Give every weight
through 163, including the first eleven, an extra half
millionth on either side. There is **no** .03 padding in
this calculation. Allow each component to vary independently.
For each subset $S$ of the eleven recorded primes, require

$$
  (2m_p-1)/2000000\le w_p < (2m_p+1)/2000000
  \qquad(p\in S)
$$

where $m_p$ is the actual integer reading. For exclusion
we enlarge the upper edge to a closed one. Every positive
witness has been rechecked against the exact half-open
interval. The two target conditions are different.

* **Fixed** requires one weight vector to pass both
  unmodified meshes simultaneously.
* **Padded** allows a single target vector. Each real and
  imaginary coordinate can lie anywhere between the two
  numerical values extended by $10^{-7}$ in each direction.

A mixed set contains a passing witness and a failing witness.
A failing witness misses on all ten products. An excluded set
admits no passing choice of weights and targets in the box.

| Recorded cells imposed | Fixed | Padded |
|---|---|---|
| None | Mixed | Mixed |
| Just 2 | Excluded | Mixed |
| All ten except 2 | Mixed | Mixed |
| All eleven | Excluded | Mixed |

The first [passing stress witness](t216_face.json) changed
eight readings. The [new witness](t216_pivot.json) respects
all ten except 2. It passes both original meshes with maximum
error 9.981222 ppm rounded up. Imposing just the cell at 2
gives a lower bound above 10.06286 ppm at 163. Every other
product is already excluded. With all eleven cells and
padded targets the two witnesses give 9.85915 and 10.25604
ppm to five decimal places.

### Why two extreme tests settle 2,048 subsets

An exclusion persists when more readings are enforced.
A witness persists when readings are removed. Hence the
single-cell exclusion and the ten-cell passing witness
settle the fixed-target pass question for every subset.
A failing witness obeys all eleven. Exactly 1,024 subsets
contain 2 and exclude the menu. The other 1,024 are mixed.
With padded targets two opposite witnesses obey all eleven,
so all 2,048 subsets are mixed. The 2,048 decisions follow
from set inclusion. They all use the same packet.

[PivotCell.lean](PivotCell.lean) proves the implications
for arbitrary worlds and readings. The [mask enumeration](t216_pivot.json)
checks the deductions separately. A [75-digit independent calculation](t216_cross.json)
uses complex intervals from mpmath to check the ten
exclusions with 2 alone, both kinds of witness and the
near-threshold passing example. It shares the original
numerical references and does not repeat the optimizer.

## How much target freedom is enough?

Keep all eleven cells and let the target coordinates range
over their numerical hulls with a common absolute padding
$\eta$. Even at zero this differs from requiring one product
to pass both meshes. [Sixteen bisections](PIVOT216.md) put
the onset of possible acceptance between
$4.11895751953125\times10^{-8}$ and
$4.119110107421875\times10^{-8}$. The lower box excludes
every product. The upper has a witness at about
9.999999933 ppm. These decimals describe the numerical
problem as posed. They do not imply that level of physical
accuracy.

The limiting site is $t=50$. Write the product as $A/B$
and the target as $T$. The signed test is
$10^{10}|A-BT|^2-|BT|^2<0$. At fixed other coordinates,
$A$ and $BT$ are affine functions of one real coordinate.
The [face reduction](face216.py) encloses the sign of the
difference quotient on a box. Where its sign is determined,
one endpoint minimizes the test regardless of the remaining
coordinates. Repeat on the smaller face. A nonnegative
lower bound at that site rules out a pass. A proposed
success must still satisfy all seven sites.
[EulerFace.lean](EulerFace.lean) checks the scalar identity
and the two endpoint implications. Python constructs the
interval enclosures. The [replay guide](REPLAY216.md) gives
the full verification boundary.

Independent boxes can include weights or targets that no
automorphic form realizes. The result identifies a decisive
reading for this prior, task, packet and precision. Whether
similar exclusions recur on a new band remains open.

carrier: catalytic_tape
geometry: which subsets exclude a product and how target uncertainty changes that answer
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh pivot216.py --check
hardware dependency: none
