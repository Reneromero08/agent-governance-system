# Can the gas be right for the wrong reason?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh evaluate218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**For two states a single change rescued a gas prediction.
Under the tested constraints, neither rescue could have
kept all the weights accurate.** A third state already
passed, but only because its last weight was wrong by at
least .26112. The gas comparison is useful. It is also
insufficient to identify the hidden coefficients on its own.

These tests extend the [218–220 score](BAND218.md).
The .03 weight limit applies separately against every
numerical reference. The gas limit is a strict 10 ppm
on all seven sites and both direct meshes.

![Two repaired weights leave their accurate intervals and a third case has incompatible bounds](BAND218.png)

## 1. How wrong must the weight at 163 be?

The [registration](TRANSFER218.md) asked for every passing
product at 163 with the earlier fitted weights fixed. Let
$I$ be the interval between the smallest and largest
independent estimates at 163. The cost is the infimum of
$\operatorname{dist}(x,I)$ over all last weights passing
the fourteen gas checks. This is a distance to the hull.
A distance of zero is weaker than equality to all estimates.

The initial method covers the whole search region between
the two outer bounds obtained by padding $I$ symmetrically
by the original passing weight's distance. Outside that
region the known witness is already closer. Every undecided
leaf counts as a possible pass in the lower bound.

| Packet | Initial bracket, rounded outward | Open leaves | Refined bracket, rounded outward |
|---:|---|---:|---|
| 2 | 0 | 0 | 0 |
| 3 | 0 | 0 | 0 |
| 7 | 0 | 1 | 0 |
| 13 | [0.00325192, 0.00325599] | 2 | [0.00325362310681, 0.00325362310683] |
| 16 | 0 | 0 | 0 |
| 22 | [0.26112071, 0.26112511] | 2 | [0.26112343342625, 0.26112343342627] |
| 23 | 0 | 0 | 0 |
| 24 | 0 | 0 | 0 |
| 25 | 0 | 0 | 0 |
| 30 | 0 | 0 | 0 |
| 33 | 0 | 0 | 0 |

The [second method](INTERVAL218.md) checks the leading
coefficient of each cleared quadratic loss. All 154 lower
bounds on this panel were positive. Each feasible set is
an interval. From an existing passing weight, move toward
the nearest point of $I$. One failed comparison excludes
every point farther in that direction. A joint pass supplies
the other side. Both positive brackets took 44 bisections,
each with a single blocking site at $t=20$ on the first
mesh. There were no tied blockers. All eleven pairs of
brackets overlapped. See [the exact endpoints](t218_interval.json)
and [the conditional proof](OneSite.lean).

On the development control, packet 32 on 216–218, the same
method tightened the [earlier bound](PIVOT_RESULT216.md)
to [0.03898425208037, 0.03898425208039], with $t=50$ on
the second mesh blocking. This control does not add a new
test case.

### Two kinds of failure at the last prime

Nine of the eleven passing products used an inaccurate
weight at 163. Substituting individual reference estimates
kept nine gas successes in total. It lost 13 and 22 and
gained none. These two cases differ.

* On 13, the required error floor is positive but well
  within .03. Some accurate weights preserve a gas pass.
  Shortening the unchanged product also works.
* On 22, the reference interval starts near $-0.509843$.
  The original fit used $-0.797714$ and passed at about
  9.94155 ppm. Reference substitution gives about 10.60149
  ppm. A passing point exists near $-0.770966$. No weight
  closer to the reference interval than the lower bound
  can work. Even the entire hull padded by .03 has worst
  error above 10.49019 ppm. Only 163 passed on this packet.

The [original numerical records](t218_interval.json) include
all 35 substitutions, 55 leaves of the .03-padded test with
one open leaf and the separate minimum-cost covers above.
Products on 3, 7, 23 and 30 also passed only at 163, but
each allows an accurate replacement. This distinction would
be lost by counting wrong weights alone.

### Did a single recorded prime decide packet 22?

No. Start from the reference intervals on all 38 primes
through 163, padding each independently by half a millionth.
A disclosed input imposes its actual half-open rounding cell.
The most permissive prior already rules out every product.
The smallest lower bound across the ten products exceeded
10.43656 ppm for the two fixed meshes and 10.31322 ppm with
each component of the target hull padded by $10^{-7}$. The
latter test even allows one target vector anywhere in that
expanded box.

In each setting the [subset audit](t218_pivot.json) tested
the empty set, the full set, every singleton and every
complement of a singleton. Inclusion rules out all 2,048
subsets. Full-set failing witnesses exist, and there is
no passing witness for any complement. No prime was pivotal,
including 2. The earlier pivotal-prime finding depended on
the packet and the uncertainty set. This uses hidden
comparisons for diagnosis and gives no blind recovery credit.

## 2. What if each product could change its final weight?

The [exploratory test](REACH218.md) used all 35 primary
fits and all ten endpoints. For each candidate the last
weight alone could vary in $[-2,2]$. This is a design range.
A changed product need not represent any Maass form.
The [choices](t218_reach.json) were committed while direct
integration was in progress, before inspecting target values
or independent weights. This has weaker timing than the
original panel freeze.

Let $W$ be the corrected guide, $T$ the target and $r$
the site radius relative to $W$. Conditional on
$|T-W|\le r|W|$, test the product against $W$ at
$\tau\pm(1+\tau)r$, with $\tau=10^{-5}$. The smaller
tolerance is sufficient. The larger is necessary.
Clearing the denominator gives a real quadratic in the
last weight at every site. The algorithm encloses its
coefficients and roots using integers. It returns a common
witness, a sufficient obstruction or an open decision.
The [verification](t218_evaluation.json) checked the
actual proposed weights and computed feasibility again
using both direct meshes.

| Test | Passing state and endpoint pairs | States with any pass |
|---|---:|---:|
| Unchanged gas products | 36 / 350 | 13 / 35 |
| Unchanged and accurate | 27 / 350 | 8 / 35 |
| Any permitted last weight | 61 / 350 | 15 / 35 |
| Any permitted last weight, all used weights accurate | 35 / 350 | 12 / 35 |

The last two rows are attainable totals with the answers
available. The observer made just two new submissions on
previously excluded packets. It did not recover the four
extra joint opportunities. All four were at 163 on 3, 7,
23 and 30. A future reader needs to estimate the last
coefficient independently to exploit them.

| Forecast | Directly feasible | Directly infeasible |
|---|---:|---:|
| Supplied a passing weight | 59 | 0 |
| Excluded the whole range | 0 | 288 |
| Open | 2 | 1 |

All measured radius premises held. There were no false
definite calls. The 350 comparisons share the same 35
states. Treating them as independent trials would overstate
the evidence. Among the 289 actual failures, 254 had one
globally impossible constraint, 18 had one excluding the
entire design range and 17 needed two conflicting readings.
For each of the latter 17 every individual site, including
both meshes at that site, had a passing value in the range.
The [three unresolved forecasts](DISCLOSURE218.md) led
to a question about the minimum number of disclosures.

### What the two actual submissions did

| Packet | Prime | Fitted weight | Submitted weight | Gas error before and after, ppm | Weight error before and after |
|---|---:|---:|---:|---:|---:|
| 27 | 139 | −0.716432 | −0.771450 | 10.2212 to 9.9650 | 0.00000043 to 0.055019 |
| 28 | 157 | 0.162000 | 1.090610 | 13.9321 to 9.8693 | 0.012294 to 0.916316 |

The trials allowed a change only on packets where the
site rule had excluded all unchanged products. Packet 27
could pass with changes at 139 or 149. Packet 28 could
pass only with a change at 157. Neither packet admitted
an accurate passing change anywhere on the menu. Along
with 22, these are the three cases in which reachability
and joint reachability differ at the packet level.

[Reachable.lean](Reachable.lean) proves the conditional
radius argument, quadratic exclusions and a displacement
bound. An [independent complex interval calculation](t218_cross.json)
reassigned the packets and checked the sign tests, the
alternative targets, the claimed brackets and all 384
subset decisions at 75 decimal digits. The reference data
and model assumptions are shared. See [replay](REPLAY218.md).

carrier: catalytic_tape
geometry: the distance between feasible and accurate last weights
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh evaluate218.py --check
hardware dependency: none
