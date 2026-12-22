# Study 292. How the Compass recovered the calibration behind 36 regions

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify292.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover the calibration needed to recover the 36 rank-one orders
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: numerical archive with synthetic multiplicative response and routing

Research-Gate: diagnostic finite observability theorem, sealed routing design and one archive falsification

**Two independent calibration ratios suffice.** A blind learner selected two extra scalar readings under one cyclic rerouting of a shared pilot. After calibration the ideal gas recovered 2,850 of 2,850 orders. With existing spatial uncertainty, 2,041 orders were forced and the remaining 809 each admitted at least two strict orders. Every region had at least 19 certified examples. The counts are for the same 76 levels.

![The four sign planes and certified counts](MAP292.png)

## What was discovered

[Plan](PLAN292.md) at `f98c268b1`. [Two designs](seal292.json) sealed at `62e19a581` before opening either archive for this test. [Results](orders292.json) and [independent audit](audit292.json) at `c5a8f7f3e`. This extends [276](STUDY276.md) from one invisible relative gain to two and tests the strict orders of [291](STUDY291.md). The stopped 291 selector stays frozen.

The [bench](design292.py) supplies a table of changes to log absolute readings when each of six anonymous knobs moves one log unit. The outputs correspond across settings. The [learner](learn292.py) knows that the source can move and the reader stays fixed. It identifies the columns fixed under every routing, takes their output differences against one reference and asks which added rows put all these differences into the measured span. It gets no gain names, wave values, ordering labels, analytic product law, required dimension or winning route. The intervention menu, exact responses and linear log model are supplied.

* Both anonymous wirings gave passive rank three, two independent nuisance differences and final rank five. Neither passive access nor any of 30 single additional readings suffices. Of 435 pairs, 192 suffice. Twenty-four of those work in a single new setting.
* The learner prefers one switch, then short integral corrections. During synthesis, the initial pivot basis hid integral expressions under the second labeling. Before sealing, we added a search over short representatives on redundant passive rows. Both runs were sealed together. No archive outcome informed that correction.
* For wiring 292, call the three coordinates A, B and C in norm order 5, 13 and 17. Let P and R denote passive and rerouted pilot products including gains. The selected route places (B,C,A) into the three receivers. It purchases R_AC and R_BC. Then |R_AC/P_AB| = g_C/g_B and |R_BC/P_AC| = g_B/g_A. The pilot cancels twice. The other wiring selects the inverse cycle.
* The first nonzero archive contrast (0,1) supplies a reusable pilot. The paired test includes that contrast. Its unknown amplitude never enters the program. Setup is six passive and two additional scalar readings on the pilot, 36 × 6 integer responses in the supplied design table, and 466 access sets checked per labeling. Runtime uses six entries per pair. No third absolute gain, training sample labels or new spectral data. The two rerouted readings are synthetic capabilities. They are not existing physical measurements.

## Why two is the minimum here

For real nonzero source contrasts $d_i$ and unknown positive gains $g_i$, observe the six entries of the outer product of $g_i d_i$ with itself. A positive mixture weight is common to all entries. Multiplying $d_i$ by $e^{h_i}$ while dividing $g_i$ by the same amount preserves the entire passive tensor. The common part of $h$ never changes an order. Two directions remain after removing it.

A scalar rerouted product at slots $i,j$ sees the change $h_{\pi(i)}+h_{\pi(j)}-h_i-h_j$. One linear equation always leaves a nonconstant direction. Move along it until two magnitudes reverse. The [audit](audit292.py) gives explicit power-of-two examples with identical measured values and different strict orders for all 30 single purchases under each labeling. Two independent equations remove this freedom. Determinants in this two-dimensional space reproduce the full pair census independently. More generally $n$ such channels require $n-1$ independent scalar constraints for universal order recovery, attainable if ratios connecting a spanning tree are available. This assumes unknown generic sources and the specified log-linear observations. A known finite template catalogue may need less.

## The calibration plane is the order plane

Let $u_i=\log|d_i|$ and subtract their average. The point now lies on $u_A+u_B+u_C=0$. Unknown gains translate it by their own centered logs. That is why the two calibration relationships and the map in the figure have the same dimension.

The three equal-magnitude lines $u_i=u_j$ divide the plane into six sectors. The extra comparison $|d_i d_j|=d_k^2$ becomes $u_k=0$ after centering, and matters only when $d_i d_j$ is positive. With three positive cross terms all three lines matter. The resulting twelve sectors have equal angles. With one positive cross term only one extra line matters, giving eight sectors. There are three such sign patterns. Hence **12 + 8 + 8 + 8 = 36**. These are strict order types, excluding boundary ties. The chart counts certified spatial examples per sector. Its angle is geometric and its area is not a frequency estimate.

## Test against archived intervals

[Grader](verify292.py) uses gains (2,5,11), Study 286 gas means rounded to trillionths, and the [290 decoder](verify290.py) on all unordered pairs with lower ID as 99% primary. This gain layer acts after construction of six entries. The independent spatial boxes come from the same 1,140 archived coefficient intervals. Each gained record is restored and its digest checked. Directly known gains reproduce the learned exact-pilot spatial decisions. Every reference point lies inside all six spatial bounds.

| Test | Correct strict orders | Abstentions | Wrong |
|---|---:|---:|---:|
| Ideal, gains ignored | 860 | 0 | 1,990 |
| Ideal, swapped pilot replies, wiring 292 | 1,115 | 0 | 1,735 |
| Ideal, swapped pilot replies, wiring 1292 | 1,232 | 0 | 1,618 |
| Ideal, learned calibration, either wiring | 2,850 | 0 | 0 |
| Spatial, exact pilot, independent intervals | 1,335 | 1,515 | 0 |
| Spatial, exact pilot, rank one | 2,041 | 809 | 0 |
| Spatial, bounded pilot, rank one, wiring 292 | 2,016 | 834 | 0 |
| Spatial, bounded pilot, rank one, wiring 1292 | 2,021 | 829 | 0 |

The bounded pilot uses ±0.1% around each exact pilot value, propagated through learned monomials. Marginal envelopes discard shared-error correlations. They give conservative certificates. The difference between wirings shows that exact equivalence need not preserve uncertainty. No claim of noisy optimality. Exact recovery also assumes stable gains and a nonzero pilot in every slot.

[First check](region292.py) intersects the boxes with rank one. For each sign pattern, bounds on products become linear inequalities on sums of log magnitudes. A contradictory subsystem has a positive dependence supported on at most four rows in three dimensions. Indeed a minimal positive dependence has a one-dimensional kernel on its support, since a second relation could be used to zero a coefficient. The code checks these dependencies by minors and compares integer products exactly, including the possibility of a tie or reversal. [Second check](audit292.py) instead asks which of all 36 strict regions intersect the same boxes. It eliminates the three variables by Fourier–Motzkin elimination with rational exponentiated bounds and a strictness flag. It finds the same 2,041 singletons. No rounded floating logarithm decides feasibility.

## A boundary test for total loss

Among 809 abstentions, **645** admit exactly two orders. In 547 of those, the cross signs are already fixed. In the other 98 the alternatives have different signs. At the other extreme, **nine** pairs admit every order. Two even have a decisive variance flag, (3,59) and (8,60).

For positive-width boxes $[l_{ij},h_{ij}]$ define

$$L=\max(0,\max_i l_{ii}),\qquad U=\min(\min_{i\le j} h_{ij},\min_{i<j}(-l_{ij})).$$

**All 36 orders are possible exactly when $L<U$.** Pick a common square strictly between the bounds. Equal magnitudes then fit in the interior for every sign pattern. Arbitrarily small perturbations realize every sector. Conversely take a diagonal attaining the largest positive lower bound and make it strictly smallest in magnitude. All other squares and absolute products must then exceed that bound, for every allowed sign choice. Its own upper bound is larger by positive width. When $L=0$, nonzero magnitudes and both cross signs already force $U>0$. The [post-trial test](boundary292.py) agreed with the independent 36-region enumeration on all 2,850 cases. [Witnesses](boundary292.json) give the nine common intervals.

The 809 ambiguities are within the six-box model with a generic nonzero rank-one source. Additional arithmetic restrictions, correlated coefficient errors or access to the unmixed components could exclude competing possibilities. The test does not establish 809 physically indistinguishable pairs of automorphic forms.

## Lab interface and replay

A planner can return either a direction that preserves all purchased answers while changing the target, or explicit coefficients composing the target from the answers. In log coordinates a purchase is useful when it detects such a direction. After calibration, hand the remaining feasible order set to the next instrument. This gives Compass and Eigenbuddy a way to separate missing access from inadequate precision. No other lane or model weights changed.

From this directory with managed disk Scratch use `bash ../compass_cpu.sh SCRIPT --check` for `design292.py`, `verify292.py`, `audit292.py`, `boundary292.py`, `plot292.py` in order.

Carrier: catalytic_tape
Geometry: quotient of log responses by common scale
Tape-native loop: apply gains to borrowed intervals, certify order, restore endpoints and check digest
Repro: bash ../compass_cpu.sh verify292.py --check
Hardware dependency: none
