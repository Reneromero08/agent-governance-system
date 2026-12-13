# An error at 61 became a measurement of 67

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score67.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**Two estimates of 61 gave a third reading when we subtracted
them.** The common weight canceled. The difference predicted
the unmeasured weight at 67 within .10 on 27/30 original
outputs. The nine-parameter fit made 23/30. The first
references failed a precision check. A separate three-way
check reproduced both counts. All results here concern a new
target on [already studied states](BAND204.md).

## Why did the variance rule lose?

For the 14 cases where it changed the heights, the fixed pair
had the smaller actual maximum error across 59 and 61 every
time. We [specified a diagnostic](DIAGNOSE204.md) in `3f02a2d0`
after seeing these errors. Keep the fitted operators fixed.
Decompose the sum of their nominal variances at 61.

| Component | Fixed (6,8) | Selected alternative |
|---|---:|---:|
| Numerical floor | 97.6613% | 11.4899% |
| Unmeasured 67 | 2.3324% | 88.5095% |
| Rounded inputs and later primes | 0.0064% | 0.0007% |

Write the modeled variance as $V+tF$, where $V$ contains
the shared sources and $F$ the floor contribution. The
original ranking uses $t=1$. A change in the assumed standard
deviation by a factor $\lambda$ corresponds to $t=\lambda^2$.
For fixed pair A and chosen alternative B the two tie at

$$
t_*=(V_B-V_A)/(F_A-F_B).
$$

All 14 have $0<t_*<1$. The square roots range from .4366
to .9508. At zero the pairwise order reverses in all 14.
This diagnostic changes only the score at 61 of these two
existing fits. It does not solve the full selection problem
at a new noise level. The original floor still regularizes
the fit. Its interpretation as independent random noise is
what deserves testing.

## How much can disagreement reveal?

Take $x_A=w+a u+e_A$ and $x_B=w+b u+e_B$, with $w$ the common
weight at 61 and $u$ the missing weight at 67. The gains $a,b$
are computed from the fitted rows acting on the 67 column.
Suppose the common offset is unrestricted and the only remaining
information is $|e_A|\le A$ and $|e_B|\le B$.

**The exact feasible set** consists of all $u$ satisfying

$$
|(x_B-x_A)-(b-a)u|\le A+B.
$$

For unequal gains it has center $(x_B-x_A)/(b-a)$ and radius
$(A+B)/|b-a|$. Both endpoints can produce the very same readings.
For equal gains a consistent pair leaves every $u$ possible.
[Lean](Sensitivity.lean) checks elimination in both directions,
the equal-gain case, the signed error, the endpoint lower bound
and the variance comparison over rationals. Known correlations
or extra constraints on $w$ can shrink this interval.

The prediction uses two **fixed** pairs, (6,8) and (10,11),
on every state. They share 30 earlier pairs. Their union needs
34 pairs. The gain difference has magnitude .000584 to .000626.
To guarantee accuracy .10 from separate bounds, the sum of the
remainder bounds would need to fit inside roughly 58 to 63
millionths. The [exact replay](t204_exact.json) uses realized
remainder magnitudes, which require the references. Obtaining
useful bounds from the original packet alone remains open.

## What survived the checks?

[Forecasts](t204_forecast67.json) were committed in `cb364540`
before retaining any reference at 67. The collocation programs
had solved for that mode internally while grading earlier
weights. The predictor reads the saved eleven-weight search,
its forecasts and its two replacements. It has no grid input.

The [first score](t204_score67.json) failed the required
$10^{-6}$ reference agreement on **32/32**. Discrepancies ran
from 1.77e-6 to 7.83e-5. We kept that failure in `077d1b38`,
along with [a separate plan](CHECK67.md). At the earlier
heights, the Bessel argument at 67 was well above the turning
point. Lowering the heights increased the unnormalized column
norm by at least 364,000 times after bringing both integrals
to a common exponential scale. Sample counts also changed.

The two new collocation solves agreed with a direct projection
onto sine mode 67 within 6.30e-11 across all 32. The largest
residual was below 2.82e-11. All three checks share catalogue
parameters and numerical assumptions. These are consistency
checks without a rigorous error enclosure.

| Method at 67 | Within .10 | Within .001 | RMS error | Maximum | Two replacements within .10 |
|---|---:|---:|---:|---:|---:|
| Difference of fits at 61 | 27/30 | 2/30 | .0566 | .1496 | 2/2 |
| Nine-parameter fit | 23/30 | 3/30 | .0781 | .1938 | 2/2 |

The [three checks](t204_verify67.json) give identical counts.
The difference missed indices 2, 14 and 23 at .10. The joint
fit also missed 3, 24, 29 and 31. It failed the 24/30 target
and the prediction that it would beat the difference in mean
squared error. Neither method is reliable at .001.

Using the reference at 67 to subtract its signed response
removed 93.30% of squared error at 61 for fixed heights and
99.996% for the chosen alternatives on the 14 disagreements.
That is an explanation after grading. Using the **predicted**
weight instead reduced the fixed estimate's RMS error at 61
from 1.54e-4 to 4.09e-5 on the original 30. This is a
secondary diagnostic with the same observations.

**Next falsifiable test.** On the next unseen band keep
the original weights and fixed heights. Retain competing
minima before any alarm. Test the same difference at 67
against the joint fit with both references near the turning
point and a direct sine projection from the start. Price the
numerical floor separately for choosing a pair and solving
the equations. Count abstentions against all-state predictions.
[Reproduction](REPLAY204.md).

carrier: catalytic_tape
geometry: gain differences determine an interval for a coordinate hidden by a common offset
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score67.py --check
hardware dependency: none
