# How many new reflection pairs can separate 71, 73 and 79?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score73.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## What is already known

This is a new target on familiar states. The 33 forecasts in
[206–208](TRANSFER206.md) and the grades through 71 are open.
Two estimates at 67 gave 31/33 estimates of 71 within .10. In
the shared linear model even the smallest worst-case radius at
71 exceeded .10. The median contribution to that radius from
73 alone was about .099. The earlier grid solves computed many
terms internally. We neither saved nor inspected the reference
weights at 73 or 79. No new band is being drawn for this extension.

I inspected predicted sensitivities without forming the new point
estimates. On packets 0, 1 and 2 I tried offsets 19 through 46
at selected spacings for one extra site. On packets 0, 2 and 4
I compared sets of one, two, three, six and sixteen extra sites
for 73, and some larger sets for 79. The choices below were
informed by those modeled radii.

## Freeze the reader and predictions before opening either target

Use only the eleven rounded inputs and the 30-pair values of
37 and $r$ from the frozen forecasts. Add the offsets below to
the 35-pair system in [the first study](TRANSFER206.md), with
the same formula for each log-height. Compute each design
separately. The eleven-parameter fit promotes 73 after 67 and
71. The twelve-parameter fit also promotes 79. Use the unit
floor for solving as before.

| Extra pairs | Offsets | Highest fitted prime |
|---:|---|---|
| 1 | 33 | 73 |
| 2 | 28, 33 | 73 |
| 3 | 25, 29, 33 | 73 or 79 |
| 6 | 21, 24, 27, 30, 33, 34 | 73 or 79 |

The sites change with the budget, so this compares designs,
without claiming pure effects of sample count or minimality.
Every extra pair is computed from the same inputs. Each unit-box
radius is the sum of absolute responses to the eleven rounding
errors, the omitted prime weights through 89, and the per-site
floor terms, scaled as in the primary shared test (.003).
Save all three components. Report the zero and unit floors too.

* In the eleven-parameter fits predict all 33 within .10 at 71 and
  73 using two extra pairs and within .001 at both using three.
  Expect three to beat two and two to beat one in squared error
  at 73. Report all counts at .10 and .001.
* In the twelve-parameter fits predict .10 on all 33 at 79
  using three pairs and .001 on all using six. Expect lower
  mean squared error at 79 with six. Require all four estimates
  from 67 through 79 within .001 simultaneously with six.
* Test the primary radius itself by asking whether it covers each
  signed error at every fitted target from 67 upward on all three
  references. Report any overshoots even when the point estimate
  passes. Record the first design whose predicted radii at both
  71 and 73 are at most .001, in increasing budget order with
  eleven parameters. Abstain if none. Predict a decision and
  correct estimates for each packet. Count every design tried.
  This is a test of a model with no rigorous remainder bound.

## Grade on separate references

Use the two saved collocation grids and direct projections for
67 and 71. For the new targets, solve two simultaneous sine
systems at (.420,.470) and (.427,.457), using the two catalogue
parameters, 112 and 108 terms, 260 and 252 samples per height,
shifts .29 and .77, angles 1.534 and 1.539 and densities 256 and
272. Retain rank, residual and through-47 checks. Compare both
with separate 47-term sine projections at .451 for 73 and .417
for 79, using the same projection rule as before. Require pairwise
agreement within $10^{-6}$ at both new targets. Report the largest
gaps and block claims on faulty references. Keep all admissions
and original forecasts. Any further investigation is retrospective.

carrier: catalytic_tape
geometry: sensitivity to the next unobserved prime at different reflection heights
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score73.py --check
hardware dependency: none
