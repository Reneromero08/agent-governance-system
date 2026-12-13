# The next hidden weight leaves a measurable error

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score73.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [shared error calculation](SHARED206.md) identified 73
as the largest modeled contribution to uncertainty at 71 for
27/33 packets. We [registered](PREDICT73.md) the next two
targets at `5618b41c`. This extension uses the **same 33 states**
as [206–208](BAND206.md). The new weights at 73 and 79 were
unseen. Design choices were informed by sensitivities computed
on a few packets. No additional prime values were supplied.

At `d38603c1` we froze [198 fits](t206_extension.json) before
computing the [new references](t206_lower.json). The reader adds
reflection pairs to the existing 35. These are calculations
from the same observations. Each design uses different heights.
The data cannot separate the effects of count and placement.

## How much did the new measurements help?

All six designs passed .10 on every fitted weight in the table,
on all 33 states, against all three references. Here are the
numbers passing .001 per weight. Each maximum is the worst
absolute error at the highest fitted prime, rounded up.

| Added pairs | Parameters | 67 | 71 | 73 | 79 | Maximum at last prime |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11 | 33 | 2 | 2 | — | .038688 |
| 2 | 11 | 33 | 7 | 2 | — | .028275 |
| 3 | 11 | 33 | 33 | 33 | — | .00003117 |
| 3 | 12 | 33 | 33 | 33 | 5 | .016568 |
| 6 | 11 | 33 | 33 | 33 | — | $1.599\times10^{-8}$ |
| 6 | 12 | 33 | 33 | 33 | 33 | $7.495\times10^{-6}$ |

At 73 the eleven-parameter mean squared errors decreased from
one to two to three pairs on each reference. At 79 the
twelve-parameter error decreased from three to six. The first
eleven-parameter design whose modeled radii for both 71 and 73
fell below .001 was the three-pair design every time. Its
forecasts passed 33/33. A fixed choice would have performed
identically. All six designs were evaluated per packet. No cost
saving or minimum number of observations is established.

Both lower grids and the separate sine projections agreed
within $4.00\times10^{-10}$ at 73 and $5.54\times10^{-10}$
at 79. [The registered grades](t206_extended_score.json)
at `fc5c3d31` retain one failed prediction about coverage.
Of 660 state, fit and weight combinations, six exceeded the
primary radius on at least one reference. The zero floor also
had six violations and the unit floor had none. These comparisons
share states and inputs.

## A reference can be good enough for one question and too coarse for another

For both six-pair fits, at least one original reference at 67
fell outside the primary modeled radius on states 10, 29 and
30. For state 29 all three did. The diameter needed just to
span the references on 29 and 30 was about 5.96 and 2.16 times
the full predicted diameter for the twelve-parameter fit.
No estimate with those radii could pass the all-reference test
on those two states. The $10^{-6}$ reference agreement
requirement was adequate for the .001 point test but allowed
far more variation than the proposed error bars.

In a [separate numerical check](resolve67.py) at `5e55d791`
we re-estimated the spectral parameter and Fourier coefficients
of the three flagged states from modular inversion. Starting
from the catalogue with mode one fixed, project onto the first
50 or 54 sines at heights .730 and .758 respectively. Use
72 or 80 midpoint samples on the half-period. Linearize the
matrix in the spectral parameter with steps $10^{-11}$ and
$10^{-13}$, then solve for the parameter shift and coefficients
by four Newton steps on the matrix pencil. Project mode 67
separately at .489 or .496 with 96 or 108 samples.

The two PARI/GP runs used 160 and 192 bits. They share the
catalogue seed. Neither uses the forecast nor the old 67 value
in the solve. Their parameter differences were below
$2.71\times10^{-25}$. The largest gap at 67 was below
$3.05\times10^{-22}$, and the largest tested Hecke residual
was below $3.78\times10^{-18}$. These are agreement checks
on numerical approximations. The recorded equation residual
is for the linearized pencil.

| State | Radius at 67 with 12 parameters | Worst new absolute error |
|---:|---:|---:|
| 10 | $1.44\times10^{-10}$ | $4.76\times10^{-12}$ |
| 29 | $1.50\times10^{-10}$ | $2.93\times10^{-11}$ |
| 30 | $1.74\times10^{-10}$ | $3.74\times10^{-11}$ |

Both [recomputed references](t206_precision.json) landed
inside both original intervals on all three flagged states.
This implicates reference resolution. We did not repeat
high-precision solves on the 30 unflagged states. The original
all-reference coverage claim remains failed.

## Did 73 actually explain the error at 71?

This is a retrospective diagnostic. Let $g$ be the difference
of the original response rows. The two hidden weights have
the same scaling. Their model predicts that the old estimate
of 71 includes $(g_{73}/g_{71})$ times the weight at 73.
Subtract that term, holding the original gain fixed. Use the
three-pair, eleven-parameter forecast for 73. Test a sign reversal
and compare with substituting the independently measured weight.

| Input for the correction | Mean squared error relative to the old estimate | Improved states | Within .10 |
|---|---:|---:|---:|
| No change | 1 | — | 31 |
| Measured 73 | .065823 | 29 | 33 |
| Frozen prediction of 73 | .065821 | 29 | 33 |
| Reverse the predicted contribution | 3.844099 | 2 | 22 |

The direction and counts agree across references. The
[feedback test](t206_feedback.json) reproduces the gain using
only the old rows and the new estimate. The frozen correction
cut squared error by 93.42%. This checks the predicted sign
and scale of a particular error source. For actual use the new
joint fit of 71 is much more precise, with worst error below
.00000470 on the three-pair design. The next independent test
needs a new band, a fixed design and a reference resolution rule
chosen before inspecting residuals.

[Replay instructions](REPLAY206.md)

carrier: catalytic_tape
geometry: new reflection sites and the resolution needed for an independent reference
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score73.py --check
hardware dependency: none
