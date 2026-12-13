# Where the Compass can read a missing prime weight

The ten coefficients at primes 2 through 29 were enough to recover the
coefficient at 31 within .01 for **109 of 109** new states. The same
fit got **0 of 112** within .01 on an earlier band, even though it
identified the right wave and predicted its fourth zero in 108 cases.

**Where we checked the symmetry mattered.** Moving one pair of
evaluation points to the turning point of the missing mode recovered
all 112 and worked across all four bands. This last test used data we
had already examined. The [audit](AUDIT.md) separates each prediction
from the information available when we made it.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer selective purchases between arithmetic and wave observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical experiment in a supplied modular model
OFF-FRAME: resolves individual Maass states and predicts a withheld node

## What primes have to do with the singularity

In [Hartnoll and Yang's model](https://arxiv.org/abs/2502.02661) of
the approach to a spacelike singularity, an odd Maass state can be
described through the state-specific weights attached to primes. In
the dilatation basis, zeros of the corresponding L-function on the
critical line give nodes of the wavefunction. Each state uses the same
prime labels. The unknown here is the **Hecke coefficient** at 31.

We gave an arithmetic reader ten such weights rounded to six decimals.
It had to estimate its spectral parameter and predict positive zeros.
A second reader reconstructed the wave independently from a rounded
spectral parameter. We shuffled the two lists separately and required
a unique nearest match in both directions on the first three positive
zeros, excluding the common zero at the origin. The largest coordinate
difference had to be at most .03. The predicted fourth zero then had
to agree within .03 with a separate direct Mellin calculation.

This tests inference in a supplied modular model. Both calculations
use the same [published catalogue](https://zenodo.org/records/15490636).
There are no astronomical observations in this test. The result says
nothing about whether nature realizes the model inside a black hole.

## New band, 170 <= r < 178

The [registered Compass](PROTOCOL.md) used warnings from the arithmetic
reader to decide where to buy more measurements. It corrected two
misses from the [previous rule](../spectral_160_170/README.md) and
met the target of all 109 at a mean below 12. It spent 89 more weights
than measuring eleven everywhere. Its advantage was smaller worst
fourth error on this panel. It has no demonstrated cost advantage.

| Rule | Weights read | Correct matches | Match and fourth |
|---|---:|---:|---:|
| Ordinary ten | 1,090 | 61 | 59 |
| Extend unmatched only | 1,138 | 109 | 107 |
| Extend unmatched or warned | 1,288 | 109 | 109 |
| Measure eleven throughout | 1,199 | 109 | 109 |
| Infer the eleventh from ten | 1,090 | 109 | 109 |

The last row is a [separate follow-up](COMPLETION.md) designed after
seeing the ordinary ten-prime fits fail. We froze its estimates before
checking the wave matches, fourth zeros or hidden coefficients. It
used no wave input for the estimate. All 109 signs were correct.
Mean absolute error was 0.00001020 and the largest was 0.00006371.
The worst fourth error was 0.021274. The reduction of 109 measurements
relative to fixed eleven counts input weights only. Estimation costs
computation. We have no lower bound on how many weights are necessary.

## Why the missing coefficient can be estimated

The odd radial profile must obey H(u) + H(-u) = 0. With the series
cut at 512, the unknown weight x at 31 enters linearly. Its multiples
are 31 times the integers 1 through 16, whose weights are already
available from the ten inputs. The square of 31 lies above the cutoff.
All other unmodeled prime factors are omitted. At each trial r, write
the computed profile as H0 + x H1. Choose x in [-2, 2] that cancels
as much of the even part as possible, then minimize the normalized
defect over r. This uses the modular reflection law and the Hecke
recurrence. A finite Euler product alone does not perform this inference.

The critical failure is visible in catalogue **state 1266**.
The fixed fit clipped x to **2.000000**. The catalogue gives **0.468126**.
It still matched the wave and missed the fourth zero by only 0.00394.
A tiny reflection residual can coexist with a large error in a direction
to which the sampled profile is insensitive. [State records](sensitivity.json)

## Moving one pair of checks

In [equation 7](https://arxiv.org/html/2502.02661v2) the radial factor
for prime p includes K of imaginary order ir at z = 2 pi p y.
The [modified Bessel equation](https://dlmf.nist.gov/10.25.E1) changes
character at z = r. In the log coordinate u, the paired heights
are exp(u) and exp(-u). To put the lower height at that turning
point, use **u = log(2 pi p / fitted r)**.

After examining the [sensitivity results](sensitivity.json), we
[specified this comparison](TURNING_POINT.md) and reran the final
coefficient fit. We kept the ten inputs, the estimated r and seven
inner points fixed. We compared the old outer pair at +/- .08 with
pairs placed for 31 and for 37. In all columns the target is still
the weight at **31**. The extra evaluations cost computation only.

| Band | States | Within .01 at old pair | At 31 | At 37 | Match and fourth at 31 | Worst fourth error at 31 |
|---|---:|---:|---:|---:|---:|---:|
| 140 to 150 | 112 | 0 | 112 | 1 | 112 | .0024271 |
| 150 to 160 | 122 | 51 | 122 | 0 | 122 | .0046452 |
| 160 to 170 | 126 | 126 | 126 | 0 | 126 | .0104864 |
| 170 to 178 | 109 | 109 | 109 | 3 | 109 | .0212737 |
| **All** | **469** | **286** | **469** | **4** | **469** | **.0212737** |

Fourth-error bounds here round upwards. In state 1266 the estimate
became **0.468113**. Over 469 states the mean absolute error fell
from 0.362232 to 0.00000616, with maximum 0.00003188 or less.
Every sign was correct and no estimate clipped. A direct Bessel
sum at the same fitted r agreed with every relocated estimate to
within 6.7e-10. [Full comparison](turning.json) and
[independent check](verify_turning.py)

The displaced pair at 37 can admit the next omitted mode as well.
This comparison supports a dependence on location and leaves open how
wide a useful range of locations is. It cannot establish a unique
optimum. The four bands include the original 109 and are a retrospective
test of this idea.

## What the Compass learned

A prediction can be accurate even when the observer has almost no
sensitivity to a hidden coefficient. Grade the prediction and the
hidden quantity separately. Here the differential equation supplied
a way to choose where to check the symmetry before asking for more data.

The next falsifiable test would hide the weight at a different prime,
freeze the placement rule before inspecting new states, and include
nearby offsets as controls. Compare to fixed sampling at equal measured
input and keep the fourth zero withheld.

carrier: catalytic_tape
geometry: reciprocal triple matches and the placement of extra prime measurements
tape-native loop: borrow, restore, compare, request, seal and check the fourth
repro: python3 -B score.py --check
hardware dependency: none
