# Can a single chosen intervention repair unseen predictions?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_repair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 design the missing observation and Q34 transmit a repaired predictive law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite clocks with controlled high sites and random wiring

Register after [exact geometry](geometry.json), before simulating any
diagnostic paths. The response at 16 of 330 four-site settings sees
all eleven missing directions. All remaining settings of this size
have zero sensitivity. The learner will find which settings they are
using only the calibrated unordered images at sizes one through three
and the uniform center of the compatible family. The family stays
fixed for each session, with a fresh random bijection at every trial.

## Cases and controls

Use 32 charts with independent private names per side. On each chart
test six cases in hidden order. The healthy center has fair switches.
In the remaining cases set the conditional bias toward even parity
at each of the eleven origins as follows.

* All +1 or all −1, separately.
* Five +1, five −1 and one zero at random positions.
* One +1 at a random position with the rest zero.
* All +1/2.

Faults start with the first trial. The learner receives no fault
list or labels. Compare the discovered setting repeated throughout
with a new uniformly random four-site choice per trial using the
same decoder. Supply both with the same prior calibration. Pair
the underlying draws. A comparison of checkpoints uses equal costs.
A separate early-stop assessment charges only the consumed prefix.

On each trial, set the chosen four sites high on the first component
and select the other four uniformly. With probability one half observe
the mapped first component, else the remaining one. Read every site
of the blind component twelve times at the usual 30/67 and 2/67 rates.
Threshold at three hits. Price 132 independent readings per trial.
Only the requested input, paid sensor outcomes and prior calibration
may inform the observer.

## Detector

Write the response law at the chosen setting as b + Jw in the cube
coordinates learned from the calibration. Include the sensor channel
and both components. Verify that all useful four-site settings have
the same b and the same J up to an overall sign. Use the sign to share
the estimator across these settings. Other settings have likelihood
ratio one. For each informative reply z accumulate the vector

```text
inverse(F) times signed J[z] / b[z]
F = sum over z of outer(J[z], J[z]) / b[z].
```

Round each increment to 20 binary places. Divide the running sum
by the number of informative trials plus 64, clip to the cube and
round to 12 binary places. Start at zero. Hold the forecast fixed
within each 32-trial block. Multiply its probabilities of the block
replies relative to the center, using **only past blocks** to make
the forecast. At a block end, update the estimate and declare an
alarm on the first cumulative ratio at least 100. Otherwise keep the
center forecast for deployment. A first-stop mass bound should give
a 1% false alarm ceiling under the specified center.

## Forecast and price

Freeze the estimates at first alarm and at 256 and 2,048 trials.
For fixed cost, continue updating after an alarm. Use the center at
a checkpoint with no alarm by then. Keep the stopped score separate.
Report alarm counts including healthy false positives, mean cost with
misses charged to cap, and Brier improvement versus the center for
**every unseen intervention of sizes five, six and seven**. Integrate
over the latent output masks. Weight input masks equally. Include
absolute scores and fractions of the available gain when positive.
The main comparison is the balanced fault at 2,048 trials. Erasing
absolute phase is an analytic negative control for this case, even
with the correct cyclic order provided. Do not trade reading fees
against squared error in unspecified units.

Use NumPy default_rng seed prefixes 792380 for private names, 792381
for calibration tape, 792382 for case order, 792383 for fault locations,
792384 for random probes, 792385 for world and sensor draws and 792386
for observation tape, followed by chart and within-chart indices as
needed. Seal the policies, paths, receipts and forecasts in Git before
joining them to the cases. Keep the cost of obtaining the initial
calibration separate until that assumption has been tested.

## Next step

carrier: catalytic_tape
geometry: probability laws on bijections agreeing on small unordered images
tape-native loop: borrow, disturb by pi, extract observations, reverse and verify
repro: python3 -B run_repair.py check
hardware dependency: none
