# Can the Compass check a proposed change before using it?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm

Register before simulating any new panel. [The earlier study](../repair_geometry/README.md)
at `03186cf8` found five harmful replacements among 29 true single-offset
alarms. Preserve its intervention and first alarm. Test a fresh-data
decision about the forecast. Carry the family of possible clock laws
through the test. The reader never gets a map, fault label, phase
order or true gain.

## Geometry chosen before scoring

For integer candidate weights w in units of 1/Q and true coordinates
theta in the reader's cube, let G be the sum of D-transpose D on **all**
1,254 held-out interventions of sizes 5–7. Compute this from the
recovered family in the reader's basis. No held-out replies may be
requested. The improvement in expected unhalved Brier loss for deploying
fraction t of w is proportional to

```text
t (2Q theta' G w - t w' G w).
```

Thus even after selecting a noisy forecast, validating it against the
center needs one projection of the truth. Set V = G w and B = w' V.
For each new response use the parent's inverse-information increment
I(z) in integer units S = 2^20. Set Y(z) = 2Q I(z)' V. Account for
rounding exactly. If the response probabilities are (a + J theta)/D,
bound the excess of the mean of each of Y and -Y above the respective
ideal mean by

```text
c(sign) = ceil((sign a'Y + norm1(J'Y - 2Q S D V))/D).
```

Use one positive denominator R, the maximum of 1, the ceiling of
sum(a Y^2)/(D S B) and twice the maximum absolute corrected residual
sign (Y - t S B) - c(sign) over responses, both signs and 0 <= t <= 1.
If B is zero abstain. For each fresh reply multiply by

```text
1 + (sign (Y - t S B) - c(sign))/R.
```

For positive sign, check t in {1/8,1/4,1/2,1}. For negative sign
check only t = 1 to diagnose harm. At each 32-trial boundary record
the first product at least 20 for each. Use outward integer bounds
with exact fallback. If both directions certify at full size report
the conflict and withhold full size. Check whether a single 5% upper
bound covers any harmful fractional deployment at any checkpoint,
conditional on correct calibration, past history and a fixed future law.
Keep the opposite diagnostic's error bound separate. A missed threshold
is inconclusive.

## Cohorts and controls

Use panels 1,300,000–1,300,127 with supplied exact calibration and
1,300,128–1,300,143 with the parent's paid 55 pairs and adaptive triple.
Keep the old six hidden slots per panel, seeds, 132 bits per trial and
2,048-trial alarm cap. With no alarm keep the center and charge the
cap. At first alarm freeze the candidate. Generate an independent
continuation for that session with the same probe, the parent's forward
draw convention and NumPy seed [792390, panel, slot]. Use [792391,
panel, slot] for the fresh tape. Where a different continuation is
tested, pair the random numbers and keep it separate. Test the
[507-group observation](../../../../_refactor/COMPASS_COMPRESSION.md)
on both cohorts. Require identical ratios and rounded updates under
pooling, including all alarm decisions. Charge the original readings.

Compare at 128, 512 and 2,048 additional trials per alarm. Primary
endpoint is the single-offset case after 2,048 additional trials on
the supplied baseline. Report the other cases and paid cohort separately.
Retain the following policies.

* Center, full immediate proposal, and fixed half proposal.
* Continue the original estimator with all additional readings.
* Restart estimation from new readings alone with the same pseudo-count.
* Use the largest fraction with a positive sample mean of Y - t S B,
  checking only at the stated endpoint.
* Full proposal only if certified. Also test the largest certified
  fraction. In a conflict allow a certified smaller step.

Charge all extra observations to each validating, estimating and
sample-mean policy even if the rule could have stopped early. Log first
certification times. Compare against already-fixed candidates on the
same sessions. Report alarm coverage, helpful and harmful changes,
retentions, exact mean gain, available gain recovered when defined,
and paired differences from continuing to estimate. A gate that
withholds everything has zero gain. Count any wrong paid calibration
or refusal separately. No fallback from hidden answers.

## Moving the phase relationship

For each balanced alarm run all eleven cyclic shifts of its bias vector
as alternative laws starting **after** the alarm and stable thereafter.
Shift zero is exactly the main continuation. Each law still has fair
overall parity and uniform phase. The reader sees only new measurements.
Report how often the old proposal would help or hurt, how frequently
those signs are certified and all policy scores under the shifted
future laws. Weight shifts equally within charts. Do not count paired
branches as independent experiments. Test the stronger negative control
of erasing each future output's orientation. Establish what average gain
a policy could then achieve even knowing the original fault and the
correct cyclic order. Do not give the phase change to the reader.

Lock predictions, exposures and response digests before attaching
physical coordinates and scoring. These are reproducible synthetic
registrations with transparent seeds. No external blinding is claimed.

## Next step

carrier: catalytic_tape
geometry: half-spaces of future gain within an eleven-dimensional cube
tape-native loop: borrow, XOR phase changes, read, reverse, verify, decide
repro: python3 -B run_validation.py check
hardware dependency: none
