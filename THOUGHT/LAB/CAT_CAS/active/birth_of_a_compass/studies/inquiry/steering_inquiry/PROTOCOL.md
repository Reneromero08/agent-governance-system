# Can forecasting turn a known gap into a useful intervention?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels

## Before fitting or measuring new streams

The [anonymous memory study](../anonymous_memory/README.md) withheld
18 answers on nine streams after 60 calibration purchases. Targeting
the missing examples recovered six. Balanced splitting recovered seven.
Counting opportunities equally tied all 16 actions on 60 of 63 steps.
On those archived streams a preliminary count found 167 opportunities
if we stop each fitting process at its first single unknown entry
after at least 28 purchases. Use this stopping rule to increase coverage.
Report the old 60-purchase endpoint separately.

```text
d563bee0934feaebe37899d0dcda692665d29581b1347495df408d4bbad88579  ../anonymous_memory/SHA256SUMS
aabf9e0672972bec2562cf4d5ad42f7c3d2a564a0bba22b612daba75d9d84207  ../anonymous_memory/repair.json
2aaa7bc56f2692ec87979b25430953675e0bd510625f776266937114ab61c418  ../anonymous_memory/repair_audit.json
```

This is a calibration of an observer carrying all consistent response
tables. A successful intervention identifies the last missing entry
of the observer's own table. It need not identify the hidden world.

### Learning to forecast

Reuse the 96 archived calibration streams 2500 through 2595 only for
training. Use reader B's observed mismatch masks and anonymous public
prediction columns. No rule key, missing truth labels, alternative
site answers or hidden rules enter training. The model knows that the
first twelve readings use one stable reference. Keep every local row
consistent with those twelve. The next regime is unknown. Use equal
prior mass on three hypotheses.

* A new persistent row predicts the sign exactly.
* A second row is related to the reference. Its agreement proportion
  with the reference across a panel's 16 public sites predicts the
  probability of observing the reference sign. Shrink this proportion
  toward one half by multiplying its displacement by lambda.
* Each sign has probability one half.

Average uniformly over surviving reference rows and all 96 alternatives
including the reference. Multiply by the likelihood of each purchase
in sequence. Fit lambda from 0, 1/4, 1/2, 3/4 or 1 by maximizing the
joint marginal likelihood across archived streams, breaking ties toward
zero. Freeze the protocol, fit and policy source by SHA-256 before new
data. Treat this as supplied model structure with a fitted parameter.

### Fresh observations

Measure 384 streams numbered 3000 through 3383 using mapped_row, base
seed 5100000000, stride 10000, with the same public predictions,
anonymous B coordinates and restoration checks. Each measurement
costs 256 conditional restarts. Calibration buys at q XOR 7 on panels
4 through 63. Use reference A before panel 16 in all arms. Thereafter
use three paired sign mechanisms with common templates, labels and sites.

* **Scrambled**, the primary test, continues the previous task with
  B's signs permuted within A's strata on each panel.
* **Stable** continues the same rule B directly.
* **Fair** uses an independent random 16-bit word at each panel, drawn
  by Python Random(5200000000 + 1000*stream + panel).getrandbits(16).

Reuse each observed comparison sequence under the same five hidden
schedules as before. Readers know only a ten-reading maximum, monotonicity
and membership feedback starting at ten observations. At the first time
between 28 and 60 purchases inclusive when exactly one response bit
remains open, freeze this prefix. Never use later calibration observations
for that trial. If none occurs, count the fit outside coverage. At the
secondary endpoint count all refusals and test single gaps at exactly 60.
The secondary endpoint may repeat the primary. Do not pool them.

### Intervention

Use the same budget as the prior challenge. Offer one purchase per
panel on 92 through 95, stopping upon exact identification. Withhold
all later boards and all unpurchased answers. Given the sole gap g,
for each possible sign and each remaining delay d from zero, ask if
any row's updated low 10-d bits match g shifted down d places. Prefer
the largest predicted probability of having such a row now, then at
successively later delays. Break remaining ties by lowest local index.
Update the forecast from the chosen comparison at every step.

Use the same prefix on copies for each comparator. Compare the learned
policy with the identical ranking using fair probabilities (the previous
targeted rule for a single gap), the split that balances the current
admitted pool, and uniform independent site choices averaged over all
65,536 sequences. Reverse the forecast probabilities as a diagnostic.
Record complete paths and rejection of unjustified certainty. Compare
first-panel forecasts on all 16 sites to one half using squared probability
error. Evaluate unpurchased labels only after choices are frozen.

### Interpretation and checks

For a positive primary result require at least 100 eligible scrambled
streams, lower average first-panel error, and a higher repair fraction
than each of the three comparators with positive lower bounds of paired
95% percentile intervals. Resample 20,000 times with NumPy default_rng
seed 5300000000, taking all 384 streams as units and retaining the five
schedules together. Pool eligible fits within each resample. Report the
stable and fair arms separately, including their own eligibility.
Report ties and losses. Do not interpret separate schedule trials
within a stream as independent. A stable-only gain does not pass the
primary test.

Count the fraction attainable with hindsight for each actual sign
sequence. On the fair arm also average the decisions over both possible
answers at every step and compute the optimal success fraction given
all public panels in advance but no future answers. Derive a bound for
a singleton target under fair answers. Verify the controls, eligibility,
actions, forecasts and counts independently. Check mathematical claims
in Lean and distinguish them from the simulated outcomes.

## Next step

carrier: catalytic_tape
geometry: histories still capable of supplying a missing response bit
tape-native loop: borrow, compare, restore, forecast a missing observation and intervene
repro: python3 -B run_steering.py check
hardware dependency: none
