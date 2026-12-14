# Can a reader revise its own cost of learning and its trust in history?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how much to spend building a model and when to trust it from one-bit observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with supplied duration and prediction operators

The [preceding reader](../learning_the_hidden_sources/REPORT.md)
spent nearly half its purchases fitting a temporal model. It also
kept using a model after its evidence deteriorated. Retain its
neural rule, original sensor, order catalogue, physical charge and
15,140-purchase budget. Every comparison starts at the first purchase.
Use new installations throughout. No earlier transfer responses, known
failures, source identities, change locations or generator outputs
are inputs to learning. Freeze the curriculum before fitting, the code
and weights before transfer, then seal all decisions before scoring.

## What can change

Start with the decoded reader at six survey passes and 768 balanced
rounds. Let it compare the reward of its survey and model building
against an online reference. A deficit licenses a search over
one, three and six survey passes and 96, 256 and 768 balanced rounds.
The objective is actual total successes. Preserve the 3/4 versus 1/4
chronological fit and selection split. Score all candidate runs at
full price. They can share a physical problem stream, never replies
to orders they did not purchase. A search with no prefix deficit
must retain its durations.

After selecting a schedule, let the reader test the stability of its
own forecasts. Run both a constant and the best time-dependent model
in shadow on the purchased history. Quantize each prediction to 8
bits. Compare their squared errors on the same order. Search over
trailing windows of 16, 64, 256, 1024 and 4096 replies and biases of
−1024, 0 and 1024 loss units per observation. Include permanent trust
in the validation winner. Choose by next-bit squared loss on that
record, without observing any alternative reward. Make a separate
paid trial of the resulting decision policy on a new development set.
Keep the inherited decision if the revision fails to improve total
reward there. Carry unresolved schedules, predicted gains, unrecovered
losses, both explanations and the attempted edit in the records.

The experimenter supplies these alternatives, a full-price comparison
procedure, a trigger for searching and a validation gate. The reader
must select and test the duration and trust rules. Test the inherited
neural rule inside every new fit. Store the selected schedule and
trust decision in the existing parameters if the checks pass.
Check earlier outputs, rejection of false records, cold restart,
rollback and restoration. Distinguish a shorter fixed schedule from
adaptation to a particular deployment. Distinguish improved shadow
forecasting from improved decisions after action selection changes.

## Tests

Train on 16 new small binary installations and validate the trust edit
on 12 more. Include persistent, independent and changing streams. Never
fit on a graph. Test in two disjoint cohorts. In each use two families
with 12 persistent, six changing, two independent and two blind cases
per family. Use different graphs and larger widths than the previous
test. A changing stream must go from persistent to independently
redrawn and back, with unannounced, independently varying switch times.
Blind sources have identical response distributions. Keep the source
schedule exogenous, frozen before the reader acts.

Primary analysis uses all 72 persistent and changing installations.
Report 10,000 seeded paired bootstrap resamples by installation and
domain and cohort breakdowns. Claim useful improvement over the previous
controller only for a gain of at least two percentage points on all
purchases, a positive descriptive 95% lower bound and improvement on
both cohorts. Claim an advantage over any control only for a positive
paired lower bound. Report separately the 24 changing installations,
each phase, timing of actual switches, and the 16 controls. Include the
previous reader, a fixed shorter design (three passes and 256 rounds),
stay on success across 65 orders, stay on success across just the six
selected orders, a fixed choice, the selected schedule alone, trust
alone on the old schedule, and immediate reward. Report the proposed
policy even if the paid validation gate rejects it.

Check the feedback boundary by independent direct lookups, reconstruct
the forecast and switch logic, replay all witnesses and verify the
conditional arithmetic with Lean through FormalGen. Record paid
observations, virtual fragment visits, CPU cost and packet sizes.
Hold all transfer data out of any subsequent training. This is a
finite experiment about learning procedure selection inside a
supplied grammar. Open-ended growth remains a separate goal.

carrier: catalytic_tape
geometry: paid response histories with competing temporal and constant forecasts
tape-native loop: store competing schedules and forecasts in a borrowed region, uncompute and compare SHA-256 digests
repro: python -B run.py check
hardware dependency: none
