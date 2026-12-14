# Can the Compass learn the hidden sources from paid feedback?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar

The [previous counterexample](../detecting_a_silent_change/REPORT.md)
gave the controller both models and the source dynamics. Withhold
all three here. Do not reuse earlier failures, source pairs, labels,
switch points or evaluation records for fitting. Start at the native
[order program](../learning_which_comparisons_count/order.holo).

## Information contract

Each purchase commits one of the previous 65 orders. The instrument
loads three fifths of the pair stream and probes one seventh of the
triple stream, rounding down. Charge both streams fully even on a hit.
The learner receives one bit. Forbid access to placement, source,
transition, rank, target, graph, time of hit, alternative answers,
generator seeds and scores. The catalogue is public. The instrument
runs independently of the controller and does not react to its actions.
Compare policies on precisely the same sequence of problems. The
controller must choose from its own past observations alone.

The outcome is whether the chosen partial search finds a five-tap
measurement. Each problem has a hidden feasible five-tap witness
and a family of physically equivalent prescriptions. Verify the
minimum and uniqueness among short witnesses separately. Permit an
exact simulation of visits by inverting the subset order. Check that
shortcut against direct physical lookups. Compute and report the
number of logical visits, including calibration. This is a study of
choosing an order within a layer, with a common budget for that layer.

## What the system has to learn

Use an initial survey of 65 orders, six six-draw bursts per order.
Choose six candidates from observed success and variability. Give
each selected order one draw in each of 768 randomly ordered rounds.
Use the first 576 rounds to fit rival predictive states, reserving
192 for selecting an explanation. Compare a history-free model with
partitions of consecutive response windows. Estimate response
probabilities and transitions without access to the source clock.
The learner can represent up to four states. Retain the alternatives,
including competing descriptions of the same observations, in .holo.
A state is a prediction about future responses. Its index is not
a ground truth source label.

I supply the catalogue, representation grammar, survey, clustering
and filtering primitives, optimizer and the rule for acting over
two steps. Let the reader choose a construction rule by forward
prediction on fresh paid development streams. Demand a demonstrated
temporal prediction gain on unseen development feedback before
a native edit. Carry the rule and a fitted example through the
existing EIGEN_BUDDY parameters. Retain the old sensor, prices,
partial searches, native outputs and rollback address. Independently
reconstruct the chosen example after cold recovery. On each new
installation rebuild the states from local paid experience using
only the decoded construction rule. Keep its live posterior in
working memory. Separate this from changing neural weights at every
installation.

## Held-out tests

Precommit generators, learner and weights before transfer. In each
of two separate cold cohorts test 12 independent persistent streams
per domain, four independent-redraw streams per domain and two
streams per domain with an unannounced change in timing. Use new
binary banks and graph incidence measurements, increasing widths
in the second cohort. Never train on graph data. Test two, three
and four underlying situations. Include a blind negative control
whose sources have identical response laws. Use 8,192 decisions
after the survey and calibration. No extra observations for diagnostics.

Compare a fixed order chosen by calibration, a recent-history control,
a one-step version with the same inferred states and an unrestricted
model search with the same observations. Test the original native
order, fixed shuffle and a simple online learner that can start
exploiting from the first purchase. Report the full-session bill and
the evaluation segment. Include a source-informed reference without
providing it to any controller. Use exact source laws to check the
calibration of predictions after sealing decisions. Keep all failures.
Run separate audits of byte restoration, adversarial changes, empirical
outcomes and the algebraic conditions via FormalGen and Lean.

The 48 persistent installations are the paired primary units.
Use 10,000 seeded paired resamples. A useful improvement over the
history-free selected order needs five percentage points after
calibration, positive gains in both cohorts, a positive lower
95% descriptive bound and no invalid claims. Report the other
comparisons even on failure. Require a positive paired lower bound
against a control to claim superiority over it. Report false changes
on redraws and performance after unannounced changes separately.
A successful finite model does not establish general recursive
expansion, a new physical channel or unsupervised recovery of the
true source labels.

carrier: catalytic_tape
geometry: probabilities on rival predictive states and alternative models of measurement placement
tape-native loop: encode unresolved forecasts and paid traces in a borrowed region, uncompute and compare SHA-256 digests
repro: python -B run.py check
hardware dependency: none
