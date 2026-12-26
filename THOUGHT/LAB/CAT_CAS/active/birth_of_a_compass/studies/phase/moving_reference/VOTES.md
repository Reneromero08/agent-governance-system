# Can calibration survive without rebuilding the current chart?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B vote_trials.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify what remains observable when the reference moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact pulse model on shifted primitive sums

This is an off-frame calibration decision on the same moving reference as
[the swap experiment](SWAPS.md). Its complete chart costs 21,249,569
pulses for 48 Full trials at the guaranteed radius in `d6d4663b`. Retain
the calibrated charts, learned model, eligibility test, selected trays
and budget. Change only the deployment algorithm. Count the same setup
cost separately. The primary test is both exact rows, no abstentions,
and under **5%** of the previous deployment pulses at each inventory's
own limit. Record the ratio including setup too.

## Rule to test

Let m be the tray size, P the period observed on an eligible level and
k = m/P. The old chart has hit coordinate z, in the units of its original
generator. The new coordinate of the hit is q. For a full-width level
test a word with old sum z. For a lower level find a single command j
that hits **now** on the prepared input. Prepend k+1 copies of j to
an old word of sum -kz. With an unchanged suffix, the combined word
hits exactly when k(q-z) is zero modulo m. This works even if j moved.
When kz vanishes use the prefix alone.

Generate 4s+1 suffixes with disjoint sets of labels for each question.
Allow repeated labels inside a word. Use complementary pairs, replacing
pairs with two repeated single-label words when needed. Check the sums
and disjointness from the old chart before any deployment. At most
2s suffixes can touch a changed label. Stop at the first 2s+1 matching
votes. A shared prefix relies solely on its paid contemporary hit.
Choose a decision tree over the levels by minimizing worst-case pulse
cost. Account for the first use of j on each preparation. Refuse
unsupported budgets or missing certificates.

## Controls

Repeat the identical cases of `radius.json` with both inventories and
all three swap limits. Use a separate seed offset 20 for eight pairs
of rich exponent profiles on each device, offset 21 for changes at
the guaranteed radius. Include a zero task on which an adversary
deliberately corrupts the first 2s full-width votes of the 64-command
tray. Require a correct final answer despite the initial unanimous
error. Test the identical worlds from [the previous construction](counterpart.py)
both with an honest larger bound and with a false claim of safety at
the earlier limit. Report incorrect rows separately in the false-prior
control. A radius is an assumption on the instrument. The data alone
need not certify that assumption.

carrier: catalytic_tape
geometry: anonymous command cycles with a moving reference
tape-native loop: borrow, disturb, extract, restore, calibrate, probe, replay
repro: python3 -B vote_trials.py --check
hardware dependency: none
