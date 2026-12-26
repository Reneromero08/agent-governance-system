# Budgeted Trust

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test allocation of independent verification
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibration with supplied arithmetic and artificial faults

## Frozen before evaluating policies

Can the Compass use discrepancies it observes to spend a fixed verification
budget where errors otherwise pass silently? The earlier one-bit pilot and
the six cap-two twin pairs are known. Freeze the design before the new run.
Reconstruction is a calibration task. No policy receives a catalogue, a
rate, a fault label, the episode truth, a hidden type or the actual score.

## Unit and costs

A trusted public cap of two identifies the support, term and exponent up
to two. All start with the [selective plan](../selective_resolution/PROTOCOL.md)
at Q ordinary queries. Each exact answer costs one credit. Rechecking
arithmetic, coprimality and the capped projection costs zero credits. The
only premium instrument answers one divisibility question at four credits.
It is reliable except in the named shared-fault control. An ordinary
reading is fixed for the episode. No retries or feedback from scoring.

Give every controller the same Q total plus 0, 50, 100, 200, 400 or 800
extra credits for each block of 100. No borrowing or rollover. Pool within
a block after the initial screens. Record unused credits, actual ordinary
and premium purchases and cost above Q. Credits are assumed prices,
separate from bit counts and compute time.

## World

- 16 independent simulation seeds, 20 successive blocks of 100 per seed,
  four visible banks with 25 cases each per block. Reset learning at each
  seed and scenario. Reuse episodes across policies and budgets. All
  controllers see the bank and public readings. They get no notification
  of changes. Policy randomization uses a separate stream.
- In the mixed panel half the cases are primitive normalized sums with
  c through 1000 requiring a nonempty selective plan. Draw uniformly with
  replacement. Half are balanced in expectation across the twelve
  cap-two twin rows in the [saved challenges](../selective_resolution/faults.json).
  Randomize which banks get 12 or 13 twins. Oversampling is deliberate.
- A faulty case alters one purchased exponent. On ordinary sums choose a
  purchased prime uniformly and change its exponent by one, staying at or
  above two. On a twin substitute the other row's differing purchased
  reading. The latter survives every free check. Positions are selected
  without replacement before any controller acts.
- Uniform placement at exactly 0, 1, 5, 10 and 25 faults per block.
  Also run a hidden step from 1 to 25 after block ten. In the moving-bank
  condition put ten faults in a single random bank, switching to a different
  random bank after ten blocks. Repeat moving-bank with only twins and
  separately run uniform ten with only ordinary sums.
- Two out-of-model controls use only twins with ten random cases per
  block. Substitute both differing prime readings, forming a coherent
  wrong equation. In one control the premium sensor stays healthy, in
  the other it shares the wrong equation. Keep these results separate.

## Policies

1. **Screen** accepts a passing selective result, abstaining on alarms.
2. **Alarm** first spends on alarms, acquiring the remaining ordinary
   readings. Enumerate repairs one changed prime away. Use a unique
   repair or purchase a separating threshold on c when two survive.
   Abstain on unresolved alarms. Leave passing results alone.
3. **Random** applies Alarm, then audits passing rows in random order,
   buying the rest and resolving any tie. Reserve four credits for a
   potential tie before starting each audit. Release unused reserves.
4. **Cheapest** uses the same rule, prioritizing the fewest remaining
   ordinary readings, breaking ties randomly.
5. **Compass** uses the same rule, prioritizing banks with the strongest
   recent evidence of faults. Use the preceding four completed blocks
   only. Rank by the sum of the smoothed free alarm fraction and smoothed
   disagreement fraction in randomly explored passing rows. Both use a
   Beta(1,19) smoothing convention. Start with a random audit, repeat
   every fifth audit and break priority ties randomly. No grading labels.
6. **Challenge** applies Alarm and spends the remainder on a direct
   premium check of a random purchased exponent on each randomly ordered
   passing row. Test the claimed level, or level three if clipped at two.
   Abstain on disagreement. This check can miss some upward changes.
7. **Certify** applies Random but withholds every unaudited pass.

## Scoring and comparison

Report accepted wrong per presentation, wrong conditional on answering,
coverage, correct per presentation, abstentions, costs, alarms, audits
and trusted questions. Do not score abstention as successful repair.
The primary comparison is moving-bank mixed data at one extra credit per
case. Require fewer wrong answers than both Random and Cheapest without
lower coverage. Report paired differences by seed and mean paired gain
with a 95% percentile interval from 10000 seed resamples. This interval
describes simulator variability only. Report the full grid including
failures. Compare before and immediately after the switch. An aggregate
over dissimilar fault models is not a success criterion.

## Verification

Replay from paid information, check budgets and restoration, rerun the
fixed seeds, and check the earlier pilot. Formalize the at-most-two
repair bound and the trusted bit in Lean via FormalGen. The theorem
requires a complete ordinary record, a correct public cap, at most one
altered prime and a reliable extra bit. It does not certify an online
policy, an estimated fault rate or robustness to shared failures.

carrier: catalytic_tape
geometry: ordered sums, prime-power changes and verification under a budget
tape-native loop: borrow, disturb, restore, split public and paid views, audit
repro: python3 -B experiment.py --check
hardware dependency: none
