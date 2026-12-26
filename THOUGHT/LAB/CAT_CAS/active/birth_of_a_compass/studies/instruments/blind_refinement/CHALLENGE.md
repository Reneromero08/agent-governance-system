# Can the Compass test a shortcut before trusting it?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B challenge.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums

This calibration resolves a decision about which purchases can be skipped.
This is a follow-up after seeing the frozen results in `10906c53`.
Uniform calibration found the correct fixed set in all eight cases but
inferred 60 to 84 false edges per device. The adaptive controller got
2,222 of 4,656 complete rows wrong. Keep those failures visible.

## Frozen follow-up

Use sixteen unseen seeds 882101 through 882116. Keep the 96-button panel,
independent shuffling and polarity, 2,048 examples and the original
fresh tests. Compare Uniform to a new restricted calibration population.
For the latter draw Rich rows but reject every shift where both 17 and 19
divide the shift. Supply no restriction flag to the learner. Use the same
tests on both calibrations, avoiding any reused rows, and add one deliberate
test where D=17 times 19. Keep all tests out of every fit and challenge.
Score a whole row only if every prediction is right.

Compare the original fixed and adaptive policies with these safeguards.
Keep the learned two-input gates unchanged, including any errors.

* Screen. If two retained buttons never have one of their four joint
  outcomes, check how surprising this absence is after independently
  shuffling one column. With marginal counts a and b for the missing
  combination among n examples, the chance of zero overlaps is
  choose(n-a,b) / choose(n,b). Keep the implication only if this is
  at most 0.01 divided by four times the number of retained pairs.
  This is a filter, not a guarantee against a biased population.
* Screen plus probes. Buy up to 64 fresh anonymous calibration rows.
  In each row read only the endpoints of surviving implications and
  remove any edge contradicted by the new readings. Pay once per button
  per row. Never consult a test answer. Compare a Uniform probe source
  with a Rich probe source. All calibrations and probes are artificial.
  In particular, access to a broader population is an explicit assumption.

The primary correction test asks whether screening lowers Uniform whole-row
errors on new seeds relative to the earlier adaptive policy, using fewer
test purchases than the fixed policy. The stress test asks whether the
screen alone survives deliberate censoring and whether paid probes recover
missing evidence. Include their cost when evaluating savings. Record all
remaining mistakes. Replay the input requested from each challenge row and
each test example from its paid replies.

carrier: catalytic_tape
geometry: anonymous binary partitions of shifted primitive sums
tape-native loop: borrow, disturb, extract, restore, learn, query, replay
repro: python3 -B challenge.py --check
hardware dependency: none
