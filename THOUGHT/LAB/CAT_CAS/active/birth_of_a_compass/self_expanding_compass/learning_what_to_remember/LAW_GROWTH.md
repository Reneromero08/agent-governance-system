# Two learned sensor programs and a reproducible pause

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_law_growth.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, expand a sensor language from unexplained readings
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite commutative machines, known binary query and error interfaces

The prior reader treated every question as missing all active names,
hitting some, or containing every active name. Even if it changed
the three output bits freely, it could not distinguish a partial hit
on one name from a partial hit on two. Both new sensors can distinguish
these cases. That is a limitation of the old representation.

## What came from the learner

I offered a [finite-state language](law_language.py) with up to three
states. Each active name supplies one symbol indicating membership
in the query. Transitions must commute so that processing order cannot
change the answer. The learner received 8,928 answers to distinct
within-device questions on 144 anonymous six-name devices. Hidden
supports, device labels, the number of missing laws and positions
of the bad bits were withheld. The allowed error count was supplied.
The challenge functions were visible to the experiment designer.

The two inherited laws failed to explain 60 measured histories even
after allowing any nonempty support and two errors. Broadening to all
eight old tables still left 48. The candidate languages through one,
two and three states left 60, 24 and zero histories unexplained when
added to the two inherited laws.

At the first sufficient depth the search had considered 122 machines
giving 62 distinct response tables. Fourteen tables helped on at least
one disputed word. Exactly one minimum pair covered every deficit.
The [calibration record](discover26.holo) preserves the possible
explanations for each anonymous word. Fifty-nine words had multiple
surviving explanations. All 344 memberships agreed with the independent
implementation. The experiment identifies a vocabulary even when it
cannot identify the device behind every word.

| Program | Miss transition | Hit transition | Accept |
| --- | --- | --- | --- |
| Two states | Stay | Switch between 0 and 1 | State 1 |
| Three states | Stay | Advance from 0 to 1 to 2, then stay at 2 | State 1 |

Both start at zero. The first computes odd parity and the second
accepts exactly one hit. The 8-byte program was decoded from
[reader 26](reader26.holo) after a process restart. The [Lean proof](SensorGrowth.lean)
verifies the two transitions at arbitrary input lengths and why two
states cannot express the latter behavior after an initial miss.
The [cold check](rule26.holo) used FormalGen, tested altered-statement
rejection and checked 4,288 occupancy and law combinations through
64 active names against the independent source.

## Held-out comparison

The frozen [trial](law_trial.py) is at c6e7f434f. It mixes both old
and both new [sensor laws](../../neon_compass_aids/blind_bridge_suite_v5/eigen_buddy_slack_aware_followup.py)
from Neon's Wave 14. None of the five arms gets a per-device law
label. The supplied four-law comparator knows the list. Every arm
gets the same public 3n prefix and at most four further distinct
questions. The two-inversion schedules can continue into follow-ups.
The one-inversion schedules affect the prefix. The 384 fresh
devices cover seven through ten names with 96 per size. The
independent grader checks every feasible world and its remaining
error budget before and after the follow-ups. All 1,920 executions
must restore the borrowed tape.

| Method | Correct out of 384 | Wrong | Open | Correct on new laws out of 192 | Extra readings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reader 26 | 230 | 0 | 154 | 153 | 720 |
| Previous two-law model | 102 | 0 | 282 | 25 | 545 |
| Expanded vocabulary, fixed follow-ups | 196 | 0 | 188 | 146 | 823 |
| Expanded vocabulary, capacity fallback disabled | 240 | 0 | 144 | 153 | 708 |
| Supplied four-law tables, same policy | 230 | 0 | 154 | 153 | 720 |

**The [80% criterion](LAW_GROWTH_PLAN.md) failed by one answer.**
153/192 is 79.69%. Reader 26 got 95/96 parity cases and 58/96
exactly-one cases. It agreed with the supplied four-law model on
all predictions and all executed histories. It correctly answered
all 72 new-law singleton and pair trials. On the original laws it
answered 35/96 containment and 42/96 overlap trials, matching
the previous model's totals on those laws.

Across the 384 devices the paired gain was 128 answers over the
old model, with a 95% percentile interval of 110 to 147. The gain
over fixed queries was 34 with interval 23 to 46. Reader 26 lost ten
against disabling the capacity fallback, interval −18 to −3. Those
ten net losses were on the older laws. Intervals resample devices
within size, with 2,000 replicates. These are designed trials, not
a population estimate. Each method also paid 9,792 prefix queries.
The initial test used 14.61 child CPU seconds and 52.77 elapsed.
All metered executions restored the tape.

## Where to resume

All 39 unresolved new-law devices had **no singleton or pair left**
at the end of the public prefix. The inherited question policy then
returns the first unused mask in its ordering. It spent four readings
per case while scoring zero candidate splits. This is visible in
the [receipt](score26.holo) by selecting new laws with no claim and
checking the surviving family, tail length and split counter.
This locates a policy limitation. Whether better questions can
settle those cases at the same price is still open.

At Raúl's request, pause here. Keep this evaluation out of training.
The next test on resumption should ask whether the learner can detect
that it has stopped comparing questions and invent a useful objective
for the larger surviving sets. Neon's Wave 14 hybrid is an available
independent control for adaptive follow-ups. It was not added to
this frozen test or run in this checkpoint.

The actual model edit changed 896 allowed coefficients. The 2,925
older responses stayed within tolerance and the undo journal
recovered reader 25 exactly. The integrity checks detected 44
single-digit changes. FormalGen checked the Lean proofs locally.
They do not certify the Python evaluator or establish open-ended
invention. The learner chose states, transitions and outputs within
a supplied grammar. It relied on an externally supplied two-error
bound, known query semantics and a supplied adapter for more laws.

The weights and training records reproduced byte for byte. Run
`python -B run_law_growth.py check` to repeat fitting, cold checks,
historical retention and the trial, or use `transfer` for the trial
alone.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_law_growth.py check
hardware dependency: none
