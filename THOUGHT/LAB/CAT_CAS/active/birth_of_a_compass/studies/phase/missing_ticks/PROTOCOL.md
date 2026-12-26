# Can the Compass regain its bearings when observations go missing?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_ticks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 transfer a decision under uncertain elapsed time
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration after a regularly sampled prefix

Fix before generating the new suffixes, measuring scores or counting
ambiguous gap locations. Use [hidden phase](../hidden_phase/README.md)
at `509fec7a`. Keep its 240 game transfers and fitted charts and words
from the first 96 regularly spaced probes. Those fits and their errors
are already known. Test recovery after acquisition. Learning a clock
from an irregular start is a different test.

## Same observations, different knowledge of time

Use 96 more paid pairs per stream. Keep the two sensor weights, one
purchase, 151,200 possible translations, and the single-account rule
from the previous experiment. One reader sees the elapsed intervals.
The others receive only ordered pairs. Charge each first token and
partner, even when a move was already released. Unobserved ticks
advance the mode without providing a measurement.

Use fresh seed 792317. Share each case's new first tokens and uniform
sampling tickets across schedules. Count transitions from the final
training observation to each test observation. A missing tick makes
a step of length two instead of one. Test indices are 0 through 95.

* Regular has no gaps.
* Single has one extra tick just before a uniformly selected test
  index from 8 through 63 inclusive.
* Sparse skips independently with probability 1/16 each interval.
* Dense skips independently with probability 1/4 each interval.
* Independent redraws the position uniformly every time. It is the
  evidence-free control. The prefix and fit stay intact.

Use nested sparse and dense skip indicators from the same random
numbers. Within each schedule every observer receives exactly the
same paid readings. Do not reveal the schedule to the hidden reader.

## Readers and measures

1. Fixed keeps counting one tick per arrival.
2. Open propagates uncertain elapsed time without using the replies
   to update the clock.
3. Tracking propagates the same uncertainty, then uses the observed
   partner to update its distribution after every prediction.
4. Timed sees each interval before issuing its forecast. It uses
   the same imperfect fit. Omit this comparison on Independent.

Open and Tracking start with equal weights on six possible fixed
skip probabilities, 0, 1, 2, 4, 8 and 16 parts in 64. Keep exact
integer weights on rate and cumulative skipped ticks. At each step
form the probability of high under the fitted word. Round only the
probability used for betting and prediction to the nearest 1/88,
with half rounded upward. For the update use the exact weight 15,
1 or 9 of the received partner at each possible position under the
fitted map. The map and pattern cannot change.

Keep the entire family of translations until challenged by subsequent
replies, using the previous conservative log grid and cutoff 100.
The forecast precedes the reply. Read out the move, game forecast
and translation at separate first unanimous nonempty agreements.
The fitted clock or chart alone cannot authorize an answer.

**Primary test.** On the 177 disputed Sparse transfers require
positive mean log gain over uniform and more correct moves with
Tracking than with each of Fixed and Open. Also require better final
exact skip-count accuracy than Open on all 240 Sparse streams.
Report failures, deferrals, earlier correct moves with multiple maps,
true exclusions, costs, gains and forecast quality across schedules.
Break out perfect and imperfect initial fits. No selection between
rules after seeing the evidence.

Score cumulative skipped ticks by the highest marginal count after
a reply, breaking ties toward fewer. On Single record the first
three consecutive post-gap estimates equal to one, first time the
mass on at least one gap reaches 90%, false alarms before the gap,
and final count. Report the same alarm on Regular. These are
diagnostics under a fitted model, separate from release guarantees.

## What elapsed time can be known?

For the Single experiment also give an ideal reader the true pattern,
map, alignment, exact single-gap promise and all 96 replies. Derive
the best possible probability of naming the exact gap index, averaged
over all legal gaps and sensor randomness, separately from estimating
current position. Count which indices remain indistinguishable under
the full observation law. Verify the calculation independently at
short lengths. Compare to an offline maximum-likelihood timestamp
using the fitted program and the same promise.

For a separate population calculation, allow an unknown constant
independent skip probability below 1/3 from the start, with a uniform
initial phase. Ask which of the old period, translation and pattern
results survive if exact two- and three-time laws are available.
Look for an exact obstruction when sampling always skips a tick.
Keep this law-level calculation separate from all finite scores.

## Next step

carrier: catalytic_tape
geometry: uncertain clock offsets and all 151200 anchored cube translations
tape-native loop: borrow, disturb with pi shifts, extract paid readings, uncompute and verify
repro: python3 -B run_ticks.py check
hardware dependency: none
