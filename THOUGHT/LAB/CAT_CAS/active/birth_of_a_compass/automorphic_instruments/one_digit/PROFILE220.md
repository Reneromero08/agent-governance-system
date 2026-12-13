# Should the search account for the first unknown prime from the start?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh profile220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## Separate search before comparisons

The main arm still abstains on 21 and 31. Its two refits
with location faults are 24 and 25. The original queue stopped
on local defects above .2 on those two, despite an earlier
exhausted edge path with much smaller defect. I have seen
the endpoint traces, including the approximate locations
of those paths. No comparisons or answers are available.
The original search scores and all of its questions stand.

Test both methods on all original abstentions and every
midpoint emission with a location or rank fault. A cell
fault alone goes into the [cell study](CELL220.md).
Calculate across the entire domain 8–222, without using
the band floor or the endpoint traces as starts. Use
the fixed 252-wide window and .02 spacing of the local fit
on both arms. The same eleven rounded weights enter both.

* **Fixed.** Search with the observed column alone. Free
  the coefficient at 37 only in the usual local fit.
* **Profile.** At every trial remove the component along
  the new column for 37 before calculating the loss.
  Normalize by the same observed column. Use the same
  local fit as the control. This uses extra arithmetic.

Use the quarter grid, bracket every interior minimum with
its neighbors and refine both endpoints over .25. Keep
the 16 best distinct proposals separated by .02. Attempt
the original local fit in rank order. Accept the first
with all original checks, an in-range location and defect
at most .0001. No queue, continuation or extra path. Record
evaluations, columns and all attempts. Retain misses.

I expect profiling to rescue more locations within .01
of **both** reference estimates than the fixed sweep and
at least three of the four in total. A tie fails. Only
the profile arm also produces wave and coefficient
forecasts. Replace just the flagged packets in a separate
copy of the original midpoint prediction list in memory,
keeping any new abstentions. Commit forecasts before the
comparison wave. Commit the new assignments before the
held fourth, and score the same .03 match, resolved counts,
.001 fourth, dense gas, .03 through 157 and fit warnings.
Check lost correct matches. I predict every accepted profile
candidate will pass identity and the fourth. No new
successes can enter the primary or question scores.

carrier: catalytic_tape
geometry: move elimination of the first unseen coefficient from local refinement into the global search
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh profile220.py --check
hardware dependency: none
