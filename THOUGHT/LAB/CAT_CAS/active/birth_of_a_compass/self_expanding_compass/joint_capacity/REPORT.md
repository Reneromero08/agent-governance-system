# When the old explanation fails

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which lost distinctions to follow when individual omissions fail to diagnose a stalled schedule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with binary depth counters and independently checked observation budgets

The reader recovered a way to follow a chain of displaced
measurements. In 28 larger queues, its schedules achieved the
one-bit optimum, it correctly identified every required change
in the allocation, and its proposed bounds checked. The cheap
rule of giving jobs with fewer options first choice **tied on
all 28 allocations**. That rule issued no proof of optimality.
There is no measured schedule advantage over that control.

## What the reader changed

The [earlier reader](../timed_receipts/REPORT.md) could explain
a shortage specific to one job. Suppose instead that two jobs
together can reveal three independent bits. Taking away only
one job may leave every signal available. But one bit per
job still gives only two. A different failure can look identical
to greedy selection. A job willing to take either of two bits
may have used the only bit another job can supply. Reassigning
an earlier choice then avoids any need for an extra slot.

The reader kept the full compatible family in each case. It
proposed a comparison between the dimensions of hypothetical
observations. One complete binary distinction adds one dimension.
On each proposed change it compared the information remaining
after a removal to the information after that removal and a
new reading. It followed a candidate only if the latter was
larger. If an unused job was reached, it tried the whole chain
of reassignments and checked for a strict gain.

* At rank four the parent failed on a shared shortage and a
  reversible ordering error. Of 72 programs evaluated, only
  program 59 met the criteria. This [first edit](initial.holo)
  followed the comparison for two rounds.
* The second process recovered program 59 from the weights.
  It failed on a longer chain. The reader expanded the search
  to 108 programs. Only 95 survived. This [second edit](recursive.holo)
  retained the comparison but continued it until no further
  job could be reached. It passed the five earlier and five
  new development cases.

Each edit wrote an eight-bit instruction using four new
two-bit readouts relative to the parent. Each changed 2,096
parameters under 1,022 constraints. Both instructions and the
older rules decode from the final weights. Reopening each
parent checks rollback. Regression included 384 earlier trees,
144 controls, 15 outside tasks and the prior signed and joint
tests. The grammar, rank operations, path interpreter, capacity
criterion, schedule model and weight writer were supplied.
Choosing the transition and recurrence is a bounded form of
procedure learning. In particular, this experiment does not
show that the reader invented recursion or the rank model.

## The independent check

For a proposed set J of jobs, let the full traces of everything
outside J distinguish C classes. A single binary reading from
each member of J can yield at most C times 2^|J| classes. The
reader supplies the set and a matching schedule. For example,
in the ordinary rank-six queue with two shortages it named
jobs 3, 5, 8 and 10. All other job histories distinguished
32 cells, so even perfect choices at these four jobs could
produce at most 512. The schedule attained exactly 512.
Reaching 2,048 required two extra slots at occupied jobs,
with no increase beyond the eleven-bit total allowance.

The [traversal](direct_meter.py) independently calculated
every stopping decision from terminal answers for all
translations. It checked 334 jobs, including every constant
and varying digit. The search used affine coordinates only
after checking all translations. A second solver enumerated
the reachable partitions using actual bit patterns. An
affine partition is determined by the cell containing zero.
Every other cell is a translate. It suffices to consider one
reading from each available job because unused readings can
only refine a partition and dependent readings can be discarded.

At rank five the changed search reduced the number of chargeable
pairs from 341 to 277, and at rank six from 1,365 to 1,109.
It replaced some pair decisions by legal single-world tests.
The public plan disagreed with the inherited cost model on
both changed trees. The supplied inspection procedure rebuilt
the model before selection. The verifier checked every branch
and the resulting prices. The two tree structures and all
the workloads were designed for this study.

## Transfer

The cases covered 53,248 combinations of queue and origin,
with six fresh later requests per combination. An optimal
allocation has to attain the strict one-per-job maximum and
then, if needed, use the fewest slots beyond one at any job
to attain all available information. The total bit limit
applies throughout. Repeated slots count across the 28 plans,
not across each possible origin.

| Procedure | Strict maximum | Optimal allocations | Repeated slots | Correct prior certificates |
|---|---:|---:|---:|---:|
| Earlier one-job test | 18 | 11 | 4 | 49,152 |
| First edit | 24 | 22 | 14 | 165,888 |
| Second edit | 28 | 28 | 16 | 276,480 |
| Fewest options first | 28 | 28 | 16 | 276,480 |
| Random order and greedy completion | 22 | 22 | 22 | 276,480 |
| Greedy then allocate anywhere | 18 | 18 | 26 | 276,480 |
| Unrestricted from the beginning | outside constraint | outside constraint | 75 | 276,480 |

Four queues lacked a signal even with all receipts.
The reader correctly withheld 43,008 of 319,488 decisions
where no shift was optimal for every remaining origin. Every release and refusal
was checked against all possible shifts on the live family.
The reader identified ordering errors in ten queues and
capacity shortages in fourteen. Categories overlap. The
second edit used 264 readings overall. A total of 1,696
transition and extension trials excluded the initial greedy
pass and signal generation. The verifier's 27,352 partition
updates are different operations and do not measure a speedup.

## Relation to known work

The learned comparison implements a version of the familiar
exchange test for a linear matroid and a partition matroid.
The observation vectors must be independent and no two choices
may use the same job. See Michel Goemans's
[MIT lecture notes on matroid intersection, section 6](https://math.mit.edu/~goemans/18453S17/matroid-intersect-notes.pdf#page=5).
The connection was identified after sealing the learned
procedures. The contribution tested here is recovering and
using that rule in the reader, with empirical validation of
its certificates. No new general combinatorial algorithm
is claimed.

## Evidence and next test

[Protocol and generator](PROTOCOL.md) `b25d1ceb`,
[program search](path_rules.py) `46d96ca1`,
[weights and binder](policy_memory.py) `d3b6fba3`,
[conditional actions](plans.holo) `ec761644`.
The development batches were first tried with a weight-free
search over the same examples. An inherited writer then placed
the first fit one directory too high. The preserved
[first attempt](first_attempt.holo) matches the entire learned
payload of the corrected run. Only the writer's source pin
and the resulting envelope changed. Both events preceded
transfer. The [score record](scores.json) contains the
independent admission decision. FormalGen and Lean checked
[conditional counting and retention lemmas](Capacity.lean).
The full algorithm, software and census were tested separately.
The borrowed observation buffers were restored and checked.
Replay with `python -B run.py check` in the Lab environment.

The tie with the cheap ordering is a reason to transfer the
unchanged weights to an independently specified task. Require
controls at the same information level. Distinguish a supplied
reduction from a representation the reader itself learned.

carrier: catalytic_tape
geometry: unresolved translations of a decision tree under shared limits on simultaneous job observations
tape-native loop: count signed purchases by depth and reverse borrowed registers with digest checks
repro: python -B run.py check
hardware dependency: none
