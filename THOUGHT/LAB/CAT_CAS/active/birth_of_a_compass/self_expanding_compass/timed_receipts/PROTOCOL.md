# Is the total flat while the work changes over time?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find an informative instant inside a provably cheapest service with a constant total
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with one additional bit from a depth counter

The [previous study](../learning_while_serving/REPORT.md) showed
that issuing only jobs certified cheapest for every surviving
placement cannot narrow a full family from the totals alone.
The live origin family must be carried. The new channel adds
one bit about a required job. No extra diagnostic runs, job
repetitions or hidden labels may enter a policy.

## Development population

Use the established rank-three and rank-four trees and every
possible origin. The jobs are the entire collection of single
products of two distinct input bits and XORs of two different
such products. The operator supplies the catalogue as a queue.
Keep all jobs whose prices are invariant across placements at
the start. Defer every other job for a final check of which
can then be certified. Every arm executes exactly the same
initially admissible set at shift zero, once per job. All arms
pay the same prices. The allowed ordering is public.

## Proposed interface

Run the signed population synchronously. At depth t count
how many purchases are actually made at that depth. Number
depths starting at zero. Allow the controller to preselect
one depth and one binary digit of its count before the job
starts. Return that bit. No per-state charge, observed trace,
job resubmission or alternate placement query is allowed.
The total-only control gets no such signal. This extra
access is supplied by the designer. Selection of a useful
reading from the public prediction must precede testing.

Use the known search and cost law to predict which paid
nodes can vary. Partition all possible origins by predicted
replies. Choose one job, instant and bit at a time by minimizing
the largest remaining cell, then the sum of squared cell sizes,
then catalogue order, time and bit. Use the same schedule
regardless of actual replies. Drop a job from the candidate
pool once it has been selected. End measurement when no
remaining bit refines the partition. Execute the remaining
jobs without measuring. Keep any finer distinctions visible
to the new instrument if present. Check specifically whether
the top x bit remains invisible.

## Controls and evaluation

Compare the new schedule against totals, the initial job order
with the best bit per job, and 64 random choices of distinct
jobs, times and bits at the same reading budget. Report the
best as well as the median and worst random results. Give
a random schedule the same number of measurements, including
if some are uninformative. Test every single linear bit as
a negative control. Check an information lower bound for
the number of binary measurements needed for the full cost
partition.

After committing the schedules, verify every measured bit
by an independent traversal of actual stopping decisions
and check every job's total over every origin. Test prospective
minimum-cost decisions on the entire deferred queue against
all possible adjustments. Require no false certificates.
Include a witness of equal total and different purchase
timing if one exists. Report the extra observation as well as
any gain. This is a feasibility test of a supplied sensor
language. No weight edit or independent-domain claim.

carrier: catalytic_tape
geometry: unresolved translations of a decision tree under one-bit readings from certified service
tape-native loop: count signed purchases by depth and reverse borrowed registers with digest checks
repro: python -B run.py check
hardware dependency: none
