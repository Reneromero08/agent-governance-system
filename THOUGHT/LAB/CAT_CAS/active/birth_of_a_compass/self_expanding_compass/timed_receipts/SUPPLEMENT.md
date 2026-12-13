# Can the number of bits required from one job be diagnosed?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find an informative instant inside a provably cheapest service with a constant total
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with one additional bit from a depth counter

This is a follow-up on the same two development populations.
The [sealed results](scores.json) found a rank-three obstruction.
Removing one job left only eight distinct histories, even with
all other depth counters exposed. The initial rank-four schedule
attained all 128 cost classes with seven bits. Neither original
measurement schedule may change.

Make a second prediction using the public search model alone.
The new test must take the same procedure and run it at both
sizes, without hard-coding the job, rank or selected bit.
After a failure, give the algorithm all its *predictions* about
every other job. For each possible omission, find a group of
origins still sharing one record and count the maximum number
of required cost classes in such a group. If that maximum is
L, at least ceil(log2 L) bits are needed from the omitted job.
This is a necessary condition even with unlimited access to
other jobs. An adaptive reader has the same earlier observations
on those origins until it spends a bit there.

Preserve the initial measurement plan and grant additional
slots only where that argument forces them. Choose a best
remaining split according to the earlier criterion until
the information lower bound for total bits is reached or
no permitted split helps. Take all scheduled readings during
one execution of each permitted job. Compare with the
original plan and a spare bit placed on a different job.
Require no loss at rank four. Seal before checking, verify
with direct signed traversal, and count all releases.

The budget per job is changing here. The number of purchases
and jobs remains fixed. This is a diagnostic and a test of
a supplied change in capacity. The algorithm did not invent
the extra observation channel or its proof rule.

carrier: catalytic_tape
geometry: unresolved translations of a decision tree under one-bit readings from certified service
tape-native loop: count signed purchases by depth and reverse borrowed registers with digest checks
repro: python -B run.py check
hardware dependency: none
