# Two jobs can cost the same and differ in time

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find an informative instant inside a provably cheapest service with a constant total
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with one additional bit from a depth counter

For the 256-origin search the Compass selected seven single-bit
readings from already required work. They distinguished every
one of 128 cost classes. That is the minimum number of binary
answers for this population. The fixed job order with the
best reading per job matched the complete search. On the
64-origin search one bit per job provably could not suffice.
A second reading of one specific job brought the smaller
case to its five-bit minimum.

This was a **change of observation**. The observer gets to
inspect a binary digit of the synchronous purchase count
at a chosen depth. This number was previously hidden by summing
all depths. The extra access, task catalogue, observation grammar,
ranking, capacity rule and public model of the stopping program
were supplied. The reader chose the jobs, depths, digits and
location of the additional observation. It used the inherited
price law without writing any new weights.

## What the meter saw

In a rank-four job the total price was 22,906 for every possible
origin. At depth 2 the counters were 508 at origin 0 and 512
at origin 32. Bit 2 of the count separated them. All depths
start at zero. Every allowed job was executed exactly once
in each schedule at a certified minimum. An entire population
was served synchronously so these are aggregate counts per
search step, independent of processor speed.

| Census | Rank three | Rank four |
|---|---:|---:|
| Possible origins | 64 | 256 |
| Jobs in the catalogue | 120 | 406 |
| Universally cheapest at the initial placement | 26 | 92 |
| Of those, timing varied | 20 | 71 |
| Purchases per installation for those jobs | 41,964 | 2,101,664 |
| Candidate digits varying across origins | 529 | 6,105 |
| Candidate comparisons for the selected order | 2,307 | 45,014 |
| Candidate comparisons in original order | 529 | 6,105 |
| Readings before follow-up | 4 | 7 |
| Cells found in selected and original order | 16 | 128 |
| Cells from total bills alone | 1 | 1 |
| Random cells, worst / median / best of 64 | 1 / 1 / 4 | 1 / 1 / 8 |
| Deferred decisions certified by selected order | 4,288 of 6,016 | 80,384 of 80,384 |
| Deferred decisions certified by totals | 0 | 0 |
| Random certificates, worst / median / best | 0 / 0 / 1,600 | 0 / 0 / 31,488 |

These are exhaustive finite enumerations across placements.
The random control samples jobs, times and digits uniformly
from the specified ranges, including uninformative times.
It is weak. The simpler original-order control is the more
important comparison. All single input bits gave invariant
purchase timing. No incorrect minimum was certified.

## A restricted capacity can bind at one job

Only job 22 at rank three distinguished four cost classes
that all the other jobs together could not distinguish.
Deleting it leaves eight complete timing histories, even
when every digit at every depth is visible. Origins 0, 1, 2
and 3 give one witness with four different price functions.
A single binary answer there can at most double eight to
sixteen. This holds for adaptive choice of its time and
digit as all the other receipts can be given in advance.
The initial greedy policy reaches that upper bound. More
search within that policy class cannot solve the problem.

The [follow-up](SUPPLEMENT.md) took the same predicted jobs
and omitted each in turn after a failure. It found the four
classes, inferred a two-bit requirement for job 22, and added
depth 18 to its existing reading at depth 2. It preserved
every other observation. A fifth bit spent elsewhere stayed
at 16 cells and 4,288 certificates. The chosen fifth bit
yielded 32 cells and 6,016 certificates. Both fifth-bit
comparisons used the same number of measurements. The
original one-bit-per-job constraint has explicitly changed.
The rank-four reader needed no revision. The resulting
[packets](revised.holo) keep both possible origins in each
cost class.

## What the signals mean

Write the hidden translation as two r-bit words a and b,
lowest bit first. The [post hoc explanation](explain_bits.py)
fit the constant and each input coefficient from zero and the
single-coordinate translations. It then checked the resulting
XOR formulas at every composite translation. After removing
a fixed flip where needed, the [observed contrasts](contrasts.json)
in the selected plans were

* rank three, b1, b2, a1, b0 XOR b1, a0 XOR b2
* rank four, b1, b2, b3, a1, a0 XOR b3, a2, b0 XOR b1

At rank three the third and fifth readings are of a single
job whose output function is (x0 AND x1) XOR (x1 AND y2).
The fifth exposes the previously hidden a0 because the
second already gave b2. At both sizes only the highest
bit of a remains free. This is an explanation of the
observed cases. Extrapolation beyond them is untested.

## Replay and limits

[Initial protocol](PROTOCOL.md) `ea0c9a15`,
[sealed plans](schedules.holo) `3ab71448`,
[initial evidence](scores.json) and follow-up registration
`3219d6fe`, revised plan `7f215146`.
The first verification attempt hashed the timing arrays
directly instead of their individual digests. The verifier
was corrected before scoring. The sealed plan stayed intact.
The [direct traversal](check_time.py) checks actual signed
decisions for every admissible job, origin and depth. A
separate bottom-up traversal checks prices for the entire
queue. The [follow-up verification](capacity.json) uses the
same jobs, takes all requested bits of a job during a single
trace, verifies the omission witnesses and tests all possible
adjustments on all deferred jobs. Each measurement uncomputes
a borrowed register with digest checks.

FormalGen and Lean 4.35.0 checked [two implications](Timing.lean)
about three distinct labels with only one special binary
reading, and equal totals with different components. The full
trace census, observation model and empirical scores are
outside those proofs. Rebuild in fresh processes with
`python -B run.py check` under the Lab environment.

Only the upstream cost model is in the inherited weights.
The capacity diagnostic used a supplied search over individual
omissions and a supplied way to change the reading budget.
The schedules are finite software results with a public clock,
a specified queue and synchronous populations. There is
no demonstration of cheaper end-to-end computation. A real
counter has a cost. No inference here requires that cost to
be zero.

## Next limitation

What if one job at a time looks replaceable, but a whole set
shares too little capacity? Test whether the reader can detect
that its individual-omission explanation has failed, search
for a stronger witness, and reuse that diagnostic on other
workloads. Require fresh job families and held-out changes to
the underlying search. Preserve an independent test that can
distinguish a bad measurement choice from insufficient access.

carrier: catalytic_tape
geometry: unresolved translations of a decision tree under one-bit readings from certified service
tape-native loop: count signed purchases by depth and reverse borrowed registers with digest checks
repro: python -B run.py check
hardware dependency: none
