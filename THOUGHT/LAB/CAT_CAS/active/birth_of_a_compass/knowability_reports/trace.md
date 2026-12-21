# Trace | The right decision survived a change of world. The cost did not.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_trace.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering sufficient observations under overlapping interference
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible shared lanes and anonymous tokens, no hardware claim

Research-Gate: diagnostic task-specific observation, transfer and pulse loss

[Goal](GROWTH_TEST.md) · [Freeze](TRACE_TEST.md) · [Learner](trace_sensor.py) ·
[Auditor](audit_trace.py) · [Receipts](trace_stream.jsonl) · [Proof](trace_proof.py)

**Stop the stack series.** A controller selected sufficient observations
under four informative meters and abstained under parity. Every accepted
result was exact. Live acquisition spent 216,626 payload pulses against
121,390 for pair checks. I designed the new experiment language, imaginary
worlds, partial-memory rules and compiler. I also chose when the old
learner would acquire a new mechanism. No additional autonomous stage
is established. Further local improvements to these sensors would leave
that bottleneck intact.

Protocol fe75c5e8b and implementation f2f58e4fb. Run here

    python3 -B audit_trace.py check
    python3 -B audit_trace.py graphs
    python3 -B trace_proof.py

The first command replays 21 receipts. The second checks the projected
height families on 331,620 contexts and 2,652,960 restored trials over
every labeled graph of two through five names. The last checks the later
proof and aggregates costs. FormalGen skipped the payload.

## What transferred

On a general interference graph a button shares a lane with each
neighbor. Sharing need not be transitive. A single known count no longer
describes what happens through an arbitrary intervening program. The
new compiler asks only whether a repeated name a has a neighbor among
the distinct intervening names S. The solver sees the job up front.
This is a different contract from full recovery in [Orbit](orbit.md).

The learner reused the old running program R = reverse(S) a S.
It considered R and S, optional copies of a at the ends and reference
padding. It calibrated anonymous symbols by equality on an independent
pair of mutually blocking buttons. It compared 770 candidates against
the possible observations in representative worlds. On height or height
modulo four it selected a S a. On the zero indicator it selected R a.
On the height-nine indicator it shifted a S a into view with reference
pulses. All 770 candidates failed on parity.

| Sensor | Live payload pulses | Pair pulses | Live readings | Correct jobs |
|---|---:|---:|---:|---:|
| Height | 55,960 | 18,906 | 2,824 | 9 |
| Zero indicator | 59,644 | 25,432 | 2,510 | 9 |
| Modulo four | 53,314 | 19,200 | 2,777 | 9 |
| Height-nine indicator | 47,708 | 57,852 | 2,532 | 9 |
| Parity | 0 | 0 | 0 | 0 of 9 attempted, all abstained |

The original running program alone solved 18 informative jobs. Disabling
it solved 27, losing the zero channel. Removing reference padding solved
28, losing eight of nine height-nine cases. All other informative outcomes
in these arms were abstentions. Erasing facts between jobs used 343,376
pulses. Acquiring every pair used 128,592. Free knowledge of the meter
and analytic height ranges tied the live payload exactly. The small
benefit on one meter does not reverse the loss.

Across the four informative installations the transferred lesson cost
3,318 pulses and 395 readings. Reference calibration added 1,224 pulses
and 72 readings. Including those costs live used 221,168 setup pulses
and 11,110 readings. Pair-only under the same initialization used
125,932 pulses and 13,211 readings. Both emitted 37,346 commands for
55,296 input commands. Adjacent reduction alone used 54,442. The live
total was 258,514 against 163,278 for pair checks. Parity cost a further
306 reference pulses and 18 readings. At parity the job alone cannot
generally determine a shortest answer.

Payload lane visits were 2,159,424 live and 576,332 pair-only. The old
lesson added 10,756 routing visits and the four reference calibrations
2,448 lane visits. The model ran 8,913 simulated pulses in 758 hypothetical
cases. Live scanned 2,642,699 letters and made 241,373 clause checks,
inferring 35,346 blockages. Peak stored independent pairs, clauses and
clause members were 1,080, 1,501 and 11,168 respectively. Verification
across all five meters used 512,768 pulses and 3,447,882 lane visits.
The exhaustive projection check separately used 32,249,664 pulses.
Receipt replay took 4.29 CPU seconds and 21,832 KiB peak RSS here.

## Why exactly these projections work

Consecutive pulses of the same name cancel on every reachable state.
A pushed copy above an earlier one requires an intervening neighbor.
That neighbor cannot pop before the newer copy pops. Hence consecutive
pulses restore even when the first one popped an exposed copy.
Nonneighbors operate on disjoint lanes and commute. In a reduced prefix
a new a can pop precisely when its most recent predecessor has no
intervening neighbor. Those commutations and cancellations hold on every
background. A reduced word increases private height once per letter from
clean and is shortest since each command increases height by at most one.

For m distinct names, S alone has height m. With one added a it has
height m+1. With two surrounding copies the height is m if free and m+2
otherwise. In R the center a always survives. Each surrounding pair
either cancels or survives together. If all names commute with a the
height is one. Otherwise at least one neighbor survives on each side
of a, preventing any additional outside a from canceling. Hence the
blocked heights for R are 3,5,...,2m+1 plus one per outside copy. The
free height is one with zero or two outside copies and zero with one.
A clique of a with the first j names realizes each blocked possibility
by retaining exactly j pairs. Independent reference padding adds its
length. Equality of a free token with any blocked token thus defeats
a universal test. At parity even arbitrary experiments have the same
reading on every graph at a fixed length. The word aba has minimum
one without the edge and three with it.

## A bound outside the learner's language

For a single reading that lights exactly at height d, the shortest
universal test for any neighbor of a among m distinct candidates,
m at least one, has length

    max(d, m+2 rounded up to the parity of d, 2m+2-d).

Every name including a must appear to distinguish no edges from a
single incident edge. With no repetitions no graph matters. At least
one world must light up, so length must reach d with its parity.
Adding an edge cannot reduce the minimum length since the less
restricted world allows all reductions of the more restricted one.
The independent world therefore ends at height at most d. At most d
payload names can occur an odd number of times. Counting occurrences
gives the last lower bound, including with reference padding.

When m is at most d, pad a S a to the bound. One of its two outcomes
is d. Otherwise split S into U followed by V with exactly d names in V.
Issue U a reverse(U) V a. Without interference the residual is V.
Interference only in V leaves d+2 letters. If U contains a neighbor,
the first part retains at least three letters, no V letter repeats it,
and the final a cannot cancel. This attains the bound.

I derived this construction after scoring. At d=9 with 17 commands the
maximum is 12 candidates while the sealed grammar reached nine. The
checker verifies 12,078 small graph and threshold combinations, excludes
all shorter words for one or two candidates through d=6, and checks
each isolated edge at the new ceiling. This theorem concerns a single
universal reading and says nothing about an optimal diagnosis sequence.
No new tuning round follows.
