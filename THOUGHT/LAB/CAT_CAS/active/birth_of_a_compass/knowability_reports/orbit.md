# Orbit | An experiment becomes an operand

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_orbit.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inducing experiment composition and a law for its readings
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible stacks with opaque scalar meters, no hardware claim

Research-Gate: diagnostic exact induction, transfer and a scale-free alternative

[Goal](GROWTH_TEST.md) · [Plan](ORBIT_TEST.md) · [Learner](orbit.py) ·
[Auditor](audit_orbit.py) · [Receipts](orbit_stream.jsonl) · [Proof checks](orbit_proof.py)

**Result.** The learner rejected its old experiment language, substituted
a running experiment into a new word and learned how the resulting readings
compose. It recovered all 24 main maps and emitted a shortest equivalent
program on each. Total readings fell 64.1% against direct pair insertion.
Physical motion rose 45.2%. The simple independence check followed by
insertion still won on pulses. Stop the present planner as a cost proposal.

Freeze 86f9ec6af and implementation 6179856a8. Replay here

    python3 -B audit_orbit.py check
    python3 -B orbit_proof.py

The first command replays 37 rows byte for byte. The second recomputes
costs and checks the fitted transitions and independent decoding argument.
These are mathematical arguments and Python checks. FormalGen skipped the
payload.

## Where the change came from

[Weave](weave.md) derived a sensor by hand that the former grammar could
not express. Here the solver got the earlier pair sensor by replay, access
to an eight-button calibration bank, one marked button and scalar readings.
It received no partition simulator, pilot labels, target count, chart ID
or designated slot for substitution.

For each candidate it asked whether appending a button with neutral effect
preserves the other observation and whether two different observations
stay distinguishable when extended by the same effect. It tested both
orders. The 18 legacy placements all failed. Of 40 additional recipes,
one survived. Over both families the ledger records 40 identity violations,
11 lost distinctions and six length failures.

The survivor starts with x a x for the marked a and first button x.
Each fresh button y turns the entire current word W into y W y.
With three candidates this gives z y x a x y z. Neither a reversal
operator nor this update was in the learner. Reversing the path emerges
from reusing the same intermediate word. The simulator supplies physical
reverse execution separately to restore each paid trial.

On a clean stack all names outside a's group are erased by the return
trip. Names in its group survive twice around a. If there are k of
them, clean height is 2k+1. The [previous proof](weave.md) establishes
uniqueness at minimum length up to ordering. The learned instrument
therefore transfers to any number of distinct candidates on static stacks.

The calibration routine tried to predict the next visible value after one
more nonneutral button. It measured four successive transitions and
required at least one unused transition to verify a fit. Let x be the
current meter reading and T its fitted successor.

| Hidden meter at height h | Learned T(x) | Result |
|---|---|---|
| h | x + 2 | 4/4 |
| 7 + 5h | x + 10 | 4/4 |
| 2^h + 3 | 4x − 9 | 4/4 |
| h / (h + 3) | (2 + x) / (5 − 2x) | 4/4 |
| 7 + 5h again | Retrieved second law | 4/4 |
| h again | Retrieved first law | 4/4 |
| h², outside control | No verified fit | 4 abstentions |

Substitution of each hidden scale g into T(g(h)) = g(h+2) proves those
four recurrences exactly. For the outside control the path 1, 9, 25, 49,
81 refuted all retained models and all three new fits. The four control
jobs were compiled with the direct pair result and excluded from the
learner's score. The negative pilot cost a further 53 reads and 502
pulses. The actual meter functions change between installations, while
the button partition sampled for a job is independent of its pilot.

## What was necessary

Removing the ability to reuse an experiment exhausted the legacy grammar
on every pilot. Freezing the initial scale fit solved eight main maps,
the two installations using the identity scale. A fresh learner on each
installation solved all 24, at higher cost. Within this implementation,
operand reuse enables a composable sensor and changing its decoder enables
transfer. These are two separately tested dependencies. They are not two
independent inventions of learning machinery.

I supplied the grammar expansion on exhaustion, the algebraic tests, the
classes of numerical fits and the binary planner. In particular the
planner already represents a sequence by the number of nonneutral steps.
It combines indices by addition and subtracts a measured child index to
get the other. The learner discovered which program realizes those
assumptions, which exact coefficients work, the splits to use and which
stored model to reuse. It did not invent iteration, the concept of counting
or the planner. I changed the mechanism between studies. Direct methods
also solve the external job. No advance in the conservative count of
autonomously invented successive stages is claimed.

## What it cost

Every setup total includes the reverse path. Live includes the original
137 readings and 774 pulses plus 523 bank readings and 5,054 bank pulses.
Cold pays the original experience for each installation. The other
controls need no original lesson. The halving reference is given free
decoding. The screen tests all-independent first, then inserts on failure.

| Method | Exact maps | Setup reads | Setup pulses | Routing visits | Setup + output |
|---|---:|---:|---:|---:|---:|
| Persistent learner | 24 | 2,423 | 58,658 | 363,430 | 112,982 |
| Erase experience | 24 | 3,948 | 70,880 | 399,738 | 125,204 |
| Frozen scale | 8 | 1,250 | 23,596 | 136,118 | Incomplete |
| No operand reuse | 0 | 602 | 5,208 | 18,316 | Incomplete |
| Direct pair | 24 | 6,749 | 40,398 | 256,290 | 94,722 |
| Halves, free scale | 24 | 1,776 | 53,428 | 346,446 | 107,752 |
| Screen then insert | 24 | 3,797 | 26,718 | 175,734 | 81,042 |

Across 98,304 raw commands the common optimum was 54,324. Adjacent
cancellation alone used 93,494. Only the screen control beat that total
after setup among the full-map methods. The planner saved 13 job readings
and 598 setup pulses over balanced halving before pilot costs. The two
approaches were close because every planned first block covered the whole
remaining set. The split objective weights each binary assignment equally,
which is a poor description of many sparse partitions. For example, on
the six all-independent jobs live used 12,276 pulses before pilot cost.
The screen spent 768.

The planner builds exact outcome frequencies by extending each state
by either zero or one transition. At a split it combines the child
frequencies, charges a single left reading and weights the cost of each
child plan by the number of compatible assignments of the other child.
It minimizes expected readings then expected forward pulses within this
split family. It performed 762,321 state products, with 64 open plans
and 2,080 known-state entries. It retained four laws and one recipe.
Its 1,763 deployment probes reached length 127. The largest deployed
reading needed 64 bits. The compiler used 694,164 block visits.
Verification added 703,396 pulses, 4,399,412 routing visits and 96
restorations. Whole replay across methods took 2.98 CPU seconds and
16,856 KiB peak RSS. The record process reported 420,704 KiB peak RSS.
The difference remains unexplained. There is no speed claim.

## What the solver could have done without a formula

I derived the following after scoring. It is an independent theorem,
not part of the sealed learner or a rescue score for the negative control.

A finite pilot cannot identify an arbitrary scale. Even an injective meter
that swaps heights 19 and 21 agrees with the identity on all words of
length at most 17. A reading of 21 can mean nine or ten matching names.
A parity-only meter is worse. Every pulse changes height by one in absolute
value, so parity just reports program length modulo two in every world.

Yet any **fixed injective** scale on odd heights permits an exact decoder
using equality alone. Write t(k) for the opaque response of the discovered
program on a set containing k matches. Obtain t(0) from a single anchor.
Remember each symbol as its meaning becomes known. Start from a reading
of the whole candidate set and compare with balanced halving given true
decoding.

1. With a known count, follow ordinary halving. Stop at zero or full,
   otherwise read the left half, recover its members and infer the right
   count by subtraction.
2. An unknown singleton means one. For a larger unknown symbol read
   the left half. If it equals zero, the right inherits the parent
   symbol. If it equals the parent, the right is empty.
3. Otherwise both halves contain matches. Read the right too, recurse
   on both and record their total for the parent symbol.

The last case is the only one incurring extra readings. Both child counts
are strictly smaller. No descendant can be waiting to name the same
symbol. Each newly decoded value above one therefore pays once, at
most two extra readings if the true count fills the whole set and one
otherwise. A full set incurs no oracle recursion, but every additional
split below it is also a full set and charged to a new symbol. Thus over
any stream on a common scale, with d distinct newly learned counts above
one, the overhead is at most **one neutral reading plus 2d** over the
balanced oracle. This bound is on readings. Long words still cost pulses.

The independent proof checker used opaque objects as readings and recovered
all 8,190 binary assignments through length twelve, checking the overhead
bound for each. It used no ordering, numeric values or sensor formula.

**Open problem.** Can the learner replace its failed numerical model by
discovering what equality of outcomes implies for its next experiment,
while retaining the experimental program? A solution should also account
for when an old direct check is cheaper than reconstructing the whole map.
