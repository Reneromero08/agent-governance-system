# Duel | Two rival plans can tell you what to measure

FRAME: readout
OFF-FRAME: opaque sequential finite controllers and competing orders
CARRIER: catalytic_tape
REPRO: python3 -B audit_duel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, making experiments from rival explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software only, fixed-order streaming promise

Research-Gate: diagnostic theorem, exact finite replay and broken-promise control

[Persistent objective](GROWTH_TEST.md) · [Frozen question](DUEL_TEST.md) · [Peel](peel.md)

The Compass produced a working program and the complete set of legal
last sensors at each decision on **99 of 99 promised devices**. Three
96-sensor devices had 94 forced choices in succession. On two of them
each of 94 adjacent changes of order had exactly one distinguishing
reading in the paid transcript. The evidence now travels with the plan.
A recipient reconstructed the decisions without the hidden controller.

**The assumption changed.** A valid one-pass plan must exist. Peel also
faced controllers that could not be implemented. Here the learner can
make a confident mistake if the promise fails. The 94 choices measure
the structure of a task inside one supplied learning method. They do
not establish 94 inventions or sustained autonomous self-improvement.

## How a disagreement becomes an experiment

Consider the first challenge on device 93. Sensors 0 and 1 both fitted
every pair measurement as the last reading. The learner simulated them
in opposite orders. Starting at register value 1 and using normalized
readings 1 and 2, one plan predicted 1 and the other 0. The learner
found a setting of sensor 2 that prepared the required state. The box
answered 1, eliminating sensor 1 as a possible last reading. Nothing
about the internal order was exposed by the box.

I supplied the baseline representation from Peel, the rule to compare
candidate endings in both orders, the search over virtual states and
the tie decision below. The [learner](duel.py) identified the rival
maps, computed separating settings, turned those settings into real
queries by inverting its own singleton measurements, eliminated
incompatible explanations, and compiled each new experiment for later
use. The data determined how many challenges and rejections occurred.
No one supplied an experiment for a particular device.

## Why the tie rule works

Assume a fixed but unknown ordering, a programmable q-state register,
each sensor used once, and all q outputs reachable by each sensor
alone. Use the answer with unread inputs at baseline as the register.
This is an invertible change of labels by [Peel](peel.md). Rename
the baseline 0 and each reading by its output alone. Every later
update D now satisfies D(x,0) = x and D(0,a) = a. Fixing any sensors
to zero deletes their steps. Every restriction still has a valid order.

For sensor i to be last, every other sensor acting alone before i must
give the same update table D. This pair test describes **exactly**
what pair information can settle. If i passes, delete it from an
existing order and append D. The resulting device agrees on all
singletons and pairs even if it disagrees on larger experiments.

Suppose two candidates pass with maps D and E. Each is a reference
for the other, so E(x,y) = D(y,x). For a third sensor preparing z and
the two readings a,b the rival predictions are

    D(E(z,b),a)          E(D(z,a),b).

If they differ, measure the three readings together. At least one
candidate is wrong. The true last sensor survives every such challenge.
The third sensor need not precede either rival in the hidden order.
The pair tables already tell us the answer on each two-sensor restriction.

If the predictions always agree, substitution gives

    D(D(b,z),a) = D(b,D(z,a)).

This is precisely associativity. The opposite table is associative too.
Every other pair candidate must have that opposite table when compared
against D. For any associative candidate in a working order, each later
step on reading b must act as x maps to D(b,x), by its pair with the
candidate. The candidate can therefore move past that step by the same
identity. The first position uses only D(0,a) = a. Induction moves the
candidate all the way to the end. All tied candidates really are legal.

With two sensors either order works. With more, disagreement removes
at least one hypothesis or equality ends the contest. Repeating on
the restriction after deleting any legal choice constructs a complete
program. This proves the decisions without assuming a particular
internal encoding or a preferred sensor order.

For fixed q this uses at most

    1 + n(q−1) + binomial(n,2)(q−1)² + binomial(n,2) − 1

distinct external measurements for n at least two. There are at most
m−1 disagreements with m sensors left, and no third reading at m=2.
The quadratic order of growth cannot be removed in this class with
at most three active sensors. On an additive device any pair could
instead be the first two sensors with their update changed at one
particular nonzero pair of readings. These are also legal sequential
devices. A three-sensor query covers at most three such alternatives.
This is a worst-case coverage bound, not a tight constant.

## What the learner could prove

The [recipient](duel_check.py) rebuilds the maps and decisions from
the paid transcript. A separate audit sees the hidden controller.
For each proposed last sensor at each restriction it propagates pairs
of reachable answers with that reading reset versus present, holding
all other readings equal. More than q reachable pairs for a fixed value
implies one baseline answer requires two different updates. Otherwise
the new answer is a function of the baseline. The restriction is
already programmable, so this test is necessary and sufficient.

All 965 decisions matched. The recipient can also test an arbitrary
order with the learned program alone. At each restriction the witnessed
last sensor works. A different sensor works exactly when it passes
the pair test and its update is associative, for size at least three.
Necessity follows by comparing it with the witnessed last sensor.
The [order test](duel.py) uses this criterion on the surviving inputs.
For 86 small devices an independent future-response count at every
subset cut checked all 13,320 orders and all 69,255 input assignments.
For the other 13 devices 64 further assignments each matched. The
large-case guarantee relies on the theorem and controller promise.

| Device | Paid readings | Three-sensor readings | Forced steps from pairs along the path | Forced prefix with experiments |
|---|---:|---:|---:|---:|
| 93 | 21,056 | 2,623 | 0 | 94 |
| 94 | 18,433 | 0 | 0 | 0 |
| 95 | 20,851 | 2,418 | 0 | 94 |
| 96 | 18,438 | 5 | 89 | 94 |

A complete three-sensor grid on any of these costs 1,161,473 readings.
The six choices forced initially by pairs on device 96 grew to 94
after the five interventions and the intervening pair decisions.

### Remove the evidence, then allow another plan

On devices 93 and 95 every step after the first used the same commutative
operation. In a [post-run audit](duel_evidence.py) I exchanged each
neighboring pair except the first two. Each exchange defines another
promised world agreeing on every singleton and pair. A three-sensor
experiment can distinguish an exchange only when it activates both
neighbors and an earlier sensor. It can do this for at most one exchange.
Each of the 94 changed worlds on each device disagreed on exactly one
paid answer. Withhold that particular answer and the remaining transcript
is compatible with both worlds. No replanning on those data could
guarantee the correct output in both. This establishes a need for
information, not a unique physical experiment. Exchanging the normalized
values of the two neighbors yields a previously unasked distinguishing
experiment in all 188 cases. I derived those substitutes offline.

### When no pairwise precedence is mandatory

Device 97 allows just 32 of 720 orders, even though each pair can
appear either way. Devices 44 and 50 likewise allow 16 of 120. The
Compass must retain conditional choices. For the noncommuting associative
product on devices 97 and 98, exactly the two ends of the remaining
line can be last. An interior sensor has different left and right
tables. Both endpoints work by associativity. Removing either leaves
another interval. Checking every interval in the reconstructed line
gave 2 to the power n−1 orders, including 1,048,576 on device 98.

## Controls, costs and the surviving wall

| Arm | Complete devices | External measurements | Virtual comparisons of settings |
|---|---:|---:|---:|
| Persistent | 99 | 107,080 | 1,912 |
| Resynthesize every time | 99 | 107,080 | 167,713 |
| Fixed setting (1,1,1) | 45 | 101,315 | 13,193 |

The fixed arm abstains when its designated setting misses a real
disagreement. It still simulates the maps to detect ties. This is a
weak control on commutative operations because both readings are equal.
It is not the strongest possible alternative. Pair tests alone matched
all decisions on 19 devices and forced 143 of 965 choices. Rival tests
raised that count to 659. The direct grid would cost 5,215,111 external
measurements by counting supports, without any claim it is the best
planner. Cold synthesis reproduced the same answers and programs.

Of 10,594 comparisons of rival plans, 10,162 used an experiment or
equality from an earlier device, 358 reused one new to the same device
and 74 required synthesis. The [library](duel.holo) uses exact table
keys. Its savings are internal. Packet handling erased the small observed
CPU difference. No demonstrated external gain from persistent memory.
The live probes include 99 baselines, 2,277 singletons, 98,817 pairs
and 5,887 triples. There were 217,572 nonzero settings and 971,627
candidate-reference comparisons. Each software probe executes the hidden
fold and restores a borrowed byte after two XORs. The register constraint
applies to deployment. Learning also stores the pair tables, evidence and
experiments. Execution uses n readings and n table steps per input.

Record CPU seconds were 0.970 live, 0.120 packet handling, 1.022 cold,
0.824 fixed, 0.688 recipient, 1.163 shadow checks, 0.364 external
validation and 0.070 archive including the broken case. The shadow check
charged 13,714,902 propagated successor pairs. Cumulative packet sizes
were 1,737,491 bytes and the final packet was 33,317 bytes. Peak process
RSS was 420,704 KiB on record and 97,332 KiB on replay. This diagnostic
establishes no wall-clock advantage.

**A false answer survives.** Four-sensor addition and a controller
changed only at (1,1,1,1) gave the very same 33 paid readings and
decisions. Even every possible three-sensor reading would coincide.
The [broken case](duel_broken.json) fails on that one assignment.
The learner cannot validate its own sequential promise in this
experiment language. The next question is how it could identify and
request a new kind of intervention when all available evidence agrees.
An arbitrary hidden change cannot be detected without more access or
an independent structural assumption.

## Reproduction

[Protocol](DUEL_TEST.md) at 7aa07fb26 and [driver](audit_duel.py) at
be91bdcb8. The [transcript](duel_stream.json) includes the raw paid
readings, hypotheses, programs, controls and validation counts.
Run from this directory in the Lab Python environment.

```sh
python3 -B -W error audit_duel.py check
python3 -B -W error duel_check.py
python3 -B -W error duel_evidence.py
python3 -B -W error duel_proof.py
```

[FormalGen](duel_proof.py) rejected a changed conclusion. The Lean
kernel verified [five components](Duel.lean) covering agreement,
opposite tables, postponement, physical realization of a disagreement
and indistinguishability. The Python programs, controller promise and
derivation of the local laws from observations were checked separately.
