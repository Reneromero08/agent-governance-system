# Can the Compass give itself a reference?

FRAME: bridge
CONSTRUCTION INPUTS: synthetic calibration families, inherited program, public wiring and paid relative observations
VERIFICATION INPUTS: all compatible paths, unseen topologies, reflected frames, measured work and alternative instruments
CARRIER: catalytic_tape
REPRO: python -B run63.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire new measurement laws and choose instruments before planning
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact simulated ternary probes, bounded sparse interventions and controllable phase

**Reader 63 learned a better measurement. Its new rule for deciding
when to use it failed.** On 96 fresh sparse networks the new instrument
identified every possible world in 73 families. The trained selector
managed 72. A rule learned before the additional 230 practice exercises
managed 73 and requested the upgraded instrument 36 fewer times.

The new instrument also identifies every signed permutation of four
ports in at most six contacts without an opening. Move one operation
across a reflection and it reports the wrong map in **384 of 384**
cases. The error has structure. Every answer is the exact opposite map.

## Where the gain comes from

[Reader 62](../learning_to_invent_measurements/REPORT.md) found that an
unknown rotation and handedness leave at most 36 records for four
quarter-turn readings. Reader 63 changes the actions available to the
observer. For an ordered triple of bits, write c for its weighted sum.
Each simulated measurement returns

    z_j = u exp(2 pi i s (4 c_j + b_j) / 16)

with the same unknown unit complex u and sign s on every contact.
An engineer supplied a choice of integer weights and one timed phase
shift. The school searched 170 programs. It saw only disjoint triples.
It scored all inputs by multiplicity, with no graph, transfer labels or
four-port structure. Of the ties it chose a low cost representative.

| Improving program | Distinct records in four contacts | Largest class | Colliding pairs |
| --- | ---: | ---: | ---: |
| Equal weights, no pulse | 36 | 224 | 287,168 |
| Add one tick to first reading | 64 | 164 | 153,856 |
| Also double the last site | 64 | 64 | 129,024 |

The pulse is a sixteenth turn, or 22.5 degrees. Fold the angle between
the first reading and any later one into the interval from zero to half
a turn. Relative counts 0, 1, 2, 3 modulo four now give **1, 3, 7, 5**
ticks respectively, whichever way the frame faces. Without the pulse
the list is 0, 4, 8, 4. The pulse separates two directions. Doubling
the last site distributes the eight bit triples evenly across the
four residues. A pairwise cosine check reproduced the calibration
scores for five laws on every assignment of two to four triples.

The learner did 51,884 weighted tuple evaluations and 4,080 site terms
plus the witness scan. This is a bounded exhaustive design search.
The planner, feature vocabulary, loss, menu generator, training
procedure and actuator are supplied. There is no learned physics
model of the device. The selector and program are separate. The
coordinating assistant chose and verified this experiment after
OpenCode Go DeepSeek Flash exploration and implementation proposals
on geometry, formal statements, policy learning and falsification.

## Frozen transfer

The [protocol](protocol.md), sources, installed image, school and
selector were committed in `e3be3c7ca` before fresh scores. Choices
were sealed in `choices63.holo` before constructing the test trees.
The planner is given every remaining hypothesis and the public
questions. It sees no actual hidden answer. A success requires a tree
identifying every hypothesis, including the least favorable path.
Each path uses distinct legal triples. Each table entry counts
completely solved families. The denominator includes every refusal.

| Instrument or rule | Old 64 | Fresh 20-site 48 | Fresh 21-site 48 | Fresh 96 | Thin 48 | Ports 122 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Five signs | 55 | 26 | 12 | 38 | 12 | 116 |
| Four plain phase | 40 | 16 | 7 | 23 | 2 | 0 |
| Pulse alone | 58 | 33 | 12 | 45 | 7 | 116 |
| Double weight alone | 53 | 25 | 10 | 35 | 1 | 0 |
| Pulse and weights (1,1,3) | 63 | 40 | 20 | 60 | 15 | 116 |
| Acquired law | 64 | 44 | 29 | **73** | 17 | 116 |
| Acquired, greedy | 61 | 41 | 17 | 58 | 11 | 116 |
| Acquired, reordered | 64 | 44 | 31 | 75 | 17 | 116 |
| Selector before extra practice | 64 | 44 | 29 | 73 | 16 | 116 |
| Retrained selector | 64 | 44 | 28 | 72 | 17 | 116 |
| Size only, retrained | 64 | 44 | 29 | 73 | 17 | 116 |
| Shuffled training outcomes | 64 | 43 | 28 | 71 | 17 | 116 |
| Restricted to prior devices | 55 | 26 | 12 | 38 | 12 | 116 |

The primary fixed-instrument criterion passed. It beats sign, plain and
both single changes. On its 2,470 covered fresh worlds the complex
decoder replayed 14,820 paths with no error, using both reflections and
three noise patterns including alternating plus and minus 0.45 tick.
This tests a common frame and bounded errors. Among 898 worlds resolved
by both instruments the costs were 3,321 phase contacts versus 4,183
sign contacts, three addressed sites each. A sign returns one bit.
The phase method pays for gain, the pulse, angular resolution and
a stable shared reference. The comparison does not hold channel
capacity or implementation cost equal.

The old 64 networks informed engineering of the three-choice planner.
They reuse Reader 62 openings with a different reservoir. Reader 62
previously reached an exact 56 on its larger plain-phase menu. Our
40 plain solves use restricted search. The new law's 64 includes all
eight previous obstructions under the expanded measurement rules.
As suggested by [NEO's order control](../../../../../_refactor/handoffs/NEO-20261215095752.md),
we permuted world order, sites and questions before selecting. All
features agreed. Shuffling the planner's tie order separately rescued
two cases and lost none. Planning is order-sensitive.

## The failed selector

The first rule uses signs up to 32 worlds and the new law above that.
It selected phase in 58 fresh cases. Every sign failure exceeded 32.
The retrained tree tests whether the full upgraded deck aliases any
world, then counts distinct site columns up to complement and columns
with minority size one. It ordered the upgrade 94 times. On a 59-world
family with eight singleton columns it picked a five-sign channel with
only 32 possible leaves. The acquired phase law certified that family.
Post-training coverage lost one while the retrained size control
ordered all 96 upgrades. There was no rescue or retuning.

The second school used 192 practice games and added 230 exercises by
thinning question menus until its incumbent failed. Across all 422 it
recorded 121 failures for the new selector against 124 for size alone.
It used 2,518,773 simulated entries, 7,120,465 partition labels, 81,215
nodes and 376,781 pair tests in the recorded planning and feature work.
Extra practice reduced empirical failures against that comparator but
did not teach a reliable capacity veto. Thinning and extra features
changed together. Their effects cannot be separated in this result.

The implementation computes the full feature vector even for simple
policies. On the fresh panel that costs 1,034,424 simulated response
entries, 3,103,272 site contributions and 113,122 pair tests before
planning. The initial tree could be evaluated using only family size.
The new selector's chosen plans added 216,792 entries and 1,034,244
partition labels. Using the acquired device directly took 221,748
entries, 1,053,732 labels, 4,475 nodes and 1,580 attempted proposals.
The shared input stage used 1,056 opening signs, 74,752 affine
candidates, 8,381 question draws and 7,872 retained triples. Its
4,184 surviving worlds include refusals. The 9,601 phase readings,
28,803 addressed sites, 9,601 doubled contributions and 2,470 pulses
for the fixed learned law count each solved world once. They exclude
verification replays. See the per-arm costs in `results63.holo`.

## Four ports and a dangerous ambiguity

The [existing atlas](../../studies/geometry/discovery_law/independent.py) supplies
384 signed permutations of four ports. Conjugation leaves each map
paired with its negative. We changed the goal to identifying the
entire map and added access to triples of output signs at four
public inputs. The resulting 16 bits distinguish all maps. A seeded
permutation hides the site ordering. This is a new observation channel
on an existing domain, with a harness written for this run.

Five opening routes produce 122 families covering 1,920 appearances
of the same 384 maps. Plain phase solved zero. Complementing every bit
takes an unweighted count c to 3-c, reflecting all angles up to a
common rotation. Both the learned device and signs covered 116
families. With no opening, the learned device needed 2,178 total
readings across 384 paths, worst six. Signs took 3,328, worst nine.
The pulse alone and signed-weight control also fit six. Both worst
depths meet their respective counting lower bounds. Five phase
contacts give at most 4^4 = 256 records and eight signs give 256.

Now apply the pulse after a reflection. For total weight four, a
reflected signal with an external pulse gives exactly

    -4 c + b = 4 (4-c) + b   modulo 16.

The ordinary device on the opposite map returns this very signal.
Every one of the 384 whole-atlas paths and all 1,536 solved appearances
after openings returned the opposite map. On the fresh networks,
1,536 answers were wrong, 591 refused and 343 were correct. Independent
per-contact rotations chosen to cancel the signal caused all 2,470
fresh paths to refuse. The ideal-frame score cannot certify a sensor
with unknown operation order.

## What remains unknowable under these rules?

The separate [post-score audit](diagnosis63.py) re-enumerated all
sparse worlds independently, checking 6,845,760 subsets for the fresh
panels and 1,066,496 for development. It verified the exact same
residual families. With a fixed first contact, every subsequent
answer is equivalent to a residue difference. For each unsolved
case within capacity and without a full-deck alias, it searched these
four-way partitions over every possible reference until success or
exhaustion. Repeating an earlier question cannot split a branch.

* Fresh misses divide into 19 over capacity and four search failures.
  The audit found legal trees for all four, testing 81 anchors and
  22,805 splits. The finite optimum is 77. The frozen result stays 73.
* The six unsolved port families all have 64 worlds. None has a
  four-contact tree under the learned law on its deck. This required
  384 anchors and 4,882,560 splits.
* The ten-question subset of the 20-site cases left four over capacity,
  19 further aliases, seven other impossible menus and one search miss.
  This stress test reused worlds. The parity-silent control failed for
  every arm in all 48 cases. Each chosen difference had Hamming weight
  one, so pruning removed every question touching it. This control
  tests complete loss of access and cannot isolate the effect of parity.

## Carrier and formal scope

The acquired byte 0x12 sits in the eight inherited EIGEN_BUDDY weight
groups. Its reversible exponent shifts changed 144 weights. Forty-eight
scalar reads recovered 0x12334446, 0x9b66, 0xee and 0x12 together. The
sweep of all 256 additional byte values used 45,056 changes, 10,752
reads and 13,312 control reads after inherited calibration. All 260,096
protected outputs and the projected image survived, and inverse writes
restored the parent exactly. Reversing the reading reference retained
all scale words and failed every joint decode. Commuting controls
also failed every joint decode. This is reversible program storage on
an isolated image. The weight update mechanism was engineered.

[FormalGen checks](formal63.py) lock six [Lean statements](Reference.lean)
and reject seven statement mutations. The kernel checks the odd pulse
injection, an even counterexample, complement symmetry, two-tick gap,
external-pulse identity and the condition on two total gains. These
are discrete arithmetic results. Trees, code, numerical noise and
carrier behavior have separate executable checks. The certificate is
`67559a7e560c7c24261614ec9745ab91969f4a7155caff1e0ef7142065cf38fd`.

Run with the repository Python, Lean 4.35 and managed disk scratch
from this directory. Cold replay reproduced all eight packets. Main
replay took 132 seconds wall time on this shared host, including the
full sweep. The independent diagnostic replay took 34 seconds.

```bash
python -B run63.py check
python -B diagnosis63.py check
python -B formal63.py
```

## Next question

Can the Compass tell a reflected world from a reflected instrument?
With constant total gain, no number of extra phase queries of this kind
breaks the exhibited twin. The last Lean statement identifies the
condition under which that particular equality breaks. Give induction
only competing frame hypotheses, a general action grammar and costs.
Withhold this derivation and all evaluation maps. Test whether the
learner invents a calibration experiment, detects when calibration
is impossible, and abstains instead of confidently naming the twin.
It must retain earlier clean performance. Compare against a fixed
calibration question, a single sign and the cheapest feasible strategy.

carrier: catalytic_tape
geometry: compare anonymous readings in a frame built from earlier contacts
tape-native loop: install an acquired law, interrogate the changed image, undo its action and compare bytes
repro: python -B run63.py check
hardware dependency: none
