# The Compass learned different phase schedules for different worlds

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_loom.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing portable interventions from inferred response factors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim

Research-Gate: diagnostic exact product decomposition, transfer and phase ambiguity

**The two independently initialized learners returned working ordinary
sequences on 16 of 16 fresh rings. Swapping their schedules yielded
0 of 16.** The [previous fixed phase formula](pulse.md) worked on
the eight original-convention rings and missed all eight shifted ones.
Both learners produced a four-step schedule without receiving a period,
phase ramp, cell boundaries, sign pattern or time of first return.

This is transfer inside a finite family. I supplied the linear model,
the phase mixer, the search for independent factors, the compilation
rule, the dimension targets during calibration and a switch to a frozen
transfer test. The Compass chose the measurements, inferred the cuts
and coefficients, revised its schedules and isolated ordinary witnesses.
It never saw the hidden alphabet of factors. The separate analysis
below explains the schedules after the run. The learner did not derive
that explanation or change its own compilation rule.

[Goal](GROWTH_TEST.md) · [Protocol](LOOM_TEST.md) 242398248 ·
[Learner](loom.py) and [grader](audit_loom.py) 24a247950 ·
[Ledger](loom_stream.jsonl) · [Post-score identities](loom_identity.py)

```sh
python3 -B audit_loom.py check
python3 -B loom_identity.py check
```

## What the learner acquired

Each calibration device joined two unknown cells. The first complete
lap produced a response tensor whose entries were returns on ordinary
words of that length. The learner fit its model from scalar observations
using [Pulse](pulse.md). It then found the shortest positive return
length by propagating independent reachable columns one step at a time.
A linear output vanishes on a span exactly when it vanishes on the
basis. In dimension n a shortest positive return, if any, occurs by n
since the span generated from the first-step images stabilizes by then.

For a cut after position j, pair a basis of reachable columns at j
with a basis of output rows propagated backward through the remaining
slots. This pairing has the rank of the entire prefix versus suffix
table because the omitted columns and rows are linear combinations
of those retained. Rank one means the table is an outer product.
Multiple rank-one cuts split recursively since multiplication by a
nonzero outside factor preserves the remaining cut ranks. Fixing
everything else to a successful word therefore recovers each piece
up to a scalar. The learner enumerates pieces only through width five.
In the device construction the internal rank at step j of a width k
cell is the binomial coefficient k choose j. Different consumed subsets
have disjoint possible completions. The grader checked every cut and
all 44 recovered factors including repeats.

For each new row of phase weights the learner tried the 64 normalized
possibilities in fixed order until no known piece ending there vanished.
The longest piece minus one rows suffice to determine the next decision.
When that suffix repeats, the intervening rows form a cycle. Rechecking
all offsets proves that any concatenation of the stored factors with
nonzero overall scale will return a signal at its full length. The
argument needs a single product, with no additive cancellation between
products. Greedy extension can get stuck even if another cycle exists.

| Calibration history | Original convention | Shifted convention |
|---|---:|---:|
| Models independently verified for every continuation | 11/11 | 11/11 |
| First scheduled probe hit at one lap | 7/11 | 8/11 |
| Encounters needing fallback | 1, 2, 5, 6 | 1, 3, 6 |
| First update covering all eleven laws at every offset | 8 | 6 |
| Distinct factors known then | 9 | 9 |
| Physical rank additions | 83 | 83 |
| Longest verified parent dependency inside one device | 2 | 2 |
| Stored mixtures exposing later errors | 44 | 43 |

On each of the seven misses a random fallback exposed an error.
One took two laps. The revised schedule subsequently passed that
device's one-lap test in the algebraic audit. Each stream had its
own persistent memory. All seven recoveries used the same supplied
fallback. Across the two streams 166 physical additions and seven
repairs give no count of independently invented learning strategies.

## The invariant behind the two schedules

Letters are ordered 0,1,2,3. The symbols +, i, −, j mean 1, i, −1, −i.
Read each string as one row applied to the four actions.

| Convention | Learned cycle | Effective step exponents modulo four |
|---|---|---|
| Original | `+-ji ++++ +-ij ++--` | 0, 2, 1, 3 |
| Shifted | `++-i ++++ ++-j +++-` | 0, 1, 2, 3 |

Let e(t,a) encode the chosen coefficient as i to that power. The
device multiplies letter a in local slot j by i raised to j times
d(a). The hidden d was (0,0,0,0) or (0,1,0,0). Across every step,
including wraparound, both learned cycles make

    e(t+1,a) − e(t,a) + d(a) − d(0)   mod 4

a fixed permutation of the four residues. Thus every cell sees
distinct geometric progressions in its columns. Its alternating return
is a Vandermonde determinant times nonzero column and row factors.
The unequal raw schedules recover the same underlying separation rule.

**A single fixed full-phase schedule cannot protect both conventions
at all offsets.** Every two-letter cell requires the corresponding two
effective increments to differ. Four distinct residues sum to 2 modulo
four. The shift changes the sum by one. The two sets of six safe
normalized increments are disjoint. This is a worst-case statement,
not a lower bound for the specific 16 sampled rings.

A constant increment is sufficient and stronger than necessary.
After absorbing d into the rows and normalizing the first column, the
post-score check enumerated all 64 increments. Six protect every pair.
Of their 36 ordered successions, 30 also protect every triple, exactly
those that do not undo the preceding increment. All 150 triples of
increments obeying these constraints protect the four-letter cell.
This finite list exhausts the possible local windows because the first
row can be divided out column by column. For example, the cycle
`++++ +i-j +-ii +ij-` works in the original convention with changing
increments. In a separate impossibility control, four conflicting
two-letter twists partitioned all 4,096 ordered row pairs into four
sets of 1,024 failures. No universal full-row pair survives.

## What the learner overlooked

The following counts evaluate historical schedules offline on the
first lap of the eight future devices in each stream. They never
entered training. Only the final schedules ran against the held-out
sensors.

| After encounter | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 0 | 0 | 0 | 0 | 0 | 2 | 5 | 8 | 8 | 8 | 8 |
| Shifted | 0 | 0 | 4 | 7 | 3 | 8 | 8 | 8 | 8 | 8 | 8 |

Between shifted encounters four and five the cycle simply started
one step later. The sole unprotected letter pair 03 now cancelled at
offsets 0 and 3 instead of 1 and 4. That explains every first-lap
miss at both checkpoints. All learned constraints still passed.

**The missing interaction was already measurable inside the second
model.** Fix the last slot of its 013 factor to letter 1. The only
survivors 031 and 301 have coefficients −i and i after normalization
of the full factor. The resulting two-slot response is exactly the
later 03 law up to scale. The compiler remembered whole factors.
It waited until encounter six to enforce this one on its own.

An even simpler explanation is possible with a strong family prior.
Assume alternating cells with a common unknown twist. Adjacent swaps
of letters a,b give a coefficient ratio of
−(i^(d(a)−d(b))). The differences determine the twist
up to a common phase when the graph of observed letter pairs connects.
Enumerating the 64 normalized twists leaves one after just two devices
in each stream. A specialist given this prior could calculate a safe
ramp then. This is a deduction, with no measured cost advantage. The
general compiler received no such rule. The next question is whether
the learner can propose and test restrictions of its own factors
without assuming that every restricted response will recur as a device.

## Costs, recovery and verification

All fresh learners were frozen. Fresh rings contained 8 to 29 cells,
20 to 83 slots and 48 to 207 hidden states. The learner scanned lengths
2 through 128 with at most one initial probe per length and specialized
the first hit using the previous multilinear procedure. Every live
success was at the first full lap and was checked as an ordinary
sequence. The two streams reuse the random control seed by holdout
index. These are finite observations without a population estimate.

| Stage or arm | Solved | Reads | Mixed | Applications | Vector adds | Weight products |
|---|---:|---:|---:|---:|---:|---:|
| Calibration | 22/22 | 7,385 | 759 | 97,484 | 13,344 | 17,792 |
| Live transfer | 16/16 | 2,517 | 2,455 | 653,842 | 413,154 | 550,872 |
| Live including calibration | 16/16 | 9,902 | 3,214 | 751,326 | 426,498 | 568,664 |
| Fixed ramp | 8/16 | 2,262 | 2,232 | 847,786 | 598,128 | 797,504 |
| Independent phases | 0/16 | 2,032 | 2,032 | 1,056,640 | 792,480 | 1,056,640 |
| Equal weights | 0/16 | 2,032 | 2,032 | 1,056,640 | 792,480 | 1,056,640 |
| Swapped cycles, marginal | 0/16 | 2,032 | 2,032 | 1,056,640 | 792,480 | 1,056,640 |
| Direct random ordinary | 0/16 | 2,032 | 0 | 264,160 | 0 | 0 |

Swapping reuses both calibration streams. Counts include state
restoration by replay. A mixed slot incurs eight action applications,
six vector additions and eight weights. Reported observations used up
to 56 magnitude bits per component. The compiler made 4,351 factor
evaluations. Separate verification covered all model images, 166
reported growth events, 110 mixed isolations and 3,088 individual
lap determinants across the transfer arms. Non-lap returns had to
vanish. Acquisition, fitting, compilation, all controls and grading
together took 8.51 s elapsed and 8.50 s CPU with 420,704 KiB peak RSS.
Byte-identical replay took 8.25 s elapsed and CPU with 62,480 KiB peak
RSS. No per-arm timing or hardware claim.

Before the first record was written a grader assertion compared a
printed number with an exact complex number. A diagnostic repeated
the first calibration device, then I corrected the comparison to use
exact values on both sides and sealed the source again. The schedule,
seeds, learner and protocol were unchanged. Costs above cover the
complete scored run. The aborted grade and debugging were extra.
