# Kinship | How the Compass learned which questions to skip

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_kinship.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering shorter sensors and revising relational constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible switches with unbounded stacks, no hardware claim

Research-Gate: diagnostic exact rule induction, counterexample and proof

[Moonshot](GROWTH_TEST.md) · [Freeze](KINSHIP_TEST.md) ·
[Learner](kinship.py) · [Evaluator](audit_kinship.py) ·
[Receipts](kinship_stream.jsonl) · [Proof checks](kinship_proof.py)

**Verdict.** One learner discovered the three-command measurement from
[Rotor](rotor.md), recognized that its first constraints were inconsistent,
relearned on its own signal and handled the remaining twelve devices
without requesting another lesson. It recovered the exact command law on
each. Sensor search accounted for a small part of the savings. Reasoning
about relationships between three commands accounted for much more.

Protocol 7b13fd3d4, sealed code 3d315f17f. Replay here with

    python3 -B audit_kinship.py check
    python3 -B kinship_proof.py

The first replays fourteen deterministic receipts byte for byte. The second
checks the totals, logical characterization, silent failure and two new
verification words. FormalGen skipped this payload. Proofs below are
mathematical arguments with executable checks.

## What the learner did

The old Rotor learner supplied the first slow calibration. The new learner
classified each ordered pair by the outcome of delaying the first letter
past the second in both directions. Here * means a changed name, = a
preserved name and - no single name works. The learner generated short
words and found these fingerprints from the scalar readings.

| h(aba) | h(bab) | Role of (a,b) |
|---:|---:|---|
| 1 | 1 | == |
| 1 | 3 | *- |
| 3 | 1 | -* |
| 3 | 3 | -- |

For *- it picked bac out of six permutations. Height one identifies the
replacement c, height three rejects it. This is exactly the experiment I
had derived manually. The learner also retained the pair roles encountered
in every ordered triple. No explicit ancestry or path operation was
available to its planner.

The first device supported nine patterns. After just ten readings on the
second, the inferred relationship between 5 and 4 had no remaining value.
Both 5 to 3 and 3 to 4 were assigned --. The first was real. The second
was an incorrect deduction from the old restrictions. The contradiction
was inside the model. It did not locate which premise was false.

Without consulting job outcomes or the answer key the learner spent its
second lesson. Its accumulated library now had 23 patterns. The first
model with repair disabled abstained on the same conflict. The revised
model deduced 18,188 of 21,531 unordered roles on the next twelve devices
without querying the pair directly. It stored the new constraints between
devices and discarded local button names. All 43,716 table cells in that
transfer set agreed with the independent address oracle. All 28 jobs
including the two lesson devices had minimum length and preserved the
effect on their sampled backgrounds. Universal correctness conditional
on a correct table follows from the [normal form proof](rotor.md).

**Autonomy accounting.** One internal contradiction caused a verified
change of the learner's memory. The choice of measurements and queries
was its own within a supplied grammar. I supplied the role representation,
template limits, example mining, propagation strategy, generic contradiction
handler, previous teacher and compiler. The new code did not invent a
repair strategy or write its own learner. The two-lesson cap is the
experiment budget. No increase in the count of independently invented
successive stages is justified. I changed the program between studies.

## Cost and interventions

All pulse totals for calibration include reverse execution and an exact
restoration check. Output counts one forward deployment per job. Physical
pulses, software computation and verification are distinct costs.

| Devices | Old setup | Learned setup | Direct setup | Raw jobs | Learned output |
|---|---:|---:|---:|---:|---:|
| First two | 2,536 | 14,376 | 408 | 17,664 | 3,794 |
| Three of size 23 | 15,154 | 2,922 | 2,352 | 26,496 | 2,180 |
| Three of size 47 | 75,898 | 8,082 | 6,066 | 26,496 | 1,744 |
| Three of size 95 | 310,450 | 21,258 | 15,918 | 26,496 | 2,432 |
| Three mixed forests of size 53 | 85,414 | 9,594 | 3,918 | 26,496 | 8,500 |
| Total | 489,452 | 56,232 | 28,662 | 123,648 | 18,650 |

The learner paid 9,402 reads and 173,596 setup fork visits. The old method
paid 65,699 and 1,574,880. The supplied recursive control paid 4,777 and
96,516 and beat the new procedure on every device. It knew the geometry,
leaf sizes and forest membership, recovered the shape and matched all
changed entries. The control does not separately emit the full dense table.
Raw execution took 123,648 pulses. Adjacent cancellation alone used 114,854.
Including both lessons the new total was 74,882, saving 34.8% against
adjacent and 39.4% against raw. It beat both on 13 of 14 devices.
The second device cost 16,342 versus 8,832 raw. The first large device
saved just 64 pulses against adjacent. No universal payback claim.

On the last twelve devices, every removal preserved the correct tables.
These are separate comparisons with the intact policy. The effects overlap.

| Intervention | Setup pulses | Increase |
|---|---:|---:|
| Intact | 41,856 | 0 |
| Remove triangle propagation and its pivot scoring | 262,746 | 220,890 |
| Use first unresolved pivot | 61,218 | 19,362 |
| Remove simultaneous image relation preservation | 63,414 | 21,558 |
| Return to four-pulse name checks | 43,314 | 1,458 |

The plain pivot saved six pulses on device 2. The four-pulse alternative
used the same number of readings as the intact model. Both controls used
the revised memory for the other decisions. None of the four changes is
individually necessary for accuracy.

The learner tested 729 images and made 795 final choices by exclusion.
It scored 44,351 candidate pivots and performed 3,236,886 ordered triangle
checks on transfer. The dense table peaks at 9,025 cells. Triangle
verification alone is cubic. Calibration cached 1,900 repeat requests
across all devices. The compiler took 2,134,825 block visits, 515,271
lookups, 125,894 substitutions and up to 2,050 retained letters. Separate
job verification used 778,904 pulses, 2,521,084 fork visits and 112
restorations. Whole replay across all methods used 16.10 CPU seconds
and 30,360 KiB peak RSS. The recording process reported 420,704 KiB peak
RSS. The discrepancy is unresolved. No host performance claim.

## Why 23 is sufficient here

For distinct buttons in these forests, *- is strict ancestry, -- means two
different colors at the same leaf and == means independent locations.
Ancestors of one node form a chain. A same-leaf pair has identical
relations to every third name and neither member is an ancestor. Ancestry
is transitive. Enumerating the four roles on the three pairs subject to
only those restrictions leaves exactly the 23 observed ordered patterns.
Equivalently there are six labeled chains, six forks with two possible
relations between the descendants, six single directed edges with an
unrelated third vertex and five partitions with no ancestor edges.

Every actual triangle thus survives learned pruning, at arbitrary depth.
A changed name is in the other half of the same fork, unrelated to the
old name, with equal counts of roles. Flipping that fork twice restores
the name. Flipping it on two descendants preserves their relationship.
Consequently the image filters cannot discard the true answer either.
The chosen short sensors distinguish the remaining candidates by the
Rotor action. Induction over insertions gives exact reconstruction on
arbitrary disjoint unions of complete binary switch components with a
uniform number of colors per component. The guarantee follows from
this external family argument. Internal consistency alone is weaker.

## A confident mistake and a cheaper check

I replayed the first learner on three independently addressed colors
and on a device where only 1 and 2 share a stack. Single-color leaves
are allowed for this counterexample. The transcripts were identical.
Both assignments 1 to 0 and 2 to 0 were independent. The nine-pattern
library forced 1 and 2 to share a stack. All six ordered consistency
checks passed. It retained 1212 as four commands even where the minimum
was zero. After the second lesson both devices were classified correctly.
This is a post-run counterexample, outside the sealed panel.

Here is a way to certify an entire proposed partition in a **switch-free**
forest of stacks, with no assumptions about the number of colors. I derived
it after the experiment. The learner has not discovered it.

1. For every proposed block of size at least two, choose an anchor a and
   write a b a c a ... a with each other member once between anchors.
   Concatenate the blocks. Demand full height. Every pulse must push.
   If a member lives elsewhere, its surrounding anchors cannot both push.
   Conversely, when every block is internally correct each block pushes
   freely, even if two proposed blocks occupy the same stack, since the
   blocks have no common symbol.
2. List one representative per block, then repeat that list without its
   final element. Demand height one. A stack with one repeated representative
   empties. The final representative occurs once. Any shared stack with two
   or more representatives receives a sequence with no adjacent repeats,
   even across the join. Its height rules out a total of one.

For n names and k proposed blocks this costs at most 2n+k-1 forward
pulses plus restoration. The checker agreed on all 44,167 ordered pairs
of actual and proposed partitions for sizes two through six. It ran
88,334 restored probes with 1,114,124 total pulses. This separately
relaxes the four-pulse limit.

There is a sharp special case. Certifying all names independent requires
at least 2n-1 forward pulses even across adaptive queries. On the all-
independent transcript, two names appearing at most once each could
secretly share a stack without changing any reading. Hence at most one
can appear fewer than twice. The second word attains the bound. In
contrast a word of length at most four can expose at most two possible
hidden pairs on this transcript. For a difference one endpoint must
repeat with the other between its occurrences. The small exhaustive
check verifies the bound on all words using up to four names. Thus a
short-probe certificate takes at least half of n choose two readings,
rounded up. The obstruction is partly in the allowed experiment length.

**Next question.** Can the learner challenge an apparently consistent
deduction by designing a longer word that would expose any one of many
possible errors, before being told which error occurred? Close local
pivot tuning. Keep the new long-word check separate from the sealed run.
