# The Compass had enough evidence halfway through

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_relay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering reusable interventions through conditional measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite exact linear software devices, no hardware claim

Research-Gate: diagnostic exact conditional closure, failed attribution and latent phase proof

**One persistent learner solved 27 of 48 unfamiliar devices.** It had no
dimension labels or training boundary. On the 27 successes it correctly
classified 1,681 untried programs. Simply replaying recent hits solved
25 devices for fewer than half as many readings. The most important
finding came after scoring. By encounter 24 the first-pass measurements
already identified four hidden phase conventions under a shared
difference model. The online learner missed six subsequent devices.

I supplied the multiplicative family of 64 programs, the four attempts
per encounter, the rule for opening and moving a two-slot window, the
isolation and portfolio algorithms. The learner acquired its words,
constructed further experiments from their successes, recovered
constraints and chose programs for the next device. I derived the
shared difference model after scoring. It was never used online.

[Persistent goal](GROWTH_TEST.md) · [Frozen plan](RELAY_TEST.md) a91779d45 ·
[Learner](relay.py) and [audit](audit_relay.py) cbe68df39 ·
[Ledger](relay_stream.jsonl) · [Attribution](relay_credit.py) ·
[Phase inference](relay_frames.py)

```sh
python3 -B audit_relay.py check
python3 -B relay_credit.py check
python3 -B relay_frames.py check
```

## What one ordinary return tells us

Use the [Loom](loom.md) actuator and scalar sensor. Each full phase
program p has four fourth-root entries, the first fixed to one.
At slot t it applies the row p to the componentwise power t, starting
at zero. The external task is to return an ordinary sequence that works.
The Compass tries up to four programs, scanning lengths 2 through 64.
After the first nonzero signal it fixes one slot at a time by linearity
until it has an ordinary word. All such words were independently checked.
The same loop runs from encounter 1 through 48, without regime labels.

For each adjacent pair in that word, measure its entire 4 by 4 response
table with everything else fixed. An alternate success opens another
window one slot farther right on the new word. Each table rules out a
program if the contraction with some normalized starting row u and
the following row u times p vanishes. Keep all remaining possibilities.
Before each encounter choose programs greedily covering the most still
uncovered records, then fill free slots by a seeded shuffle. A fresh
miss by itself adds no record. This makes the initial cold period costly.

### Why the conditional test is exact here

A cell emits all permutations of its distinct letters with alternating
sign and gain i^(j d(a)) for letter a in local position j. A complete
lap is a serial product of cells. Let q(a) = p(a) i^d(a). The gain of
a cell starting anywhere is its Vandermonde determinant in q times
nonzero column factors. A program therefore succeeds exactly when q
separates all letter pairs within each cell. Additional laps cannot
repair a cancelled first lap.

In an ordinary witness every cell is a permutation. A window across
a cell boundary has only one successful filling. A window inside a
cell has two, ab and ba. Their coefficient ratio is −(i^(d(a)−d(b))).
Both contractions include the common nonzero factor u(a)u(b), so
that window excludes exactly q(a) = q(b). Starting from any position,
each successful swap carries its left letter one position farther
right. Reopening the next window eventually compares it to every
later letter in its cell. Starting at every position therefore tests
all necessary and sufficient inequalities. This argument applies to
any ordered concatenation of these cells, given a witness and enough
budget to finish the windows. The device generator, sign rule and
proof are outside the learner.

The grader checked 3,072 program memberships by hidden determinants
and checked every physical read. All 27 recovered sets agreed exactly,
including 399 untried successes among the 1,681 untried cases. On
the same witnesses the first pass alone admitted 63 false positives
across eight encounters. No live table queue capped. The longest
measured chain of windows had four tables including its first window.
A final boundary window can contribute depth without information.

## What actually transferred

On encounter 23 the ordinary word 01323 yielded an alternate 10323.
Opening its next window exposed 03 versus 30. That comparison removed
nine false possibilities, including one previously observed failure.
The next encounter used +++−, which had failed on device 11. No program
that had succeeded before encounter 24 would work there.

With all other stored records held fixed, removing record 15 or 23
individually loses 24. Removing 24 loses 42. This gives a longest
three-encounter chain. A separate chronological replay withholds one
record at acquisition and allows all later decisions and memories to
diverge. Inside the proved family this replay is exact because after
any hit the same complete set is recovered irrespective of witness.
Withholding 23 loses 24, 25, 29 and 42. Withholding 24 loses 42.
Withholding 15 instead gains 22 and loses nothing. The path through
23, 24 and 42 survives both definitions. Device 39 also depends on
the mix of past records but was solved by a random filler, so a change
of filler can count as dependence. None of these tests counts new
learning algorithms.

**The two extra wins cannot be attributed to recursive measurements.**
The frozen first-pass control discarded its tentative set on one
conflict and kept just the winner. In a post-score sufficiency check,
discarding only observed failures from each first pass reproduced
all four planned programs in order on all 48 encounters. The extra
windows used 3,756 reads and 186,744 applications. The weaker memory
retained 62 false possibilities, but no choice changed. Stop local
tuning of recursive measurement depth on this panel.

## The stronger deduction from the same data

I tested whether a two-term table's ratio exponent could be written

    e(a,b) = c + d(a) − d(b)  modulo four

with a shared c and a convention-specific set of letter potentials d.
This is a structural assumption. A triangle eliminates the potentials
by giving c = e(a,b) + e(b,z) − e(a,z). The first success at encounter
6 already supplied a triangle. Every observed triangle gave c = 2.
With c fixed, the edges in the original witness form a connected path
through each cell. Summing differences on that path supplies all its
missing pair relations without paying for another swap. This explains
why the recursive measurements contain redundant information here.

For each record retain every potential vector consistent with its
tables, fixing d(0) = 0. Find every smallest collection of vectors
explaining all records. The calculation branches on a constrained
record, tries each admissible vector and removes all records it
explains. No labels, device layouts, failure sets, number of conventions
or correct programs enter inference. The separate checker withheld
the labels until after inference and also recovered identical minimum
covers from first-pass tables at every successful prefix.

| Through encounter | Minimum conventions | Minimum explanations | Conventions forced |
|---|---:|---:|---:|
| 6 | 1 | 1 | 1 |
| 15 | 2 | 1 | 2 |
| 20 | 3 | 4 | 2 |
| 23 | 4 | 4 | 3 |
| 24 | 4 | 1 | 4 |

At 24 the unique minimum was 0010, 0330, 0300 and 0310. These match
the four hidden conventions. Under this prior and minimum-cover rule,
any one program separating all four letters for each convention would
cover every later device. Each convention has six such programs.
Their sets are disjoint because the four adjusted exponents must
sum to 2 modulo four and each convention changes that sum differently.
This proves sufficiency of four trials for all future serial products
from these conventions. It does not establish that the learner knew
there were no other conventions or that the future had to reuse them.

The online learner covered past device-specific successes. It never
won with a universal program for 0330. Encounters 26, 27, 36, 37, 41
and 44 failed after the evidence for a complete portfolio was present.
The next test should withhold the difference hypothesis and ask how
the learner can discover and challenge a shared law from comparisons
around a loop. Include a family where the loop value changes.

## Falsifier outside the family

Two length-three response tensors agree on all 32 paid reads, including
the initial mixed hit and the ordinary witness 000. One returns 2 on
000 alone. The other adds 1 on 111 and −i on 222. The extra terms
cancel at the first attempted program ++ii. No adjacent substitution
of 000 reaches either extra word. The learner admits every program for
both. The untried program +−ii gives 2 on the first and zero on the
second. Over arbitrary finite linear devices a paid transcript can
therefore leave the correct program set undecidable.

My initial counterexample used −1 on 222 and failed. The first program
was shuffled, so the device returns differed on one observation.
The grader stopped after writing all 48 stream rows. I retained that
failed construction and added the general correction of dividing each
extra coefficient by its path's initial phase. The full stream prefix
was checked byte for byte on resumption and again on replay. Its Git
blob was cf7fd155b0edb04cafa8412393d37fe7cb071c25 before adding the
control row. The learner, protocol and stream were unchanged.

## Marginal and total costs

| Arm | Solved / 48 | Reads | Follow-up reads after word | Mixed | Applications | Vector adds | Weight products |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recursive | 27 | 16,660 | 8,689 | 7,876 | 2,308,564 | 1,395,042 | 1,860,056 |
| First pass | 25 | 12,403 | 4,344 | 7,971 | 2,128,832 | 1,430,436 | 1,907,248 |
| Recent successes | 25 | 7,996 | 0 | 7,908 | 1,912,012 | 1,417,962 | 1,890,616 |
| Shuffled programs | 17 | 9,883 | 0 | 9,825 | 2,487,748 | 1,856,658 | 2,475,544 |
| Fixed ramp plus shuffle | 15 | 9,845 | 0 | 9,792 | 2,500,292 | 1,870,374 | 2,493,832 |

The live arm spent 7,971 readings solving and the rest investigating.
Of its 27 hits, 22 came from memory-selected programs and five from
fillers. It opened 410 initial and 313 follow-up tables, caching 26
distinct normalized tables with 92,384 contraction checks. Counts
include failed queries and reverse replay of every state transition.
The combined recorded census with grading and the corrected falsifier
took 4.96 s elapsed and 4.95 s CPU, peak RSS 60,480 KiB. Independent
replay took 4.95 s elapsed and 4.94 s CPU, peak RSS 60,788 KiB. These
times exclude the first aborted grade and post-score deductions.
No per-arm timing or hardware claim.
