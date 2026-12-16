# Reader 77 · The question hiding inside a refusal

FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B run77.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register

**The Compass discovered a useful weaker question on 12 of the 24
refusals from [Reader 76](../discovering_the_reset/REPORT.md).**
It kept the original question where it worked, distinguished agreement
from disagreement where the source could remain hidden, and spent
nothing where no stable distinction was possible in the supplied game.
I did not supply the grouping. The original implementation of its new
question failed 38 trials. A second, separately sealed experiment found
a reliable way to ask that same question.

## Back on the original problem

Let P and Q be two predictions. The reader can send the corresponding
commands without seeing their effects by name. Its old job was to
distinguish three situations on every trial.

* P and Q differ and the first source is active.
* P and Q differ and the second source is active.
* P and Q agree.

The [return protocol](return.md) at `307764c78` gave the frozen
learner all 72 pairs of previously inferred laws. No past refusal
flags were passed. Internally a clock simulator constructed possible
equality records. The rule received shuffled disjointness masks. It
grouped the three anonymous cases and the planner chose the most
informative grouping it could realize, then the fewest readings and
edits. Each choice was [sealed](return_questions77.json) before scoring.

| Prior cases | Answer chosen | Readings per trial | Initial trials | Errors |
|---|---|---:|---:|---:|
| 48 solved | All three answers | 3 | 62,208 | 0 |
| 12 refused, reversed counts | Do P and Q agree? | 2 | 8,640 | 38 |
| 12 refused, common divisor | One constant | 0 | 12,096 | 0 |

The 12 constant plans earn zero. A constant cannot mislabel its
own token. In the middle row 6,198 trials had different predictions
and 2,442 had equal predictions. The [original score](return_scores77.json)
includes every miss, concentrated on six of the 12 instruments.
The question was optimal on the supplied clock game in all 72 cases.
The chosen experiments did not all transfer.

The independent cost was 203,904 responses over 82,944 trials, or
248,832 if every trial must consume the original triple. The reduced
charge assumes a command may be prepared without observing the initial
response. It saves one reading per comparison and three per refusal.
Of 1,728 button draws, 28 overlapped earlier streams and seven repeated
within the new one. After removing both kinds, 81,054 trials remain,
8,352 on the new question. Both sources and all initial command settings
were exercised with a fresh injective naming per trial. The planner
considered 1,496,144 observation choices across the 72 cases, with
only eight distinct three-node relations evaluated by the rule.
The search uses one representative per additive effect on clocks.

### Why knowing less can be optimal

On eight reversed pairs, each port's multiplicities in the two laws
sum to five. On four they sum to seven. Work on the corresponding
clock. When P is 1 and Q is −1, every possible follow-up output of
the second mechanism is the negative of the first. The initial
responses are negatives too. Anonymous equality records agree
throughout, even if the next move depends on the previous comparisons.
The two source-specific answers must merge. The third can survive.

On eight other refusals, all counts vanish modulo two. On four they
vanish modulo three. Every follow-up then produces zero on that clock.
The three cases (0,1) on source one, (1,0) on source two, and (0,0)
all give the identical all-zero record. No finer always-correct
question survives. This argument uses Reader 76's calibration game
allowing arbitrary prediction pairs. A narrower physical menu could
exclude a witness. A particular result can still sometimes rule out
a source, as in [the earlier one-sided study](../discovering_the_reset/contrast.md).

## The invariant the successful experiments used

Write the relative command as D = P Q⁻¹. Send it down one port
alone, then another alone. If the active mechanism uses those ports
n and n+1 times, the readings encode Dⁿ and Dⁿ⁺¹, in either order.

**Dⁿ = Dⁿ⁺¹ exactly when D is the identity, exactly when P = Q.**

The exponent, its order and the source can stay unknown. This
works for noncommuting groups. The relative command also stays
fixed when both predictions are multiplied on the right by the
same element. What matters here is a gap of one in both possible
laws. On counts (2,3) and (3,2) the gap flips sign. A shared reset
would demand 2a+3b = 3a+2b = 1, impossible over the integers.
The weaker experiment works precisely because equal readings are
insensitive to that flip. Within this two-power construction the
unit gap is necessary across *all* groups. A zero gap always agrees,
and for a larger gap a nonidentity generator of a cyclic group of
that order gives false agreement.

[Gap.lean](Gap.lean) proves cancellation, invariance under the
common shift and the adjacent-power test for arbitrary groups with
injective labels. I inferred the direct construction from the
selected experiments. Searching for the first pair of ports with
unit gaps in both laws reproduced all 12 selected plans with **13
port-pair checks**. The earlier search considered 199,704 observation
choices on these cases. The two figures have different units.
The direct rule is specialized to this question and has no claim
to solve every other grouping.

## What corrected the 38 misses

The original planner took the first realization passing four clocks.
A clock forgets order. For example, on case 60 it sent P through one
port and then mixed Q with P and inverse Q across two ports. Those
programs looked right under addition. The order of their products
mattered in deployment.

I initiated a [separate repair](repair.md) at `7e6b0e6e1` after
seeing the failures. Each of the 12 questions had 14 tied realizations
in the inherited catalogue, all costing two readings and four edits.
I supplied five ways of ordering them. The learner ranked those
preferences by errors on permutations of three objects on the other
eight cases, holding out each count family of four. Each training
fold used 8 × 14 × 72 = 8,064 simulated evaluations with reuse across
preferences. A separate comparator selected directly on each case's
own small permutation table.

| Plan selector | Replay errors out of 8,640 | S₄ errors out of 13,824 | B₄ errors out of 3,538,944 |
|---|---:|---:|---:|
| Original first | 38 | 696 | 27,264 |
| Last | 4 | 144 | 6,912 |
| First best on own S₃ table | 10 | 216 | 10,368 |
| Preference learned on other families | 0 | 0 | 0 |
| Longest, shortest, or balanced individually | 0 | 0 | 0 |

I expected short expressions to help. All three preferences tied
in all folds. The fixed tie order selected *longest*, which agreed
with balanced in these cases. It generated the adjacent-power plans.
The learner never received the unit-gap test. There is no unique
winning preference and no measured gain over a fixed good preference.
The [selected plans](repair_questions77.json) and [scores](repair_scores77.json)
keep this distinct from the original run. Replay reused the failures.
The group tests cover all signal pairs in both source orientations,
including combinations a particular button menu may never reach.

### A trap in the tesseract test

I then checked all 168 ties. Cyclically reduce the difference between
the output words for the two readings, cancelling adjacent inverses
and matching inverse ends. End cancellation removes a conjugation,
which preserves whether a product is the identity. If one P and one
Q of opposite signs remain under each law, the equality test works
in any group. This sufficient test marked 48 plans. All 48 passed.
The remaining 120 have explicit counterexamples.

| First failure in the audit | Plans |
|---|---:|
| Permutations of three objects | 78 |
| Permutations of four objects, also failing on signed axes | 18 |
| Permutations of five objects after passing S₄ and B₄ | 24 |
| Passed every group and the word test | 48 |

Even all 384 tesseract symmetries miss 24 defects exposed by a group
of size 120. The [post-hoc audit](invariant77.py) compresses 14,400
pairs in S₅ to 161 simultaneous conjugation orbits. The 29 different
failure sets have 14 maximal members. Eight pairs catch every bad
plan, using both source sides per pair. All 3,432 seven-member
subsets of the maximal sets fail. A second [direct permutation
implementation](crosscheck77.py) rebuilt the entire 14,400 × 168
table and confirmed the optimum without the orbit reduction.
The [eight examples](invariant77.json) are a regression panel for
this fixed catalogue. The five-object group was chosen after examining
the other groups and had been used for earlier product calibration.
It is a falsifier here, not an independent novelty claim.

## How the Compass learned to change a question

The primary [protocol](protocol.md) was frozen at `d15710d03`.
Two startup fixes preloaded the inherited tensor backend before
the deep reader imports at `1f4f385ea` and `1d32db499`. Both failed
launches stopped before training. A question gives each possible world
an answer token **before** seeing the actual reading. The answer must
be correct for every allowed reading from that world. I chose the
outer objective of retaining as many later pairwise decisions as
possible. If two worlds have different tokens, the answer alone
distinguishes them when later promised one of those two.

The [isolated learner](ask77.py) tried 384 local rules on 36 small
binary practice problems. I supplied one name per identity, an
affine test on separation counts, a two-input bit operation, union
of messages and a choice between one round or iteration to stability.
There were 214 safe rules. One attained 223 retained distinctions,
ahead of 198. The [winning program](policy77.holo) was (2,1,8,1).
For f arbitrary replacements it sends its current names to neighbors
separated by at most 2f settings, repeating to stability. No desired
partition or graph-search output was given to it.

Why it works follows from a chain. If two possible identities share
a reading, their stable answers must be equal. If A overlaps B and B
overlaps C, the answer for A must equal that for C, even if A and C
have no common reading. Conversely, each reading can be decoded to
the entire connected component of its compatible identities. This
is the most informative stable question. [Question.lean](Question.lean)
proves both directions for arbitrary observation relations. With
independent settings, each side can excuse f disjoint discrepancies.
A common reading exists exactly when the total is at most 2f.

### Primary results

The [questions](questions77.holo) were sealed before the [scores](scores77.holo).
There were 18 banks of 12 inherited laws across signed permutations,
clock 11 and permutations of four objects. All four fault budgets
reused each bank. These 72 panels are correlated. There were 1,179
calibration attempts. I supplied the minimum-subset search. It
examined 90,136 subsets on the primary order. The relabeling audit
repeated that search.

| Replacements | Full | Useful weaker | Constant | Retained of 1,188 | Settings used |
|---|---:|---:|---:|---:|---:|
| 0 | 4 | 14 | 0 | 1,131 | 115 |
| 1 | 0 | 16 | 2 | 611 | 131 |
| 2 | 0 | 1 | 17 | 44 | 12 |
| 3 | 0 | 0 | 18 | 0 | 0 |
| All | 4 | 31 | 37 | 1,786 | 258 |

Each of 68 refusals of exact identity had a concrete shared reading
for two identities on the full bank. The retained questions achieved
the independent upper bound with a minimum number of settings and
survived permutation of identities. All 1,680 distinct projected
records across 76,992 world/error events decoded correctly. A
full-identification-or-nothing policy retained 264 of 4,752 decisions.
A single round of propagation gave unsafe questions on 39 panels
and scored 1,309 after invalidating those panels. Shuffling the same
class sizes was unsafe on all 31 useful weakenings. Greedy deletion
used 271 settings, 13 more than exact selection. The example at
zero-based panel 5 used five settings to isolate one identity from
eleven. Of 45 individually distinguishable pairs there, only 11
could survive in one stable answer.

The twelve designed interval challenges also reached the bound.
At 4, 12, 64 and 128 identities, each instrument alone formed one
overlap chain and carried no stable distinction. Together they
distinguished every identity under one replacement. The longest
chain took 128 rounds including the stopping check. Compressing to
separate final answers before combining destroys information.

## Anonymous wave transfer

The same program received only shuffled separation masks from
[Study 275](../../automorphic_instruments/one_digit/STUDY275.md).
The original task and meanings were hidden from the receiver.
The instruments, including the two added settings, came from that
study. The analyst knew the archive and earlier results. The new goal
was the finest stable question among all 76 singles and 2,850 sums.
[Wave code](waves77.py) was frozen at `9ff869bcb`. The [questions](wave_questions77.json)
preceded the [grade](wave_scores77.json). The table uses a
conservative envelope and a separately computed inner core of
guaranteed available readings. The two questions differ.

| Box model | Settings | Stable answers | Unique identities | Sums directly overlapping a single | Sums bound to a single by a chain |
|---|---:|---:|---:|---:|---:|
| Outer | 6 | 2,713 | 2,582 | 11 | 40 |
| Core | 6 | 2,714 | 2,584 | 11 | 40 |
| Outer | 8 | 2,911 | 2,897 | 0 | 0 |
| Core | 8 | 2,913 | 2,901 | 0 | 0 |

The six-setting result does not change the original 11 direct
ambiguities. A stable label is more demanding than a case-specific
exclusion. At eight settings the learner isolated all 76 singles
without being told which entries were singles. The 29 unresolved
entries under the outer model are all sums. Numbering the catalogue
from one, 2+12 and 3+12 differ on three settings. Both can share a
reading with 4+12. All three require one answer. Neither box model
is an exact model of a physical source. Changing relative gain or
allowing correlated settings can change the conclusion. See the
[separate gain study](../../automorphic_instruments/one_digit/STUDY276.md).

### Keep enough information to reopen the question

For a pair already separated by d settings, retain only the
positive part of 2f+1−d. Each extra disjoint setting reduces this
demand by one, down to zero. A zero can never become positive
under independent additions at fixed budget. Two different counts
can be distinguished by some future number of disjoint settings.
This is a pairwise minimality statement for unrestricted extensions,
not a bound on total bytes or a rule for changing calibrations.

In the [post-hoc sparse check](sparse77.py) the outer six-setting
bank left just 236 of 4,279,275 pairs. Of these, 214 needed one more
disagreement and 22 needed two. The first addition touched 236
pairs and left 44. The second touched 44 and left 15. All 280
updates combined recovered the full question, adding 315 unique
identities. Reverse order took 282 checks. Charging one hit per edge
regardless of demand wrongly separated three direct overlaps. With
separate one-fault budgets per block, the two new settings cannot
break any old edge. This is an incremental comparison count after
full calibration. It excludes component reconstruction, storage,
acquisition and the independent all-pairs verification.

## Attribution and replay

The Compass chose a local update, memberships, challenges, settings
and a preference among tied plans. I specified the stability contract,
reward, training language, planning algorithms, repair options and
validation. I predicted the grouping before the return run, derived
the invariants, and generated the regression panel after the results.
The learner did not change its own reward or initiate the repair.
I used the OpenCode Go DeepSeek Flash delegation workflow with four
explorations, four proposals and three fresh reviews. I checked
the proposed reductions against the actual records, corrected the
catalogue count, and used full overlap chains and separate rival
fault allowances. The direct algebra and final tests are my work.

The EIGEN_BUDDY register reopened inherited models and recovered
the four program integers through reversible weight writes. The
main run counted 150 page reads, 6,844 weight queries, 152,400
protected reads and 176 changed bytes, with restoration and parent
checks. Software learned the rule. Later tests read the same program
from the sealed policy. FormalGen checked 11 locked Lean statements
and rejected a statement mutation per slot. These proofs cover
algebra and observation relations. Python selection, numerical
bounds and data generation remain empirical checks.

Run in this directory with the AGS Python environment, managed
disk scratch and Lean 4.35.0. The primary record took 108.77 s and
the clean process replay 99.17 s including startup. Artifacts replayed
byte for byte. The formula studies are deterministic finite tests.

```sh
python -B tests77.py
python -B run77.py check
python -B audit77.py
python -B proof77.py
python -B waves77.py check
python -B sparse77.py
python -B return77.py check
python -B repair77.py check
python -B gap77.py
python -B invariant77.py check
python -B crosscheck77.py
```

**Next question.** Can the Compass invent the small counterexample
that makes it distrust its own simulator before it sees a deployment
failure? Hide the group, the port rule and the eight witnesses.
Charge every diagnostic and require a fresh case where the change
improves the original decision.

carrier: catalytic_tape
geometry: infer a transferable distinction that survives all admitted readings
tape-native loop: reopen inherited pages, encode the learned dynamics, recover them by weight queries and verify restoration
repro: python -B run77.py check
hardware dependency: none
