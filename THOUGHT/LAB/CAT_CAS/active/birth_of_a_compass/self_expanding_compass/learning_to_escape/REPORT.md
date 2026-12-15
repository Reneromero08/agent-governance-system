# Learning when to search deeper and when to move on

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, anonymous row families, verified branch costs, public probes and previous openings
VERIFICATION INPUTS: new error channels, fixed references, all single faults, novel solutions, matched budgets and rollback
CARRIER: catalytic_tape
REPRO: python -B run68.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse equivalent branches and learn how to leave a solved pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections

**Reader 68 solved 314 of 430 fresh games. Reader 67 solved 172 on the
same games.** Both kept the same 127 initial wins. With one extra
attempt, the new program recovered all 45 of its predecessor's repairs
plus 142. The change that mattered most for repairs was searching
more alternatives close to the end of a problem. Remembering the past
mattered most for finding a different opening after a success.

The reader also left the old two-anchor cycles. It found 383 distinct
new opening pairs across 58 walks. Erasing memory reduced this to 51.
A simple rule against revisiting any previous reference matched all
383, down to the same resulting plans. The learned rule can be replaced
by that rule for these walks. The combined coverage and memory test
passed. A stronger claim of superiority over explicit exclusion failed.

## How the instruction changed

The controller first inferred a symmetry from 36 anonymous rows of
readings. It tried permutations of the four answers, required them
to undo themselves and required a constant shift to remain constant.
Two hypotheses preserved the tables. The identity moved no rows.
The other moved all 36 by exchanging 1 and 3 while keeping 0 and 2
fixed. In the complex plane that is conjugation of the four unit
phasors. A bad reference gives a common shift. Conjugation reverses
that shift too.

On every new game the interpreter has to **find the partner of each
row** in the public prediction matrix. It checks the bijection and its
action on errors. With a history unchanged by reflection, a complete
solution under one reply can be reflected into the other. Copy the
action, permute the child slots and relabel the leaves. Only copy
a completed sibling in the same state of the used contacts. Charge
a visit for every node and leaf copied, including abandoned work.

Independent checks covered 37,265,344 shifted entries and rejected 430
deliberately broken tables. With the hooks off, every original planner
output matched exactly. The reflected version of the initial search
alone raised coverage from 127 to 132. In the learned retry, reflection
raised recoveries from 183 to 187. Inspection cost fell from 714,084,056
to 547,069,904 labels, including ranking and the row checks charged to
the individual retry. The full experiment includes other work below.

On 163 small dense games the controller formed 52 repair exercises
and 52 walks. In each of six rounds it evaluated nine candidate bytes
on the same six failures and six starts, then recombined and mutated
the strongest programs. It compared three surviving programs on another
16 failures and 16 starts. In all it tried 34 distinct configurations
out of 255. An isolated process received codes, aggregate results and
costs. No tree, game identifier, winning question or hidden value
entered the optimizer. All three finalists repaired 16 of 16.
They produced 47, 48 and 29 new pairs out of 48.

The student selected byte **255**. Charge a previous visit and an
edited gain heavily. Try three choices at an internal node while
more than three questions remain. At three or fewer, allow up to 81.
The opening has its own limit of twelve. Every parameter hit its
largest supplied value. Setting all five to their maxima by hand
would reproduce this controller. The engineer supplied the memory
statistics, depth switch, available coefficients, score, mutation
process, symmetry grammar and exact simulator. The reader identified
the map, produced its own exercises and selected the weights.

Its [EIGEN_BUDDY image](reader68.holo) replaced instruction 25.
Removing the old instruction changed 160 weights, installing the
new one changed 352. The inverse changed 352 then 160 and restored
the original bytes. Read counts were 62, 36, 62. The other three
words, 1,016 protected readings and projection were unchanged.
The one-byte instruction requires the interpreter. It contains
neither an answer table nor the tree.

## One attempt after failure

The [protocol](protocol.md), engine and image were frozen at
`59d81a661`. The initial planner selects a tree for all possible signed
words given a fixed first triple. Either the reference or a later
reading can be corrupted. Full verification includes identifying
the fault position and displacement. The retry preserves all words,
contact costs, wiring and the first contact. It gets at most
3m(4+3k) steps for m signed messages and k questions after the
reference. A copied leaf also counts. Every accepted policy passes
the separate complex phase replay.

| Family | Games | Initial | New retry | Prior retry | Forward | Pilot | Random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Training-like | 120 | 66 | 52 | 26 | 31 | 51 | 52 |
| Pairs | 72 | 24 | 22 | 14 | 17 | 20 | 19 |
| Sparse | 90 | 23 | 7 | 3 | 4 | 5 | 5 |
| Hard dense | 96 | 2 | 78 | 1 | 1 | 65 | 76 |
| **Ordinary subtotal** | **378** | **115** | **159** | **44** | **53** | **141** | **152** |
| Large | 32 | 4 | 28 | 1 | 2 | 28 | 28 |
| Four-port atlas | 8 | 8 | 0 | 0 | 0 | 0 | 0 |
| Linked | 12 | 0 | 0 | 0 | 0 | 0 | 0 |
| **Total** | **430** | **127** | **187** | **45** | **55** | **169** | **180** |

Every retry column counts additional wins on the same initial
failures. The wider old retry matched forward continuation. The
primary gain holds on the ordinary aggregate. The training-like
family tied random. Many transfer games share underlying structures,
so a row count alone cannot establish generalization.

Of 107 initial timeouts, 97 recovered. Across all 187 recoveries the
first opening tried on the retry worked 181 times. Keeping width
three throughout recovered just 46. The strongest simple competitor
shuffled up to twelve leading choices and used the same depth schedule
and reflection. The learned retry won 19 head to head and lost 12,
a small edge on this panel. The pilot tried three choices then 50
when at most two questions remained. Without the gain penalty we got
185 repairs. Erasing or shuffling the failure history gave 178.
Memory won 25 disputes and lost 16 against erasure. **On hard dense
games the direction reversed. Erasure recovered 85 and memory 78.**
Across ordinary games at least one rival solved 23 that the new
program missed. Selecting retrospectively would be extra information.

The [historical replay](history68.holo) recovered eight of nine
failures from walks in Reader 67. The pilot recovered six and the
old reciprocal retry recovered none. Keep these out of the fresh score.

## What counts as leaving the loop?

Each walk starts by moving the reference to the second opening in
a verified solution. A fresh search then tries to leave via another
base opening. Count an unordered pair once per walk, excluding the
seed. A reversal earns no credit. Each transfer must have a checked
inverse. We rechecked the original backup on 169,850 events.
There were 54 ordinary starts and four atlas starts. Large and linked
gave no eligible starts. All four atlas starts reached eight new
pairs even under the random walk control.

| Control | New pairs | Immediate returns | Full eight | Charged steps |
| --- | ---: | ---: | ---: | ---: |
| Reader 68 | 383 | 0 | 44 | 2,567,014 |
| Erase history | 51 | 361 | 0 | 2,642,292 |
| Shuffle history | 71 | 331 | 0 | 2,627,023 |
| Forbid last reference | 345 | 0 | 30 | 2,568,350 |
| Forbid all visited references | 383 | 0 | 44 | 2,567,014 |
| Random unvisited | 307 | 0 | 30 | 2,468,304 |
| Disable reflection | 365 | 0 | 41 | 2,536,073 |

Reader 68 spent 399,857,344 label inspections on its walks.
The hard exclusion rule produced the same openings and plan hashes
on all 58. Different openings demonstrate flexibility within a game.
They say little about whether the next game will be easier.

## A limit that additional search cannot remove

We froze a [separate challenge](bound.md) at `8bfe09e27` after
the twelve linked failures. Neon's Wave 36A2 on Hormigua's board
suggested screening capacity before planning. We derived a separate
bound for the one-fault model with a paid reference. The constants
from the earlier error-free instrument do not carry over. Nor can
we substitute a purpose-built deck with a different reference gain.

Pick m nonempty candidate words with pairwise disjoint bit supports.
Along a history of zero replies, let d paid contacts include the
reference and leave one final contact. At most 3d incidences can
touch those supports. A word touched at most once permits either
sign. A displacement can cancel its only nonzero absolute reading,
even on the reference. If that reading is already zero modulo four,
use no fault. This also justifies following the zero history before
the final step whenever the average is below two hits per word.

* An untouched word can hide the last contact too. It has both signs
  and its fault still available.
* Otherwise at least 2m − 3d words have exactly one hit. Both signs
  of each remain possible. The last contact has only four replies.

A necessary condition for success is **2m ≤ 3d + 2**. With 15
disjoint singleton supports, ten contacts leave d = 9 and at least
one of these obstructions. At least eleven contacts are necessary.
The screen rejected exactly the 12 linked games out of 430 and no
verified solution. Passing the screen proves no upper bound.

Each linked presentation has 202 nonempty equality patterns on six
handles and two signs per pattern. At eleven contacts the unchanged
base planner solved 11 of the original 12 and 11 of 12 fresh
presentations. All 204,092 reachable events passed, including fault
location. That establishes an exact worst-case minimum of eleven
on 22 fixed menus. None of those wins needed the new retry.
These tests leave the original eight-contact scores unchanged.

### What went wrong on the other two?

[Exhaustive checks](extend68.py) tested 651,248 pair and offset
combinations across the two menus. Replaying the original searches
found the same failures. A physical ambiguity made larger search
budgets unnecessary. Each problematic word has a single active bit.
Its two signs agree except where the bit can receive an odd weight.
At such a contact the disagreement, if present, is a half turn.
Assign the first exceptional triple to the positive sign and the
second, if present, to the negative. Apply a half turn only when
the selected gain reveals a disagreement. Neither world ever needs
two faults because physical triples cannot repeat.

[Direct replay](repair68.py) checked the same response under both
signs for all 118 legal next choices on each menu using the physical
lookup table. Thus an adaptive policy sees the same history and makes
the same next choice. The original menus cannot identify every sign
at **any** allowed depth. This use of one common transcript also
matches the caution about adaptive order in Study 266 on the board.

| Menu | Anchor | Opposite signed rows | Exceptional triples | Reordered triples | Events after repair |
| --- | ---: | --- | --- | --- | ---: |
| 0 | 4 | 354, 355 | 23, 42 | 22 | 9,278 |
| 1000 | 32 | 348, 349 | 23 | 15, 21 | 9,206 |

Reader 66's inherited detector and edit rule swapped the last two
pins of each listed triple. All site sets and both reference triples
stayed fixed. Three exceptional triples are necessary to defeat
the witness. Each edit can add at most one, so these edits are
minimal in number of reordered triples. As a cross-check, of 300
single permutations on each menu, 12 reached three on the first
and zero on the second. This count tests only that one witness.

After the changes both full trees passed on the first attempt in
eleven contacts, with 18,484 events and 148,158 contacts. These
two results concern changed menus. We supplied the decision to
switch to repair and the capacity test. The inherited program chose
the actual edits. No new weights were fit on the linked cases.

## Costs and verification

| Retry alone | Steps including copies | Copies | Label inspections |
| --- | ---: | ---: | ---: |
| Reader 68 | 2,083,156 | 806,058 | 547,069,904 |
| Reciprocal | 2,171,504 | 0 | 716,738,288 |
| Forward | 2,207,820 | 0 | 678,152,208 |
| Pilot | 2,034,965 | 813,021 | 492,083,992 |
| Random | 2,110,586 | 809,024 | 556,151,344 |

The ordinary subset cost 1,456,781 steps and 359,327,440 inspections
for the new retry against 1,316,852 and 335,335,936 for forward.
The old reciprocal fallback on remaining failures would cost another
235,961 steps and 104,934,024 inspections for zero rescues. We used
the recorded comparison to compute this separately. Initial wins
and new repairs passed 409,180 and 689,722 physical events.

The following totals include controls. Visits and copied nodes or
leaves are separate here. The labels column counts search labels.
[Read the packet counters](read68.py) for certification, rank,
map and reverse charges. Caches share identical calls within an
arena. The logical charge above applies to each policy in isolation.

| Stage | Calls | Visits | Copies | Search labels | Verified events | Verified contacts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Training](school68.holo) | 1,373 | 5,160,941 | 3,140,479 | 1,168,398,144 | 2,795,318 | 19,414,876 |
| [Historical](history68.holo) | 80 | 380,739 | 74,203 | 80,102,744 | 72,596 | 495,486 |
| [Trial](results68.holo) | 6,294 | 32,901,796 | 12,921,424 | 11,213,654,896 | 11,885,970 | 88,480,332 |
| Parent validation | 430 | 3,227,906 | 0 | 916,987,872 | 409,180 | 3,056,476 |
| [Linked challenge](bound68.holo) | 26 | 593,509 | 7,619 | 138,449,760 | 204,092 | 1,637,614 |
| [Failure replay](extend68.holo) | 4 | 157,213 | 7,619 | 41,127,360 | 0 | 0 |
| [Edited menus](repair68.holo) | 2 | 39,606 | 0 | 8,855,040 | 18,484 | 148,158 |

Training and trial additionally transported 1,965,930 and 10,524,890
events at 13,654,292 and 79,633,828 contacts. The edited menus
required 900 edit scores, 2,160 projection slots, 242,400 raw
slots, 242,400 hash slots, 1,440 pair slots and 651,248 independent
offset checks. Counts across controls overlap.

FormalGen locked five [reflection statements](Reflection.lean)
and five [capacity statements](Capacity.lean). Ten statement
mutations failed the lock checks. Lean returned `lean_kernel_verified`
on both. The proofs cover the algebra, a conditional decoder,
erasure and counting given the incidence and reply assumptions.
The sensor interpretation, search code and experimental counts
remain separate checks.

* Reflection certificate `f1ae806ae8977b45636e7bdc55bc6744cb9511168c239b66d33b81280f1e0892`
* Capacity certificate `8fabdb47a68813b1f30f4934707a0e1d0714189e6d5a5daffb0e03b4493a0cce`

From here use the repository Python, C++20, Lean and managed
disk-backed `AGS_LAB_SCRATCH`. The first command includes training,
reopening the image, rollback and all frozen tests.

```sh
python -B run68.py check
python -B proof68.py
python -B read68.py
python -B bound68.py check
python -B capacity68.py
python -B extend68.py check
python -B repair68.py check
```

The full cold run took 208.19 s here, 163.77 user and 14.30 system,
with peak RSS 511,716 KiB. The three linked replays took 63.10,
53.54 and 51.68 s respectively. All seven packets reproduced byte
for byte. Timing depends on machine load.

## Delegation and attribution

The coordinator used the AGS `/delegate` dispatcher with
`opencode-go/deepseek-v4.1-flash`. Four exploration reports preceded
synthesis and four implementation proposals under receipt
`504ab2606155e4f7cdfc5d3ef29488da`. Two more explorers challenged
the lower bound, followed by one Lean proposal under receipt
`52dd1cdf32a27ceaf2d87a65cd3435fe`. Workers supplied text.
The coordinator selected the design, corrected the index convention
for copied nodes, integrated the bounded byte learner, separated
the untouched-word obstruction and checked the experiments and proofs.
The workers and coordinator are distinct from the student being tested.

## Next question

**Can the Compass decide for itself what to change when it fails?**
The same failure signal concealed wrong search order, harmful
memory, insufficient contact budget and impossible wiring. Freeze
the successful plans. Give a student the public observations,
its own failed trace and the price of each possible intervention.
Withhold the cause and the best intervention. Score whether it
learns to spend the next unit of work on a useful change, beating
the best single intervention and a simple hand-written selector
on new families. Charge diagnosis too.

carrier: catalytic_tape
geometry: discover a symmetry of the replies and search for distinct policies with memory
tape-native loop: reload the reader, change its instruction, run paired experiments, reverse the change and compare bytes
repro: python -B run68.py check
hardware dependency: none
