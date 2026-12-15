# When a failed search calls for different measurements

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, synthetic paired experiments, public unresolved signatures and legal triples
VERIFICATION INPUTS: fresh menus, proofs of collision, every physical fault, matched changes, intervention costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run66.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a rule for choosing what to change after a failed attempt
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections

**Reader 66 kept all 43 menus its parent solved and recovered 43
more. Every recovery changed the order of the three existing inputs
to one or more questions. Reweighting a failed search alone recovered
zero of 33 fresh attempts.** The registered two-part objective failed.
The measurement repair transferred. We do not yet have evidence for
the proposed search update on the fresh failures.

A simple rule that accepted the same measurement repairs and then
used peak load, fixed six or even shuffled weights solved exactly the
same 86 menus. On the six-port panel we tested detection and repair
of a pair obstruction only. These simulations test a specific error model. The scope of autonomous
learning here is limited by the supplied grammar and actions.

## What changed in the reader

[Reader 65](../learning_to_correct_the_reading/REPORT.md) could
recover the word, pulse sign, error location and displacement despite a
single bad contact. The reference itself could be wrong. It needed a
menu on which the possibilities could be separated. Two rivals that
disagreed at only two possible measurements could hide a disagreement
each. Its pair test was an after-the-fact audit.

Here the first policy still has to attempt the task. Its failures feed
the second policy. Only the public unresolved words, triples and horizon
enter. One retry is allowed. A different order on a triple lets the
reader change which site receives double weight, at the same number
of contacts and without adding any sites. We count the edits.

A separate interpreter received Reader 22's three-state discrepancy
table. It played 672 small games in alphabets of size two and three.
It intersected possible replies under alternative settings, then tried
buying more distinctions until the histories separated. It examined
2,792 plans, 5,654 transcripts and 26,732 transitions. **One of 168
programs** predicted both the action and the price on every game.
The next program got 64 actions wrong. The student saw no four-symbol
tasks, phase menus, prior failure causes or successful remedies.

With states x and y equal to 1 when clean and 2 when spent, the
inferred number of distinguishing questions is `5 − (x + y)`.
A question counts if **either** allowed gain separates the pair.
This gives three, two or one required distinctions. The student also
chose the direction of the decision in the supplied grammar.
The learned byte is 124. The writer replaced 77, preserving the other
56 bits, all 1,016 protected readings and the projected state. Reading
before, during and after cost 48, 40 and 48 observations. Uninstall,
install and their inverses changed 176, 248, 248 and 176 values.
Reversing these operations restored the prior image byte for byte.

Engineers provided the grammar, training objective, grouping index,
fault model, two kinds of intervention and how to execute them. The
reader inferred the pair requirement and decision rule, found the
offending pairs, chose the action and generated the actual permutations
or per-message search weights. The conflict weights are temporary.
The reusable program is stored on the inherited software tape. The
reader did not invent the two available interventions.

## How the measurement generator works

For two signed words, form the difference of their weighted site sums
modulo four. A common origin shift is unobservable. For each offset,
count the triples on which at least one available gain could break that
offset. If fewer than three do, two rivals can make the same replies
even when questions depend on past answers. Each rival can pay for one
disagreement. A wrong reference is included. A certificate of this kind
rules out a solution on the original menu. Failing to find a certificate
leaves solvability unknown.

Project the signed site differences of the conflicting pairs onto all
five alternative orders of each triple. Prefer those removing the most
missing distinctions, weighted by current deficits. Rescan every pair
that could still conflict, including newly created collisions. Accept a
step only if the total deficit decreases. Stop after three edits. Deploy
only after a complete tree passes independent physical replay.

Each reorder changes the distinguishing count of any particular pair by
at most one. The largest initial deficit bounds the number of necessary
edits below. On each of the 43 successful repairs the observed count
attained that lower bound. Thirteen needed one edit, sixteen needed two
and fourteen needed three. Those 87 edits were minimal in number. Other choices of edits
could give different successful paths.

When no collision was found, the reader tried increasing the priority
of messages stranded together in failed branches. At each node with
no admissible action, each live row receives its learned pair requirement
against all other rows. Sum by message and scale the largest charge to
16 before adding one. Only the ranking changes. The update scale was
selected on earlier failures from seven options. We kept the resulting
test at one retry.

## Frozen decisions

The [protocol](protocol.md), learner, parent image references, controls
and generation seeds were fixed at `64f615f74`. The table excludes all
three development menus. Each entry is the count of completely solved
menus. Random and balanced also reorder pins. Forced weights and wider
search leave the physical menu unchanged.

| Panel | Menus | Parent | Reader 66 | Balance | Random | Forced weights | Wider |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary maps | 5 | 5 | 5 | 5 | 5 | 5 | 5 |
| Ordinary linked | 12 | 10 | 12 | 11 | 10 | 10 | 10 |
| Ordinary sparse | 64 | 28 | 28 | 28 | 28 | 28 | 28 |
| Hidden link | 24 | 0 | 23 | 21 | 0 | 0 | 0 |
| Hidden map | 6 | 0 | 6 | 6 | 0 | 0 | 0 |
| Hidden network | 16 | 0 | 12 | 12 | 4 | 0 | 0 |
| Missing site | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| **Total** | **131** | **43** | **86** | **83** | **47** | **43** | **43** |

**41 of the 43 gains were on deliberately impaired menus.** On ordinary
menus the change was 43/81 to 45/81. Four paired wins against balancing
and one loss give a narrow margin. Another repair existed on hidden
network 76 with incidence balancing, and on 83 with a random reorder.
No single policy here solved all 88 menus solved by at least one arm.
The simple alternative combining balancing and peak also solved 83.

The 53 collision certificates led to 47 edit retries and six withheld
proposals. Four edit retries failed. Two menus exceeded the volume
bound. All 33 search retries failed, including every shuffled variant,
the two fixed scores and widening from three to nine branches. There
was no certified solution on any of the 33 in this trial. That leaves
a question about the test itself. Did the update fail to find existing
solutions, or was there no solution for it to find?

## Avoiding the all-pairs scan

Split the menu into as many disjoint blocks as the inferred number
of necessary distinguishing questions. With fewer exceptions than
blocks, one entire block must have zero exceptions. Within each
block subtract its first signed residue from every residue of the
same message, modulo four. Use the resulting bytes as an exact key.
A constant offset disappears. For keys that match, check the implied
offset against the whole menu. Repeat for each block and deduplicate.
A highly repetitive family can still produce quadratic work.

| Masked family | Messages | Raw entries built | Entries normalized | Full pair comparisons of gains | Gain comparisons after grouping |
|---|---:|---:|---:|---:|---:|
| Four ports | 768 | 98,304 | 98,304 | 37,699,584 | 128 |
| Five ports | 7,680 | 1,536,000 | 1,536,000 | 5,897,472,000 | 200 |
| Six ports | 92,160 | 26,542,080 | 26,542,080 | 1,223,045,775,360 | 576 |

The full-pair column is the computed size of a dense scan. It counts
two gain comparisons per triple per unordered pair, with all offsets
recoverable from the resulting differences. We did not execute a
trillion-entry scan. Hashing, memory and normalization have real cost.
On the masked six-port deck the index proposed three block matches
and only two distinct pair-offset candidates needed full checking.
It isolated one collision. Two proposed swaps removed it. With both
rescans this took 79,626,240 raw entries, the same number normalized,
1,728 pair slots and 3,456 projection slots. The three ordinary scale
menus produced no candidate pair. Passing this test cannot establish
a complete six-port decision tree.

On main panels of up to 768 messages an independent checker packed
both gains into a byte and compared all pair offsets, including
the final proposals. It checked 41,760,872 offsets on fresh menus.
Larger menus used another block partition and direct scalar checks
of every reported witness. FormalGen and Lean verified [seven locked
statements](Separation.lean) including the two-budget overlap law
and an adaptive policy theorem. If every branch has at most a+b
disagreements, some common transcript exists for allowances a and b.
They also checked the three-block pigeonhole step, modular normalization
and the edit-count bound. All seven altered statements were rejected.
The certificate is
`8cc1535ca412a2a2312f870aa0a1bffb762310a4599142a60979c3cb2b4c2a20`.
The phase-to-cost interpretation and executable planner are outside
the formal proof.

## Cost and verification

The 131 fresh menus used 211 planner calls for the selected policy,
3,214,419 tree visits, 122,938,586 candidate tests and 971,629,162
response-label inspections including the extra weighted pass.
This includes failed attempts. Forty calls ran out of visits.
The index has separate costs. The
initial scans formed and normalized 5,517,392 entries each, and
examined 152,484 pair slots. Proposals compared 34,450 order changes,
used 208,344 projection slots, rebuilt and renormalized 4,183,616
entries and compared 135,000 more pair slots. The planner still paid
for its first attempt even on certified collisions.

A total of 96 reorders reached the retry planner, 87 on successful
menus. All 37 failed retries left the previous state intact. Six
additional proposals stalled before a retry. The peak gate took
963,127,754 inspections for the same coverage. The balancing control
spent 201 reorders and 1,010,135,984 inspections. Each strategy's
budget charges its own complete attempts even when plans coincided.

The independent replay verified 767,210 actual events, including
95,694 faulty references and 639,618 later errors, across 31,898
clean decisions on solved fresh menus. These events used 6,590,280
contacts, or 19,770,840 site readings. The 43 newly solved menus
accounted for 355,266 events and 2,863,172 contacts. Each sparse
family additionally starts with eleven public openings. Event counts
describe exhaustive possibilities within each menu. They are dependent.

The main record took 89.34 seconds here. A separate training and
replay process reproduced all bytes in 99.04 seconds with peak RSS
558,876 KiB. Timings vary by host. Across controls the evaluator
computed 780 distinct planner runs on fresh cases, 130 with complete
trees. It replayed every complete tree including the control trees.

## Changing the reference after failure

The main comparisons kept the reference fixed on search retries.
[The separately frozen follow-up](origin.md) at `3060c1ab1` asks
whether to spend the failure weights on choosing the first question
instead of reranking every question. It measured each candidate's
signed count difference from the old reference. It chose the one
with the lowest squared bin masses on the stranded messages and
then restored normal question ranking. No search through alternative
reference trees was permitted within a policy.

| Retry | Earlier 33 misses | Fresh ordinary start, 39 retries | Same fresh menus, random start, 41 retries |
|---|---:|---:|---:|
| Relative difference with charges | 4 | 6 | 4 |
| Relative difference without charges | 1 | 1 | 4 |
| Relative difference with shuffled charges | 2 | 3 | 2 |
| Absolute counts with charges | 3 | 6 | 7 |
| Absolute counts without charges | 1 | 3 | 5 |
| Random new reference | 0 | 2 | 4 |
| Reweight search only | 0 | 1 | 2 |
| Change reference and reweight search | 0 | 1 | 4 |

The earlier misses are development evidence for this follow-up.
Their original plan and retry hashes all reproduced. On the new
64 menus the ordinary start solved 22. The proposed retry reached
28, with six recoveries and 8,018 verified events. In paired
comparisons the proposal won six and lost one against unweighted
differences, won five and lost two against shuffled charges and split
two wins each against weighted absolute counts. Across all controls
11 of the 39 retries have some solution. On the random start it
reached 24/64 from 20. The absolute rule reached 27 and the proposal
tied the uniform rule. The registered attribution test therefore
passes on the ordinary start only. These small paired differences
need replication. No claim that the relative rule is best.

Seventeen fresh menus solved on both initial references, five only
on the ordinary one, three only on the random one and 39 on neither.
In the small paired subset where the other start proves feasibility,
the proposed retry recovered one of three from the ordinary start
and three of five from the random start. The absolute rule got two
of three and five of five. The starts are paired views of the same
64 menus. The controller did not receive the other start's outcome.

The proposed ordinary retry used 321,150 response entries to score
directions, 66,901 planner visits, 28,921,648 planner labels and
52,722 deployed contacts on the recovered menus. The absolute rule
used the same score entry count, 67,019 visits, 28,564,624 planner
labels and 50,778 deployed contacts. The evaluator computed 985
cached plans across both cohorts and starts, 102 with complete trees.
Recording took 62.47 seconds and cold replay 63.23 seconds. The
sealed follow-up preserves individual attempts and costs.

## A coordinate change produces verified counterexamples to the planner

In an exploratory audit after the reference trial, we exchanged the
first two paid questions of every eligible complete policy. Both must
use the base gain. Call the old reference A and the old second question
B. After exchanging them, let t denote the new first reply, A relative
to B. Then the old first reply is −t. The old reply to any subsequent
question is its new reply minus t, all modulo four.

This calculation uses signed counts including a physical error. A
single fault on the original reference can become a single fault on
the second contact. The swap preserves the allowed family of histories.
Change the first question stored in the tree and permute the four
branch pointers at each internal node. No new search, no added sensor,
and no additional contact are required to translate a solved policy.
Swapping back restored every tree exactly. Lean checked the first
reply, later replies, inverse and entire list of relative replies
in [Exchange.lean](Exchange.lean), with four locked statement changes
rejected. The certificate is
`9937b33a9255f9d45bf2e0b3fcaf3369fce8ba013248e6f52a9f50ebed6b4b06`.

The 102 successful follow-up records had 97 distinct planner outputs
within menus. Sixteen used an ineligible gain on their second question.
**All 81 eligible exchanges** reproduced the original event and cost
records in 95,224 physical scenarios, using 616,676 contacts. The
transformation visited 48,577 internal nodes. Running the planner
from scratch at the exchanged reference, with identical ranking
weights, **failed in 11 of the 81 cases**. These 11 cases span eight
menus and 13,592 verified events. Ten came from the follow-up's fresh
cohort and one from the seen cohort. This is a retrospective contrast
restricted to available solutions. No additional menus enter the score.

The audit spent 274 planning calls on reconstruction and controls,
625,023 visits and 209,173,808 label inspections. Recording took
63.12 seconds. The cold replay reproduced the packet in 68.18 seconds.
The transformation still requires a source solution.
It supplies constructive examples where a search misses an answer
at a reference known to work. It makes no assertion about a reader
without such a source.

## How to reproduce

Use the repository Python, Lean, a C++20 compiler and the launcher's
managed disk `AGS_LAB_SCRATCH`. In this folder run

```sh
python -B run66.py check
python -B formal66.py
python -B origin66.py check
python -B exchange66.py check
python -B proof66.py
```

The [curriculum](school66.holo), [reader](reader66.holo),
[main trial](results66.holo), [reference trial](origin66.holo) and
[exchange audit](exchange66.holo) use the Lab .holo envelope, with
adjacent hashes. The complete input and result packets reproduced in
new processes. All validation and search took place in this checkout.

[Study 264](../../automorphic_instruments/one_digit/STUDY264.md)
suggested reusing conflicts from abandoned branches. Its numerical
results are independent of this study. OpenCode Go DeepSeek Flash
provided four exploration reports and four implementation proposals.
The coordinator corrected the gain quantifier and tested both rivals'
error allowances in the overlap calculation. The collision index uses
complete byte keys. Reordering coordinates inside a triple and
choosing the first triple were tested as distinct interventions.
Failed branches affect priority only. They never authorize pruning
a feasible branch on the strength of a bounded failure.

## The next experiment

Can the reader **generate its own hard positive training cases**?
Give it verified policies on small worlds and let it seek changes of
coordinates that preserve correctness while making its own solver
fail. Hold the transported solution out of the repair learner. After
learning, remove the source plans and test untouched, independently
generated menus. Match work with ordinary restarts and measure how
often a recovered strategy itself generates a harder example.

carrier: catalytic_tape
geometry: learn how much separation a pair needs, then generate changes from the missing distinctions
tape-native loop: reload the reader, change its instruction, run paired experiments, reverse the change and compare bytes
repro: python -B run66.py check
hardware dependency: none
