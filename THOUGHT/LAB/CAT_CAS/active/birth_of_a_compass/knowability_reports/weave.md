# Weave | Knowing that something is wrong can still leave repair expensive

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_weave.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, lifting learned experiments into reusable verification programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: changing partitions of reversible stacks, no hardware claim

Research-Gate: diagnostic synthesis, failed pulse criterion and sharp count bound

[Goal](GROWTH_TEST.md) · [Freeze](WEAVE_TEST.md) · [Learner](weave.py) ·
[Scoring](audit_weave.py) · [Receipts](weave_stream.jsonl) · [Proof checks](weave_proof.py)

**Mixed result.** The Compass generated two shortest verification programs
from one pair sensor. It repaired all 33 maps before seeing the jobs,
including 21 changes from its prior. It lost the required pulse comparison
against pair checks at every scale. Stop this repair policy. The informative
failure is that a large experiment can reveal a false belief cheaply while
leaving many explanations for the failure.

Protocol add963cee and sealed implementation 5230dc85a. Run here

    python3 -B audit_weave.py check
    python3 -B weave_proof.py

The first command replays 42 rows byte for byte. The second checks totals,
the representational obstruction and the independent construction below.
These are hand proofs with executable checks. FormalGen skipped the payload.

## Two discoveries and their limits

Replaying the first [Kinship](kinship.md) device gave the learner the
sensor 010. It generated 34 register programs. Six produced that sensor on
two names. It tried to retain each program against every competing stack
partition through five names, stopping a candidate at its first counterexample.
The simulation count was 234 alternatives and 1,842 simulated pulses.
The stored failures include the rejected word, competing grouping and
aliased height.

On the first six-button job the learner needed to check whether all names
were independent. Only one register program survived. For four names
it writes 0123012. On epoch 4 it needed to check whether all shared a
stack. Its previously successful rule failed in simulation. On the word
01201 both one stack and the partition (0,0,1) (buttons 0 and 1 together, 2
alone) produce height five. Two equivalent programs survived for the new
question. They write 0102030 on four names. Both experiments transferred
without resynthesis to 24 and 64 names. Neither output word was supplied
to the learner. Both had been derived by the coordinator before this run.

All 10,588 independent checks on partitions through eight names agreed.
A failed pooled query prompted smaller experiments. When both halves passed,
the learner searched for a bad relation between the halves. It retained
validated equalities and differences until every pair was determined.
The check on the original prior alone gave the correct map on 12 epochs
and happened to give an optimal program on 13. On all 33 the repaired
tables matched the true partition, emitted a minimum-length program
and agreed on the independent background. The shortest-program argument
for stacks is the leaf case of [Rotor](rotor.md).

I supplied the stack hypothesis class, simulator, two-register grammar,
homogeneous grouping, failure localization and repair algorithm. The learner
selected both extensions, the actual experiments and the changes to remember.
The second extension was triggered by a map that had just been repaired.
Erasing that map increased calibration at 64 buttons on the unchanged common
stack from 254 pulses to 15,270. This establishes a causal memory benefit.
The original sensor plus the supplied repair machinery still solved every
case. The count of necessary independently invented successive stages does
not increase. New mechanisms between studies remain coordinator interventions.

## Full cost

Each cell is the sum of 11 epochs. Setup includes forward and restoring
pulses. Every method except the frozen prior recovered the same table.
Fresh insertion and pair-only tied on this panel. The direct control uses
the previously derived two-word check, then fresh insertion on rejection.

| Buttons | Live | Pair only | Forget prior | Direct | Raw jobs | Output |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 642 | 552 | 990 | 572 | 22,528 | 6,692 |
| 24 | 10,366 | 8,586 | 16,432 | 5,786 | 22,528 | 9,894 |
| 64 | 113,196 | 61,152 | 123,862 | 36,478 | 22,528 | 10,270 |
| Total | 124,204 | 70,290 | 141,284 | 42,836 | 67,584 | 26,856 |

Add 774 setup pulses, 137 readings and 580 fork visits for the initial
Kinship experience to each learner method. Deployment is charged forward
once. Live thus cost 151,834 pulses, pair-only 97,920, direct 69,692
and adjacent reduction alone 57,564. No acquisition method paid for
itself on the aggregate workload. Direct insertion needs no lesson.
Across the epochs live, pair, forget and direct used 3,548, 11,715,
3,540 and 6,519 terminal readings respectively. Their setup routing
costs were 846,128, 472,650, 952,164 and 285,992 fork visits.

At 64 buttons a single hidden merge cost 1,644 live versus 12,020 direct.
The subsequent unchanged map cost 506 versus 256. Changing from two groups
to sixteen groups of four cost 61,464 versus 3,418. In that one transition
1,649 of 1,698 live readings rejected a hypothesis. The learner narrowed
478 conflicts while repeatedly trying to affirm a stale map. Even among
optimal verification words, asking about the wrong groups dominates cost.

Live used 2,480 pooled and 1,068 pair queries with maximum length 127.
It processed 269,632 edge checks, 949 witnesses and 556 joins. It stored
at most n parents and n choose two known differences alongside the prior,
two generated rules, alternatives, nine failed hypotheses and an n squared
deployment table. Deployment took 513,864 block visits and up to 1,990
retained letters. External checks added 513,920 pulses and 2,625,704
fork visits. Exhaustive checks added another 305,352 pulses and 1,164,332
fork visits. Sealed replay took 2.41 CPU seconds and 15,016 KiB peak RSS
here. No speed comparison.

## Why both checks are optimal

Let n be at least two. Initial independence uses every name once and
then every name except the last in the same order. Its height is one
exactly on the independent partition. Any shared stack sees at least
two names in order, with no adjacent repetition even at the join.
If two names each appear at most once in a diagnostic transcript, putting
just those two together cannot be detected. Thus 2n-1 forward pulses are
necessary even over multiple adaptive readings on the independent path.

For the common stack the generated program alternates a fixed anchor
with each other name, starting and ending on the anchor. Full height
requires every pulse to push. An outsider between two anchors would
allow those two anchors to cancel. Conversely the common stack sees
no identical neighbors.

For a lower bound on the common path, cancel adjacent identical pairs
in every query first. Those reductions preserve every possible outcome.
All names must occur or a missing one could be isolated. Between every
two successive occurrences of a given name in a reduced query select
one intervening name and connect the two names. If this graph is
disconnected, assigning its components to different stacks still lets
every reduced pulse push. It gives the same transcript. Connectivity
needs at least n-1 edges. With L total reduced pulses there are at
most L-n such gaps across the queries. Thus L is at least 2n-1.
These are bounds for the two extreme partitions. They do not give
a mixed-partition recovery algorithm.

## The missing operation

After the sealed loss I asked what one reading could reveal beyond a
yes or no. Let a be an anchor and S an ordered list of m distinct other
names. Write the list, then a, then the reversed list. Every other stack
is restored by the reverse pass. The anchor's stack receives the matching
names, a, and their reflection with no adjacent equal letters. Consequently

    h(S a reverse(S)) = 1 + 2 times the number of names in S sharing a's stack.

The same operation is recursive. Start with a and wrap the current
program in the next name on both sides. This is substitution into
the middle slot of the original pair sensor. It needs no new actuator.
The claim requires clean start, distinct names and no active routing
switches. Repeating a name twice in S already invalidates the count.

**Uniqueness at minimum length.** Fix the anchor and allow any decoder
of a single terminal height valid on every partition. All m+1 possible
counts need different readings. Height has fixed parity and is bounded
by word length L, so L is at least 2m. Every name must appear, including
the anchor, because moving an omitted name could change the count without
affecting the observation. At length 2m, zero would have to occur.
That requires even multiplicity of every name, costing at least 2m+2.
At length 2m+1, height one must occur. That forces exactly one name
to occur once and every other name twice. All m+1 heights are now
occupied, so each count has a unique height as well.

Suppose m is at least two and the singleton name is a candidate b.
Put only b together with the anchor. The independent reading of one
must change, so those three pulses give height three. Instead put only
a doubled candidate together with the anchor. Its four pulses and the
separate singleton give height one or five. This cannot agree at count
one. The anchor must therefore be the singleton.

Putting just one candidate with the anchor forces that candidate to
surround the anchor. The two sides are permutations. With the anchor
alone and all other names sharing a stack, height must still be one.
Two permutations cancel completely only when the second reverses the
first. This proves uniqueness up to ordering for m at least two. With
one candidate either name may be the singleton.

The independent checker validated 43,684 counts through six names,
using 513,544 restored pulses, and examined every word through the
minimum length on two, three and four names. It found 2, 2 and 6
optimal words for a fixed anchor respectively. None of the six old
seed-compatible programs can even count on three names, for any anchor
placement. This is a limitation of that precise grammar. The coordinator
derived the count instrument. It has not been learned or used for repair.

**Open question.** Can a learner infer from aliased outcomes that its
experiment language needs composition, introduce a previously built
program as an operand, then discover and exploit an informative reading
without being given the slot, the reversal or the decoder?
