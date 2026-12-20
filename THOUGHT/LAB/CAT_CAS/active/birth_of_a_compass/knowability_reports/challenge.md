# Which successful beliefs deserve a challenge?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_challenge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, challenge successful beliefs before relying on them
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite permutation model and exact audit bounds only

Research-Gate: diagnostic finite theorem and counterexamples

**Two checks exposed every hidden change affecting the five individual
predictions. Repeating the original success exposed none.** The Compass
chose different questions when only three of the five predictions mattered.
Its first question was suboptimal under a one-reply deadline.

[Plan](CHALLENGE_TEST.md) frozen at 896cf5f81 · [Planner](challenge.py)
sealed at c8173003c · [Verifier](check_challenge.py) · [Counts](challenge_results.json)
· [Conflicting worlds](challenge_twins.py)

Run from this directory with assertions enabled.

```sh
python3 -B check_challenge.py check
python3 -B challenge_twins.py
```

## How the Compass challenges itself

In [Revision](revision.md) the previous action succeeded even after inputs
3 and 4 traded places. Assume a stable unknown permutation of inputs to a
predicted bijection. A past success confirms the unordered image of a named
set. The old history fixes 0, 1 and 2 individually and confirms the pair
{6,7}. We extended the interface so a new test can ask whether a predicted
exchange works for **any** input pair. It receives one bit.

Before any new feedback the planner swaps two of its own predicted values
in imagination, replays its successes and keeps the swaps that survive.
It marks requested individuals whose predictions change. It then searches
for a shortest list of questions that exposes every such objection. In
precise mode it also excludes questions that can fail on a harmless swap.
Execution stops at the first failure. The planner can decline precise mode.

We supplied the perturbation method, audit objective, success history,
requested individuals, pair interface and search procedure. The Compass
computes the vulnerable claims and challenges. It never sees the actual
drift, a suspect list, an optimal cost or the classes below. This tests
how to audit a successful predictor. It neither invents the feedback
channel nor repairs the answer after an alarm.

## What it asked

| Requested individuals | Chosen pair checks, zero based | Wrong cases | Alarms | False alarms |
|---|---|---:|---:|---:|
| 3, 4, 5 | {0,3} then {0,4} | 537,600 | 537,600 | 0 |
| 3 through 7 | {0,3} then {4,6} | 591,360 | 591,360 | 0 |
| 3 through 7, repeat {6,7} twice | same familiar exchange | 591,360 | 0 | 0 |

The second question is revealing. Position 4 belongs to {3,4,5} and 6
belongs to {6,7}. No surviving error can move one into the other's group.
A successful joint exchange therefore pins both individually. With 3
already checked, 5 and 7 follow by elimination.

These are 160 prior systems times 336 demonstrations times 12 compatible
permutations, including identity. The plan is computed once per request and
reused because renaming output values preserves all equality checks. The
verifier reconstructs the prediction from the old relation and three
images. It expands all 4,480 output exchanges and checks effects on both
borrowed-bit layers, then scores by exact cached effects. Setup uses
473,760 motor symbols. Each two-check policy used 860,160 replies
and 90,961,920 equivalent motor symbols with early stopping. Repetition
used 1,290,240 replies. Checking all five against 0 used 1,128,960.
An anchor policy using elimination needs only three checks in the worst
case. A direct hand-designed mixed pair matches the two-check optimum.

**Deadline loss.** For all five, the chosen first question exposed 8 of
11 faulty permutations per demonstration. Asking {3,6} first exposes 10
and {0,4} then completes the certificate. The learner breaks ties by label
and minimizes worst-case certificate length. Order matters under the
[board's deadline question](../../../../_refactor/handoffs/KBQA-20261220225103.md).
No retuning. These counts describe a finite census with repeated structure.

## Why two-position doubts suffice for any size

Give each input a signature listing which successful tests included it.
A permutation preserves every success exactly when it permutes each
equal-signature class internally. If a requested individual can move,
it can exchange places with another member of that class. This remains
true after any further successes. Thus a two-position witness suffices
even against long cycles. A requested prediction is certified precisely
when its signature is unique. The argument concerns individual predictions
and set-image success under bijections.

For each class of size m with t requested individuals put d = min(m-1,t).
Let D be the sum of d and M its maximum. With at least three positions
the minimum number of extra successful pair checks is

    max(ceil(D/2), ceil((D+M)/3))

**Exception.** For one class, one request and at least four positions,
the cost is two. The frozen formula missed these five profiles through
size eight. One edge leaves the target interchangeable inside the edge
or among the untouched vertices. Two incident edges work. At size three,
the complementary edge suffices.

**Lower bound.** Draw an edge for each additional pair. Within each old
class at least d distinct nonempty edge signatures must appear. If a
requested vertex has the empty signature, every other vertex in its class
must be touched. Those include the other requested vertices, plus at
least one further signature if any unrequested vertex exists. Each edge
has only two endpoints. Now weight signatures in one largest-demand class
by two and the others by one. An isolated edge contributes at most three
because two endpoints in the same class share a signature. A connected
component on v >= 3 vertices contributes at most 2v <= 3(v-1), at most
three per edge. This gives both bounds, also on the all-pass branch of
an adaptive policy.

**Construction.** Take d requested vertices per class. Repeatedly pair
vertices from the two largest remaining demands. When 2M <= D, the
largest remaining count stays at most half rounded up, leaving at most
one vertex. Otherwise each smaller demand pairs with the dominant class,
leaving 2M-D vertices. Use two-edge paths on triples of leftovers. Attach
two remaining vertices to a common third point or one to a different
class or already touched point. A single vertex without such an anchor
is the exceptional situation above or the size-three complement. Every
selected vertex is distinguished and a final omitted request in a fully
requested class follows by elimination. The edge counts attain the bound.

## When an alarm can mean exactly what it says

The [independent census](check_challenge.py) checks all 1,155 profiles of
class sizes and request counts for n = 3 through 8. A second labeling
checks transfer, giving 1,234,626 compatible worlds counting repeats.
An independent search uses full permutations and shorter question lists.
All corrected costs and vulnerable sets matched. Each of 3,548 single
deletions from ordinary certificates let some relevant fault through.
180 profiles needed no check. Ordinary shortest plans raised collateral
alarms in 81 canonical profiles. Precise plans cost no extra questions
whenever possible. In **44 profiles** the learner refused a precise alarm.

After scoring, [a separate check](challenge_twins.py) found conflicting
truth with identical full pair replies in exactly those 44 profiles.
For example, with no prior observations on four positions, a three-cycle
fixing the requested position and a four-cycle moving it both fail every
pair test. Even adaptive use of failures cannot tell them apart.

Here is a general explanation. Mark all requested vertices and any sole
unrequested vertex in its class. Harmless changes fix every mark.
Pairs of marks are safe. With three or more marks use the construction
above with marked anchors. With two marks in different classes, their
pair settles both. One mark in a three-member class can use its complement.
Zero demand needs no test. The only remaining obstructions are these.

* Two marks in one class. Fix both, derange every unmarked block internally,
  then compare with swapping the two marks. All pairs have the same status
  because no other vertex is fixed.
* A single mark in a class of size at least four. Cycle the other members
  of its class, then compare with cycling the entire class. Derange every
  other class identically. Again all pair answers agree.

Unmarked blocks here have at least two members. These twins prove
impossibility even with the entire reply vector. Otherwise an exact
alarm costs the same worst-case number of questions as certification.

## Cost and limits

The search planner tests O(n²) swaps against O(n²) candidate pairs plus
history and goals. Its memoized cover search can require exponentially many
states. The separate construction groups signatures and uses a heap, with
linear storage in input incidence plus positions and O(n log n) pairing
work. At 4,096 positions it certified all individuals with 2,730 questions
from no history and 1,024 from 2,048 established pairs. These are structural
checks of the construction only. No runtime or general intelligence claim.
Unknown nonbijective errors, changing drift or noisy successes invalidate
the guarantee. The next question is which **new observation** could split
a conflicting pair of worlds while respecting the user's deadline.

OpenCode Go DeepSeek Flash assisted with exploration, work and fresh review.
The main analysis rejected the unqualified cost proposal, corrected the
isolated-edge proof and verified against actual permutations.
