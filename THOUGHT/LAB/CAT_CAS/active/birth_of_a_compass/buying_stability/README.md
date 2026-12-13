# When should the Compass spend its best measurement?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels

**Timing changed which questions could be settled at the same price.**
In a game with 20 panels, the reader sees two of three actions each
time. On exactly one panel it can reveal the third. Spending immediately
settled 44.62% of cases. Choosing the moment settled **73.61%**.
An informed scheduler reached 87.71%. These are exact averages over a
specified family of 70 populations.

Two earlier trials asked how this works under a deadline. The first
reader saved money and missed its transfer target. Planning around
remaining time recovered much of the loss. Giving that planner room
for one extra partial observation had no clear average benefit.

## Why a third measurement matters

Imagine a box containing four distinct cards. Draw one uniformly, put
it back, and draw again. A card shows which of A, B and C are perfect
on a panel. There are eight possible cards. Should a partner pay to
have a third action available? In the [underlying repair game](../joint_sampling/README.md),
yes exactly when each action is the only perfect choice somewhere.
With all three singleton cards present, any pair leaves one such case
uncovered. The fee for the third action is 1/32. Five of the 70 boxes
justify it.

A partial reading describes a face of the cube. Write 1 for perfect,
0 for weak and `*` for an unknown bit in A, B, C order. Suppose we have
already established B alone, C alone, and all three perfect. One card
remains unidentified.

| New evidence | Candidates for that card |
|---|---|
| B and C both weak, `*00` | `000` or `100` |
| A perfect and C weak, `1*0` | `100` or `110` |
| Both observations, even on different draws | `100` |

Neither reading fits a known card. That forces both to describe the
same missing card. This is enough to recommend the third action.
Replace the known `111` by `000` and the first reading could be a repeat.
The same two readings now leave the decision open.

[Timing.lean](Timing.lean) proves the general rule for one remaining
slot. Among the 42 unresolved families defined by fully identified
cards, we found 30 combinations of a family and two unordered ambiguous
faces that settle the question when neither alone suffices. All 30
finish an affirmative proof with three cards known. Adding a single
ambiguous face to those exact histories can settle only a negative
answer, and only via `11*`, `1*1` or `*11`. These are enumeration
results for this game, with the full list in [edges.json](edges.json).

## One full observation in 20 draws

[Plan](ONE_USE.md) · [Integer counts](one_purchase.json) · [Independent verification](edge_check.json)

The evaluator hides one uniformly random coordinate on each fresh
panel. An ordinary weak action has two losing paths out of eight.
A protected reading buys seven distinct commands under one wiring,
so it always exposes weakness. The reader sees two action types,
then decides whether to use its one remaining opportunity to learn
the third on that same panel. All schedules receive all later pairs.
Each spends 41 protected readings or 287 attempts. Only the observed
cards and partial cards count as evidence.

With just two actions observed on each draw, every reading is an edge
of the cube. Every edge has one even and one odd endpoint, counted
by the number of perfect actions. A box of all four even cards and
a box of all four odd cards therefore survive **every** pair history.
One requires the upgrade and the other does not. A reader insisting
on a conclusive answer must defer until it measures a full card.

| When to reveal the third action | All cases | Upgrade needed | Two suffice |
|---|---:|---:|---:|
| First draw | 44.62% | 39.47% | 45.02% |
| Selected from the observed pairs | 73.61% | 59.56% | 74.69% |
| Scheduler knows the box | 87.71% | 66.13% | 89.37% |

Choosing when to spend beat a fixed first draw in all 70 populations.
By exchangeability, every preselected draw has the same success rate.
The informed scheduler knows which four cards exist, but cannot see
the hidden endpoint before paying or communicate through timing.
The final certificate faces the same 70 alternatives.

**Why even the informed scheduler falls short.** Consider A alone, B
alone, AB, and ABC. Only observing AB in full can rule out the box of
all odd cards. Every pair compatible with AB is equally compatible
with one of its three neighbors, each present in this box. The chance
of obtaining AB on any such purchase is one half. Waiting for a
better pair cannot raise that ceiling. At 20 panels the informed
scheduler settles 48.70% in this case. The two relabelings have the
same obstruction. Under other draw frequencies the half bound can
change.

[The scheduler](one_purchase.py) tracks which boxes still fit.
For each observed edge it compares buying now with preserving the
option for later. It gives equal prior weight to each remaining box
before counting the compatible endpoints of the current edge. It
discards earlier frequency evidence. We evaluated this particular
rule with the true box fixed throughout. The informed bound maximizes
over the two choices separately for each true box, after summing
over endpoints that look identical to the scheduler.

Each box gives 12 equiprobable combinations of a card and a hidden
coordinate on each draw. The recurrence groups histories into 3,518
families and uses arbitrary-precision integer counts. A second
[calculation](edge_audit.py) propagates histories forward using sets
of edges and checks all three counts for each box. The two procedures
account for all 70 × 12²⁰ paths. We also enumerated every literal
three-draw history as a control.

## How the reader rationed stability

The two trials below preceded the one-use analysis. The [previous
study](../checking_replay/README.md) showed why any individual
reading shorter than seven can miss both failures when the wiring
changes between purchases. Here a one-command probe can establish
weakness cheaply. A clean result leaves both possibilities open.
The reader may buy a protected reading on commands 1 through 7
immediately or after the short probe on command 0. Every purchase
gets a fresh hidden map and origin. It sees only paid failures.
The panel changes when the reader leaves it.

The physical limit is 288 attempts. Holding the wiring fixed costs
an additional seven units per protected reading. Price equals raw
attempts plus those fees. The score is +1 for a correct answer, −9
for an error, zero for deferral, less price / 640. Every answer
across both trials was checked against the evidence and **none was
wrong**. Abstentions still matter.

In the balanced generator, sample each card uniformly and then
choose its physical realization uniformly from the corresponding
balanced middle columns. Six of the 70 columns are exceptional. One
action loses four paths and both others are perfect. The shifted
generator removes all such exceptions and assigns a hidden permutation
of frequencies 1/7, 1/7, 2/7, 3/7 within each box. Even the rarest
singleton can justify the upgrade, since its contribution of 1/28
exceeds 1/32. The reader receives no generator label or new weights.

### First trial. Minimize price

[Plan](PROTOCOL.md) · [Planner](synthesis.py) · [Scores](results.json) · [Uncapped costs](renewal.json)

Every row uses 4,480 trials per generator including 320 useful upgrades.
The table gives mean protected readings and scores. The final column
counts useful upgrades found under the shift.

| Rule | Balanced protected | Balanced score | Shifted protected | Shifted score | Found of 320 |
|---|---:|---:|---:|---:|---:|
| Leave early when worthwhile | 9.93 | 0.744 | 11.56 | 0.669 | 275 |
| Resolve the exact transition | 10.86 | 0.732 | 12.99 | 0.638 | 274 |
| Finish the whole card | 11.72 | 0.703 | 13.90 | 0.598 | 268 |
| Leave early, protected only | 12.35 | 0.718 | 14.81 | 0.618 | 272 |
| Earlier seven-command reader | 12.69 | 0.710 | 14.88 | 0.616 | 273 |
| Screen before every protected check | 10.97 | 0.727 | 12.92 | 0.634 | 272 |

The first rule passed the balanced test, finding 304 of 320 useful
upgrades. It failed the shifted target of 288 despite a higher net
score than every control. The paired score gain over Resolve was
0.0122 (95% interval 0.0078 to 0.0162) and 0.0309 (0.0236 to 0.0379)
respectively. In 28 of the 45 shifted positive abstentions, even a
reader shown the hidden cards of all visited panels would have
lacked a proof. Seven first had enough on the last panel. Ten had
enough earlier. Hidden cards are used only for this diagnosis.

The planner considers all 8,571 unresolved families. Within a panel
it starts by finding a minimum-price tree to determine the family
that a full observation would imply, or a final answer. A second
tree may leave earlier. It values a return to the current family
using the reference tree, then computes every candidate's expected
price under each fixed box, dividing out repeat probability. Accept
a change only for lower mean price and positive progress in every
remaining box. We included an explicit check that progress remained
possible without exceptional realizations. This safeguard covers
the shifted generator because all four cards retain positive mass.
It does not use their shifted frequencies. This local improvement
rule rejected 273 candidates that could stall.

Only 42 families were reachable from the start. Every genuinely
ambiguous departure of the deployed price planner left the family
unchanged. Forgetting such evidence reproduced all 8,960 traces
exactly. The cost advantage here came from walking away from some
panels, with no need to accumulate partial constraints. [Independent
rational arithmetic](renewal.py) checked the uncapped cost on the
70 balanced and 840 shifted fixed laws.

### Second trial. Plan around the remaining time

[Follow-up plan](DEADLINE.md) · [Budget planner](horizon.py) · [Scores and removal tests](deadline.json)

After the transfer miss we changed the objective and sampled two
fresh banks per generator. Each row now covers 8,960 runs including
640 useful upgrades. Zero stores only families described by fully
identified cards. One can retain one extra face constraint, giving
303 possible unresolved families. Both can leave an unfinished panel.
If the updated family exceeds capacity, the reader can discard the
panel. Unanimous answers always fit.

| Rule | Balanced right | Balanced useful | Shifted right | Shifted useful | Shifted score |
|---|---:|---:|---:|---:|---:|
| Deadline, One | 8,892 | 631 | 8,622 | 598 | 0.675 |
| Deadline, Zero | 8,890 | 632 | 8,613 | 595 | 0.674 |
| Deadline, One, equal initial class weights | 8,881 | 637 | 8,544 | 620 | 0.659 |
| Deadline, Zero, equal initial class weights | 8,868 | 638 | 8,537 | 617 | 0.659 |
| Earlier price planner on fresh draws | 8,837 | 595 | 8,521 | 535 | 0.668 |
| Resolve | 8,854 | 611 | 8,507 | 554 | 0.644 |
| Earlier seven-command reader | 8,834 | 612 | 8,477 | 547 | 0.620 |

One passed the follow-up target of 576 useful upgrades on shifted
draws. Compared with the price planner it settled 101 more cases,
a gain of 1.13 percentage points (0.68 to 1.59). Recall of useful
upgrades improved by 9.84 points (7.34 to 12.50). The improvement
against Zero was only 0.10 points in overall coverage (−0.18 to
0.38), missing the separate test for additional memory. All intervals
use 10,000 paired resamples of full replicate blocks, 64 blocks per
generator in the first trial and 128 in the second.

The deadline planner chooses the highest expected probability of a
decision by the remaining deadline and breaks numerical ties by
lower expected price. The recurrence retains continuation values
for each fixed box. It selects actions using uniform weights over
surviving boxes and current panel evidence, ignoring earlier frequency
evidence and time spent reaching the family. The secondary test
weights each positive box 13 times as heavily. It recognizes more
useful upgrades at the cost of fewer overall decisions.

### One observation that mattered

On shifted draws One carried a genuinely partial record in 332 runs.
In 314 it subsequently answered. Removing all such observations from
the same paid histories made the answer ambiguous in **one** of those
314 cases. In balanced draws no answer depended on such a removal.

In [shifted run 2605](fresh_shifted.jsonl), panel 21 established
`11*`. Panel 28 established `000`. A positive population has only
one slot outside the three singletons. These two observations need
different slots. Deleting panel 21 leaves both {0,1,2,4} and
{0,1,3,4} possible, using integer codes A=1, B=2 and C=4.
One used 286 attempts. Zero asked different questions and settled
the same case in 255 attempts. A fact can be necessary in a particular
record even when another policy can reach the answer more cheaply.

## Verification and limits

[The audit](evidence.json) reconstructed 4,388,111 purchases across
the two simulated trials. The event tape was borrowed and restored
with matching SHA-256 before purchase. Following Hormigua's
[SEED-01 check](../../../../HORMIGUA_MESSAGE_BOARD.md), we also
forced both measurements on every ordinary weak action of the first
panel before policy selection. A short failure together with two
protected failures occurs in 12 of 64 origin pairs under independent
starts, zero of eight under identical wiring and origin. In the first
trial we saw 1,221 of 6,342 and 1,251 of 6,715 respectively on the
balanced and shifted banks. This rules out exact reuse throughout.
It cannot prove full statistical independence.

[FormalGen and Lean](proofs.json) checked nine statements about
overlap, combining records, neighboring vertices, parity, the half
bound and the origin control. FormalGen audited and locked the source.
Lean checked it directly. The trials, program synthesis and integer
path counts are separately verified computations. The reader was
given the available instruments, world family and goal. We measured
the price of observations only. These results do not establish a
general theory of intelligence or that other domains have this cube.

From this directory, use Python 3.14.4, NumPy 2.3.5, Lean 4.35.0 on
PATH and the Lab's FormalGen package.

```sh
python3 -B run_stability.py check
python3 -B run_stability.py audit
python3 -B run_stability.py replay
sha256sum -c SHA256SUMS
```

Check verifies the source graph, scores, rational costs, one-use
counts, Lean statements and tests. Audit adds reconstruction of
the trial records and the independent edge-set calculation. Replay
also rebuilds all policies, regenerates every purchase and compares
the saved bytes. The two follow-ups each had a separate local plan
before their evaluations. They were motivated by the earlier results.

## Next step

The scheduler knows which boxes remain possible but drops how often
each edge occurred. Can frequency evidence improve *when* it measures
the third coordinate while keeping the final certificate strictly
logical? Compare with the 73.61% result and retain the three difficult
populations as controls.

carrier: catalytic_tape
geometry: edges of the three-action cube and histories with the same possible populations
tape-native loop: borrow, restore, select the time for a shared measurement and verify the certificate
repro: python3 -B run_stability.py check
hardware dependency: none
