# Chorus | When a single exception makes every input look essential

FRAME: readout
OFF-FRAME: aggregate observations on renewable binary product networks
CARRIER: catalytic_tape
REPRO: python3 -B audit_chorus.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing projections from conflicts and testing their limits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new software instrument, no hardware claim

Research-Gate: diagnostic registered stop on price with a separate conditional identification result

[Goal](GROWTH_TEST.md) · [Protocol](CHORUS_TEST.md) and
[plan](../../../../_research/gates/compass-counterfactual/014.plan.json) 07fee23c2
· [Learner](chorus.py) and [grader](audit_chorus.py) 8d96cb0ff ·
[Decision](../../../../_research/gates/compass-counterfactual/014.result.json)
· [Prices](chorus_pairs.json) · [Receipts](chorus_stream.jsonl) · [Final packet](chorus.holo)

**The Compass rejected its old two-input limit and delivered every batch
and all 59,882 reachable entries. Its choice of experiments failed the
price test. Stop local tuning.** A simpler planner using the same learned
rules cost 329,479 against 349,270 for the adaptive planner.

The most consequential finding came after scoring. On 996305, evidence
from 1,058 of 4,096 pairs already determined a unique compact rule under
a three-input and six-error assumption. Five exceptions were still ahead.
By the end the learner's exact explanations required all twelve inputs
in five of six output fields. Both descriptions are mathematically valid.
They have very different consequences for predicting the next case.

## How a familiar limit broke

[Kiln](kiln.md) assumed that each output bit depended on at most two
input positions. Here the learner starts from none. Whenever two inputs
agree on the proposed positions but differ in the observed result, it
keeps the pair as a witness. At least one differing position must enter
any exact explanation. The learner refines the family of minimal sets
meeting all its witnesses, using [Graft's refinement](graft.py), and
tests its preferred surviving set against all previous evidence. If it
fits, no smaller set could fit. This stops by the full twelve positions
on these deterministic systems. The smallest explanation may be nonunique.
Only the last projection masks persist through .holo, breaking ties by
overlap. Unknown patterns borrow the nearest projected label.

On the first device, five examples in the first nine-pair block sufficed
to rule out every two-position explanation for field 1. For the last
surviving mask 2176, pairs coded 3250 and 3206 project to the same value
and disagree on the field. Field 3 crossed the same boundary by example
eight. Across the 18 boards, 76 of 108 fields eventually required more
than two positions and 16 required all twelve. [Breakpoints](chorus_breaks.json)
store the first prefix length, last defeated mask and witness codes per
field. A code is left + 64 × right. Within a block the order is for
replay only. The learner sees the certified block as a unit.

The coordinator supplied Boolean projections, the refinement and voting
algorithms, two methods of testing predictions, prices, scheduling and
the new physical interface. The Compass chose feature sets, forecasts,
which pairs to test together and follow-up splits. It neither invented the
instrument nor learned the separate sparse-error analysis below. Sol
reviewed the proof and comparator design after the OpenCode Go dispatcher
refused an unattributed scratch allocation. Main-agent code ran the test.

## How to check a guess without trusting it

Each sensor request mixes b ordered pairs from the available materials.
It returns six counts, one per output bit. Each count needs
⌈log₂(b+1)⌉ bits. Charge b operations plus eight per six-bit plane,
including every repeated mix. Each nonstock product costs another
operation to keep for calibration and one for fresh delivery. This
instrument differs from Kiln's single reading. The studies have different
tariffs and cannot support a direct speed comparison.

A count of zero or b settles the field on every member. For a mixed
count, read half, subtract from the known count and repeat where needed.
The learner compared the predicted prices of two approaches before seeing
the answers. One grouped pairs forecasting the same whole product. The
other measured a total plus the smaller forecast side for each bit,
sharing repeated subsets. A balanced swap preserves the total but breaks
the split. A false forecast cannot invalidate the final reconstruction.
It can generate expensive further questions. Forecasts missed 4,803 entries.

The [independent checker](chorus_check.py) reads subset membership and
counts without using forecasts, generator outputs or the name of the
selected method. It reconstructs every bit by saturation and subtraction,
replays discovery, and checks the batch route and costs. It also checks
all 4,096 possible masks at each fit. Integer XOR convolution counts
opposite labels by difference. Subset sums flag a mask if its complement
contains any observed difference. This verified the learner's exact
minimum widths. The grader separately checked every pair against reality.
[Lean](Chorus.lean) verified the count bound, saturation, projection
collision and a conditional uniqueness implication. [FormalGen](chorus_proof.py)
rejected a changed statement. The search and simulation remain Python checks.

## Cost and intervention results

| Group | Live | Equal forecasts | Coordinate | Single | Two inputs | Cold |
|---|---:|---:|---:|---:|---:|---:|
| Sparse | 80,486 | 80,557 | 111,055 | 184,463 | 299,636 | 80,697 |
| Wider | 91,127 | 81,399 | 121,914 | 175,891 | 367,347 | 91,482 |
| Exceptions | 177,657 | 167,523 | 376,110 | 180,500 | 310,617 | 177,292 |
| Total | 349,270 | 329,479 | 609,079 | 540,854 | 977,600 | 349,471 |
| Operations | 103,078 | 83,863 | 296,583 | 61,798 | 214,072 | 103,047 |
| Calls | 12,395 | 12,932 | 14,240 | 59,882 | 49,294 | 12,418 |
| Sensor bits | 184,644 | 184,212 | 442,320 | 359,292 | 572,646 | 184,818 |

The strongest registered comparator grouped equal forecasts. The 71
unit saving in the first group missed the 288 floor. The next two lost
9,728 and 10,134 units. Of 200 blocks, live chose disjoint grouping
163 times. The overlap strategy saved calls overall but paid for 19,215
more mixes and 432 more bits than grouping. The polarity control preserved
all actions and prices. Even individual readings were cheaper on three
devices with exceptions. Carry saved 201 units overall and lost 365 on
the final group. No broad transfer benefit established.

Each time the minimum width rose above two, replay the block with the
previous projection of that field refitted by majority. All other fields
remain identical and the receipts guarantee the same future observations.
Of 129 such replays, 76 increases cut the price, 40 raised it and 13 tied.
They cost another 58,074 mixes and 132,570 bits outside the main bill.
In the exception group alone 25 helped and 36 hurt. Field 3 on 996303
had three successive useful increases, from 2 to 5 to 6 to 7. The savings
were 19, 67 and 202. Its next expansion cost one extra unit. These are
local price effects. Later blocks do not require a previous fit to succeed.

Calibration and fresh delivery each produced 958 nonstock items. A
12-byte loan was restored and checked after sensing and preparation.
Packets totaled 70,155 bytes and peaked at 6,268. Maximum serialized live
result components in the grader were 45,443 bytes excluding the receipt
stream, runtime memory and transient tables. Recording CPU seconds were
approximately 2.46 live including interventions, 9.90 restricted, 2.26
group, 2.35 coordinate, 2.45 individual, 2.22 cold and 2.23 complement.
The replay matched the artifacts. These are finite observations only.

## The invariant behind the failure

On the complete Boolean cube change one entry of a constant field. At the
changed point, flipping **any** input bit now changes the output. Every
position is essential to the exact table. A constant plus one exception
still describes it completely. No observation can decide whether the
exception was an accident or an intended conjunction.

There is another bound on testing. Associate each pair with a binary
signature of which sensor calls included it. Under arbitrary deterministic
tables every pair must appear. Two pairs with different outputs cannot
have the same signature. Swapping their outputs preserves every paid
count and adaptive choice. For q different actual products in a block,
at least ⌈log₂(q+1)⌉ calls are therefore necessary for an unrestricted
count certificate. A correct forecast on a full 64-product block can
meet the seven-call bound by total plus six predicted sides. No recorded
block attained its signature floor. The floor concerns call count alone.

## A rule plus exceptions, after scoring

The [separate diagnostic](chorus_limits.py) assumes each underlying field
uses at most three positions and at most six output bits are changed
across the whole device. These bounds come from the fixture. They were
never used to score or repair the learner.

For every three-position projection, group the observed inputs by
projected value. Charge the minority count in each bucket. To test a
particular base bit value at a point, force that bucket to the proposed
value and charge every disagreement there. Minimize over projections
and add the unconstrained minima for the other fields. Every smaller
support extends to three positions. This is the exact least number of
bit changes needed for the proposal. Reject a value when the minimum
exceeds six. If both values remain possible the evidence is incomplete.

| Seed | Reachable pairs | Forced changes | Least changes for a different reachable base | First prefix fixing the full base | Later changes |
|---|---:|---:|---:|---:|---:|
| 996301 | 1,296 | 3 | 25 | 1,225 | 0 |
| 996302 | 4,096 | 6 | 516 | 2,178 | 4 |
| 996303 | 2,304 | 3 | 131 | unresolved | — |
| 996304 | 4,096 | 6 | 516 | 2,048 | 2 |
| 996305 | 4,096 | 6 | 516 | 1,058 | 5 |
| 996306 | 4,096 | 6 | 514 | 4,096 | 0 |

All 30 reachable planted flips were identified before cross-checking
their locations. Six lay outside the reachable sets. The prefix check
considers all 4,096 formal inputs, without supplying future labels or
reachable sets. On 996303 the reachable base is unique but extrapolation
is ambiguous. A unique base table does not imply unique parameter names
or a causal interpretation. Later exceptions can still occur after the
base is fixed.

The next question is whether the Compass can keep competing explanations
of a surprise, including a stable rule with a local exception, and choose
a discriminating experiment **before** widening. Give it neither the
three-input limit nor the error budget. Include fresh genuine rule
changes that look like isolated faults at first. Require a measurable
benefit over disjoint grouping with the same forecast information.

## Replay

```sh
python3 -B -W error audit_chorus.py check
python3 -B -W error chorus_check.py
python3 -B -W error chorus_limits.py
python3 -B -W error chorus_proof.py
```
