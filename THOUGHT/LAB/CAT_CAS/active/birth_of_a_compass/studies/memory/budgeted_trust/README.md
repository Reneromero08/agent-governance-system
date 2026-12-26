# Budgeted Trust

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn where to check a measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic arithmetic evidence under a supplied fault model

**A history of sensor errors was valuable when those errors stayed
concentrated.** With one extra credit per case pooled across a block,
the Compass gave 89 wrong answers in 32,000 cases when the faulty bank
moved once. Random audits gave 690 and cheapest-first gave 658. All
three answered every case. Uniform faults gave a much smaller difference.

[Protocol](PROTOCOL.md) · [Results](results.json) · [Follow-up controls](controls.json) ·
[Lean](../../inquiry/selective_resolution/Resolution.lean) · [FormalGen](../../inquiry/selective_resolution/verification.json)

## What was tested

The [frozen design](PROTOCOL.md) preceded the policy run in commit
`01a49cbc`. This is a synthetic follow-up to [selective resolution](../../inquiry/selective_resolution/README.md).
It uses 26,100 eligible primitive sums through c = 1000 and twelve deliberately
deceptive rows from six known pairs at cap two. The mixed panel draws half
from each with replacement. No catalogue or key enters the policy. It
learns bank reliability from a four-block history, without storing equations
or seeing correct answers. It receives a public bank identifier.

There are 16 seeds, 20 blocks of 100 cases and 11 scenarios. The 352,000
presentations are paired across policies and spending caps. They include
repeated sums and reused draws across scenarios. Fault rates specify the
fraction of cases altered per block, with one selected, purchased exponent
changed on each faulty case unless specified otherwise. Neither the rate
nor the change point is disclosed. Each block contains 25 cases per bank.

The initial plan costs Q ordinary credits per case. All controllers get
that plan and the same extra budget. A new ordinary reading costs one.
A reliable yes/no question costs four. Arithmetic, rechecking the clipped
projection, memory and computation are free under this pricing model.
Costs below are additional to Q. One block cannot subsidize another.

## Primary endpoint

Ten cases per block fail in one bank, so its local rate is 40%. A new
random bank takes over at block 11. Each block can spend 100 extra
credits. Initial purchases total 32,890 credits over 32,000 cases.

| Policy | Extra credits spent | Correct | Wrong | Abstained | Answered |
| --- | ---: | ---: | ---: | ---: | ---: |
| Screen | 0 | 28,800 | 1,607 | 1,593 | 95.02% |
| Alarm | 1,783 | 30,393 | 1,607 | 0 | 100% |
| Random | 30,818 | 31,310 | 690 | 0 | 100% |
| Cheapest | 30,716 | 31,342 | 658 | 0 | 100% |
| **Compass** | **30,760** | **31,911** | **89** | **0** | **100%** |
| Challenge | 31,503 | 30,393 | 1,278 | 329 | 98.97% |
| Certify | 30,818 | 18,690 | 0 | 13,310 | 58.41% |

The frozen test passed. Across all 16 seeds the Compass beat both
comparators without lower coverage. Relative to Random it prevented 601
additional wrong answers, an absolute gain of 1.878 percentage points
(95% paired seed bootstrap interval 1.713 to 2.031). The gain over
Cheapest was 1.778 points (1.619 to 1.944). These are simulation intervals
over the specified seeds and generator. Costs are close but unequal
because some blocks cannot afford another full audit.

The selective screen raised 1,593 alarms. These came from ordinary sums.
All 1,607 changed twin rows passed silently. The Compass audited 15,325
passing readings, including 3,193 randomly selected for exploration. It
identified 1,518 ties and used one trusted question on each. The 89 missed
cases all came from twins. Of those, 24 occurred on startup and 50, 10
and 5 in blocks 11, 12 and 13 respectively. All other blocks had zero
errors in this run. The timeline is stored at `primary.timeline`.

| Extra ceiling per case | Actual Compass extra credits | Compass wrong | Random wrong | Cheapest wrong | Compass abstentions |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 1,607 | 1,607 | 1,607 | 1,593 |
| 0.5 | 14,992 | 616 | 1,207 | 1,179 | 0 |
| 1 | 30,760 | 89 | 690 | 658 | 0 |
| 2 | 53,688 | 0 | 0 | 0 | 0 |
| 4 | 53,688 | 0 | 0 | 0 | 0 |
| 8 | 53,688 | 0 | 0 | 0 | 0 |

At two credits all three could check every row in this condition.
Two is the first successful *tested* ceiling. It is not a universal bound.

## Where the policy helps

Wrong answers at one extra credit per case. All three columns answered
all 32,000 cases of each condition. The step changes the fault count
from one to 25 in block 11 without a bank preference.

| Fault setting | Compass | Random | Cheapest |
| --- | ---: | ---: | ---: |
| Uniform 0% | 0 | 0 | 0 |
| Uniform 1% | 54 | 59 | 61 |
| Uniform 5% | 314 | 309 | 310 |
| Uniform 10% | 670 | 692 | 683 |
| Uniform 25% | 2,197 | 2,198 | 2,043 |
| Step 1% to 25% | 1,128 | 1,149 | 1,073 |
| Moving bank, mixed 10% | 89 | 690 | 658 |
| Moving bank, only twins 10% | 360 | 1,831 | 1,265 |
| Only ordinary sums, uniform 10% | 0 | 0 | 0 |
| Two coherent changes, healthy premium channel | 3,200 | 3,200 | 3,200 |
| Two coherent changes, shared premium fault | 3,200 | 3,200 | 3,200 |

At two credits Compass still missed 69 in uniform 25%, 42 in the step
and 26 in the all-twin moving bank. At four it recovered all rows in all
the single-fault scenarios tested. The ordinary-only generator was easy
for the free screen. A high success rate there alone would say little
about detecting plausible wrong answers.

## What the Compass learned

After seeing the primary results, we repeated the moving-bank conditions
with the same paid interfaces and altered histories. These [controls](controls.py)
are exploratory. The policies still audit with the same cadence and budget.
Only the information used to rank the banks changes.

| Evidence for ranking | Mixed wrong | Twins only wrong |
| --- | ---: | ---: |
| All | 89 | 360 |
| Randomly rename banks each block | 675 | 1,836 |
| Free alarms only | 89 | 1,831 |
| Random audit evidence only | 115 | 360 |
| Clear all history | 690 | 1,831 |

Each row has complete coverage. In the mixed case the free alarms already
located the unreliable bank. When every initial error was plausible,
random checks supplied the only useful history. Renaming the banks
largely removed the advantage. This is evidence for tracking a persistent
source of errors. The controller cannot predict an arbitrary fault or
infer a calibrated per-case probability from this score.

## The boundary of one trusted bit

For a complete record (A,B,C) with one altered exponent, try fixing each
term by the other two. Reject invalid order, bad arithmetic, loss of
coprimality or any change beyond one saturated prime coordinate. With
C fixed, the larger addend lies in [C/2,C). Two possible values in that
interval cannot differ by a nontrivial integer prime-power factor. At
most one addend repair survives. The only other candidate fixes C.

If two candidates survive, their totals differ. Ask if the true total is
divisible by the lowest power of a differing prime that separates them.
The public cap forces that threshold above two here. A reliable bit
selects the correct candidate. In the earlier example with readings
(1,8,3), asking whether 9 divides the true total distinguishes (1,2,3)
from (1,8,9). The [Lean development](../../inquiry/selective_resolution/Resolution.lean)
formalizes a single prime-power shift in either direction, derives
`separateRepairs` and `atMostTwoRepairs`, and checks both via FormalGen.
The proof assumes the true equation is admissible. It does not certify
the Python policies or the reliability of an external sensor.

The test suite reproduces all 24 constructed substitutions (24 required
a bit), 16 changes to the exact 2 channel in the earlier eight pairs
(four required a bit), and 18,828 single-step perturbations through c = 128
at caps one through four (six required a bit). All were corrected.

In the two coherent controls, both changed readings describe the other
valid twin. The complete vector passes arithmetic so the Compass spends
zero premium bits. Even Certify accepts every coherent fault once it can
audit everything. The Challenge policy proactively tests a purchased
exponent and abstains on disagreement. At the largest budget it flagged
2,689 of 3,200 and missed 511 with a healthy premium channel. With the
same fault reaching that channel, it flagged none. A trusted question
can only help when it gets asked and separates the possibilities.

## Reproduction and audit

From this directory in the Lab managed disk-backed Scratch environment,
using Python 3.14, NumPy, SciPy, the local FormalGen installation and
Lean 4.35.0, run these commands offline.

```sh
python3 -B ../selective_resolution/verify.py --check
python3 -B experiment.py --check
python3 -B controls.py --check
python3 -B test_trust.py -v
```

[world.py](world.py) prepares ordinary measurements and a separate
paid channel. [trust.py](trust.py) handles public inference and ranking.
The scheduler adds two smoothed recent fractions, (alarms + 1)/(cases + 20)
and (disagreements + 1)/(explorations + 20), per bank. Only the preceding
four completed blocks count. At each fifth audit starting with the first
it explores at random. An early implementation counted a skipped,
unaffordable candidate toward this cadence. That gave 90 primary errors.
The committed code counts completed audits as specified, checks the count
in each block and reran every condition. All tables use the corrected run.

[experiment.py](experiment.py) charges all operations, replays each
decision against a consumable dictionary of purchased answers and grades
afterward. It verifies restoration of 3,520 tape loans. Results contain
one row per scenario, budget and policy using the supplied column order.
Divide wrong by n for the unconditional silent rate and by n minus abstain
for the error rate among issued answers, leaving that rate undefined when
no answer was issued. The counts are repeated simulation outcomes, not
measurements of natural sensor faults.

carrier: catalytic_tape
geometry: capped prime valuations on ordered sums with hidden faults
tape-native loop: borrow, disturb, restore, reveal paid readings, replay, grade
repro: python3 -B experiment.py --check
hardware dependency: none
