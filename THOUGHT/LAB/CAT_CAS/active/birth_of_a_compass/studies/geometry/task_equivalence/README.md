# What does the Compass need to know?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer

**Two settings can safely remain indistinguishable if the Compass can
name one command that works in both.** For example, a setting that accepts
commands 2 and 5 and one that accepts 5 and 9 can both use 5. Stopping
at the first success at each setting would miss this opportunity.
If a third setting only accepts 9, joining all three would be unsafe.
Compatibility can fail transitivity.

The [earlier experiment](../../cooperation/fault_depth/README.md) asked for the
composition bit or the exact setting. Here the [task](PROTOCOL.md) is
to act correctly. The Compass discovers which differences matter from
repeatable calibration tokens, binary measurements and success bits.
Each installed observer may return one bit once per deployment.
Calibration, requests, computation and pulses are charged separately.

| Result on the same cyclic instrument | How it was checked |
| --- | --- |
| Exact extra installations for any error allowance | [Lean and FormalGen](CommonAction.lean) |
| At most ten replies for any task under one error | [Local tree edits and composition](ROUTING.md) |
| When nine replies suffice in the worst case at minimum stock | [Placement classification](PLACEMENT.md) |

The [hidden geometry experiment](../../cooperation/unknown_geometry/README.md) varies
the families themselves. It gives an installation law for every finite
binary hierarchy and tests how the arrangement affects reply counts.

## The exact installation rule

There are 31 instrument families. For the algebra, label the 62 settings
by x = d+15+A, with drift d from -15 through 15 and offset A either 0 or
32. Label the pivots p = 0 through 30. One instrument can return any
binary predicate of gcd(64, x-p). Its local alphabet can have seven letters.
The [physical reduction](../../cooperation/fault_depth/README.md#what-can-a-peer-see)
explains the paid implementation and the worst-case restriction.

A pair x = p, p+32 differs only in family p. Pair two families 16 apart
and the four corresponding settings look identical everywhere else.
There are 15 such quartets and one remaining family with two settings.
Call a quartet **hard** if its four menus of working commands are
pairwise disjoint. Let h count those quartets.

Starting with 2f+1 installed copies of every family and allowing f
arbitrarily wrong replies, the smallest expanded inventory is

**31(2f+1) + h.**

* In a hard quartet every action identifies the setting. Restricting
  any adaptive controller to that quartet gives the
  [earlier impossibility](../../cooperation/fault_depth/INSTALLATIONS.md) at the
  original stock. An extra copy is necessary inside each such quartet.
* Otherwise choose a pair with a common command. Two local binary
  predicates can give the three classes different nonzero words.
  Outside the quartet both bits are zero. In a hard quartet a third
  predicate suffices for four words. The remaining two settings use a
  single predicate. Each extra layer of 62 private indicators raises
  the distance between any two settings by two. After f layers,
  settings with incompatible assigned commands have distance at
  least 2f+1. The resulting fixed reports attain the lower bound.

[CommonAction.lean](CommonAction.lean) proves both directions in
`minimumStock` for arbitrary nonempty menus. The 22 new declarations
and 18 inherited ones passed the [kernel audit](common.json).
The proof assumes the original inventory is retained. Designing from
an empty bank, pricing training or minimizing pulses poses other questions.

## Learning from anonymous measurements

The [learner](discovery.py) reads three bits for each token and family,
then groups tokens by the columns that distinguish them. It receives
shuffled tokens, columns and independent alphabets. It never receives
the numerical coordinates. It first finds one working command per
token. Known successes give an upper bound on the required purchases.
Treating every untested entry as successful gives a lower bound.
`interval` proves containment. Both completions are possible under the
sole promise of nonempty menus. Extra knowledge of a task generator
could narrow the bounds.

Only a command still possible in at least two rows of an unresolved
quartet could change the purchase. The learner tests these possibilities
until there is a shared success or none remain. [Compilation](selection.py)
uses the resulting records. The [scorer](task_audit.py) opens the
complete table after the plan is fixed.

The main [protocol](PROTOCOL.md) was recorded at `43786e60`.
Each task has 64 commands and accepts a hit on any of its independently
permuted trays. Each row sums 16 separate tasks. A purchase means one
extra registered observer for one task. The common calibration is reused.

| Trays | Paid success tests | Extras after first success only | Minimum extras learned | Tasks brought down to nine replies |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 50,823 | 240 | 240 | 0 |
| 2 | 45,646 | 224 | 197 | 0 |
| 3 | 39,106 | 208 | 139 | 0 |
| 4 | 30,100 | 200 | 69 | 0 |
| 6 | 19,340 | 184 | 15 | 12 |
| 8 | 12,978 | 177 | 1 | 16 |
| 12 | 7,219 | 122 | 0 | 16 |
| **Total** | **205,212** | **1,355** | **661** | **44** |

The last column is the exploratory [placement follow-up](PLACEMENT.md).
It uses identical training histories. The 112 tasks needed 106,395 tests
to find one success per setting, 205,212 to certify the minimum and
444,416 for a full sweep. The selective method paid 686,325 tray pulses.
It saved installations on 94 tasks. All 1,019 chosen pairs had different
menus. Requiring identical menus or demanding full recovery would have
cost 1,680 extras. These totals compare separate deployments.

## Verification and limits

The [fixed reports](common.json) gave valid commands on all 693,718
assignments of task, setting and faulty observer, including no error.
The learner also faced every one of the 64 compatibility graphs on a
quartet, with distance checked at f = 0, 1, 2, 3. The exact formula
applies beyond these examples. The training strategy has no optimality
claim for its number of tests.

Calibration cost 5,766 replies, 375,505 ordinary pulses and 1,065,970
composed pulses. On the first task per tray count, 42,656 replies and
42,656 deliberate inversions were measured through the pulse model and
reused for scoring. Additional registration took 1,449 ordinary pulses.
The tape was restored on all 150 loans in this run, with a separate
93-loan registration receipt. When the command wiring shifted by one
without further training, **646,092 of 693,718** fixed-plan decisions
failed. Stable, reliable calibration matters.

Run these commands here in the Lab environment with NumPy, FormalGen,
Lean 4.35.0 and the managed disk-backed Scratch settings.

```sh
python3 -B experiment.py --check
python3 -B routing.py --check
python3 -B frontier.py --check
python3 -B opening.py --check
python3 -B -m unittest -v test_decisions test_routing test_frontier
```

carrier: catalytic_tape
geometry: learned response partitions and common actions under one error
tape-native loop: borrow, disturb, extract, restore, calibrate, compose, compare, replay
repro: python3 -B experiment.py --check
hardware dependency: none
