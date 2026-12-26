# When can a Compass ignore the wiring?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover the addressed setting without decoding the hidden wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration

**The Compass can leave the wiring ambiguous and still give exactly
the same transcript under every allowed fault.** One additional
calibration question at five of the original 203 endpoints was enough.
Those endpoints cover 16 of 315 wirings. The controller keeps all the
original placements. Even changing the wiring before each reply cannot
make it choose the wrong setting.

The [previous experiment](../blind_deployment/README.md) established
how much evidence buys correct action. The [protocol](PROTOCOL.md)
at `00162bd2` asks what it costs to stop the action itself from giving
away any more of the wiring. The guarantee starts **after calibration**.
The calibration answers can reveal a great deal.

The [inventory follow-up](../../phase/calibration_stock/README.md) prices
every calibration budget for the eight-family panel. It also gives a
16-family example in which identical transcripts cost one extra copy
even though recovery already tolerates changing wiring.

## What the controller sees

Eight named families occupy the leaves of a perfect binary tree in
one of 315 ways, counting equivalent left and right swaps once. Each
family has two private settings. Each observer has local letters of
frequencies 1, 1, 2, 4 and 8. Order the two private letters by local
name and identify each other letter by its frequency. The target is
the addressed family and its private choice, one of 16 possibilities.

Calibration is reliable. Each answer is a binary test on the class size
seen when one family presents a setting to another. During deployment
each installed copy answers one binary predicate of its local letter.
One arbitrary reply may be inverted. A transcript includes the questions
in these local coordinates, replies and stopping time. The policies
never receive the true tree or a global dictionary of letters.

| Requirement, 28 copies | Worst calibration answers | Worst deployment replies |
| --- | ---: | ---: |
| Correct on every fixed wiring, previous minimum | 8 | 9 |
| Also identical on every clean run for the same setting | 8 | **11 minimum** |
| Identical for the same setting and same faulty copy | 8 | Impossible at any depth |
| Correct even if the wiring changes between replies | 8 | Impossible at any depth |
| Both stronger requirements, selective extra question | 9 | 10 |
| Both stronger requirements, identify the wiring first | 9 | 8 |

The impossibilities include redesigning the calibration strategy.
Ten replies are optimal on the ambiguous pairs kept by the repair.
Eight suffice if calibration can instead identify the whole tree.
The last two strategies keep different amounts of uncertainty.

## What changed on the original runs

All controllers below recovered the correct setting on **146,160 of
146,160** fixed-wiring assignments each. This includes every possible
bad copy, even one never used, and no fault. For each target and fixed
fault choice we compare all wirings remaining at its endpoint. Count
each assignment in a group whose transcripts differ.

| Controller | Clean runs varying by wiring | Runs varying with bad copy held fixed | Wrong paths with changing wiring |
| --- | ---: | ---: | ---: |
| Original | 84 | 4,430 | 6,242 / 104,320 |
| Require clean equality | 0 | 2,190 | 2,345 / 97,604 |
| Also require fault equality where possible | 0 | 170 | 321 / 94,570 |
| Add one calibration answer only where necessary | **0** | **0** | **0 / 96,512** |

In the first three rows 218 wirings are ambiguous, with 3,488 clean
runs and 97,664 named bad-copy assignments. Of the original 84 varying
clean runs, 20 single out one wiring assuming no error. Only 18 single
out one wiring if an inversion is possible. Asking if the wiring was
fully identified understates what the controller learned.

The repair leaves **214 wirings ambiguous** in 107 pairs. Four more
wirings become singletons. All 3,424 clean runs and 95,872 named
bad-copy assignments in those pairs keep the same transcript across
both alternatives. On this uniform enumeration the mean clean cost
fell from 5.756 to 5.445 deployment replies. These are observed means
for the chosen controllers. The search optimized feasibility at a
worst-case limit.

Changing-wiring counts branch on every possible answer at every step.
They count paths per endpoint, setting and bad-copy choice, merging
wirings that give the same bit. They are neither assignment counts
nor probabilities.

## Why an extra question can do what more replies cannot

Consider the endpoint containing wirings 51 and 264. With 28 copies,
four families must have three copies and the other four must have
four. Only two assignments survive the earlier fixed-wiring test.

* Leave families 0, 1, 4 and 5 at three. Each observer outside 0 and
  1 can see a size-eight letter from either 0 or 1 in some compatible
  wiring. The adversary can choose the appropriate wiring separately
  at each observer.
* Leave 2, 3, 6 and 7 at three. The same obstruction holds for 2 and 3.

Those pairs cannot be distinguished reliably on that equipment.
The proof allows arbitrary adaptive questions. A calibration bit
can remove one of the competing wirings before this problem arises.
The original five obstructed endpoints all require another question
if the existing calibration tree is extended. Exactly one works on
each. The number 16 refers to that tree, with no claim of minimal
frequency among redesigned trees.

## Two follow-ups

**Reliability alone can still expose the wiring.** On wirings 165
and 174 a second ten-reply controller got all 642 possible switching
paths right. Five of 16 settings gave different clean transcripts.
For family 1's second private setting, the bit strings are `00001010`
and `00001000`. The seventh question asks family 6 whether the letter
is private or has size two. One wiring makes 6 the sibling of 1.
The other puts 6 in the opposite half. Both runs end with the same
correct answer. The [witness](converse.py) checks that each question
has settings forcing each honest answer. The controller that preserves
equality achieves the **same worst-case cost** on this pair.

**The calibration threshold survives changes to the fault allowance.**
For any nonnegative integer f, the fully informed minimum is
**12 + 16f copies**. At that inventory, nine reliable answers are
necessary and sufficient for either fault equality or correctness
under changing wiring. The same selective repair works. The general
construction uses at most 16f + 5 deployment replies. The specialized
one-fault controller needs only ten. See [the argument and independent
checks](AUDIT.md).

These are finite synthetic observers with trusted calibration, reliable
local frequency lists and stable family names. The changing-wiring
adversary must stay inside the set that calibration left possible.
The result says nothing about arbitrary changes of meaning, noisy
calibration, or physical geometry.

## Reproduction

Use the Lab's managed disk-backed Scratch environment, NumPy, rustc,
Lean 4.35.0 and FormalGen. Run from this directory.

```sh
python3 -B experiment.py --check
python3 -B proof.py --check
python3 -B -m unittest -v test_wiring
```

[Measurements](results.json) and [kernel audit](proof.json) cover
different parts of the argument. The [audit notes](AUDIT.md) explain
the search, its assumptions and the exploratory additions.

carrier: catalytic_tape
geometry: equivalent observations, hidden wiring changes and fault-tolerant actions
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
