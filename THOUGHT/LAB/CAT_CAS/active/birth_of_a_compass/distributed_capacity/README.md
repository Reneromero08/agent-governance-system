# What can two observers buy together?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn the order and cost of using complementary observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic coordinate panels with reliable calibration and private binary markers
OFF-FRAME: resolves the addressed private setting

**Each observer alone saves five copies. Together they save 35.**
One observer sees a row, another a column. Neither identifies a
square by itself. Together they can distinguish all 36 squares.
The question is how cheaply they can do it when any reply could be
wrong and the questions must keep the wiring private.

| Active external distinctions | Minimum installed copies at one fault | Saving |
| --- | ---: | ---: |
| Neither | 151 | 0 |
| Rows only | 146 | 5 |
| Columns only | 146 | 5 |
| Both, one-way dependency | **116** | **35** |
| Both, reciprocal dependency | **117** | **34** |

This is a synthetic grid with 38 families. The two observers are
possible targets themselves. Each family has two private settings.
A copy can answer one binary question at its own family. The
controller must name the right family and setting under up to one
inverted answer. It must ask and receive exactly the same sequence
across all allowed wirings for a fixed target and fault pattern.

The [registered experiment](PROTOCOL.md) predicted the two joint
prices. A [follow-up comparison](comparison.json) disabled exterior
signals while keeping every private marker, family and fault rule.
The 25 and 24 extra copies saved beyond the sum of individual
savings concern **installed stock**. The costs of obtaining a
calibration, solving the schedule and executing a particular path
are separate.

## The one-copy difference

Call the row observer A and the column observer B. When A is the
target, B could see any of its six letters. While A remains possible,
a column question at B could give different answers for the same
target under different wirings. So the controller has to settle A
first. We write A -> B.

With only this arrow, B as a target has a stable letter at A.
A can send a four-bit word. Its private settings use 0000 and 1111.
The six possible rows use the six words with two ones. If A remains
possible, every competing target has already spent the fault, and
the controller can finish with private tests. Otherwise B can now
answer column questions.

Add just the reverse arrow. **The old policy leaks information on
its very first question.** For the first shuffling, observer 17
used to receive one possible exterior letter for target family 27.
With reciprocal dependence it can receive six. Three of those
letters produce yes, three produce no. The [matched replay](results.json)
changed just that one cell of the public support table.

The Compass spends two membership questions at one observer to
rule it out after two negatives. A yes has a separate fault-aware
continuation. On the all-negative path the controller uses the
other observer and returns to the first for three bits addressing
six possibilities. That first observer needs **five** copies.
The [lower bound](AUDIT.md) rules out every 116-copy strategy
here, even if it interleaves questions and reallocates the stock.

| Allowed inversions | One arrow | Both arrows | Cost of the cycle |
| ---: | ---: | ---: | ---: |
| 0 | 42 | 43 | 1 |
| 1 | 116 | 117 | 1 |
| 2 | 192 | 192 | 0 |

With two permitted inversions the local supply is large enough
to screen one observer and still ask three coordinate questions.
The cycle remains. Its extra price vanishes.

## What the Compass learned to calculate

For the [specified class of coordinate panels](AUDIT.md#model),
find the cheapest set of observers to screen so that every remaining
dependency can be handled in order. This is a weighted directed
feedback vertex set. Its cost is exactly the extra stock required.
The weights follow from alphabet size and the allowed errors.

On a 6 x 4 x 4 grid with reciprocal dependencies between the first
observer and each of the other two, screening the center removes
both cycles for one extra copy at one fault. Screening **both**
smaller observers costs zero extra. The controller chose the latter
and used 300 copies. Every target and single fault passed.

Counting dependencies also loses information. The two diagrams
below have the same incoming and outgoing counts at every named
observer. With six letters per observer and one permitted inversion,
the first costs 76 copies on the sparse panel, the second 77.

```text
1 -> 2 -> 0 -> 3          1 -> 3       0 <-> 2
```

## What was checked

* All 4,164 loopless directed graphs on two to four labeled
  observers. Among four-observer graphs, 19 of 170 groups defined
  by the sorted pairs of outgoing and incoming counts had mixed prices.
* Across the registered panels, 12,928 policies with symbolic budget
  checks and 480,722 concrete target and fault assignments. The
  [signal comparison](comparison.py) added 135,584 assignments
  excluding reruns of the joint policies.
* An independent [small game](game.py) explored 395,637 adaptive
  states. [FormalGen](proof.json) checked 86 Lean declarations,
  including 17 additions. The general lower bound is conditional on
  the sensor, accounting and minimum-cost hypotheses. The attaining
  algorithm has a separate [construction and audit](AUDIT.md).

These results assume reliable support tables. Ordinary families
have distinct coordinate tuples with the required axis witnesses,
alphabet sizes are even, and an observer sees another observer at
either its baseline or its entire exterior alphabet. The [partial overlap study](../partial_overlap/README.md)
extends the rule to unions of supports and odd alphabet sizes on
two panel families. General incomplete witness sets remain open.

## Reproduce

The protocol was committed as `05406c08`. Run in this directory with
the Lab Python and Lean environment.

```sh
python3 -B experiment.py --check
python3 -B proof.py --check
python3 -B comparison.py --check
```

carrier: catalytic_tape
geometry: directed overlaps between coordinate observers and a fault budget
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
