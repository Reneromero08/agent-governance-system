# The Compass learned to combine its own answers

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to complete a diagnostic from its own incomplete results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only

**The second learning cycle passed the [protocol](PROTOCOL.md).** With
the previous search left intact, the new rule rescued 16 of 40 unfinished
fresh panels. A supplied change in search order let it solve the other 24.
The full reader matched direct binary elimination on all 96 new panels.

[Try the six switches](example.html) · [Use the stored reader](ask.py) ·
[Inspect the scores](scores.json) · [Inspect the proof](Emitted.lean)

## One cancellation the first search missed

On fresh panel 145, the first reader found 48 minimal cancellations and
hit the limit of 16,384 distinct rank queries. It correctly withheld its
answer. Three programs it had already found were

| Program | Buttons, numbered from zero |
| --- | --- |
| D | 2, 6, 7, 8, 11, 13 |
| E | 0, 1, 2, 3, 8, 11, 14 |
| F | 0, 3, 4, 5, 6, 11, 15 |
| D ⊕ E ⊕ F | **1, 4, 5, 7, 11, 13, 14, 15** |

Button 2 occurs twice and drops out. Button 11 occurs three times and
stays. The result zeros all ten response lines, has no stable proper
nonempty subset and fits the eight-button trial limit. The original
search had never visited that answer. The [trace](repairs.json) shows
this decomposition using six starting programs from the faster schedule.
All six were also present in the earlier working set.

Those six independent choices give a precise sense in which a cube
appears here. The coefficients form a six-dimensional binary cube.
Toggling one coefficient changes the physical selection by a whole
program. There are 64 combinations, 63 nonempty cancellations, 56
minimal ones and 37 minimal ones that fit the trial limit. The cube
describes this choice of coordinates. Its edges need not correspond
to single physical buttons.

## Where the feedback came from

The [controller](reflect.py) reopened the frozen [aperture](../discovery/aperture.holo)
and reproduced the previous published results. Changing the order of
buttons and the basis of the response lines should preserve cancellations
after mapping the button names back. The unfinished searches disagreed
on 10, 4 and 7 entries on old panels 6, 11 and 67. The predecessor made
no false claims there. Its publication policy returned unknown. A
stream restricted to its 117 successful panels did not trigger training.

We already knew about the three truncations. We supplied the consistency
test, an operation language, stability feedback, search schedules and
a proof template. The controller received no failure indices or answer
table. It detected the discrepancy, made 8,256 ordered pairs from its
own completed outputs, sampled 512 pairs from 65 panels, trained EIGEN_BUDDY
and admitted a checkpoint without changing any proof after selection.
No failed panel supplied practice examples.

The task was to make a third distinct nonempty stable selection. Two
bits at a button and two more at its cyclic neighbor address one bit of
an unrestricted 16-bit table. All five native runs emitted **0x6666**,
which ignores the neighbor and keeps the current button exactly when
the two inputs disagree. This is XOR, or symmetric difference.

| Seed | Initial hits | Best hits | Update | Shuffled feedback | Uniform search | Phase erased |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 86300 | 1 | 512 | 11 | 2 | 182 | 0 |
| 86301 | 0 | 512 | 9 | 7 | 78 | 0 |
| 86302 | 1 | 512 | 12 | 3 | 126 | 0 |
| 86303 | 2 | 512 | 8 | 2 | 266 | 0 |
| 86304 | 2 | 512 | 17 | 13 | 190 | 0 |

Each search drew 672 programs. The shuffled learner still used true
practice performance to pick a checkpoint. The [training log](training.json)
also includes a simpler exhaustive control. Trying the 16 context-free
rules found XOR with the same 512 hits. Binary stability itself is
evaluated by XOR of calibration responses. The new result is the
feedback loop learning to apply that algebra to *sets of buttons*.
This experiment establishes no special neural advantage.

## Untouched search versus a new schedule

The [first reader](../discovery/REPORT.md) learned to hide one button
at a time. The direct repair runs it unchanged, then tries the new rule
only on its withheld working set. The [second schedule](compose.py)
uses the same rotations to follow a path down to a single cancellation.
For each active button dropped on that path, it takes another path that
keeps that button. The resulting seeds are independent because each
has a button missing from all earlier seeds. At every step a new seed
can be combined with each already generated word. The guard checks
every result against calibration and demands exactly 2^d − 1 distinct
nonempty words for binary nullity d before publishing the minimal ones.

| Cohort | Panels | First reader | Same search + learned rule | New schedule + rule | Minimal recovered |
| --- | ---: | ---: | ---: | ---: | ---: |
| Connected graphs | 24 | 24 | 24 | 24 | 747 |
| Six relations, mixed | 24 | 8 | 24 | 24 | 1,247 |
| Seven relations | 8 | 0 | 0 | 8 | 755 |
| Eight relations | 8 | 0 | 0 | 8 | 1,166 |
| Nine relations | 8 | 0 | 0 | 8 | 1,768 |
| Small controls | 12 | 12 | 12 | 12 | 100 |
| Repeated responses | 6 | 6 | 6 | 6 | 162 |
| Overlength | 6 | 6 | 6 | 6 | 6 |
| **All fresh** | **96** | **56** | **72** | **96** | **5,951** |
| Historical, scored separately | 120 | 117 | 120 | 120 | 968 |

The direct repair recovered 862 minimal cancellations on the 16 fresh
rescues. A [post-score replay](recovery.py) found 734 in the original
working sets and **128 missing**, 62 of which were legal under the
width limit. On one of the 16 panels all minimal words were already
present but the original search could not certify completeness. On the
24 remaining failures the old traversal hit the cap before finding a
single leaf. The gain there depends on the supplied search schedule.

With composition disabled and the same new leaf schedule, the count
guard released 10 complete answers. With no leaves it released two,
both with zero nullity. These controls test dependence on both
components under this guard. An independent elimination routine solved
all 96. No previously complete answer was lost.

## What was verified

- [Sealed memory](successor.holo) embeds the original packet, new
  weights, trigger, trajectory and proof commitments. A fresh process
  denied the historical data reproduced the warm result exactly.
  Changing the basis and order preserved all 216 published answers.
- [Independent enumeration](exhaustive.py) inspected every nonempty
  subset on the 96 fresh panels, 5,187,744 in total. It replayed the
  support queries, verified all 11,050 nonempty stable words generated
  by the successor, and matched all 5,951 inclusion-minimal ones.
  Of those, 5,192 fit the eight-button bound.
- The reader also correctly predicted whether a legal cancellation
  remains under all 5,187,840 button-availability patterns, including
  the empty ones. There were 2,524,814 yes and 2,663,026 no answers.
  These are correlated consequences of 96 calibrations.
- The [prewritten proof](Rule.lean) was instantiated by changing only the
  emitted integer. FormalGen and Lean checked preservation of parity,
  completeness from valid distinct words of the right count and
  minimal filtering. The count assumes correct nullity. The
  [linked measurements](chain.json) are fixed empirical observations.
  The Lean proof does not prove the optimizer, Python implementation,
  or future performance.
- Rank requests fell from 1,025,775 to 24,785 on the fresh set, with a
  maximum of 517 on any one new panel. The new schedule also made
  10,492 compositions and 11,050 direct stability checks. This measures
  rank work only. The reader still materializes exponentially many words
  as nullity grows. The shared calibration used 15,288 simulated shots
  and 61,152 pulses with verified restoration. No new sensors were
  installed. The original sensor fallback had already separated all
  attainable pairs on the earlier stress test.

## Replay and next test

From this directory, use the Lab Python with CPU PyTorch and Lean 4.35.0.

```sh
python -B run.py check
printf '%s\n' '{"lines":10,"response":[516,235,972,123,874,975,427,398,84,38,681,762,390,327,1014,395]}' | python -B ask.py
```

[The reader](ask.py) accepts one object or an array of public surveys
with 4–12 lines and 1–16 nonzero response masks. Unknown withholds
a search that lacks a full certificate. Absent rules out a cancellation
of at most eight buttons.

The protocol was committed at 1b370882, the learner and proof template
at 385427cd, the admitted packet at dcc5c8cd, the predictions at
36d4a949 and the independent census at c4c0b7b5. The next autonomy
test is whether the controller can recognize a zero-leaf search and
choose a productive traversal itself, with the options fixed before
the failure and a charge for switching.

carrier: catalytic_tape
geometry: a basis and its finite family of binary combinations
tape-native loop: borrow, calibrate, derive, seal, reopen, restore and verify
repro: python -B run.py check
hardware dependency: none
