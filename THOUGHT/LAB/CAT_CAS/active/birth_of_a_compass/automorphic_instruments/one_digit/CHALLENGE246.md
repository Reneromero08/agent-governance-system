# Study 246. Which assumptions should the Compass challenge?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade246.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover influential assumptions from anonymous intervention results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model

**Yes. The Compass found all three controls that could change a warning,
without seeing their names, values, locations or number.** It identified
them in all 2,184 placements among 14 buttons. On a selected hard
example, none of the buttons worked alone. Pairs exposed all three.

A warning means that at least two rank assignments could still give the
same message under [Study 245's public model](LANGUAGE245.md). A button
asks what would happen if an error allowance vanished. The readings
stay fixed. All 76 numerical Picard levels were already on disk.

## One quartet gives the whole argument

Take levels **5, 32, 34 and 35**. In order of the first prime contrast
they are 32, 34, 35, 5. Their two close pairs have gaps 0.019163498578
and 0.015792144216. A simultaneous swap of both pairs preserves parity.
There are 12 possible pairs of conflicting rank assignments.

![One quartet and all eight choices of allowances](BLIND246.png)

The chart names the controls after decoding. X and Y denote uncertainty
in the prime contrasts at norms 5 and 13. P denotes uncertainty in the
mixed pilot reading. Fourteen anonymous buttons were available. Only
buttons 12, 5 and 10 respectively affected the answer, counting from 1.

* Removing X alone leaves a cutoff of 0.019700495314. The larger gap
  still fits by about 0.000537.
* Removing Y and P together leaves 0.028300000000. All 12 conflicts remain.
* Removing X with Y lowers the cutoff to 0.015112668829. Removing X
  with P lowers it to 0.004587826484. Either pair clears the warning.

The learned condition is **X and (Y or P)**. X is required even though
it achieves nothing alone. Looking only at the seven or fourteen
individual changes gives exactly the same response as a locked panel
on this example. The silent subset was chosen for that property.
It did not supply the reader with a solution or a count of controls.

## What crossed the boundary

The [plan](PLAN246.md), [blind reader](blind246.py),
[training adapter](learn246.py) and [record](learned246.json) were
committed at **c006dae80** before grading the later levels. Training
used 331 nominal quartets from the earlier 43 levels. We had previously
inspected the archive and counted silent examples. The test concerns
which information the algorithm receives.

The old arithmetic learner was told which three channels it could
adjust. Simply removing this parameter would have left a shortcut.
Those three columns stayed constant throughout calibration.

Here the discovery worker receives only the number of buttons and an
initial bit per anonymous context. It can ask for any subset of buttons
on any training context. A fresh simulation starts from the original
readings each time. The answer is one bit, indicating whether the
warning is clear. The worker never sees the numerical columns, label
vectors, status of a write or changed input values. On the 14-button
panel each input has an extra inert address. The two addresses are
observationally identical before intervention.

We supplied the interface and **monotonicity**. Removing additional
uncertainty cannot restore a conflict once all conflicts have gone.
The reader chooses the subsets. For a chosen setting on the controls
it already knows, it compares leaving every unknown button off with
turning every unknown button on.

1. If the answers agree, monotonicity fixes every intermediate setting.
2. If they differ, bisect the changing group until two settings differ
   by one button with opposite replies. This witnesses its influence
   in that context. Keep the new address and test the remaining groups.
3. Retain every minimal set that clears and every maximal set that
   fails. A set is minimal if none of its proper subsets works. Two
   minimal sets can have different numbers of buttons.

There is no stopping rule that assumes three effects. The procedure
stops when every setting has a determined answer. On the full sample,
62 initial warnings needed probes. The other 269 contexts were clear
before any removal, so monotonicity settled them immediately.

## Discovery, verification and replay have different costs

| Panel | Initial warnings | Effective buttons found by testing each alone | Last effect witnessed | All responses certified | Minimum verification cost |
|---|---:|---:|---:|---:|---:|
| Seven buttons | 62 | 3 | 29 | 402 | 192 |
| Fourteen buttons | 62 | 3 | 33 | 407 | 192 |
| Silent subset, seven buttons | 12 | 0 | 11 | 99 | 45 |
| Silent subset, fourteen buttons | 12 | 0 | 16 | 105 | 45 |

Counts in the last three columns are additional one-bit replies in
the recorded order. The time of the last effect is a hindsight statistic.
The reader cannot know at that instant that it has found every effect.
A group counts as one reply. The full seven- and fourteen-button
sessions requested 1,349 and 2,947 individual button activations.
Exhausting every nonempty subset on the 62 warnings would take
7,874 and 1,015,746 replies respectively.

The verification cost has an exact interpretation. For an arbitrary
monotone table per row, flipping a single minimal success to failure
preserves monotonicity. Flipping a maximal failure to success does too.
A verifier must check each such boundary point unless the initial bit
already gave it. Conversely those replies imply every other answer.
The 192 replies are necessary and sufficient to check a proposed full
table in that model. We have no optimality claim for learning it blind.

The [audit](audit246.json) independently rebuilt these boundaries.
It checked all 210 placements of three distinct controls among seven
and all 2,184 among fourteen. In each placement the identified set and
the entire response table agreed. On the 14-button silent subset the
last effect was witnessed after 10 to 16 probes, median 14. The first
quartet above already exposed all three. This is a claim about locating
effective addresses. That quartet alone cannot distinguish Y from P.

The 12 silent examples preserve all 132 underlying labels under any one
removal. Four more preserve the warning while some labels change.
The separate 16-row test found the same three buttons with zero
singleton witnesses. On the full 331-row panel, single tests suffice
to locate all three somewhere. They miss the conditional relationships.

### What silence cannot establish

All 42 ways to allow just one of the three controls at one of 14
addresses on the silent subset produced the same binary behavior as
locking everything. A functional test cannot distinguish a locked
control from a change with no visible effect. The [tests](test_246.py)
also check all 168 monotone functions of four buttons. The audit
constructs a nonmonotone counterexample by flipping one unasked
combination while preserving every paid reply. The guarantee relies
on the specified intervention model.

## What transferred to the held-out levels

Only after blind discovery did we pass the seven-button reader's
chosen addresses to the unchanged [arithmetic learner](reader245.py).
That later stage received numerical inputs, the original 331
multi-label lessons and **875 more software queries of 132 labels
each**. Those richer responses were unavailable to the discovery
worker. Arithmetic recovery retains all five spacing tests and
matches the 132 compatibility conditions algebraically.

The [grader](grade246.py) repriced all 21,374,050 signed quartets.
The extra communication was again 39,849 bits per replay. No measured
rivals remained, nominal or stressed. We also checked the graph under
all eight removal settings using independent interval endpoints.
The 27,101 warnings required 216,808 explicit comparisons per replay.
The other quartets are clear for every removal by monotonicity.

| Panel | Public warnings | One removal | Two removals | Three removals |
|---|---:|---:|---:|---:|
| Earlier 43 levels | 3,054 | 2,665 | 374 | 15 |
| Disjoint later 33 levels | 610 | 584 | 25 | 1 |
| Mixed | 23,437 | 20,809 | 2,524 | 104 |
| All | 27,101 | 24,058 | 2,923 | 120 |

Each entry gives the smallest number of allowances whose removal
would eliminate the public warning. A public warning can already be
resolved by the actual y and pilot readings. These numbers do not
measure experimental effort or promise a way to eliminate physical
noise. Both replays gave this distribution.

The signed quartets are correlated. Of the 120 hardest, 112 have
four distinct level IDs and reduce to **28** unsigned sets. The only
three-removal example in the disjoint panel uses both signs of
levels 49 and 50. The two-removal result there includes 20 quartets
with four distinct IDs. No new spectral band was used.

## A shorter policy after calibration

![Seven nested intervention effects and the two-question policy](CHAIN246.png)

This secondary analysis followed inspection of the scores. The
[policy builder](policy246.py) used only the blind reader's training
boundaries and anonymous addresses. It compiled two trees at **d9952093d**
before the [independent policy replay](law246.py). This is a
retrospective compression result.

Each intervention clears a set of warnings. The reader's training
responses put those sets in strict inclusion order. After restoring
the physical names, the order from weakest to strongest is

$$Y < P < Y+P < X < X+Y < X+P < X+Y+P.$$

A single scalar explains the chain. For sorted centers $a<b<c<d$,
the smallest cutoff at which a rotation or two disjoint swaps can
hide is

$$g=\min\{c-a,\ d-b,\ \max(b-a,d-c)\}.$$

The first two terms cover close triples. The last covers two pairs.
At any setting a warning remains exactly when $g$ is at most twice
the sum of the remaining allowances in common x units. Equality
counts as a warning. Every removed set subtracts a fixed amount,
so its place in the ordering is the same across quartets. Changes
in relative calibration can change that order.

For a new warning, ask whether eliminating X alone would clear it.
If so, one removal suffices. Otherwise ask whether eliminating X and
P together clears it. If so, choose that pair. If both fail, all
three are needed. X is the strongest single intervention and X with
P is the strongest pair. One binary answer cannot distinguish all
three possible minimum sizes. Two suffice. To recover every minimal
alternative, the seven response patterns require at least three
answers. The second tree attains three.

The [replay](law246.json) independently joined pairs and triangles.
The two-question policy chose a minimum-size solution on 27,101 of
27,101 warnings in each arm, using 30,144 replies. The full alternative
tree used 80,169. These counts apply to a calibrated observer relying
on the yes/no interface. With the recovered formula and numeric
readings in hand the answer can instead be computed directly.

## Reproduce

Use the Study 245 Python environment and managed disk-backed Lab
Scratch. The [intervention sweep](audit246.py) and [measured replay](grade246.json)
retain the control failures as well as the transfer scores.

~~~bash
set -e
for step in learn grade audit policy law figure
do
    bash ../compass_cpu.sh "${step}246.py" --check
done
bash ../compass_cpu.sh -m unittest -q test_246 test_245 test_244 test_243 test_symmetry242 test_discover242 test_mera242 test_242 test_band_audit242 test_hop242
~~~

carrier: catalytic_tape
geometry: minimal interventions and maximal unresolved sets on public conflicts
tape-native loop: borrow and reorder wave records, extract contrasts, restore and verify SHA-256
repro: bash ../compass_cpu.sh grade246.py --check
hardware dependency: none
