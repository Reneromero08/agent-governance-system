# How the Compass learned to change coordinates

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B switch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only

**The Compass learned a useful way to reorganize its measurements.**
On 36 new devices in scrambled coordinates, the unchanged instrument
reader separated **888 of 980 attainable pairs** with the learned policy
and **172** in the original frame. It improved on 32 devices and tied on
four. Changing coordinates preserves what can be measured. It changes
what the reader finds in a limited number of attempts.

## One device, two ways to read it

![Two response matrices for the first mixed panel](coordinates.svg)

The first mixed device by seed in the [final test](switch_scores.json)
is 10120000. A row records which reversible perturbations change the
response of a button. In the first 16 drafts the reader found no stable
program. Seven column edits later, three independent combinations in
the combined drafts canceled interference. Two added information.

In both matrices the marked rows satisfy **row 1 XOR row 2 = row 6**.
Before editing, their bit masks were 58, 60 and 6. Afterward they were
4, 6 and 2. The relation is easier to see in the second drawing.
The reader constructed `1 2 6` and `7 0 4` there. Both were tested
on the original device and passed FormalGen and Lean. Together they
separated all 24 attainable pairs out of 28 old ties. The remaining
four pairs were beyond this panel's capacity according to the scorer.
The agent itself spent its queue with an untested direction, so it
retained uncertainty about its own limit.

[Recorded proposals](switch_proposals.json), [verified bank](switched.holo)
and [proof bindings](switch_certificates.json) support the diagram.
[Pure Python replay](explain.py) independently reproduces every chosen
edit on all 120 open presentations from the measured responses and
two numbers.

## What was learned and what was supplied

The [previous test](../README.md) supplied both a rank alarm and a
search for a sparse basis. Here the frozen student still proposes button
sequences. A **second** EIGEN_BUDDY NativeEigenCore scores reversible
column edits. We provided the allowed operations, reward, action limits,
cycle check and verification. Training used public calibration matrices
from 48 earlier panels. Neither learner sees the secret signal masks
or held-out answers. The new training took no sensor shots.

Each move XORs one or two other columns into a target. Applying it twice
returns the original matrix. [Coordinate.lean](Coordinate.lean) proves
that any sequence of elementary additions preserves zero XOR for every
list of button responses. A two-donor edit is two such additions to the
same target. The worker also checks the actual trace by inversion and
column span. The [existing verifier](../verifier.py) independently tests
the tape for all states and loans and checks each new instrument with
the Lean kernel before acceptance. The program and its interface to the
simulator still rely on software tests.

The strongest learned editor compares an action to doing nothing on
the very same target. Its four native outputs reduce to two effects.
For each button whose target bit would turn **off**, add 8.660730174.
For each that would turn **on**, subtract 5.323448081. Select the
highest positive score, subject to the cycle check and 16-edit cap.

The positive-score threshold is about **38.07%** of the affected bits
switching off. Strict greedy descent requires more
than half. Of the 777 edits actually executed on open presentations
in the last experiment, 628 reduced the number of set bits and 149
kept it constant. On 21 presentations a neutral edit preceded a further
decrease. No edit increased the count. The replay establishes the
observed sequence. It does not identify a causal benefit from each
neutral move.

## Experiments in order

The reader gets 16 drafts before intervention and 16 after, at most
eight sensor trials and at most three installed measurements. All
measurement proposals are committed before seeing the hidden signal.
The scorer compares four withheld states with every compatible state
on independent fresh loans. Each open panel contributes 28 different
pairs with the same initial reading and four exact repeats. The
independent ceiling comes from compensating loan shifts. The panel
is the comparison unit because multiple pairs share the same device.

### 1. Absolute scores

[Protocol](PROTOCOL.md) · [Fit](fit.json) · [Scores](scores.json)

The [first editor](editor.holo) mutated native weights and retained
those that maximized the rank of stable draft programs less 1/32 per
edit. Among 193 candidates, training rank rose from 172 to 184.
On the mixed open panels it recovered 300 of 960 available distinctions,
compared with 152 fixed, 200 at initialization, 224 with the same edits
redirected to different lines and 916 from local greedy descent.
It changed 30 mixed and 12 ordinary panels and preserved all 960
ordinary distinctions. On the separate dense test it tied fixed at
32 of 328. The cycle guard ended 31 of the 36 mixed searches.

### 2. Relative scores

[Protocol](RELATIVE.md) · [Fits](relative_fit.json) · [Scores](follow_scores.json)

For 192 of 193 first-study candidates, the two effects of a non-silent
donor had the same sign. With a silent-donor baseline alone, the best
candidate kept every training panel as it was. We also explored the two
contrasts independently by perturbing them through the last linear
readout of each mutated network. This [second policy](decorrelated.holo)
raised training rank from 169 to 293. Both policies were frozen before
using new seeds.

| Method | Mixed, 36 panels | Dense, 12 panels |
| --- | ---: | ---: |
| Fixed, relative initialization, relative only or erased editor phase | 204 | 32 |
| First trained editor | 292 | 32 |
| Same learned edits routed through permuted lines | 268 | 32 |
| **Relative editor with independent exploration** | **876** | **320** |
| Strict local descent | 884 | 284 |
| Earlier conditional full-span search | 944 | 312 |
| Exact elimination and attainable count | 960 | 332 |

On mixed panels the main policy won 34 times and tied twice against
fixed. Against local descent it won five, tied 22 and lost nine. On
dense panels it beat local descent on five, tied on five and lost on
two. It edited every ordinary panel too, failing the selectivity test.
Its edited sequences ended through a cycle guard or budget. The strong
result here concerns which coordinates to combine. The experiment
does not establish a need for complex attention or neural inference.

### 3. When to change coordinates

[Original switch plan](SWITCH.md) · [Prospective addition](INDEPENDENCE.md) · [Results](switch_scores.json)

We fitted a small decision table around the frozen editor. The first
[fit](trigger.json) counted repeatable drafts, including duplicates.
It chose to edit every time. In one training example all 16 first
drafts were repeatable yet even 32 fixed drafts spanned just one
direction. Editing recovered four. We kept this failed switch and
registered a second observation before generating the next devices.

The [second fit](independence.json) used the number of linearly
independent stable button subsets in the first 16 attempts. Its
[learned rule](independence.holo) invokes the editor at rank **five or
below**. Both fits compared 34 simple rules using paired outcomes on
the same 48 training surveys. They earned the same reward. The second
needed 32 calls in training, compared with 48.

| Open presentations | Calls | Fixed | Learned switch | Attainable |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 28/36 | 980 | 980 | 980 |
| Two coordinate changes | 34/36 | 896 | 976 | 980 |
| Fully mixed | 36/36 | 172 | 888 | 980 |
| Dense random masks | 12/12 | 32 | 304 | 328 |

The first three rows are **the same 36 devices** in three presentations,
with matched hidden signals, taps, samples and draft randomness. The
last row uses unrelated devices. They are new seeds for this study.
Each presentation pays for its own calibration. Comparisons across
studies change seeds. The numbers above support within-study contrasts.

The learned switch matched always editing on **all 120** open
presentations with 110 calls. The earlier hand alarm applied to this
same editor matched the scores with 80 calls. The hand alarm knows
the available rank. The fitted switch only sees the rank already
found. Shuffling the learned calls gave 816 instead of 888 distinctions
on the mixed panels, a difference concentrated in three devices.

The decision to edit was fixed before second drafts. Independent
replicas ran the selected policy and its opposite. Other switches
select from these same two measured outcomes. The deployment command
runs only the selected path.

| Open totals | Edits inspected | Acquisition shots | Pulses | Evaluation shots | Pulses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 0 | 28,764 | 413,712 | 13,056 | 278,016 |
| Learned switch | 303,258 | 28,788 | 357,936 | 20,096 | 397,568 |
| Always edit | 317,778 | 28,788 | 357,936 | 20,096 | 397,568 |
| Hand alarm with learned edits | 275,484 | 28,788 | 358,512 | 20,096 | 398,080 |

Skipping calls saved offline computation. It saved no sensor shots
against always editing. The reader and editor each use a four-value
neural table per loaded policy. Candidate counts refer to table-based
action scores. Each call inspects up to 16 menus. Full-span enumeration
and binary elimination have different operations.

The last selected path installed 314 verified measurements. It split
**zero of 640 exact copies** across 160 presentations. It accepted
nothing on the 40 sealed controls. It certified exhaustion on 28 of
them, while 12 spent their proposal queues. Those 12 limits remain
unknown to the observer. The verifier and the held-out evaluator have
different jobs.

## Reproduction

The [previous experiment](../README.md) stays frozen. The original
four Eigen source hashes still match through `910881ef`. The shared
distillation initializer, Gemma probe helpers and pinned vocabulary
interface are outside this reader. A pinned-model compatibility check
runs before acquisition. No EIGEN_HOLO source needed an edit.

Two implementation corrections are part of the record. Before the
first scoring, the trace check rejected a cyclic edit whose destination
had leaked into the returned frame. Commit `cd1d26b8` fixed the guard
and retrained with the same data and settings. The earlier 286 training
figure is invalid. After acquisition, the scorer required the public
bit count. Commit `cd542f6d` supplied that field from the device.
Only the source reference changed in the proposals from `2b80824d`
to `cd542f6d`. Every queue and certificate replayed unchanged.

From the Lab root with managed disk-backed Scratch, the Lab Python
3.14.4 environment, PyTorch 2.13.0+cpu, NumPy 2.5.1 and Lean 4.35.0,
run the following commands.

```bash
P="$(realpath ../../.venv-linux/bin)/python"
cd CAT_CAS/active/birth_of_a_compass/self_expanding_compass/learned_coordinates
export PATH="$HOME/.elan/toolchains/leanprover--lean4---v4.35.0/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet --check SHA256SUMS
python3 -B explain.py
"$P" -B switch.py live
"$P" -B study.py check
"$P" -B follow.py check
"$P" -B switch.py check
```

The three checks refit the policies, regenerate proposals, check
FormalGen and Lean, compare the stored bytes and run the regression
tests. [Live mode](switch.py) supports `--kind ordinary`, `partial`,
`mixed` or `dense`, plus `--size`, `--seed` and `--sealed`. Dense
panels use nine lines. Live mode operates without writing new fixtures.

## Next step

Can the reader decide **when to stop during an edit sequence**?
Hold the learned choice of direction fixed. Compare stopping before
the first neutral move, stopping by a learned continuation value and
the current cycle guard. Charge offline moves and sensor shots, and
measure any lost distinctions on fresh panels.

carrier: catalytic_tape
geometry: the family of programs that cancel the measured loan dependence
tape-native loop: borrow, perturb, extract phase, undo, learn a new basis, verify, restore
repro: python -B switch.py check
hardware dependency: none
