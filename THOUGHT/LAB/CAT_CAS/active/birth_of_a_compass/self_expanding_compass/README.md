# Can the Compass build a sense it can use again?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B expand.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only

**Yes, in a finite parity experiment.** A reader combined anonymous buttons
into a repeatable measurement, saved what it could still confuse, then
used a second measurement after restart. The same loop can also certify
that a panel has no further distinctions to offer. The main improvement
came from changing coordinates using the measured interference patterns.
Simple search rules remain competitive.

[Compass home](../README.md) · [Search the reader studies](../COMPASS.html#readers) · [Later controlled comparisons](../knowability_reports/README.md)

## Which part of the learner are you reviewing?

The experiment on this page is the starting point. The folders below contain later readers and tests. Reader numbers follow their own chronology. For example, [Reader 84](recursive_semiosis/REPORT84.md) is [semiosis gate 007](../../../../_research/gates/compass-semiosis/007.result.json). [Counterfactual gate 084](../knowability_reports/maple.md) is a different experiment.

| Question | Read | Inspect |
|---|---|---|
| What actually runs? | [Original loop below](#one-experiment-you-can-resume) | [Entry point](expand.py) · [loop](loop.py) · [reader](reader.py) · [verifier](verifier.py) |
| What survives restart? | [EIGEN_HOLO](#what-changed-with-eigen_holo) | [Session logic](live.py) and [stored decisions](decisions.json) |
| Can it change coordinates? | [Learned coordinates](learned_coordinates/README.md) | [Switch](learned_coordinates/switch.py) and [plain Python replay](learned_coordinates/explain.py) |
| How much memory matters? | [Which histories can share a decision?](learning_what_to_remember/REPORT.md) | [Trust](learning_when_to_trust/REPORT.md) |
| Can it revise its search? | [Reader 42](learning_to_revise_strategy/REPORT.md) | [Reader 62](learning_to_invent_measurements/REPORT.md) |
| Can it use a failed intervention? | [Recursive semiosis](recursive_semiosis/REPORT.md) | [Transfer example](recursive_semiosis/REPORT84.md) and [later boundary](recursive_semiosis/REPORT90.md) |

The [long-term research proposal](RECURSIVE_BOUNDARY_EXPANSION.md) describes the ambition. Check individual reports for what ran. The original next step on this page has a [follow-up](learned_coordinates/README.md).

## One experiment you can resume

Twelve repeatable samples initially give just two readings. Each number
in the diagram is a sample handle. A box means the reader has no
observation yet that separates its members.

![Thirty unresolved pairs become thirteen, then four](relay.svg)

On the [first run](sessions/relay.json), none of the first 16 drafts
gave an independent stable reading. The measured responses allowed five
independent ways to cancel the interference. Changing coordinates exposed
all five in the second batch. The first accepted sequence of buttons was
`9 5 2 3 0 4`. It left samples 0, 1 and 2 together.

A new process checked the [saved relation](sessions/relay.holo), replayed
the proof, and resumed the remaining queue with fresh borrowed bits.
The next accepted sequence, `9 5 8 11`, separated 2 from both 0 and 1.
The [final record](sessions/continuation.holo) still groups 0 with 1.
Every remaining tie has a matching change in the borrowed bits that hides
the difference from every button. That makes further observations of this
kind uninformative. On fresh samples the saved pair of instruments made
24 of 28 distinctions, all 24 available, with zero splits of true copies.
The two sessions used 276 acquisition shots and scoring used another 128.

## What the system learns

1. **Notice a limit.** Four signs give 16 possible preparations. A public
   code reports one to three pair parities. Opposite preparations always
   agree. The reader keeps every group consistent with its observations
   and counts the pairs it cannot distinguish. Four preparations are
   withheld from calibration and search.
2. **Make a measurement.** Each [button](panel.py) flips a borrowed bit
   according to a hidden parity of the preparation and a hidden parity
   of the loan. Flipping one loan line at a time on a fixed sample reveals
   only the change in response. A string of buttons cancels interference
   exactly when these measured binary vectors XOR to zero. Its remaining
   signal can split a group. Each shot extracts the relative change,
   reverses the pulses and repeats to clear the meter.
3. **Propose and verify.** [EIGEN_BUDDY](pointer.py) scores the next
   unused button. The reader gets public observations and a policy.
   A separate [verifier](verifier.py) can see the simulator wiring. It
   exhaustively checks the actual program on every state, loan and
   accumulator value, including restoration. FormalGen locks the specific
   statement and runs Lean before installation. [Pulses.lean](Pulses.lean)
   proves the XOR and reversal identities and the adaptive obstruction
   lemma. For each candidate the kernel checks that the program is legal,
   stable and adds a distinction to the current bank. At a claimed limit
   it checks the compensating shifts for all remaining differences.
   These certificates cover the stated mathematical model. Simulator
   fidelity, worker inputs and reported scores are tested separately.
4. **Carry it forward.** [The controller](loop.py) keeps verified
   instruments. It prioritizes later proposals that are independent of
   the bank and reuse fewer buttons. Fresh observations compare the public
   reading and the outputs of all retained instruments. A second reader
   also [learns from the saved programs](relearn.py) without taking a new
   measurement. A failed search stays unresolved until there is a proof
   of a limit.

## What changed with EIGEN_HOLO

The Compass imports [NativeEigenCore](../../../../EIGEN_HOLO/eigen_buddy/core/engine.py)
and [unit_phasors](../../../../EIGEN_HOLO/eigen_buddy/core/phase.py).
The trained pointer has width eight, two heads, one layer and a readout,
537 parameters in all. Prefix and candidate phases occupy different
token positions. There are only four local binary input pairs, so
inference caches their four scores and sums over loan lines. The
[training record](training.json) pins the engine, attention, phase and
curvature sources used at `b54bbd2c`. They still match through `9e326070`.
The separate [GPT-2 adapter study](../../../../EIGEN_HOLO/holo/weights/pipeline/05_validate/phase/PHASE_REPORT.md)
tests generation. The Compass uses no GPT-2 weights or distilled archive.

The [adapter](geometry.py) uses the CAT_CAS_HOLO_GEOMETRY 1.4.0 hybrid
schema. It checks the external digest and producer, validates the schema,
and reconstructs each partition from its survey and trial history. A
separate policy type carries the exact parameters. The earlier
[trust record](../studies/memory/autonomous_trust/HANDOFF.md) has a dedicated check for
all 21 weights through a Fourier round trip and five updates. The model
archive and these records have different formats. This experiment stores
explicit coordinates and demonstrates continuation. It makes no claim
that this format compresses better or that trust updates drive the sensor.

## Three separate comparisons

A success is a pair of **different** preparations with the same old
reading that the new measurements separate. Each query starts with one
of the four withheld preparations and compares it with every compatible
preparation on fresh loans. Exact copies are checked separately. The
scorer computes the attainable count independently, by looking for a
compensating loan shift. Pairs from the same panel are dependent.

| Study and open panels | Pairs tested | Attainable | Reader | Phase erased | Exact elimination |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original](results.json), 24 | 352 | 348 | 348 | 164 | 348 |
| [Mixed coordinates](mixed_results.json), 36 | 1,008 | 980 | 248 | 304 | 980 |
| [New wiring with repair](frame_results.json), 36 | 1,008 | 984 | 976 | 420 | 984 |

Each study adds 12 sealed controls. The main readers installed nothing
on any of those panels and never split a true copy. They certified the
limit on all sealed panels in the first and last studies. In the middle
study all 12 sealed queues ran out with the limit unknown to the reader.
The wiring, budgets and seeds differ across rows. Compare methods within
each row.

### First reader and the shortcut

[Protocol](PROTOCOL.md) and [policy](pointer.holo). The reader trained
on 44 successful trials among 288 random triples. It later installed 47
programs of lengths four to eight. Twenty-three were added after a
restart. Memory changed which proposal came first on 20 occasions.
Keeping only the most recent instrument yielded 224 distinctions.
Random programs matched by number and length achieved eight.

The [retrospective replay](recall.json) also found that both the
untrained seed and a simple overlap score reproduced **195 of 195**
trial choices. Each button touched exactly two loan lines. At fixed
prefix, that makes a positive interaction score equivalent for ranking
to counting shared flips. This result alone cannot credit training.

### A reader taught by its predecessor

[Protocol](MIXED.md) and [student](student.json). The new reader started
from the same initialization and used 2,592 next-button examples derived
from the 47 [verified programs](retained.holo), with order shuffles and
invertible changes of loan basis. It took zero additional sensor shots
for training. On newly mixed panels its 248 distinctions exceeded the
initialization's 48 but trailed phase erasure (304), the original reader
(360) and simple overlap (664). The successor inherited useful examples
and still struggled to propose stable measurements within eight trials.

### How much did changing coordinates help?

[Protocol](REFRAME.md) and [decisions](frame_decisions.json). On new
wiring families, the controller asks how many independent stable programs
are possible from the calibration matrix. If the first 16 offline drafts
fall short of that rank, it enumerates nonzero combinations of the
measured columns, then selects an independent basis favoring sparse
columns. An equal column span preserves exactly which button combinations
cancel. The same reader generates another 16 drafts, with at most eight
physical trials in total. The fixed control uses the same random streams,
ranking and budget in the original coordinates.

* **976 with repair, 252 without.** The trained student improved on
  33 open panels and tied on three. All 48 panels triggered a change.
  Total independent stable rank rose from 38 to 268 across the two
  batches, after examining 11,216 candidate columns. On a retrospective
  check of the original 36 panels the same alarm fired on only three.
* **100 verified installations.** At least two per open panel. The reader
  reached the attainable count on 34 of 36 panels. The other two exhausted
  their queues. Keeping only the latest instrument yielded 576. The full
  bank separated all 144 opposite pairs and split zero of 192 true copies
  across open and sealed panels.
* **904 at initialization with repair.** Training won 16 panels, tied
  19 and lost one. With repair the original reader, overlap and Hamming
  distance each attained 984. Exact elimination also attained 984 and
  used fewer shots for acquisition. The rank test, coordinate search and
  legality rules are supplied by the experimenter. The evidence supports
  a working loop with a strong algebraic component. Neural or phase
  superiority remains unestablished.

### Sensor costs

Totals include sealed controls. Each shot of length L counts four times
L button pulses. Offline drafts, column enumeration and verification
are separate computation. The first fit used 7,632 shots and 85,824
pulses before these comparisons.

| Reader | Acquisition shots | Pulses | Evaluation shots | Pulses |
| --- | ---: | ---: | ---: | ---: |
| Original | 9,144 | 103,968 | 2,112 | 37,312 |
| Mixed | 15,168 | 294,816 | 1,152 | 24,832 |
| New wiring, fixed | 11,904 | 204,960 | 1,344 | 30,976 |
| New wiring, repaired | 11,664 | 144,672 | 6,400 | 125,952 |
| New wiring, elimination | 11,208 | 109,248 | 6,528 | 104,704 |

## Reproduce or operate

From the Lab root in the managed disk-backed environment, using the
Lab Python with PyTorch 2.13.0+cpu, NumPy 2.5.1 and Lean 4.35.0, run

```bash
P="$(realpath ../../.venv-linux/bin)/python"
cd CAT_CAS/active/birth_of_a_compass/self_expanding_compass
export PATH="$HOME/.elan/toolchains/leanprover--lean4---v4.35.0/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet --check SHA256SUMS
"$P" -B expand.py check
```

This retrains both readers, reconstructs candidate histories, checks
proofs, recomputes held-out scores, and exercises the saved restart.
To run only the illustrated handoff or the matched sealed panel, use

```bash
"$P" -B expand.py resume relay 4eedfef9bbf55997b91a4c1399b0243ed272fdca430cade27a105c4086fa9cd0
"$P" -B expand.py live --sealed
```

For a fresh experiment, use `"$P" -B expand.py live --seed 92180 --lines 7 --steps 1 --save sample`.
Choose an unused session name. Resume with the printed name and digest.
The [session code](live.py) saves a public relation in `.holo` and a
separate controller receipt with the simulation condition, remaining
queue, charges and proof bindings. The receipt belongs to the verifier.
Keep its digest independently. A resumed process rechecks the installed
programs before continuing. It will refuse to overwrite a session.

## Next step

Can a reader learn **when and how to change coordinates** on new
devices with a fixed computation budget? Compare it with this exact
search, a fixed frame and binary elimination on the same panels.
Charge candidate enumeration and measurements separately. Keep sealed
panels and score the cost of falsely declaring a limit.

carrier: catalytic_tape
geometry: unresolved pairs of preparations and phase responses to reversible perturbations
tape-native loop: borrow, disturb, measure a contrast, uncompute, check restoration, refine
repro: python -B expand.py check
hardware dependency: none
