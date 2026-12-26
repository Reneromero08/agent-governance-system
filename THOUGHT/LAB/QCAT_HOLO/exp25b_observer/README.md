# 📌 P0 Experiment 25b · An exactly returned tape changed the answer

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify.py
Research-Gate: diagnostic negative transfer. STOP_LOCAL_TUNING on qch-observer/001.

**Yes, in the software observer.** One fixed question, fixed weights, fixed
execution path. Change only the starting tape and the answer changes from
**6 to 2**. Both trajectories return every original byte. This is enough
to reject unconditional answer independence for this observer. The
prediction of a change in every test group failed.

**In the coherent control, exact restoration including an external
reference rules out this dependence.** A test of returned basis labels
alone can miss it. The two experiments use different meanings of “exact”.

[Roadmap](../ROADMAP.md) · [Goal](GOAL.md) · [Plan](../../_research/gates/qch-observer/001.plan.json)
· [Decision](../../_research/gates/qch-observer/001.result.json) · [Board](../../_refactor/handoffs/KBQA-20261226104625.md)
· [Summary and witness](summary.json) · [Paired evidence](pairs.json)

## A question anyone can check

In `kv-plain-id-25275`, row 1683 (zero-based), the last stored pair
is key 9 with token 18, encoding value 18 − 16 = 2. Token 24 ends
the list and the query is 9. Here is the complete input.

```text
5 23   11 17   3 18   15 23   8 22   4 16   7 18   9 18   | 24 9
```

| Starting tape | Score for 2 | Score for 6 | Answer | Both returns |
|---|---:|---:|---:|---|
| Zero | 1.108986735 | 1.108987927 | 6 | Exact bytes |
| Loan 3 | 1.109064817 | 1.108976483 | 2 | Exact bytes |

The score difference crossed zero. Six of the eight loans selected 2.
In the isolated replay only this row's 24 floats changed. All 255 other
rows kept identical internal differences and scores. The witness in
[summary.json](summary.json) includes every score and the loan in units
of 1/65,536. [diagnose.py](diagnose.py) also reproduced the choices
using explicit forward and inverse operations outside the nested session.

The underlying distinction is simple. For fixed input `x`, byte return
tests `returned(x,t) = t`. Independence tests `answer(x,t) = answer(x,u)`
for every allowed pair of loans. A program can read a bit, copy it to
its answer, and leave the bit in place. In the two-trajectory observer,
exact *affine* maps with a common linear part would cancel the starting
tape on subtraction. A rounded update can remain invertible while losing
this property. For example, add `round(3a/8)` to an integer register and
undo it by subtraction. The effect of replacing `a` by `a+1` is zero
at 0 and one at 1. This illustrates a mechanism. The experiment isolates
the loan, without identifying a particular rounding instruction.

## Frozen comparison

The [plan](../../_research/gates/qch-observer/001.plan.json) and [lead](../../_refactor/handoffs/KBQA-20261226103038.md)
were committed at `7d2a22feb9e20684d1457d913546ce4df82d7129` before measurement.
We rebuilt four [Wave 8](../wave8_eigenbuddy_complex/REPORT.md) observers
at seed 201. Their train, original test and longer-test accuracies and
three saved loss checkpoints matched the published rounded values.
This seed was chosen for its successful plain D8 model. The weaker
models stayed in the panel. Each row of the table covers 4,096 fresh
questions disjoint from the corresponding original datasets, with eight
fixed nonzero tape draws per question. D8 asks for a sequence of octagon
symmetries. KV asks for the value associated with a key.

| Task and path | Seed | Tokens | Correct direct / 4,096 | Max internal change in Q16 steps | Strict changed questions | Direct s | Zero s | Mean loan s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D8 nested | 25271 | 16 | 4,096 | 14 | 0 | 0.392 | 0.955 | 0.892 |
| D8 nested | 25272 | 24 | 1,045 | 17 | 0 | 0.575 | 1.467 | 1.325 |
| D8 Weyl | 25273 | 16 | 274 | 22 | excluded | 0.646 | 2.678 | 2.683 |
| D8 Weyl | 25274 | 24 | 259 | 28 | excluded | 0.819 | 3.405 | 3.447 |
| KV nested | 25275 | 18 | 958 | 14 | **1** | 0.566 | 1.358 | 1.211 |
| KV nested | 25276 | 26 | 839 | 16 | 0 | 0.690 | 1.801 | 1.717 |
| KV Weyl | 25277 | 18 | 523 | 20 | excluded | 0.747 | 3.003 | 3.064 |
| KV Weyl | 25278 | 26 | 562 | 30 | excluded | 0.865 | 3.663 | 3.625 |

- All 32,768 one-pass direct answers matched the corresponding two-pass
  zero answers. Fixed repeats of direct, zero and loan 1 had zero observed
  score or state variation. All four interrupted nested returns passed.
- The internal difference and the score vector changed in **262,144 of
  262,144** loan-versus-zero comparisons, including the excluded groups.
  All nonzero runs returned the original bytes. The four nested groups
  passed both return checks on both sides. Of their 131,072 comparisons
  over 16,384 questions, six flips corrected the same question. No other
  strict flip occurred. These are dependent observations.
- Each of 64 Weyl batches failed the zero-tape byte check on both
  repetitions, giving 128 failed calls. On diagnostic replay the second
  trajectory alone returned **183,065 negative zeros** across the 16,384
  rows, counted once. All values matched numerically and on the Q16 grid.
  Those four groups remain excluded from the strict comparison, including
  nine wrong-to-wrong switches and one correction. See [the signed-zero
  audit](diagnostic.json). The earlier [Wave 8 check](../../_refactor/handoffs/KBQA-20261226102607.md)
  used Q16 equality.

## Separate diagnostic with two nonzero loans

After seeing the failed controls, we checked **every** question where the
eight nonzero answers differed. We fixed the other 255 rows to loan 1,
varied only the selected loan, and repeated the question alone.
[All 80 replays](nonzero.json) returned exact bytes and reproduced their
respective choices. All five cases were near decisions between two classes.
The winning margin in the batch tests was positive and at most 0.000301.

| Seed | Row | Truth | Answers for loans 1 through 8 |
|---:|---:|---:|---|
| 25273 | 1707 | 1 | 15, 15, 3, 3, 3, 15, 15, 15 |
| 25273 | 2093 | 13 | 2, 2, 2, 2, 2, 2, 5, 2 |
| 25273 | 3169 | 7 | 2, 3, 2, 3, 2, 2, 3, 2 |
| 25274 | 3241 | 14 | 12, 12, 14, 12, 12, 12, 12, 12 |
| 25275 | 1683 | 2 | 6, 6, 2, 2, 2, 2, 2, 2 |

These five **include** the original case. This check rules out reliance on
the special zero tape and on interactions with other rows for these choices.
It cannot rescue the registered test or estimate a population error rate.

## What survives in a coherent observer

[The original Friend](../../CAT_CAS/4_holographic/25b_wigners_friend/2_deep_observer.py)
motivates recording a result, processing it and undoing the memory.
[friend.py](friend.py) uses a small exact version of the
[Wave 5 double commutator](../wave5/qcat_v5_hyperbolic_holo_stack_suite.py#L492).
It is a separate circuit. The trained model runs on classical floats.

Prepare Q in the plus state, correlate a clean friend memory M with Q,
and let L and R be two borrowed qubits. Apply the diagonal sign
`U(l,r) = (−1)^(lr)`. Conjugating by a right flip controlled by c
and multiplying by U gives `(−1)^(lc)`. Repeating the difference with
a left flip controlled by M gives `(−1)^(Mc)`. Undo M. Every input
column now has the sign `(−1)^(Qc)` independent of the loan. Measuring
Q in the X basis returns c. A direct controlled phase on Q produces
the same action with no loan. Here c is supplied, so one could also
simply return c if only a classical answer were required.

We checked both c values and every Q,L,R basis column in four modes
(64 signed columns). [reference.py](reference.py) separately traces out
Q, M and the escaped record and checks all entries of the 16 × 16
reduced state of the loan and its two-qubit reference. The reference
starts maximally entangled with the loan. Fidelities below are squared
overlaps with the relevant pure target. The whole target includes
correct Q, blank memory and blank record port.

| Intervention | Returned basis labels | Loan + reference fidelity | Whole fidelity | P(X = c) |
|---|---|---:|---:|---:|
| Ideal commutator | All | 1 | 1 | 1 |
| Copy M to an escaped port | All | 1 | 1/4 | 1/2 |
| Add a sign on L | All | 0 | 0 | 1 |
| Add a sign controlled by M and L | All | 1/2 | 1/4 | 1/2 |

In the last row the answer on a basis loan is `c XOR l`.
An escaped record can spoil interference even while the loan and its
reference are intact. Conversely the sign on L can corrupt the loan
and leave the answer intact.

**Why the coherent guarantee is stronger.** Fix the external question
and include every side record in the output. A coherent operation
returning each basis loan i unchanged has form
`|i⟩ → |i⟩|sᵢ⟩`. On half of a maximally entangled pair, its reduced
loan-reference matrix has entries `⟨sⱼ|sᵢ⟩/d` between `|ii⟩` and
`|jj⟩`. Exact return requires every overlap to equal 1. Normalized
side states must therefore coincide, including relative phase. No
measurement of those side states can distinguish the loans. This
argument assumes a fixed operation with a fixed initial environment
independent of the loan. It does not promise that the common answer
is correct or that the friend erased all other records.

This is why [the QCH charter](../CHARTER.md) asks for an untouched
reference. A tensor digest on the CPU cannot establish that guarantee.
The control uses one observer qubit, one clean memory, two loan qubits,
ten commutator slots and two copy/undo gates. Each fault adds one
gate. The audit adds a two-qubit reference and one record port. State
preparation and the final X measurement are common to the coherent
comparison. These are logical counts without hardware timing.

## What it cost

[summary.json](summary.json) records individual training, preparation,
runtime, peak memory and raw nanosecond counters. Acquisition used
single-thread CPU workers, with up to four running concurrently.
The times below sum elapsed intervals across workers. They overlap
in real time. They are accounting measurements on this host, with
fixed execution order and variable contention.

| Item | Measured cost | Included work |
|---|---:|---|
| Four training processes | 485.220 s | 634,880 training examples across epochs, including 300.155 s in the training loops, imports, setup, checks and packing |
| Four probe processes | 391.772 s | 180.220 s startup and loading plus 211.552 s panel work, including 1.234 s fixture preparation |
| Exact task solvers | 0.03565 s | One set of 32,768 labels using the task rules directly |
| Direct neural pass | 5.302 s | Same inputs and weights, single forward path and head |
| Zero two-pass | 18.330 s | Same program as the loan with zero input tape |
| Eight nonzero passes | 143.702 s | Mean 17.963 s per set, including returns and verification |
| Direct, zero, first-loan repeats | 5.999, 18.035, 18.115 s | Determinism controls |
| Abort and isolated witness | 0.314, 0.141 s | Nested interruption and individual change |
| Signed-zero and nonzero diagnostics | 33.675, 30.019 s | Additional processes, separate from the frozen result |

The solver through isolated-witness rows are **inside** the probe
total. The remaining panel overhead includes scoring and packaging
the observations. Training and probing used 313.56 and 218.78 CPU
seconds respectively. The full panel replay matched all eight saved
observations (about 278 s summed panel work). The two diagnostic
replays took 22.86 and 11.69 s. A separate timed run of the saved
evidence checker and the reference trace took 1.22 and 0.15 s.
Process timings end before final receipt writes and interpreter exit.
The largest gate allocation for a training job plus one panel was
238.52 s rounded up, under 3,600 s. Shared setup and both paths are
charged to each side of the gate as a conservative cap check.

The task solvers compute the correct labels directly. They do not
produce neural scores. For the same trained head the mean loan pass
took **3.39×** the direct pass in this run. The timers include the
head, inverse work and checks inside each call. External argmax,
answer comparisons and receipt construction are charged to the panel.
There is no measured computational advantage.

- A pass covers 688,128 token positions. Direct traverses them once.
  The borrowed program performs two forward and two inverse traversals.
  The [nested session](../../EIGEN_HOLO/eigen_buddy/core/eigen_buddy_v4.py#L801)
  does so across two halves with two heads and checks both levels.
  The [Weyl wrapper](../wave8_eigenbuddy_complex/run_eigenbuddy_complex_benchmark.py#L498)
  runs sequentially and keeps the first endpoint for subtraction.
- Each loan is 24 float32 values, **96 bytes** (24,576 per batch).
  Nested execution initializes a separate 96-byte shadow per row.
  The difference takes another 96 bytes and logits take 32 or 64.
  The caller input, parent states, branch outputs, digest work, verifier
  byte copies and undo frames consume additional storage. The shadow
  requires initialized space. No second arbitrary loan is assumed.
- Even with the clean controller width set to zero, each token has a
  16-float embedding. A precomputed shear tensor occupies
  `256 × T × 4 × 12 × 12 × 4` bytes, up to 7,667,712 per nested
  half and 15,335,424 for a full length-26 pass. KV translation
  uses another 24 floats per token on its translated path and Weyl
  angles use 12. These sizes describe individual tensors at different
  times. They do not estimate peak process memory by addition.
- All fixtures together represent 5,505,024 input bytes, 262,144 label
  bytes and 25,165,824 nonzero loan bytes. The four models total
  72,184 parameter bytes. Saved state entries including buffers and
  aliases encode 124,664 bytes in 269,976 bytes of JSON. The eight
  observation files use 1,298,243 bytes. All local JSON evidence
  together occupies 1,755,094 bytes.
- Peak resident memory per process reached 389.81 MiB during training,
  318.58 MiB probing and 447.51 MiB in diagnostics. The cap was
  4,096 MiB per process. These peaks include the framework and harness.
  Aggregate machine peak, energy and device instruction counts were
  not measured.

## Replay and decision

From this folder, the saved evidence and exact coherent checks require
only Python and the Lab checkout.

```sh
python3 -B verify.py
python3 -B reference.py
```

For the actual CPU replay use the repository environment with Python
3.14.4, PyTorch 2.13.0+cpu and NumPy 2.5.1. Keep the original dependencies
pinned by [models.py](models.py). The following commands read the receipts.
The first loop uses the stored weights. An optional training reconstruction
uses `models.py TAG --replay` with a tag from that loop.

```sh
set -e
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0
py=../../../../.venv-linux/bin/python
for tag in d8-plain d8-weyl kv-plain kv-weyl
do
  "$py" -B observe.py "$tag" --replay
done
"$py" -B diagnose.py
"$py" -B pairs_check.py
python3 -B verify.py
python3 -B reference.py
```

**Decision.** Keep the witness as a regression for the
[QCH runtime](../p0/RUNTIME.md) and [safe forgetting](../../FORMALGEN/OBLIGATIONS.md).
Require separate evidence for the output, the returned loan and any
unintended records. A caller promising the same answer for every loan
cannot certify this observer from its tape hash. Three clean groups
produced zero changes and four groups failed a return control. The
registered trial is closed. Further tuning on these questions would
test a selected margin. No changes were made to the observer engines.
This study establishes neither improved accuracy, physical collapse
nor a C-Wall 2 separation.
