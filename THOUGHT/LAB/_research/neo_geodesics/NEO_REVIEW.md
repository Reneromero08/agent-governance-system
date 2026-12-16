# Can NEO use one message for two different computations?

**16 December 2026 · Reviewed evidence and two retrospective tests**

[Collection](README.md) · [Goodfire](GOODFIRE_PAPER.md) · [Anthropic](WORKSPACE_PAPER.md) · [Q38](Q38.md)

**Prioritize a test of routing inside the recipient.** The archived MPNet scalar
cannot meet the joint accuracy gate by adjusting a common threshold. A different
shortcut also fails. Nonlinear host arithmetic alone makes decoded answers
appear to escape the receiver’s linear span. Neither result determines what
a new internal read operation could recover.

One persistent DeepSeek V4.1 Flash session received both full Markdown texts,
including appendices, plus the study notes, replay, 17 NEO reports and seven
source files. The stored text matched 30 inputs (807,716 bytes) from AGS
`e26e912b1d3a5820f4094c1fb03b069f8fefdeb4` and Neo3000
`2b7ec243bd13283ea6c3c2dfb99c48fd6ea276d9`. Captions and links were included.
Image binaries and interactive demonstrations were outside the consultation.
The same session reconsidered its conclusions after review. The two
calculations below were run independently in the Lab on opened records.
All NEO report names refer to `lab/` and code names to
`tools/qwen35-small-probe/qtape/holo/` at that revision.

## 1. Which mechanisms are already present?

NEO can perturb, isolate, remove, swap, restore and read continuous signals.
In `INERTIA.md` §5, `inertia/mechanism.py` selects 64 co-responsive channels
in each of Q, K and V using a high-RMS seed and cosine neighbors on 24
discovery histories. Removing those channels changes the response on held-out
frames. That establishes a contribution to this perturbation.

`JSPACE.md` and `GUARDED.md` describe a shared 32-coordinate interface built
from calibration and alignment. `receiver/decoder.py` maps J32 to 16
coordinates without a query argument. Programmed reads in `ADDRESS.md` and
`UNTAGGED.md` do use queries. In 3,072 addressed reads the conditioned route
reproduced the isolated decoder's choices, including its mistakes. Routing
and decoding have to be evaluated separately.

## 2. What would it take to import the paper mechanisms?

| Source | Missing evidence in the reviewed NEO path | Tokenizer-free adaptation |
|---|---|---|
| Goodfire, §3 and Appendix F | Activation × gradient attribution, a co-occurrence graph, Leiden communities and tests of removal, isolation and whole-layer necessity. Redundancy varies across the subset experiments. | Attribute a continuous task margin, cluster only on discovery scenes, freeze memberships, include nested subsets, energy-matched controls and a whole-block intervention on new scenes. |
| Anthropic, Methods, Workspace and methodological appendix | A context-averaged residual Jacobian composed with the vocabulary map, a sparse nonnegative decomposition over those directions and selective use across functions. | Use continuous task sensitivities and compare internal interventions across functions. This changes the construct. It cannot establish verbal reportability. |

The 192 channels alone gave relative errors .843 and .797 against a .50
sufficiency limit. Selected and nearest-RMS groups captured 35.5% and 18.7%
of discovery energy. Equal counts did not match energy. The current result
cannot identify a sufficient community. For J32, even perfect recovery
by an external decoder leaves internal reuse open.

## 3. Can J32 support a workspace?

It is a candidate communication channel. No reviewed experiment establishes
selective internal use by two independent functions. DeepSeek proposed
looking for question scores outside the column space of the frozen output Z
plus a constant. I reject this as a diagnostic of internal use.

**Study 179 counterexample.** [geometry179.py](geometry179.py) takes only
the archived frozen Z for 128 scenes × eight slots. It applies the existing
host `decision/engine.py` margins in the identity orientation, without any
J reader corrections. The 48 plane margins are dot products. Each of the 16
agreement margins has the sign of agreement between two projections and the
smaller absolute magnitude. This nonlinear rule is entirely external.

Project each margin matrix onto [Z, 1] separately for each slot because the
questions vary by slot. Pool the squared residuals and divide the residual
Frobenius norm by the original norm. Recomputing all margins independently
from the projections verified the implementation.

| Host operation on the same frozen Z | Relative residual norm |
|---|---:|
| Linear planes | 7.94 × 10⁻¹⁵ |
| Nonlinear agreements | 0.714249 |

This is a constructed control using actual Z, separate from the scored
forecasts. A large residual can occur without a query ever entering the
receiver. Conversely a real internal operation could be linear. A random
matrix comparison does not repair either ambiguity. The appropriate null
runs the full known downstream arithmetic on the identical message with
the proposed internal path bypassed.

## 4. Does Q38 persistence show availability?

On the fresh 24-frame factorial, angular retention after four observations
was .5081 transverse and .3208 along the straight path. The reported ratio
was 1.584 (paired 98.33% interval 1.301–1.908). The earlier .506 belongs
to another panel. Raw distance gave 1.474. An unfitted directional overwrite
rule gave 1.533 angular and 1.509 raw. These ratios show how geometry can
produce a similar contrast. They establish neither mechanistic equivalence
nor the absence of task relevance.

Immediate resistance, recovery, sufficiency and shared onset failed their
respective gates. In `RETRIEVAL.md` polarity was correct on 268/512 queries
and image choice on 246/512. Neither cleared the registered chance test.
A state difference, successful retrieval and reuse by multiple functions
are three separate endpoints. See the [geodesic audit](Q38.md) for the
original question and the separate GR screening issue.

## 5. What ran on borrowed memory?

OP162 used a restored 16 KiB tape for 1,536 difference words and then 496
signed wedge components. The activation step checked integrity before reuse.
The host supplied operands and scattered the update into the Qwen continuation.
Count the 6,144-byte clean copy, returned delta and 3,968-byte wedge output
when comparing resources. These sizes alone do not determine peak live bytes.

In `COMPACT179.md` four compact readers and J traveled through V16. Host
callbacks ran the numerical computations. The offline replay verified 272
loans and 17 outer owners. The separate audit reconstructed 720,896 forecasts
and 22 panel losses. At 4,312 bytes the supervised reader gained 798 correct
decisions over the teacher across 65,536 questions, while pure imitation
lost 308. Lossless storage took 58,624 bytes. The 4,312-byte result concerns
prediction quality. It establishes neither exact equivalence nor full model
execution on tape.

## 6. Which negatives deserve a new experiment?

**Cross-167 stays negative.** Changing worlds changed the final MPNet state
hash in 496/496 completed comparisons but changed only one score sign.
The registered mixed score was 111/256, ranking 245/512, individual signs
530/1,024 and both signs correct on 0/234 truth-discordant pairs. The
camera-direct arm failed too. Hashes allow equality checks only.

**Could one common bias explain this?** [cross167_bound.py](cross167_bound.py)
reconstructs the opened probes, exact target signs, shuffled primary scores
and validity mask. For a truth-discordant pair order the scores by truth
as (negative, positive). Both can be correct under a common increasing
calibration only when the cut falls between them in that order. Reverse
the scores' polarity to cover decreasing calibrations. Count interval
overlap by endpoint sweep and independently enumerate every partition
between distinct scores. Ignore the tie tolerance optimistically. Keep all
seven incomplete pairs as failures.

| Allowed adjustment using the answers | Increasing | Decreasing |
|---|---:|---:|
| One shared cut | 4/234 | 3/234 |
| Different cut for every pair, common polarity | 110/234 | 117/234 |

Even the more permissive oracle falls short of the 153 successes needed
for the 65% point gate. This deterministic ceiling covers monotone scalar
decisions with fixed polarity on this archive. It has no sampling or
generalization claim. The registered experiment disallowed polarity reversal.
A new test would need information beyond that scalar or a genuinely
different read operation. The prior precision investigation in `GUARDED.md`
concerned a different endpoint.

Preserve the retrieval and onset negatives too. `FERAL177.md` found
neighborhood gains but failed time-order and arithmetic-superiority gates.
In `JONLY178.md` kernel ridge beat Feral while its advantage over expanded
ridge remained unresolved. Retain both as comparison readers. Matching an
arithmetic solution can rule out a claimed advantage on that metric while
leaving causal use possible.

## 7. Ranked tests before any stronger claim

1. **Recipient routing.** First identify two real, frozen recipient paths.
   For example, one could select a destination by a supplied relation and
   another could compose an ordered transformation of the same object.
   If both are computed from the same decoded image solely by the host,
   stop at a claim about an external interface. On discovery scenes compare
   gradients of smooth pre-threshold margins with centered finite differences
   over decreasing steps. Freeze directions, operations and thresholds before
   drawing new paired scenes. Seal J before revealing the requested operation.
   Swap one independently randomized factor, delete its component, and test
   whether restoring it rescues both target functions. Include sham, equal
   energy and rank random swaps, full swap, nuisance questions, attention cut,
   camera, and complete host-only computation. Intervene at each recipient
   path separately. Require selective losses on the affected path plus rescue,
   bounded off-target change and evidence beyond the bypass. Two projections
   or a nonzero 2×2 interaction alone can arise from shared geometry.
2. **Relevance and overlap.** Randomly cue which factor will matter before
   the pulse. Match the initial internal displacement. Independently vary
   whether later inputs revisit its direction. Measure retention before
   drawing the specific late query. Use paired independent frames, additive
   and directional overwrite rules, signed 16×16 memory, a memoryless camera
   and shuffled cues. Require both a relevance-by-overlap effect and a useful
   delayed answer. An overlap-only result leaves semantic selectivity unproved.
3. **Tape cost and restoration.** First replay one public block with an
   ordinary array. Then compare the identical operation on fresh scenes with
   equal precision and an explicit memory budget. Include signed and compact
   arithmetic baselines. Record peak simultaneous clean bytes, copies,
   restoration state, execution time, exact owner returns, disabled writes
   and faults. Any restoration failure blocks promotion. Parity on outputs
   establishes fidelity. A resource claim requires a measured saving.

For a blind follow-up use new seeds, seal predictions before opening labels,
and predeclare minimum effects, off-target equivalence bounds, multiplicity
control and failure handling. Treat a paired scene or frame as the independent
unit. Questions within a scene and repeated loans are dependent. None of
these proposed experiments ran in this review.

## Offline reproduction

From this folder, set `NEO` to the trusted Neo3000 checkout at the revision
above. Use Lab Python for `verify.py` and the NEO numerical environment for
the remaining commands (tested with Python 3.14.4 and NumPy 2.3.5). The new
scripts check the input hashes and import local NEO code. No model or VM
is needed.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B cross167_bound.py "$NEO"
python3 -B geometry179.py "$NEO"
cd "$NEO"
H=tools/qwen35-small-probe/qtape/holo
python3 -B "$H/paired/exact.py"
python3 -B "$H/inertia/test_inertia.py"
python3 -B "$H/inertia/cross_score.py"
python3 -B "$H/inertia/controls.py"
python3 -B "$H/compact179/score179.py"
python3 -B "$H/compact179/audit/verify179.py"
~~~
