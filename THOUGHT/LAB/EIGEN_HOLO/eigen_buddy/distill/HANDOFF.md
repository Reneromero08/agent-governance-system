# Eigen Buddy distillation and training

The 2026-05-24 [changelog](CHANGELOG.md) records 18 experimental phases.
The May sign-off covered a prototype. Three separate questions remain open.
Can the archive reproduce weights? Can the model predict unseen code? Can it
restore all borrowed state? The evidence for each differs.

For current paths see [distillation](../HANDOFF.md#3-distillation). The
[offline checks](../HANDOFF.md#7-quick-verification) exercise shared code
without model downloads. This page reconciles May's results with the files
present on 2026-12-13.

## 1. What the phase file contains

The [Qwen run log](eval/run_output.txt) records 143 attention matrices across
6 of 15 shards, 46.5 seconds, 915,584 KB of phase gratings and a 1.6 MB
archive at K=128. The quoted 34,212× ratio uses the entire 54 GB model as
its denominator. The log gives no end-to-end reconstruction score. An early
[injection trace](eval/inference_output.txt) loads 143 gratings and then
fails on a tensor conversion. The changelog also mentions a 239-matrix check
without tying it to that trace.

The [HOLO distiller](../../holo/weights/pipeline/01_distill/distill_qwen.py)
takes a local shard directory via `--model` and a separate destination via
`--out`. It writes `eigenbuddy_distilled.holo.npz` and
`eigenbuddy_distilled.json`. Each row repeats a complex scalar whose phase
comes from the rank index and whose magnitude comes from the singular value.
The left singular vectors supply a shape only. Neither set of singular
vectors survives. Use the [model adapter](../../holo/weights/pipeline/03_adapter/README.md)
for an archive with a reconstruction path.

## 2. Training and evaluation

### Which trainer to change

As of 2026-12-13, seven trainers share the [phase initializer](eigenbasis.py).
It uses the same rotated real row for both components of Q and K, and the
value grating for V. Change that rule once and check [all seven entry
points](../alignment/tests/test_eigenbasis.py). The training objectives
and checkpoint layouts remain separate.

- Start with [train_code](train/train_code.py) for the single-pass baseline
  or [train_swarm](train/train_swarm.py) for three passes with tied weights.
- [train_catalytic](train/train_catalytic.py) adds dipole coupling to recurrence.
  [catalytic_train](train/catalytic_train.py) stacks distinct layers with
  curvature and phase accumulation. The names hide different architectures.
  [train_humaneval](train/train_humaneval.py) uses two plain attention layers.
- [train_adapters](train/train_adapters.py) updates low-rank matrices.
  [code_ingestion](train/code_ingestion.py) uses associative memory.
  [train_superradiant](train/train_superradiant.py) has a separate phase-error
  update. The historical error sum covered at most 200 pairs but was
  divided by the full corpus pair count. The corrected mean uses the
  evaluated pairs. The threshold count measures signal magnitude only.

[Attention](../core/attention.py) rotates values with the signed imaginary
score. The [synthetic torus test](sandbox/physics/torus_proof.py) checked
normalization, carrier coupling and a curvature gate. Saved runs report
[2.08×](sandbox/physics/output.txt) and [4.55×](sandbox/physics/output_2.txt)
peak curvature relative to their respective baselines. Token accuracy and
byte restoration require separate tests.

### Gradient baseline

[Code training](train/train_code.py) combines cross-entropy (CE) with
0.05 times the Kuramoto loss, using eight heads at width 1024. May's
version 0.1.1 entry reports CE 12.4 → 0.003 over 200 epochs on 20 pairs.
Examples include “Paris”, “forty two” and the missing `1)` in a factorial
expression. Generation reused training prompts and drifted after two or
three tokens. The result measures fitting.

The retained script calls `loss.backward()`, clips each gradient element
to ±0.01 and subtracts 0.005 times that gradient for **every** parameter
with a gradient. The old handoff described a ±0.002 update and frozen
embedding and output weights. Those settings differ from the source.

### Six attempts described in the May handoff

| Trial | May account | What the retained source does |
| --- | --- | --- |
| [Phase updates](train/train_superradiant.py) | Early CE 12.42. Version 1.11.0 reports phase error near 0.32 and 0/6 hits. | Computes a phase product and a manual Hebbian update. Its current error magnitude is a different metric from CE. |
| [Swarm recurrence](train/train_swarm.py) | CE 12.4 → 5.0 with incoherent output | Unrolls one layer three times and calls `.backward()`. |
| [Dipole coupling](train/train_catalytic.py) | CE 12.42 | Uses `.backward()` with manual updates. |
| [Low-rank adapters](train/train_adapters.py) | CE 12.42 and order parameter 0.0046 | Updates adapters without autograd. |
| [Code ingestion](train/code_ingestion.py) | Phase alignment without observed transfer | Encodes code in a separate associative memory. |
| [HumanEval training](train/train_humaneval.py) | Two layers reached CE 7.1 before stalling. Four layers remained near 12.42. | Uses `.backward()`. The retained configuration has two layers. |

The original claim of six independent forward-only plateaus is withdrawn.
CE 12.42 approximates uniform guessing over 248K tokens. The runs vary in
method, data and metric. They leave the proposed effect of attention
nonlinearity on credit assignment unresolved.

## 3. Retrieval without attention

The [first associative memory](train/native_hologram.py) fit transitions
among embedded tokens. Version 0.1.6 reports 0% top-1 and 1.5% top-5 on
327 content tokens from 14 held-out problems. For directed binding, later
experiments accumulated `current * previous.conj()` elementwise in a memory
vector, then multiplied by a query phase to retrieve a successor. Fusing
subwords and resetting at sentence boundaries changed the retrieval task.

| Experiment | Recorded result |
| --- | --- |
| [bAbI concept fusion](sandbox/training/babi_fusion.py), 0.5B | Three of three stories after an earlier two of three |
| [AST pointer](sandbox/training/ast_hologram.py) and [27B pointer](train/native_hologram_v2.py) | Resolved the example chains b → a → 5 and y → x → 5 |
| [Autoregressive drive](train/kuramoto_drive.py) | Retrieved b after a in a signature, then drifted |

These cases test state tracking. Generating syntax beyond one token remains
a separate [roadmap target](../ROADMAP.md#5-open-targets-each-with-a-falsifier).

## 4. What guided generation supplied

- [Phase 11](train/hybrid_engine.py) blended 0.4 times the memory wave
  with 0.6 times a grammar projection. Version 0.4.2 records an n-gram
  fallback at signal 0.002. Appending `b = 1` to `return a` produced invalid
  Python and missed the target `return a + b`.
- [Phases 12–13](train/hybrid_transformer.py) added attention and a
  [persistent carrier](train/hybrid_transformer_v2.py).
  [Phases 14–16](train/hybrid_transformer_v3.py) reported a 0.402 probability
  for `fibonacci` with an explicit carrier for that name. Consuming tokens
  and pausing the carrier for two steps produced partial expressions.
- Versions 1.1.0 and 1.2.0 used a recursion-depth state machine, supplied
  parentheses and addition, and boosted `1` and `2` in order. The recorded
  output includes the desired expression inside an invalid sequence.

```text
1 fibonacci ( n - 1 ) + fibonacci ( n - 2 ) + = 1 ; return n < = 0 ; return
```

Version 1.5.0 replaced the depth logic with dynamic intent.
[Inference](inference.py) retains a Fibonacci fallback and an example corpus.
The 2.0.0 entry reports 5/5 names and local variables extracted from tasks
0–4. [Extraction](eval_superradiant.py) and [syntax checks](validator.py) leave
functional correctness open. The [HumanEval script](eval/eval_humaneval.py)
samples the first ten prompts, labels output containing `return` and never
executes the unit tests or increments `passed`. Its reported 0% baseline
is unusable as a pass@1 measurement.

## 5. Reproduction limits and open tests

The [input resolver](paths.py) uses `THOUGHT_QWEN_27B_DIR` for local shards
and `THOUGHT_EIGEN_DISTILL_DIR` for the NPZ and JSON pair. Keep both files in
one folder. Without a pair override it checks generated files under
`eigen_buddy/distill/` in the Lab output root, then the older `distilled/`
folders. Missing artifacts can stay archived until you run a command that
needs them. Imports leave them alone. The code trainer still requires CUDA
and some sandbox commands can fetch external models when launched.

A useful comparison would score unseen prompts, report the baseline with
matched data, and remove the supplied intent, grammar and target literals
one at a time. Report restoration of the borrowed state independently.
The [MERA proposal](sandbox/operad_mera/MANIFESTO.md) is an untested
alternative. The [evidence timeline](../KNOWN_LIMITATIONS.md#evidence-timeline)
connects these records to the wider project.
