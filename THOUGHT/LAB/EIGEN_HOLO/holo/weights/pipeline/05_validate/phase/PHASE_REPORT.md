# GPT-2 phase checks and KV compression

## Full model generation

**2026-12-13 · Paused after the GPT-2 generation check.** At the same cache
size, compressing layers 6–11 beat compressing layers 0–5 on all three seeds.
It saved 49.4% of persistent K/V bytes, but perplexity rose from 145.55 to
201.64. Keep original GPT-2 as the quality baseline. Compressing every layer
at rank 9 or 3 made trained adapters generate almost nothing but blank lines.

### If we resume

1. Start with the [CPU commands](#reproduce-on-cpu) and rank 9 MSE. Keep
   layers 0–5 intact. The comparison tested two halves, so the best cutoff
   and the sensitivity of individual layers are still unknown.
2. Compress one layer at a time to identify fragile layers. Compare the
   resulting allocation with layers 6–11 at the same K/V byte budget.
3. Validate on longer, unseen text. Check perplexity, distinct continuations,
   repeated tokens, peak memory and tokens per second. The 12-token runs
   below establish neither long-context quality nor a speedup.

### Recorded results

| Compressed layers and loss | K/V bytes per position | Perplexity ↓ | Next token correct ↑ | Only newlines ↓ |
| --- | ---: | ---: | ---: | ---: |
| Original GPT-2 | 73,728 | 145.55 | 21.84% | 0/118 |
| Last six, rank 9 MSE | 37,296 | 201.64 | 20.55% | 0/354 |
| First six, rank 9 MSE | 37,296 | 337.74 | 15.45% | 166/354 |
| All, rank 9 PCA only | 864 | 1,439.99 | 10.09% | 15/118 |
| All, rank 9 MSE | 864 | 746.48 | 11.46% | 349/354 |
| All, rank 9 MSE + phase | 864 | 746.73 | 11.35% | 348/354 |
| All, rank 3 PCA only | 288 | 3,147.40 | 4.43% | 0/118 |
| All, rank 3 MSE | 288 | 1,554.52 | 6.10% | 354/354 |
| All, rank 3 MSE + phase | 288 | 1,546.38 | 6.10% | 354/354 |

The [runner](gpt2_generation.py) scores 902 natural next tokens across 118
held-out snippets, then starts fresh caches for 12 greedy tokens per prompt.
The frozen 124M model uses native GPT-2 attention and generation. We
train every adapter for ten epochs on the same eight prompts. We average
token log loss over seeds 42, 77 and 121 before exponentiating. Original and
PCA run once each. The [measurements](../../../../compression/llm_spectral/phase/gpt2_generation_2026-12-13.json)
separate the eight initial evaluation prompts from the 118 reported here.
`early` and `late` identify which half was compressed.

- **Phase.** Higher rank-9 layer cosine did not improve whole-model predictions.
  Adding λ = 0.001 increased perplexity on every seed and changed only
  2 of 354 continuations. At rank 3 it lowered perplexity by 0.52% and
  changed none. Keep plain mean squared error (MSE) as the control.
- **Generation.** Original GPT-2 started 94 of 118 continuations with a
  newline. Always predicting a newline can therefore match 80% of first
  tokens. The table counts runs of twelve newlines (token 198).
  Compressing the last six layers gave 46–74 distinct continuations per
  seed versus 109 originally. No compressed run reproduced a full original
  continuation on this corpus. Test longer, unseen text before adopting it.
- **Memory.** The last-six variant cuts persistent FP32 K/V tensor bytes by
  49.4%. Its fitted tensors add 3,087,408 bytes, offset after 85 stored
  positions across the batch. All-layer rank 9 adds 6,174,816 bytes and
  rank 3 adds 5,253,216 bytes with trained adapters. Attention still decodes
  full-width K/V for the current layer. Peak memory and speed remain unmeasured.

## 2026-12-13 · Corrected evaluation

**Use uniform adapters trained on attention output error as the baseline.**
A small phase penalty improved the agreement of the head signals. At rank 9,
λ = 0.001 raised mean attention cosine by 0.000267. All three seeds improved
and 114 of 118 prompts improved after averaging seeds. Rank 3 fell by
0.000117. Larger penalties reduced attention cosine at both ranks.
The [measurements](../../../../compression/llm_spectral/phase/gpt2_phase_validation_2026-12-13.json)
record the checkpoint hash, seed differences, prompt wins and controls.
These layer scores use original model inputs. The [full model test](#full-model-generation)
lets compression errors propagate from one layer to the next.

| Attention cosine on 118 separate prompts | Rank 9 | Rank 3 |
| --- | ---: | ---: |
| PCA alone | 0.579028 | 0.489406 |
| Mean squared error (MSE) alone | 0.682428 | 0.585771 |
| MSE with phase weight 0.001 | 0.682695 | 0.585654 |
| MSE with phase weight 0.1 | 0.619315 | 0.520179 |
| MSE, widths weighted by inverse locking | 0.682150 | 0.583565 |
| MSE, weighted widths in reverse order | 0.681287 | 0.585359 |

Each score averages tokens within each prompt, then prompts, layers and three
seeds. The eight training prompts supplied all 94 PCA rows. A first comparison
used eight held-out prompts. After inspecting the large penalties, we added
λ = 0.001 and 0.01 and checked the full grid on the separate
[118-prompt corpus](../../../config/corpus.txt). The ranks are K and V widths.
The same prompt order, ten epochs and K/V initialization seeds apply to each
loss comparison. At each rank, uniform, inverse phase locking and reversed
widths have exactly the same parameter count.

### What changed the interpretation

- **Phase locking.** Measure each head before GPT-2's output projection mixes
  them. Subtract each head's mean norm within a prompt before taking its
  Hilbert phase. This measures timing of norm fluctuations. Eigen Buddy
  measures the directions of complex Q/K/V states. Both use the same
  [unit directions](../../../../../eigen_buddy/core/phase.py). Within-layer
  locking here ranged from 0.260 to 0.473 across 12 layers.
- **Phase loss.** The original call passed `None` for the reference required
  to enable the loss. The disabled term compared magnitudes. The new objective
  adds λ times the mean of `1 − cos(phase difference)` on non-silent reference
  bins. A smaller circular error alone does not establish better attention.
- **Monitoring.** Layer 5 uses compressed K/V and recomputes phase from each
  prefix. Four separate prompts supplied 38 calibration tokens. Dispersion
  was weakly correlated with next-token error across 312 adjacent pairs
  (−0.101 at rank 9, +0.037 at rank 3). Of 430 measured tokens, the
  two-standard-deviation rule flagged zero at rank 9 and seven at rank 3.
  Dispersion is bounded by one. The rank-9 warning threshold and both
  critical thresholds exceeded one. No live alert is justified.
- **Storage.** A new [adapter](../../03_adapter/flat_llm_adapter.py) subtracts
  the projection onto the retained basis from its correction. At rank 9 and
  width 768 that buffer uses 9 rows instead of 759. Old checkpoints still
  load their original projection. This counts only the adapter basis.

### Reproduce on CPU

From the Lab, point `THOUGHT_MODELS_DIR` to the parent of a complete local
`gpt2` checkpoint. Reports go to fresh files under the Lab output directory.
The tokenizer files in this checkout alone cannot run the model.

```sh
PY="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
PHASE=EIGEN_HOLO/holo/weights/pipeline/05_validate/phase
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Full model and equal-budget comparison
"$PY" -IB "$PHASE/gpt2_generation.py"
"$PY" -IB "$PHASE/gpt2_generation.py" --halves --ranks 9

# Isolated layer checks
"$PY" -IB "$PHASE/task1_plv.py"
for task in 2 5; do
    "$PY" -IB "$PHASE/tasks_345.py" --task "$task" --corpus
done
for seed in 42 77 121; do
    for task in 3 4; do
        "$PY" -IB "$PHASE/tasks_345.py" --task "$task" --seed "$seed" --corpus
    done
done
```

Both generation commands evaluate both splits. Add `--details` for per-prompt
token IDs and summed negative log probabilities. The [generation tests](../../../../tests/test_gpt2_generation.py)
compare incremental decoding against an independent full-width calculation
with the cache disabled.

For the isolated checks, omit `--corpus` for the first eight evaluation prompts. The [offline controls](../../../../tests/test_phase_validation.py)
use a tiny local model and require no external weights.

---

## Original May report

The historical interpretations below predate the corrections above. In particular,
the recorded phase sweep cannot establish a null effect, and the old monitor
used the same prompt for baseline and evaluation.

**Date:** 2026-05-17
**Model:** GPT-2 (124M), local checkpoint (497MB safetensors)
**GPU:** RTX 3060 12GB, CUDA via venv torch 2.5.1+cu121
The [sweep report](../../../../compression/llm_spectral/sweeps/SWEEP_REPORT.md)
documents differences between Task 1 and its saved scores. In the May
[adapter sweeps](../sweeps/sweep.py) test texts also contributed to fitting
PCA for tasks 1–3, so only adapter training had a separate split. Compression ratios here
compare projection widths.

---

## Adapter Training (8 Tasks)

### Task 1: Push Past 85x (OUT-OF-SAMPLE)

| k | Compression | PCA Cosine | Adapter Cosine | Delta |
|---|-------------|-----------|---------------|-------|
| 9 | 85.3x | 0.690 | 0.752 | +0.062 |
| 6 | 128.0x | 0.646 | 0.731 | +0.085 |
| 3 | 256.0x | 0.588 | 0.694 | +0.107 |
| 1 | 768.0x | 0.527 | 0.649 | +0.122 |

**Finding: PASS.** Adapter at k=3 (256x) matches PCA at k=9 (85.3x) on held-out data. 3x compression gain. Delta GROWS with compression.

### Task 2: Asymmetric Budget (OUT-OF-SAMPLE)

| K | V | Compression | Adapter Cosine |
|---|---|-------------|----------------|
| 3 | 15 | 85.3x | 0.767 > sym k9=0.752 (+0.015) |
| 5 | 25 | 51.2x | 0.825 |
| 8 | 36 | 34.9x | 0.868 |

**Finding: PASS.** V needs more budget than K. Asymmetric beats symmetric at equal total.

### Task 3: Bottleneck Sweep (OUT-OF-SAMPLE)

| Bottleneck | Params/Layer | Adapter Cosine |
|------------|-------------|----------------|
| 32 | 49K | 0.713 |
| 64 | 99K | 0.752 |
| 128 | 198K | 0.784 |
| 256 | 397K | 0.802 |

**Finding: PASS.** Knee at 64-128. Diminishing returns past 128.

### Tasks 4-8

| Task | Result | Verdict |
|------|--------|---------|
| 4. Shared adapter | Gap 0.246 vs per-layer | FAIL — layer-specific |
| 5. Cross-model transfer | Gap 0.153 | FAIL — weight-specific |
| 6. Joint K+V | Joint 0.747 < separate 0.752 | FAIL — compete for bottleneck |
| 7. Warm-start | 5/6 comparisons beat random | PASS — init helps |
| 8. Direct decoder | Dec < PCA (shape bug) | FAIL* — unreliable |

---

## Phase Measurement (5 Tasks)

### Task 1: PLV Matrix (144 heads)

**Finding:** Phase-locking is overwhelmingly within-layer. Top-10 PLV pairs all same-layer (PLV 0.994-0.997). 18 phase clusters form from 515 phase-locked pairs. Layer 11 is the phase outlier (PLV=0.750 vs 0.917-0.987). This is the same layer where the KV adapter fails (-0.013 delta). Phase dispersion predicts adapter difficulty.

### Task 2: Phase Dispersion Early-Warning

The original lag calculation summed products of standardized
values. The [saved k=3 trace](../../../../compression/llm_spectral/phase/task2_k3.json)
contains four tokens. A larger sum at lag −1 on this trace leaves predictive
accuracy on new sequences untested.

| k | Attention Cosine | Phase Leads? |
|---|-----------------|--------------|
| 9 (85.3x) | 0.599 | NO (CC lag -1 = -0.816) |
| 3 (256.0x) | 0.406 | **YES** (CC lag -1 = 1.729 > lag 0 = 1.003) |

**Finding:** At k=3 (aggressive compression), phase dispersion spikes 1+ tokens BEFORE attention cosine drops. Phase is a leading indicator of compression failure.

### Task 3: Phase Coherence Loss

**Finding: FAIL.** Adding phase preservation term (lambda 0.1/0.5/1.0) to attention MSE loss has ZERO effect on adapter quality. Attention MSE already captures phase relationships implicitly through the attention output. Phase loss adds no new signal.

### Task 4: Phase-Guided Budget Allocation

**Finding: Marginal.** Allocating adapter capacity by per-layer PLV (L11 gets +25% bottleneck, L5 gets -5%) improves adapter cosine by +0.006 at k=9 and +0.002 at k=3. Effect is real but too small to matter at this scale.

### Task 5: Phase Dispersion Monitor

**Finding: Operational.** Baseline phase dispersion 0.081 +/- 0.030 on dominant cluster (Layer 5). Warning at 2sigma (0.142), critical at 3sigma (0.172). 2/15 tokens flagged as warnings during generation at k=3. Monitor functions as real-time early-warning system for compression failures.

---

## Key Findings

1. **Adapter triples compression.** k=3 (256x) matches k=9 (85x) PCA out-of-sample.
2. **Asymmetric budget wins.** V's higher intrinsic dimensionality justifies larger budget.
3. **Delta grows with compression.** Adapter learns more when PCA discards more.
4. **Layer and weight specific.** Shared/transfer/joint all fail. Per-layer training required.
5. **Phase-locking is within-layer.** 18 clusters. Layer 11 is the outlier (both in PLV and adapter performance).
6. **Phase leads attention at 256x.** Phase dispersion is an early-warning metric for compression failure.
7. **Phase loss adds nothing.** Attention MSE already captures phase. Phase-guided budget is marginal.
8. **Phase monitor works.** 2/15 tokens flagged. Real-time compression failure detection is operational.

---

## Files

The original layout is shown below. For current runs use the
[sweep command](../sweeps/sweep.py) and [saved results](../../../../compression/llm_spectral/sweeps/SWEEP_REPORT.md).

```
THOUGHT/LAB/TINY_COMPRESS/
  extensions/03_flat_llm/
    train_adapter.py          — Initial training loop (GPU default)
    flat_llm_adapter.py       — Adapter architecture + attention compute
    trained_adapters.pt       — Saved weights (12 layers)
  llm-spectral/sweeps/
    sweep.py                  — Unified sweep (Tasks 1-8)
    SWEEP_REPORT.md           — Adapter sweep report
    sweep_task[1-5].json      — Saved results (tasks 6–8 had empty files)
  llm-spectral/phase/
    task1_plv.py              — PLV matrix 144x144
    task2_dispersion.py        — Phase dispersion per-token
    tasks_345.py              — Phase loss, budget, monitor
    PHASE_REPORT.md           — Phase measurement report
    plv_matrix.json           — Full PLV data + clusters
    task2_k[9,3].json         — Per-token dispersion data
    task3_results.json        — Phase loss lambda sweep
    task5_monitor.json        — Monitor flags
```
