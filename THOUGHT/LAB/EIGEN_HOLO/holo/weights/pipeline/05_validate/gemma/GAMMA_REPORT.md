# Gemma 4B PCA KV Cache Compression — Deployment Report

**Date:** 2026-05-17
**Model:** google/gemma-4-E4B-it (4-bit, RTX 3060 12GB)
The [saved calibration](../../../../compression/llm_spectral/gemma/gemma_pca_calibration.json)
uses twice the hidden width divided by the requested K and V widths.
[calibrate_gemma.py](calibrate_gemma.py) fits and scores PCA on the same
activations. The 116× label therefore describes a nominal width ratio.
[step3_validate.py](step3_validate.py) fits a fresh basis on one text and
records [accuracy of 0.4 before hooks and 0.0 after](../../../../compression/llm_spectral/gemma/step3_results.json).

---

## Step 1: PCA Calibration (COMPLETE)

Collected K,V activations from 24 layers (layers 0-23 have separate k_proj/v_proj; layers 24-41 share KV). Computed PCA per layer from 20 calibration texts.

| k_K | k_V | Compression | K Cosine | V Cosine |
|-----|-----|-------------|----------|----------|
| 8 | 36 | 116.4x | 0.967 | 0.968 |
| 4 | 18 | 232.7x | 0.954 | 0.947 |
| 2 | 9 | 465.5x | 0.939 | 0.922 |
| 16 | 72 | 58.2x | 0.979 | 0.985 |
| 8 | 8 | 320.0x | 0.967 | 0.916 |

Gemma's KV cache is MORE compressible than GPT-2 (0.967 vs 0.95 at same k). The 2560-dim hidden state with GQA (8 Q heads / 2 KV heads) projects better onto low-dimensional PCA basis.

---

## Step 2: MTP Drafting (SKIPPED)

Upstream benchmarks show MTP is 16% slower than target-only for Gemma 4 (113.5 vs 95.3 tok/s on 26B A4B). The llama.cpp build requires CUDA kernel compilation on Windows. Not pursued.

---

## Step 3: Compressed Generation Validation (COMPLETE)

Tested PCA-compressed generation via forward hooks that replace k_proj/v_proj outputs with PCA-reconstructed versions at k_K=8, k_V=36 (116x).

| Condition | Accuracy | Notes |
|-----------|----------|-------|
| Baseline (uncompressed, T=0.7) | 4/10 = 40.0% | Standard generation |
| Compressed (PCA hooks, 116x) | 0/10 = 0.0% | Generation destroyed |

**Result: FAIL.** PCA compression at 116x destroys generation quality despite 0.967/0.968 cosine reconstruction. Small PCA errors compound nonlinearly across 42 layers of attention computation. The per-layer reconstruction fidelity doesn't capture how errors propagate through the model's forward pass.

---

## Interpretation reviewed 2026-12-13

The calibration cosine measures reconstruction on the calibration data.
The generation check measured accuracy on ten prompts with in-place hooks.
May's report proposed adapter training as a fix. That remains an open
hypothesis. The [subsequent adapter scores](../../../../compression/llm_spectral/gemma/adapters/ADAPTER_REPORT.md)
have a query alignment issue and give no end-to-end generation result.
The [separate eight-prompt report](FINAL_REPORT.md) describes the historical
counter error in the return-based hook test.

## Current entry points

| Question | Program | Historical scores |
| --- | --- | --- |
| How closely did PCA reconstruct the inputs? | [Calibration](calibrate_gemma.py) | [PCA results](../../../../compression/llm_spectral/gemma/gemma_pca_calibration.json) |
| How did answers change? | [In-place hooks](step3_validate.py) | [Generation results](../../../../compression/llm_spectral/gemma/step3_results.json) |
