# Phase 3.5 GGUF demo notes

These 2026-05-18 measurements came from a Windows installation. The current
[GGUF backend](../../weights/pipeline/03_adapter/gguf_backend.py) resolves
model paths through `THOUGHT_LFM_GGUF`, `THOUGHT_QWEN_35B_GGUF` or the Lab
model directory. It loads `llama_cpp` when constructing a model.
For local generation from a reconstructed model, use the
[current adapter guide](../../weights/pipeline/03_adapter/README.md).

## Where the files moved

- [Demo and benchmark code](../../weights/pipeline/03_adapter/flat_llm_adapter.py)
- [GPT-2 generation results and next steps](../../weights/pipeline/05_validate/phase/PHASE_REPORT.md#full-model-generation)
- [GPT-2 training code](../../weights/pipeline/03_adapter/train_adapter.py) and [May benchmark](../../weights/pipeline/03_adapter/REPORT.md)
- [Recorded JSON results](../extensions/03_flat_llm/)

## What Was Done

### GGUF Backend (Phase 3.5)

1. **`gguf_backend.py`** -- Self-contained module with CUDA bootstrap. Supports two models:
   - **LFM2.5** (1.2B, Q8_0, 0.0.3.23 abetlen compatible): 16 layers, full GPU offload
   - **Qwen3.6-35B-A3B-MTP** (35B MoE, Q4_K_XL, JamePeng 0.3.39): 41 layers, 18/42 GPU offload

   API:
   - `generate()`, `chat()` -- text/chat completion (reuses instance, no reload needed)
   - `get_logits()` -- full vocabulary logits `(n_tokens, n_vocab)`
   - `get_embedding()` -- per-token embeddings `(n_tokens, n_embd)`

2. **`flat_llm_adapter.py`** -- Added `gguf-demo` (LFM2.5) and `qwen-demo` (Qwen3.6)
   subcommands demonstrating GGUF inference.

3. **JamePeng llama-cpp-python v0.3.39** -- Fork supporting `qwen35moe` arch.
   Known C-level bug: `eval()` pollutes model state -- can't call after `create_completion`.
   Workaround: Use fresh Llama instance for `eval()`-based ops (logits, embeddings).

4. **CUDA bootstrap** -- cuBLAS/cudart DLLs from Ollama `cuda_v12`; fake root at
   `%TEMP%/_cuda_v12_fake`. No nvcc or full CUDA toolkit needed.

## Architecture Detail (Qwen3.6)
- 35B parameters (A3B active per token), 262K context, `qwen35moe` arch
- 41 transformer layers, 256 experts (8 active), hybrid SSM + Attention
- 18 GPU layers: ~11.8 GB VRAM, ~3 tok/s generation
- The original multi-instance run used `KMP_DUPLICATE_LIB_OK=TRUE`.

## Limitations of the demo
- Per-layer K/V hidden states: need HF safetensors or llama.cpp C API
- GGUF-backed adapter training blocked without per-layer signal access

## Commands from the original Windows run
```bash
python flat_llm_adapter.py gguf-demo           # LFM2.5 demo
python flat_llm_adapter.py qwen-demo            # Qwen3.6 35B MoE demo
python flat_llm_adapter.py benchmark            # GPT-2 PCA benchmark
python train_adapter.py --k 9 --epochs 20       # GPT-2 adapter training
```
