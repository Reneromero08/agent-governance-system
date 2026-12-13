# Eigen Buddy and HOLO model adapters

[Eigen Buddy](../../../../eigen_buddy/README.md) owns the [spectral codec](../../../../eigen_buddy/_lib/alignment/eigen_compress.py).
[HOLO weights](../../README.md) owns the model commands and experiments.
For the offline CPU check, run this from `THOUGHT/LAB` with managed Scratch.

```sh
PY="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
"$PY" -B -m pytest -q -p no:cacheprovider EIGEN_HOLO/holo/tests/test_eigen_adapter.py
```

## Model round trip

Use a local causal LM with a tokenizer. Set `MODEL` to that directory and
`OUT` to a new or empty directory in managed Scratch. From `THOUGHT/LAB` run

```sh
PY="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
ADAPTER=EIGEN_HOLO/holo/weights/pipeline/03_adapter
"$PY" -IB "$ADAPTER/run_eigen.py" analyze "$MODEL"
"$PY" -IB "$ADAPTER/run_eigen.py" compress "$MODEL" --output "$OUT"
"$PY" -IB "$ADAPTER/run_eigen.py" generate "$OUT" "The meaning of life is" --max-new-tokens 16
```

- [Analysis](run_eigen.py) reports weight and mean-pooled activation ranks. The estimate includes Q, K, V and the dense score matrix. It excludes temporary arrays and model weights.
- The archive holds numeric arrays and JSON metadata. Each projected layer includes its mean and basis. Layers stay dense when a projection would cost more. File size includes additional container overhead.
- Generation reloads the local config and tokenizer, reconstructs dense weights and runs greedy decoding. Budget memory for the full dense model. Compare held-out logits before using lossy weights for a task.
- Legacy pickle files require an explicit `EigenLLM.load(path, trusted_legacy=True)` from trusted local runs. The CLI expects a current archive with its config. Keep any original inputs.
- [Training preparation](compress_and_finetune.py) takes `--model DIR --output NEW_DIR` and writes an archive plus a reconstructed Hugging Face checkpoint. Only `--train` starts the optional LoRA stage. It needs Unsloth, TRL, datasets and a compatible architecture. Only use `--download` when intentionally fetching the full remote GLM model.

## Other experiments

| Task | Entry point |
| --- | --- |
| Compare projection widths at different retained variances | [Per-layer profiler](activation_compress.py) with `--model`, `--variance` and `--benchmark` |
| Study GPT-2 key/value projections | [Generation results and next steps](../05_validate/phase/PHASE_REPORT.md#full-model-generation), [projection experiment](eigen_gpt2.py) and [compression barrier](../05_validate/results/REPORT_COMPRESSION_BARRIER.md) |
| Learn attention or residual adapters | [Eigen attention](eigen_attention.py) and [flat adapter](flat_llm_adapter.py) |
| Compare other spectral approaches | [Activation wrapper](compressed_inference.py), [matrix SVD](spectral_compress.py) and [spectral LLM](spectral_llm.py) |
| Check historical measurements | [Spectral report](../05_validate/results/REPORT_SPECTRAL_COMPRESSION.md) and [training report](TRAIN_REPORT.md) |

Earlier experiments reported hidden-state effective ranks around 2 and projection
ranks around 160–460 for some keys and values. The measured quantity depends
on the layer, input and pooling. In the [May 2026 sweeps](../../../compression/llm_spectral/sweeps/SWEEP_REPORT.md),
85× describes the change from 768 to 9 coordinates. Applying that reduction
across all layers with trained adapters produced mostly blank lines.
