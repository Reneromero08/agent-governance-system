# HOLO weights

Start with the artifact you need. These outputs encode different information.

| Goal | Entry point | Output and checks |
| --- | --- | --- |
| Inspect the spectrum of Qwen attention | [Qwen summary](pipeline/01_distill/distill_qwen.py) | `eigenbuddy_distilled.holo.npz` and JSON hold phase summaries. [Shard tests](../tests/test_distill_qwen.py) check outputs. |
| Approximate layer weights with low-rank factors | [Distillers](pipeline/01_distill/) and [wormhole loader](pipeline/02_wormhole/_wormhole_loader.py) | [Reconstruction tests](../tests/test_wormhole_reconstruction.py) cover bases, rotations and residuals. |
| Generate from an Eigen Buddy weight archive | [Adapter guide](pipeline/03_adapter/README.md) | `model.eigen`, model config and tokenizer. Generation reconstructs a dense model. |
| Run inference and check fidelity | [Engines](pipeline/04_inference/) and [validation](pipeline/05_validate/) | [Benchmark checks](../tests/test_inference_benchmark.py) and [historical measurements](docs/LAB_HISTORY.md) |

## Qwen phase summary

From `THOUGHT/LAB`, set `MODEL` to the local folder with `model-*.safetensors`
shards and `OUT` to a fresh managed Scratch destination outside the model folder.
The distiller runs on CPU and refuses to replace an existing summary.

```sh
../../.venv-linux/bin/python -IB EIGEN_HOLO/holo/weights/pipeline/01_distill/distill_qwen.py --model "$MODEL" --out "$OUT" --k 128
```

The old 34,212× figure compared 1.6 MB of phase summaries from 143 matrices to
a whole model. These summaries omit the singular vectors required to reconstruct
weights. Use the [reconstruction report](pipeline/02_wormhole/REPORT.md) for
the separate rotation and residual experiment.

## Paths and ownership

- Keep large model inputs and archived factors external. Check [recorded locations](config/paths.json) against current mounts and use [path resolution](pipeline/02_wormhole/_paths.py) where supported.
- The [native pointer manifest](native/CANONICAL_POINTERS.json) maps 431 retired copies to their CAT_CAS sources. See the [deduplication record](native/DEDUPE_REPORT.md) for the checks. The [original manifest](MANIFEST.md) records historical lineage.
- See the [format history](../HOLO_HISTORY.md) and [Eigen Buddy handoff](../../eigen_buddy/HANDOFF.md) for context.

## Historical Qwen plan and reported results

```text
Qwen3.6-27B (full precision safetensors, Seagate)
-> SVD distill to .holo (U + SVh, shared bases, INT8)
-> wormhole rotation R_i + 2-bit residual correction (proven 0.84-0.89 fidelity)
-> per-layer adapter correction for weak layers
-> phase-lock + exact arithmetic for depth stability
-> native .holo inference (x @ SVh.T @ U.T, never materializing W)
-> verify against llama.cpp baseline
```

### Why this model

- The Seagate holds the full-precision source: `Models/Qwen/Qwen3.6-27B/` (15 shards, 52 GB).
- Every distiller in `pipeline/01_distill/` was originally hardcoded to this model
  (`distill_27b_holo.py` is explicitly out-of-core for Qwen 27B).
- The wormhole + 2-bit-residual fidelity repair (`pipeline/02_wormhole/REPORT.md`)
  was measured on Qwen 27B: 0.127 -> 0.862 (gate_proj), 0.188 -> 0.889 (q_proj) at k=256.
- The phase summary experiment on Qwen 27B reported a routing score of 0.402 for `fibonacci`.
- Prior distillates exist on the Seagate: `Models/.holo/qwen-27b/`.

## Known blockages and their state (2026-08-03 audit)

1. Depth-fidelity compounding (0.64^43 ~ 5e-9): truncation half fixed by 2-bit
   residual + adapters; drift half fixed by phase-lock / exact arithmetic.
2. `_residual_correct.py` (rank-4) was built, never executed; its old output
   `ds_experts_residual_r4.holo` on the Seagate is an empty stub (988 bytes).
3. GGUF dequant was faked in the old distillers; real path = `gguf_backend.py`
   (llama-cpp-python) or ggml kernels in Neo3000.
4. MHC (Sinkhorn hyper-connections): not implemented anywhere; last priority.
5. `wo_a` SVh dimension bug: trivial distiller fix.

### Follow-ups proposed in that audit

1. Fix `F:`/`E:` drive paths -> Seagate paths (see `config/paths.json`).
2. Run `distill_27b_holo.py` (out-of-core) on `Qwen3.6-27B` at k=256.
3. Apply wormhole + 2-bit residual (`pipeline/02_wormhole/`) against the
   full-precision safetensors original.
4. Measure per-layer fidelity; apply trained adapters to weak layers.
5. Port phase-lock into the inference depth path; measure depth stability.
6. Compare native `.holo` inference against a llama.cpp baseline of the same model.
