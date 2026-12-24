# HOLO evidence

Research-Gate: diagnostic HOLO evidence index and container verification timeline; no optimization, no gate promotion, and no complexity-wall crossing claimed.

## Start here

Use this page for measured results and working entry points. The
[format history](HOLO_HISTORY.md#format-history) preserves the June 2026 design essay.

Use the [HOLO guide](README.md) for current commands. Several readers share
the `.holo` suffix. Identify the producer and the fields before choosing a loader.

| Goal | Implementation | Verification |
| --- | --- | --- |
| Inspect image spectra and choose a rank | [Image codec](compression/image/holo_core.py) | [Rank recovery and rate sensitivity](compression/image/test_holo_math.py) |
| Read patch coefficients or sparse Fourier modes | [Image formats](compression/image/README.md) | [Topology signature and sampling](compression/docs/CATCAS_TOPOLOGY_HOLO_IMAGE_REPORT.md) |
| Summarize Qwen attention spectra | [Phase grating distiller](weights/pipeline/01_distill/distill_qwen.py) | [Synthetic shards](tests/test_distill_qwen.py) |
| Reconstruct and generate from an Eigen Buddy archive | [Model adapter](weights/pipeline/03_adapter/README.md) | [Offline generation and checkpoint tests](tests/test_eigen_adapter.py) |
| Inspect layer factors, rotations and residuals | [Wormhole loader](weights/pipeline/02_wormhole/_wormhole_loader.py) | [Reconstruction tests](tests/test_wormhole_reconstruction.py) |
| Check GPT-2 compression | [Cache and generation](weights/pipeline/05_validate/phase/gpt2_generation.py) | [Held-out scores and next steps](weights/pipeline/05_validate/phase/PHASE_REPORT.md#full-model-generation) |
| Compare Gemma hooks | [Shared loader and projection capture](weights/lib/gemma.py) | [Original report and limitations](weights/pipeline/05_validate/gemma/FINAL_REPORT.md) and [offline checks](tests/test_gemma.py) |
| Compare next-token predictions | [Inference benchmark](analysis/bench_compare.py) | [Qwen2.5-0.5B rank-128 results](analysis/qwen_05b_rank128.json) |

The [weights guide](weights/README.md) distinguishes these formats and points to
the external inputs. The [Eigen Buddy report](../eigen_buddy/FINAL_REPORT.md)
links the shared projection code and the original research.

## Dated evidence

The experiments answer different questions. File size measures storage.
Reconstructing a basis is one step toward recovering a weight matrix. To
check the whole model, compare its predictions on the same held-out inputs.
Dates below come from the linked records unless marked as Git dates.

| Date | What the evidence supports |
| --- | --- |
| 2026-01-10 | [Image vector quantization](compression/image/results/REPORT_VECTOR_QUANTIZATION_HOLOGRAPHY.md) produced 72 KB at 29.3 dB PSNR or 134 KB at 30.2 dB on one 2,165 KB JPEG. The 30× and 16× ratios compare bytes. The study did not match JPEG quality. |
| 2026-05-16 to 2026-05-18 | [GPT-2 projections](compression/docs/FINAL_REPORT.md#3-line-1-llm-spectral-compression) reduced 768 coordinates to 9 and produced poor text. [Adapter sweeps](compression/llm_spectral/sweeps/SWEEP_REPORT.md) measured attention cosine and [feedback runs](compression/llm_spectral/auto_feedback/IMPL_REPORT.md) measured perplexity. The 85× width ratio establishes neither whole-model savings nor preserved generation quality. |
| 2026-05-17 | [Gemma](weights/pipeline/05_validate/gemma/GAMMA_REPORT.md) recorded 40% accuracy before in-place projection hooks and 0% after. The [separate eight-prompt run](weights/pipeline/05_validate/gemma/FINAL_REPORT.md) saved its last compressed score as the baseline. Its JSON cannot establish the original score. |
| 2026-05-20 | The [math tests](compression/docs/HOLO_MATH_TEST_REPORT.md) recovered rank 4 on synthetic data. On another fixed spectrum the preferred rank fell from 6 to 2 to 1 as storage cost rose. Effective dimension describes the spectrum. Rank selection also depends on the policy. |
| 2026-05-23 | The [DeepSeek engine report](docs/ENGINE_REPORT.md) recorded a 43-layer pass with shared feed-forward weights. Routed experts were missing. Token diversity and pass timing alone leave language quality open. |
| 2026-05-28 (Git `65deecbf`) | The [topology experiment](compression/docs/CATCAS_TOPOLOGY_HOLO_IMAGE_REPORT.md) stored sparse complex Fourier modes. Its 10.6× at 65,536 modes compares against raw RGB. Its baseline differs from the JPEG study. |
| 2026-08-03 | The [Qwen 27B log](weights/docs/LAB_HISTORY.md) distinguishes [rotation scores](weights/pipeline/02_wormhole/REPORT.md) of 0.84–0.89 on selected left singular vectors from 0.34–0.57 cosine on reconstructed weights at rank 256. The 64-layer test missed the top token. |
| 2026-08-04 to 2026-08-05 | In the [same log](weights/docs/LAB_HISTORY.md), the corrected B8 phase experiment showed no consistent advantage over controls. A separate routed-expert audit on a Q8 Qwen checkpoint found 0.731 output cosine at rank 128 across 848 clean samples. |
| 2026-12-12 | [Qwen2.5-0.5B on CPU](analysis/qwen_05b_rank128.json) scored 192/494 next tokens correct on the extended set. The rank-128 `compressed`, `autotuned` and `mtp` variants each scored 0/494. Better scores on isolated projections did not carry through the full model. |
| 2026-12-13 (Git `ebfc962e`) | A [tiny GPT-2 round trip](tests/test_eigen_adapter.py) checks generation after dense reconstruction. The [Qwen shard test](tests/test_distill_qwen.py) checks a separate phase summary that omits the factors needed for generation. |
| 2026-12-13 | [B7](tests/test_b7_controls.py), [B8 transport](tests/test_b8_transport.py) and [freshness](tests/test_phase_probes.py) CPU checks cover corrected controls. The historical B8-fresh3 wiring error of 0.39 compared different tokens and baselines. The revised identity checks decoder algebra only. The August 4B results have not been rerun. |
| 2026-12-13 | [GPT-2 phase checks](weights/pipeline/05_validate/phase/PHASE_REPORT.md) compared three seeds across 118 separate prompts. A phase weight of 0.001 improved rank-9 attention cosine by 0.000267 and reduced rank-3 cosine by 0.000117. The May loss call disabled its penalty. |
| 2026-12-13 | [Full GPT-2 generation](weights/pipeline/05_validate/phase/PHASE_REPORT.md#full-model-generation) exposed repeated newlines with trained adapters at ranks 9 and 3. Rank 9 on only the last six layers saved 49.4% of persistent K/V bytes but raised perplexity from 145.55 to 201.64. The [next experiment](weights/pipeline/05_validate/phase/PHASE_REPORT.md#if-we-resume) is paused. |
| 2026-12-13 | The [Gemma trainer](compression/llm_spectral/gemma/adapters/ADAPTER_REPORT.md) captured queries twice per prompt. Treat its 22 historical adapter rows as provisional. The shared collector now checks pairing, and both generation probes keep their baseline separate. No new model scores were measured. |
| 2026-12-24 | [Unified `.holo` v5 (`HFS5`) Phases 1–6 (Super-HFS5 + True Complex Holography & Dimensional Shannon)](container/HOLO_SPEC_V5.md) & [deep accounting](ACCOUNTING_REPORT.md): packed all `863` real Lab `v1.4.0` `.holo` files (`1,159.74 MiB`) into **`132.99 MiB` with Python 3.14 stdlib `Zstd` (`8.72x` lossless, `88.53%` saved, `1.44 s` `full_audit()`)**; verified `25`-gen paged delta weights (`89.75%` savings), cryptographic two-parent `merge_drives()`, zero-JSON binary CSR+SimHash index (`6.24 ms` cold IDF across `10,000` pages), pure-Python `.safetensors`/`.gguf` packers + opt-in AVX2+FMA BF16-palette matvec (`4.58 ms` vs `47.75 ms` zero-AVX oracle = `10.43x`, `max_abs_diff = 5.25e-6`, golden `libhfs5_accel.so` `0` AVX/BMI insns); built true complex `(Re, Im)` holography & Dimensional Shannon / Dual-Regime entropy layer ([optics_v5.py](container/optics_v5.py): `D_pr`, `D_shannon = exp(H_spec)`, `I(o;x)+H(x|o)=H(x)`, `H_min` conservation, cut-in-half non-local plate recovery `0.826` cos at `50%` / `0.645` at `25%`, odd `sin`-quadrature sign resolution, erasure shards `1/4` exact XOR + `2/4` `0.815` graceful holographic recovery, progressive bitwise-exact `uint32` XOR residual, live HTML5 `<canvas>` optical bench in `xray_v5.py`, and **live bare-metal `qemu-system-x86_64` phase-conjugate quadrature catalysis** in `13,804`-byte `0`-AVX/SSE ELF with `fringe_im = 3783`, `pre_sha == post_sha`, `rc = -12` on 1-bit tamper). |
| 2026-12-24 | [Unified `.holo` v5 (`HFS5`) Phase 7 (Native SPC Conditional Compression `H(X) -> H(X|S)` & EH-04 Three-Regime Entropy)](container/spc_v5.py): unified `PAPER_SPC.md`, `canon_symbol`, and `eh04_negative_conditional_entropy.py` natively onto HFS5's Merkle-sealed `super_root_sha256` codebook with fail-closed `E_CODEBOOK_MISMATCH` (`rc = -12`), chained `TokenReceipt`s (`ECR = 1.0`, `CDR`, `sigma^Df`), conditional weight delta cartridges (`cond-pack` / `cond-reconstruct`), conditional holographic plates, and `analyze_eh04_conditional_entropy()`. Real-corpus benchmarks: (1) all `18` active `LAW/CANON/**/*.md` docs (`147,878` bytes / `29,377` word-tokens) encoded against synchronized HFS5 codebook $S$ (`99,584` bytes Zstd) into a **`540`-byte (`18`-pointer) packet (`273.85x` byte ratio, `99.63%` byte / `99.94%` token savings, `ECR = 1.0`, `4.88 ms` verified decode)**; (2) `8`-layer `512x512` (`8.42 MB` FP32) fine-tune (`6` untouched + `2` with `5%` sparse updates) packed to **`175.8 KB` (`47.91x` conditional ratio, `97.91%` savings, `8/8` bit-exact `ECR = 1.0` reconstruction in `93.41 ms`)**; (3) `128x128` conditional holographic plate (`22` bytes identical, `0.8169` cosine at `50%` cut when edited); (4) `30/30` strict HFS5 tests (`-W error`, `0` warnings) across all 5 `test_holo_v5_*.py` suites including [test_holo_v5_spc_and_conditional.py](tests/test_holo_v5_spc_and_conditional.py). Explicitly conditional compression with synchronized side-information (`H(X|S) = H(X) - I(X;S)`), NOT bypassing Shannon's limit; no physical AdS/CFT, Landauer violation, or complexity-wall crossing claimed. |
