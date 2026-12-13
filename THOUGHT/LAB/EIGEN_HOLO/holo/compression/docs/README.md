# TINY_COMPRESS research guide

The [May 2026 report](FINAL_REPORT.md) describes three experiments. The
[dated HOLO evidence](../../HOLO_HISTORY.md#dated-evidence) follows their
results into later tests. Use the paths below for this checkout.

| Question | Current sources | What was measured |
| --- | --- | --- |
| How much smaller can one image get? | [Image codecs and commands](../image/README.md) and [VQ results](../image/results/REPORT_VECTOR_QUANTIZATION_HOLOGRAPHY.md) | One 2,165 KB JPEG gave 72 KB at 29.3 dB PSNR or 134 KB at 30.2 dB. Both reconstructions are lossy. A matched-quality JPEG comparison remains open. |
| Does GPT-2 still generate text with compressed keys and values? | [Generation results and next steps](../../weights/pipeline/05_validate/phase/PHASE_REPORT.md#full-model-generation), [adapter code](../../weights/pipeline/03_adapter/README.md), [sweeps](../llm_spectral/sweeps/SWEEP_REPORT.md) and [feedback runs](../llm_spectral/auto_feedback/IMPL_REPORT.md) | Rank 9 across all layers with trained adapters produced mostly blank lines. Compressing just the last six avoided that failure, with higher perplexity than original GPT-2. |
| Can shared references shorten known text? | [Symbol compressor](../../../../FORMULA/_lib/spc/canon_symbol/canon_compressor.py) and [resolver](../../../../FORMULA/_lib/spc/canon_symbol/symbol_resolver.py) | A short identifier relies on both ends having the referenced content. Include that dependency when comparing storage. |

## Choosing a rank

The patch experiment stacks observations, centers them and projects them onto
a shared basis. For covariance eigenvalues λ, the participation dimension
`Df = (Σλ)² / Σλ²` measures how concentrated the spectrum is. It cannot tell
whether a discarded direction contains a useful detail.

In [holo_core.py](../image/holo_core.py), `choose_k` defaults to retaining
95% of variance. `choose_k_by_action` trades discarded spectral mass against
payload bits. The [synthetic tests](HOLO_MATH_TEST_REPORT.md) show that
changing the price of a bit can change the best rank on the same data.
The [formal note](HOLO_THEORY.md) gives the derivation and evaluation criteria.

## Related experiments

- The [extension report](../extensions/MASTER_REPORT.md) covers adaptive vector quantization, alternative rank metrics, random adapters and two negative audio results.
- The [GGUF demo notes](AGENT_SUMMARY.md) describe a Windows setup from May 2026. The [current model guide](../../weights/pipeline/03_adapter/README.md) covers local archive generation.
- The [January roadmaps](../roadmaps/README.md) describe proposed studies. The [HOLO guide](../../README.md) lists available workflows.
