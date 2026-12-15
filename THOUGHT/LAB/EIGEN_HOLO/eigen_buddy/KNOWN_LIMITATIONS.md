# KNOWN LIMITATIONS

This record supersedes [the original issues](_archive/roadmaps_v1/IMPLEMENTATION_ISSUES.md).
Use the [roadmap](ROADMAP.md#5-open-targets-each-with-a-falsifier) for success criteria
and the [handoff](HANDOFF.md#7-quick-verification) for CPU checks.

## Evidence timeline

The dates below identify the source records. This review on 2026-12-13 compares
the saved results with the checked-in code. No model runs were repeated for it.

| Date | Recorded observation | Limit on the claim |
| --- | --- | --- |
| 2026-01-08 → 01-10 | [ESAP](docs/ALIGNMENT_README.md) reported a +0.8430 cosine gain in a small example and +0.4280 across [three benchmark pairs](alignment/benchmarks/results/metrics.json). | Sorting both spectra makes Spearman 1.0 automatic without ties. The 218 evaluation words include three anchors. Top-10 neighborhood overlap was 23.5–27.5%. |
| 2026-01-10 | A [separate control](alignment/benchmarks/validation/results/held_out_resistance.json) used 65 anchors and 50 disjoint test words. Both random and trained vectors fit the anchors near 0.96. On the test words the mean aligned cosines were −0.0045 and 0.5185 respectively. | The [script](alignment/benchmarks/validation/held_out_resistance.py) tested one trained pair, MiniLM and MPNet. The gap supports transfer for that pair. It gives no message retrieval rate. |
| 2026-01-16 → 01-17 | [Vector communication](../../PLATONIC_IDEALISM/experiments/vector_communication/README.md) passed six checks. One Nomic → MiniLM configuration retrieved one message from eight choices in 30/30 trials with half the coordinates masked. | The [scaled Nomic → MPNet test](../../PLATONIC_IDEALISM/experiments/vector_communication/results/dark_forest_scaled_results.json) scored zero even without masking. The receiver had candidate text in both experiments. |
| 2026-01-25 | The [cassette integration](alignment/cassette-integration/README.md) returned to the Lab after the January 10 handshake milestone. | The shared handshake checks spectral compatibility. A working cassette exchange and semantic transfer each need separate tests. |
| 2026-05-19 → 05-20 | [Curriculum](FINAL_REPORT.md#3-math-curriculum-15-sections) multiplication reached 100% with separate operand embeddings. The [roadmap](ROADMAP.md) records the calculator's learned readout near 33%. | The [calculator](models/holographic_calc.py) now substitutes a product table. A held-out readout test without the table remains open. |
| 2026-05-24 | The [distillation log](distill/eval/run_output.txt) records 143 matrices in 46.5 seconds. The [18-phase account](distill/HANDOFF.md) describes training, pointer tests and guided Fibonacci output. | The 1.6 MB phase archive omits singular vectors. Training prompts were reused at generation time. The guided output leaves general code generation and whole-state restoration unverified. |
| 2026-12-12 → 12-13 | The [Native Eigen comparison](../../_refactor/test_native_eigen_contract.py) checks CPU parity. The [spectral codec tests](alignment/tests/test_eigen_compress.py) and [model adapter tests](../holo/tests/test_eigen_adapter.py) cover projection and archive behavior. | These checks address implementation contracts. Accuracy after lossy projection, learned arithmetic and energy use require their own measurements. |

The [May deployment proposals](PRACTICAL_REPORT.md) and [undated MERA sketch](distill/sandbox/operad_mera/MANIFESTO.md)
have no verified deployment result. For catalytic claims, record the initial
state, restored state and control alongside the task metric. A byte comparison
alone cannot establish energy use.

## 1. Open and resolved measurements

| ID | Failure | Measured | Status |
|----|---------|----------|--------|
| L1 | Multiplication collapse under Born-rule output | ~33% after 30 epochs; division 91.8%; add/sub ~50% | Open, architectural |
| L2 | Unseen-moduli generalization | 100% in-distribution (mod 2-19), 0% unseen (mod >= 23) | Mitigated by workaround, not solved |
| L3 | Df rank collapse under phase noise | 100% drop without thermo; 33.4% (200 vec) and 37.5% (8,904 vec) with it; target 10% | Partially mitigated |
| L4 | Zero-shot untrained Core | Outputs near zero in the original run. Single-sample coherence is always 1.0. | Expected, training required |
| L5 | Signed phase in arithmetic | The attention layer uses signed phase. Arithmetic gain remains unmeasured. | Open |
| L6 | r computation averaged over N*D | r = 0.201 with perfectly aligned vectors | Fixed (per-dimension averaging) |
| L7 | Single-layer output drift | correct for 2-3 tokens, then drift | Open, known |

## 2. L1 multiplication: the 33% collapse

The original learned readout rose from 12.9% to 32.9% with per-operation scale
and bias (8 parameters). A larger model (d=48, H=6, L=4) reached 23.1%. Loss
plateaued near 0.003. The proposed link to phase readout remains a hypothesis.

Today [`HolographicCalc.born_readout`](models/holographic_calc.py) replaces
multiplication results with `mul_table[a, b]` after applying scale and bias.
To test R1, score the learned output on held-out products with the lookup and
per-operation parameters excluded. Report lookup accuracy separately.

## 3. L2 modulus: 0% on unseen moduli

A discrete modulus embedding leaves unseen entries untrained. The workaround
predicts (a+b)/max_sum, then applies modulo in Python. It reached 100%
on moduli 31, 37, 41, 43, 47, 53 and 59. This tests learned addition with
external reduction. A frozen sinusoidal encoding generalized to modulus
31 and failed by 47. R2 still requires the modulus inside the model.

## 4. L3 directional diversity

A global phase rotation per vector preserves the span. Phase noise can
change the Kuramoto order parameter and phase-based Df while directional
diversity continues to collapse. The reported thermodynamic intervention
reduced the drop from 100% to 33–37%, missing the 10% target. Per-dimension
or additive directional noise would test a different mechanism.

## 5. L4 zero-shot output and coherence

The untrained Core produced near-zero outputs after projection. The
[current engine](core/engine.py) computes one phase per sample, then averages
the cosines and sines across the batch. With one sample the resultant length
is always one, even for random weights. With multiple samples it can vary.
The [old zero-shot criterion](_archive/roadmaps_v1/HANDOFF_V2.md) remains withdrawn.

## 6. L5 signed phase in the arithmetic readout

[Attention](core/attention.py) rotates values by `si = Im(QK†)`. An evaluation
must distinguish preserving a supplied sign from learning an arithmetic rule.

The calculator already combines real and imaginary components before the L1
lookup. R5 still needs matched real-only and complex decoders on arithmetic.

## 7. Closing conditions

| ID | Evidence needed |
| --- | --- |
| L1 | ≥90% held-out multiplication without lookup or per-operation parameters |
| L2 | ≥90% on unseen moduli with the modulus in the compute path |
| L3 | Directional Df within 10% of its starting value after 100 cycles |
| L4 | A trained Core and a coherence metric that varies on the evaluation data |
| L5 | Real-plus-imaginary readout beats a matched real-only readout by ≥10 percentage points |
| L7 | Correct generation beyond three tokens on independent prompts |

For each mitigation, retain the original failure alongside the new metric,
test conditions and a link to the evidence. L6 records a resolved defect.
