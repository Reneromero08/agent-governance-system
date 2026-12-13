# KNOWN LIMITATIONS

This record supersedes [the original issues](_archive/roadmaps_v1/IMPLEMENTATION_ISSUES.md).
Use the [roadmap](ROADMAP.md#5-open-targets-each-with-a-falsifier) for success criteria
and the [handoff](HANDOFF.md#7-quick-verification) for CPU checks.

## 0. The sealed claim, reconciled

The [distillation handoff](distill/HANDOFF.md) and [changelog](distill/CHANGELOG.md)
declare 18 phases complete. That milestone covered streaming, SVD, phase mapping
and loading the result. Arithmetic remains open. Closing a claim requires a
metric, a control that could disprove it and, for catalytic claims, a restoration check.

## 1. The five failures and the minor ones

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

A discrete nn.Embedding over modulus index returns an untrained random vector for any modulus not in training, and that vector corrupts every downstream attention score. This is a representation defect, not capacity. The working mitigation removes modulus from the compute path and applies modulo in Python after predicting (a+b)/max_sum, which reaches 100% on mod 31, 37, 41, 43, 47, 53, 59. That is a benchmark pass and an arithmetic regression: the model learns addition, not modular arithmetic. Frozen sinusoidal encoding generalised one step (mod 31) and failed by mod 47, so continuity helps and then stops.

## 4. L3 Df: 33% is not 10%

Global phase rotation v *= exp(i*theta) is unitary per vector, so it preserves rank in direction space; it changes global phase angles, not directions. Phase noise therefore lowers the Kuramoto r and raises the phase-based Df, while the eigenvalue-based Df, which tracks directional diversity, keeps falling. Thermo reduces collapse from 100% to 33-37%; the 10% criterion is unmet. Candidate fixes: per-dimension noise, additive directional noise, or a collapse mechanism that preserves directional diversity.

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

## 7. What these are not

- L1 and L5 require a controlled comparison before attributing the failure to representation.
- L2 is not a capacity limit; the modulus embedding has no interpolation.
- L3 is not a bug in the daemon; the daemon works and the criterion is wrong for the operation used.
- L4 is not evidence against the architecture; it is evidence that the metric was not a metric.
- A mitigation is not a solution. L2 stays listed as open after the workaround, and L3 stays listed as partial after thermo.

## 8. Closing conditions

L1: >= 90% held-out multiplication with no per-operation parameters. L2: >= 90% unseen moduli with modulus in the path. L3: within 10% after 100 cycles. L4: requires a trained Core plus a coherence metric that is not an identity. L5: an Re+Im readout that beats Re-only by >= 10pp. L7: correct generation beyond 3 tokens. Each closes by measurement only; deleting a row is not closing it.

## 9. Maintaining this file

Do not delete a limitation when a mitigation lands; add the mitigation and keep the row. Do not relabel partial as solved. Do not let a status banner in another document override a measurement here.
