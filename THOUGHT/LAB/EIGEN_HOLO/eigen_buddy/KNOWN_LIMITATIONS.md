# KNOWN LIMITATIONS

Distilled from IMPLEMENTATION_ISSUES.md. This file is the honest record: it lists what does not work, the measurement that shows it, and what would count as a fix. It replaces IMPLEMENTATION_ISSUES.md and is referenced by ROADMAP.md.

## 0. The sealed claim, reconciled

distill/HANDOFF.md (39 KB) and distill/CHANGELOG.md (70 KB) declare LAB STATUS: PERMANENTLY SEALED and all 18 phases complete. IMPLEMENTATION_ISSUES.md records four open mathematical failures, and Section L5 below records a fifth that the original issues file did not name. Both documents are in the tree. The resolution is not that one is lying; it is that they measure different things.

Sealed is true of the pipeline: a model streams, SVDs, maps to phase angles, and emits a .holo that loads. Sealed is false of the mathematics: the arithmetic results that the pipeline was built to demonstrate do not hold. No sealed compute claim is supported by any document in this tree.

Rule going forward: sealed requires (a) the named metric, (b) a null that could have killed it, and (c) a restoration check if the claim is catalytic. A status banner is none of the three.

## 1. The five failures and the minor ones

| ID | Failure | Measured | Status |
|----|---------|----------|--------|
| L1 | Multiplication collapse under Born-rule output | ~33% after 30 epochs; division 91.8%; add/sub ~50% | Open, architectural |
| L2 | Unseen-moduli generalization | 100% in-distribution (mod 2-19), 0% unseen (mod >= 23) | Mitigated by workaround, not solved |
| L3 | Df rank collapse under phase noise | 100% drop without thermo; 33.4% (200 vec) and 37.5% (8,904 vec) with it; target 10% | Partially mitigated |
| L4 | Zero-shot untrained Core | all outputs ~0; coherence metric always 1.0 | Expected, training required |
| L5 | si readout is odd-blind | si = Im(Q.K^dagger) computed then discarded by the readout | Open, unquantified |
| L6 | r computation averaged over N*D | r = 0.201 with perfectly aligned vectors | Fixed (per-dimension averaging) |
| L7 | Single-layer output drift | correct for 2-3 tokens, then drift | Open, known |

## 2. L1 multiplication: the 33% collapse

Per-operation scale and bias (8 params) moved 12.9% to 32.9%. A larger model (d=48, H=6, L=4) was worse at 23.1%. Loss plateaus at ~0.003, so this is not an optimisation failure. Q.K^dagger is a similarity score: addition and subtraction route through in-phase reinforcement and opposition cancellation, but a product is bilinear and attention has no cross-term pathway. This is the same structural statement as L5, seen from the other side.

## 3. L2 modulus: 0% on unseen moduli

A discrete nn.Embedding over modulus index returns an untrained random vector for any modulus not in training, and that vector corrupts every downstream attention score. This is a representation defect, not capacity. The working mitigation removes modulus from the compute path and applies modulo in Python after predicting (a+b)/max_sum, which reaches 100% on mod 31, 37, 41, 43, 47, 53, 59. That is a benchmark pass and an arithmetic regression: the model learns addition, not modular arithmetic. Frozen sinusoidal encoding generalised one step (mod 31) and failed by mod 47, so continuity helps and then stops.

## 4. L3 Df: 33% is not 10%

Global phase rotation v *= exp(i*theta) is unitary per vector, so it preserves rank in direction space; it changes global phase angles, not directions. Phase noise therefore lowers the Kuramoto r and raises the phase-based Df, while the eigenvalue-based Df, which tracks directional diversity, keeps falling. Thermo reduces collapse from 100% to 33-37%; the 10% criterion is unmet. Candidate fixes: per-dimension noise, additive directional noise, or a collapse mechanism that preserves directional diversity.

## 5. L4 zero-shot: near-zero output and a fake metric

An untrained Core produces random Q.K^dagger alignments that average to near zero after curvature modulation and Born-rule projection. Worse, phase_coh = sqrt(cos_mean^2 + sin_mean^2) is computed from scalars and is identically 1.0 for any angle, so the reported coherence was a trigonometric identity, not a measurement. Zero-shot arithmetic is not a property of this architecture without a trained Core; the HANDOFF_V2 success criterion was aspirational and is withdrawn.

## 6. L5 unread si: the odd component has no reader

si = Im(Q.K^dagger) is where the phase difference between tokens lives. The readout path takes the real projection and the magnitude, so the imaginary score is computed and then not read. This is consistent with the CAT_CAS encoding finding: the public readout is even, the selecting information is odd and information-absent to a scalar projection, and no lift of the scalar readout synthesises it. The consequence here is concrete: multiplication needs the odd component and the readout does not have one. A phase-resolving readout that consumes Re and Im is the fix to test (R5), and it is a prerequisite for interpreting L1 at all.

## 7. What these are not

- L1 and L5 are not instrumentation failures; they are representation.
- L2 is not a capacity limit; the modulus embedding has no interpolation.
- L3 is not a bug in the daemon; the daemon works and the criterion is wrong for the operation used.
- L4 is not evidence against the architecture; it is evidence that the metric was not a metric.
- A mitigation is not a solution. L2 stays listed as open after the workaround, and L3 stays listed as partial after thermo.

## 8. Closing conditions

L1: >= 90% held-out multiplication with no per-operation parameters. L2: >= 90% unseen moduli with modulus in the path. L3: within 10% after 100 cycles. L4: requires a trained Core plus a coherence metric that is not an identity. L5: an Re+Im readout that beats Re-only by >= 10pp. L7: correct generation beyond 3 tokens. Each closes by measurement only; deleting a row is not closing it.

## 9. Maintaining this file

Do not delete a limitation when a mitigation lands; add the mitigation and keep the row. Do not relabel partial as solved. Do not let a status banner in another document override a measurement here.
