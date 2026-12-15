# Vector communication experiments

These experiments measure **retrieval from supplied candidates**. A sender
encodes text as a vector. A receiver scores known candidate strings and
returns a match. Performance depends on which texts the receiver already
has, the encoder pair, transfer direction and corruption method.

## Evidence by date

| Date | Experiment | What the evidence supports |
| --- | --- | --- |
| 2026-01-16 | [Original report](reports/VECTOR_COMMUNICATION_REPORT.md) and [six checks](results/test_results.json) | The report lists 16/16 bidirectional matches. All six checks passed their own criteria. Paraphrase discrimination was 4/5 and random baseline accuracy was 1/3. |
| 2026-01-17 | [Anchor selection](reports/CROSS_MODEL_ALIGNMENT_REPORT.md) and [quick comparison](experiments/cross_model_quick.py) | With four candidates and ten trials, reducing the residual from 2.63 to 1.08 left the reported 50%-mask score at 9/10. |
| 2026-01-17 | [Larger sweep](reports/CROSS_MODEL_BREAKTHROUGH.md) and [saved results](results/maximize_push_results.json) | Nomic → MiniLM, 777 anchors, k=256. One fixed message among eight choices matched in 30/30 trials with half the coordinates zeroed, 16/30 at 75% and 8/30 at 90%. |
| 2026-01-17 | [Dark Forest](reports/DARK_FOREST_HOLOGRAPHIC_REPORT.md) and [scaled results](results/dark_forest_scaled_results.json) | The scaled same-model test needed 29 of 48 dimensions for its perfect-score threshold. Nomic → MPNet scored 0% even without masking, despite a spectrum correlation of 1.0. |
| 2026-01-17 | [Embedding bridge](reports/LLM_VECTOR_BRIDGE_REPORT.md) and [Nemotron ↔ Qwen](reports/NEMOTRON_QWEN_BREAKTHROUGH.md) | The second experiment used Nomic embeddings on both sides. Its 6/6 basic score covers three messages in both directions. The decoder received candidate text. |
| 2026-01-17 | [Native hidden states](reports/LLM_TO_LLM_ALIGNMENT_REPORT.md) | Middle-layer, last-token, normalized Qwen vectors gave 5/6 sentence matches. The report lists Qwen → GPT-2 at 17–33% and the reverse at 83%. |

**Why 100% and 0% coexist.** The [large sweep](experiments/maximize_push.py)
repeated one target with different random masks. The [scaled test](experiments/dark_forest_scaled.py)
changed the receiver and candidate pool. The [early sweep](results/maximize_fast_results.json)
also varied width. A percentage is meaningful only with its experiment.
The “94% tolerance” headline refers to a masking rate. Its own four-choice
table reports 60% correct at that rate.

**Why spectrum correlation can mislead.** [AlignmentKey](../../../../../CAPABILITY/PRIMITIVES/alignment_key.py)
compares ordered eigenvalues by rank. Strictly decreasing sequences always
give Spearman 1.0. See the [ESAP controls](../../../EIGEN_HOLO/eigen_buddy/docs/ALIGNMENT_README.md)
for transfer measurements independent of this ordering.

## Finding the implementation

| Task | Files |
| --- | --- |
| Inspect the channel and sweeps | [Channel](lib/vector_channel.py), [sweep](lib/vector_channel_sweep.py) and [experiments](experiments/) |
| Inspect anchor generation | [Generator](../../../EIGEN_HOLO/eigen_buddy/vector_communication/lib/large_anchor_generator.py) owns the ordered `ANCHOR_777` tuple shared with [FORMULA](../../../FORMULA/baselines/v2_2/AGENT_HANDOFF.md). Use `list(ANCHOR_777)` for local edits. The legacy `ANCHOR_1024` list has the same 777 words. |
| Inspect shared transport | [Vector packets](../../../../../CAPABILITY/PRIMITIVES/vector_packet.py), [canonical anchors](../../../../../CAPABILITY/PRIMITIVES/canonical_anchors.py) and [bridge](../../../../../CAPABILITY/PRIMITIVES/llm_vector_bridge.py) |
| Trace reported runs | [Test scripts](tests/), [saved data](results/), [reports](reports/) and [session transcripts](transcripts/) |

For offline verification start with the [shared CPU checks](../../../EIGEN_HOLO/eigen_buddy/HANDOFF.md#7-quick-verification).
The scripts here are historical experiments. Some assume older import
paths, download model weights, use CUDA, or send text to configured Ollama
and LM Studio endpoints. They do not form a self-contained offline test suite.
