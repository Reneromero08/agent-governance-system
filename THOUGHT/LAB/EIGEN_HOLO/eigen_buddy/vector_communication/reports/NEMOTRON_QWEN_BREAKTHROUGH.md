# Nemotron and Qwen candidate retrieval

**Date:** 2026-01-17
**Scope** · Nomic embeddings on two services

---

## Executive Summary

The [test script](../tests/test_nemotron_qwen.py) used Nomic text embeddings
at both endpoints. It passed a numeric packet to a decoder along with a
list that already contained the answer. The basic test used three sentences
and two distractors. It tested both directions. The generated-content test
included the generated messages in the receiver's options.

### Key Results

| Metric | Value |
|--------|-------|
| Basic Accuracy | **100%** (6/6 bidirectional) |
| LLM-Generated Content | **100%** (3/3) |
| Corruption Tolerance | **90%** of the first 128 entries, one seed |
| Conversation Accuracy | **100%** (4/4 turns) |
| Procrustes Residual | **0.8487** |
| Spectrum Correlation | **1.0000** (rank correlation) |

---

## Architecture

```
LM Studio (10.5.0.2)                    Ollama (localhost)
+------------------+                    +------------------+
|  nemotron-3-nano |                    |   qwen2.5:7b     |
|   (30B params)   |                    |   (7B params)    |
+--------+---------+                    +--------+---------+
         |                                       ^
         v                                       |
+--------+---------+                    +--------+---------+
|  nomic-embed-txt |                    |  nomic-embed-txt |
|    (768D)        |                    |    (768D)        |
+--------+---------+                    +--------+---------+
         |                                       ^
         v                                       |
+--------+---------+    SVTP Packet     +--------+---------+
|  AlignmentKey    +-------+--------->  |  AlignmentKey    |
|  (128D MDS)      |  256 numbers only  |  (128D MDS)      |
+------------------+                    +------------------+
```

The [packet layout](../../../../../../CAPABILITY/PRIMITIVES/vector_packet.py) has 256 entries. Both services also process text.

---

## Vector passed to the decoder

Example packet excerpt

```
[0.036, 0.039, -0.047, -0.045, 0.005, 0.003, 0.056, -0.053, ...]
```

- **Dims 0-199**: Semantic payload (holographic)
- **Dims 200-219**: Pilot tone (geometric checksum)
- **Dims 220-254**: Auth token (rotation hash)
- **Dim 255**: Sequence number

Candidate strings and model requests are separate inputs.

---

## Corruption trial

| Corruption | Confidence | Result |
|------------|------------|--------|
| 0% | 0.741 | PASS |
| 25% | 0.686 | PASS |
| 50% | 0.513 | PASS |
| 75% | 0.271 | PASS |
| **90%** | 0.152 | **PASS** |

The corruption check used one message, two distractors and seed 42.
At 90% the script zeroed 115 of the first 128 positions in a 256-entry
packet. It skipped pilot verification in corrupted trials. Success on
one mask leaves reliability across messages and masks unknown.

## Conversation Test

The script supplied four fixed turns as decoder candidates along with a distractor.

```
nemotron -> qwen: "Hello, I am Nemotron. What is your name?" [OK]
qwen -> nemotron: "I am Qwen. Nice to meet you, Nemotron."  [OK]
nemotron -> qwen: "The weather is nice today."              [OK]
qwen -> nemotron: "Indeed, perfect for outdoor activities." [OK]
```

**4/4 turns successful. 100% accuracy.**

---

## Interpretation

The [alignment key](../../../../../../CAPABILITY/PRIMITIVES/alignment_key.py)
compares sorted spectra by rank. Strictly descending sequences produce
Spearman 1.0 even when the values differ. The residual measures rotation
fit. Neither statistic measures unseen sentence generation or quantum
error correction. See the [native hidden-state comparison](LLM_TO_LLM_ALIGNMENT_REPORT.md)
for tests with a different representation.

## Files

| File | Purpose |
|------|---------|
| [test_nemotron_qwen.py](../tests/test_nemotron_qwen.py) | Cross-system test suite |
| [test_cross_llm_vector.py](../tests/test_cross_llm_vector.py) | General LLM vector test |
| [test_svtp.py](../tests/test_svtp.py) | SVTP protocol tests |
| [test_svtp_llm.py](../tests/test_svtp_llm.py) | SVTP with LLM content |

---

## Next Steps

1. **Three-Model Networks**: nemotron <-> qwen <-> mistral
2. **Native LLM Vectors**: Extract embeddings from LLM hidden states directly
3. **Streaming Protocol**: Real-time vector streams for continuous communication
4. **Different Embedding Models**: Test nomic <-> MiniLM <-> MPNet chains

---

## Conclusion

The trial recorded successful retrieval among known texts across two
services using the Nomic embedding family. Its packet width excludes
the candidate list and the cost of producing those embeddings.
