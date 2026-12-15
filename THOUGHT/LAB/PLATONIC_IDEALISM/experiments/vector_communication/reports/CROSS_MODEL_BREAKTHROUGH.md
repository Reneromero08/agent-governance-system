# Cross-model retrieval with half the coordinates masked

**Date:** 2026-01-17
**Scope** · Nomic → MiniLM, one message, eight candidates
**Author:** Claude Opus 4.5 + Human Collaborator

---

## Executive Summary

The [larger sweep](../experiments/maximize_push.py) tested the same message
about transformers against seven distractors. At 777 anchors and k=256 it
retrieved the message in 30/30 trials after zeroing half the coordinates.
The random seed changed with each trial. The target and candidate pool
stayed fixed. At the same width the score fell to 16/30 at 75% masking
and 8/30 at 90% masking.

The [fast sweep](../results/maximize_fast_results.json) used 20 masks per
setting. The [larger sweep](../results/maximize_push_results.json) used 30.
The original summary mixed scores and residuals from different settings.
For example, the 10% score came from 32 anchors at k=16, while the 1.08
residual belonged to the [four-choice test](CROSS_MODEL_ALIGNMENT_REPORT.md)
at k=31. The table below keeps each score with its own configuration.

## Complete Results

### Scaling by Anchor Set

| Anchors | k | Accuracy at 50% masking | Residual |
|---------|-------|-------------------|----------|
| 32 | 16 | 10% | 2.08 |
| 64 | 48 | 55% | 2.63 |
| 128 | 64 | 90% | 5.13 |
| 256 | 64 | 83% | 7.99 |
| 256 | 192 | 57% | 7.34 |
| 512 | 256 | 93% | 12.71 |
| 777 | 256 | **100%** | 17.14 |

### ANCHOR_777 Detailed Results

| k | Residual | 0% | 25% | 50% | 75% | 90% |
|---|----------|-----|-----|-----|-----|-----|
| 64 | 14.34 | 100% | 100% | 80% | 60% | 20% |
| 96 | 15.72 | 100% | 100% | 87% | 60% | 47% |
| 128 | 16.44 | 100% | 97% | 90% | 67% | 47% |
| 192 | 17.06 | 100% | 100% | 87% | 57% | 20% |
| **256** | **17.14** | **100%** | **100%** | **100%** | 53% | 27% |

---

## Interpreting the sweep

The larger residual at 777 anchors coincided with the best score in this
sweep. However, at 256 anchors, increasing k from 64 to 192 lowered the
score. The raw Frobenius residual also depends on the number of rows and
columns. The proposed rule that 500 anchors and k ≥ 200 guarantee success
is withdrawn. See [other model pairs](../README.md) for failures.

## Files Created

| File | Purpose |
|------|---------|
| [large_anchor_generator.py](../../../../EIGEN_HOLO/eigen_buddy/vector_communication/lib/large_anchor_generator.py) | Generate 128-777 word anchor sets |
| [maximize_fast.py](../experiments/maximize_fast.py) | Quick test of anchor/k combinations |
| [maximize_push.py](../experiments/maximize_push.py) | Large-scale test for maximum accuracy |
| [maximize_push_results.json](../results/maximize_push_results.json) | Full experimental results |

---

## Next Steps

1. **Optimize anchor selection** - Which 500 words maximize alignment?
2. **Test more model pairs** - Is this universal across all models?
3. **Compression** - Can we reduce k while maintaining accuracy?
4. **Theoretical analysis** - Derive closed-form for optimal k

---

## Conclusion

The test established successful candidate retrieval for one fixed message
under 30 masks at the selected setting. Generalization needs new messages,
distractors and seeds held apart from configuration selection.

