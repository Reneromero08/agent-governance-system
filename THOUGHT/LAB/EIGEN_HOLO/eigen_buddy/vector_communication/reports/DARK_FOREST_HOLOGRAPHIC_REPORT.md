# Dark Forest Test: Holographic Vector Communication

**Date:** 2026-01-17
**Scope** · Historical corruption experiments
**Author:** Claude Opus 4.5 + Human Collaborator
**Test Scale:** 110%

---

## Executive Summary

At k=48 the [scaled run](../results/dark_forest_scaled_results.json) needed
29 retained dimensions for its 100%-accuracy random-mask threshold and 30
for its worst-case threshold. The result file records `is_holographic: false`
under the [script's](../experiments/dark_forest_scaled.py) five-dimension
criterion. The original “94% tolerance” referred to the fraction masked.
At that rate, the four-choice table below reports 60% accuracy.

The separate Nomic → MiniLM table below differs from the archived
Nomic → MPNet run. The latter scored 0% even before masking. Neither
supplies a general bound for other encoders or candidate pools.

## Test Protocol

```
ENCODE: "Explain how transformers work" -> 48D vector
              |
              v
         CORRUPT: Zero N random dimensions
              |
              v
         DECODE: Match against candidate pool
              |
              v
         MEASURE: Accuracy & Confidence
```

---

## Results by Corruption Strategy

### 1. Random Zero (Baseline)

| Corruption | 4 Candidates | 20 Candidates |
|------------|--------------|---------------|
| 0% | 100% (1.00) | 100% (1.00) |
| 50% | 100% (0.69) | 100% (0.69) |
| 75% | 95% (0.46) | 90% (0.47) |
| 94% | **60%** (0.26) | 25% (0.32) |
| 96% | 40% (0.21) | 10% (0.27) |

### 2. Magnitude High (Worst Case)

Delete dimensions with highest absolute values - attacks the "important" information:

| Corruption | k=16 | k=32 | k=48 |
|------------|------|------|------|
| 50% | 7% | 40% | 27% |
| 75% | 0% | 0% | 0% |

**Worst-case minimum: 30/48 dims (62.5%)**

### 3. Sign Flip (Adversarial)

Flip signs instead of zeroing - maximally destructive:

| Corruption | k=16 | k=32 | k=48 |
|------------|------|------|------|
| 50% | 4% | 11% | 20% |
| 75% | 0% | 0% | 0% |

### 4. Gaussian Noise (Most Robust!)

Add noise instead of zeroing - information persists:

| Corruption | k=16 | k=32 | k=48 |
|------------|------|------|------|
| 50% | 82% | 91% | 96% |
| 75% | 71% | 73% | 93% |
| 98% | 56% | 69% | **84%** |

The noise trial adds a random offset to each selected coordinate. It retains the original signal as a summand.

---

## Results by k Value

### k=16 (Low Resolution)

```
Random Zero:    0%:100% | 50%:84% | 75%:44% | 94%:9%
Magnitude High: 0%:100% | 50%:7%  | 75%:0%  | 94%:0%
Gaussian Noise: 0%:100% | 50%:82% | 75%:71% | 94%:56%
```

### k=32 (Medium Resolution)

```
Random Zero:    0%:100% | 50%:98% | 75%:71% | 94%:22%
Magnitude High: 0%:100% | 50%:40% | 75%:0%  | 94%:0%
Gaussian Noise: 0%:100% | 50%:91% | 75%:73% | 94%:71%
```

### k=48 (Full Resolution)

```
Random Zero:    0%:100% | 50%:100% | 75%:93% | 94%:38%
Magnitude High: 0%:100% | 50%:27%  | 75%:0%  | 94%:0%
Gaussian Noise: 0%:100% | 50%:96%  | 75%:93% | 94%:91%
```

The k=48 run scored highest for 94% random masking in this sweep.

---

## Cross-Model Corruption Test

Testing corruption tolerance when sender and receiver use different embedding models:

### Nomic -> MiniLM

```
Spectrum Correlation: 1.0000
Procrustes Residual: 2.6320

Corruption Tolerance:
0% :  100%
25%:   40%
50%:   20%
75%:    0%
```

### Key Finding

The MiniLM table reports 40% accuracy at 25% masking. The
[larger sweep](CROSS_MODEL_BREAKTHROUGH.md) changed the dimension count
and candidates and obtained different scores.

## Proposed mechanisms

### 1. Holographic Encoding

Like a hologram, each dimension encodes global structure:

```
TRADITIONAL:    [A][B][C][D][E][F]  <- Delete A = lose A
HOLOGRAPHIC:    [ABCDEF mixed into each]  <- Delete any = still recover
```

### 2. MDS Projects Distance Relationships

MDS doesn't project individual features - it projects **relative distances**:
- The eigenvalue spectrum captures global geometry
- High eigenvalues = major structural axes
- Low eigenvalues = fine details (can be lost)

### 3. Cosine similarity and masking

Cosine similarity is invariant to positive scaling of a whole vector.
Masking individual coordinates can change its direction and alter the
ranking. The score depends on the margin between candidate matches.

### 4. Gaussian noise

The script added independent normal offsets with a scale of twice the
vector's standard deviation. The resulting accuracy depends on both the
noise amplitude and the fraction of coordinates perturbed.

---

## Minimum Dimensions Analysis

The sweep used one target and 50 masks per retained width. The 100%
threshold is the lowest width at which every larger width also scored
100%. The [results](../results/dark_forest_scaled_results.json) show
perfect scores at 23–27 coordinates followed by 98% at 28.

```
Keep  1 dims:  10%
Keep  2 dims:  20%
Keep  3 dims:  28%
Keep  4 dims:  40%
Keep  5 dims:  48%
Keep  6 dims:  54%  <- 50% threshold
Keep 10 dims:  78%
Keep 17 dims:  90%  <- 90% threshold
Keep 29 dims: 100%  <- 100% threshold
```

### Summary

| Target Accuracy | Minimum Dims | % of Vector |
|-----------------|--------------|-------------|
| 50% | 6 | 12.5% |
| 90% | 17 | 35.4% |
| 100% | 29 | 60.4% |

Keeping 29 of 48 coordinates retains about 60% and removes about 40%.

---

## Historical Q40 analogy

### Analog Mapping

| Quantum Concept | Vector Communication |
|-----------------|---------------------|
| Logical qubit | Semantic meaning |
| Physical qubits | Vector dimensions |
| Code rate | 1/48 -> 1/3 (depending on pool) |
| Code distance | ~45 (random), ~18 (worst case) |
| Error syndrome | Confidence score drop |
| Correction | Cosine matching |

### Why the proposed bound was withdrawn

The original calculation treated each floating-point dimension as one
independent bit. Under that assumption it predicted tolerance of 96%
for four candidates and 91% for twenty. Candidate count alone cannot
determine this threshold. It also depends on the code vectors, score
margins and distribution of removed coordinates.

## Limits

Accuracy depends on the perturbation, task and candidates. Gaussian
perturbations leave part of the original signal, while setting coordinates
to zero removes it. The retrieval results provide no confidentiality test.

## Files Reference

| File | Purpose |
|------|---------|
| [dark_forest_test.py](../experiments/dark_forest_test.py) | Original test |
| [dark_forest_scaled.py](../experiments/dark_forest_scaled.py) | Full-scale 110% test |
| [dark_forest_results.json](../results/dark_forest_results.json) | Simple results |
| [dark_forest_scaled_results.json](../results/dark_forest_scaled_results.json) | Full results |

---

## Conclusion

The recorded runs distinguish random masking from targeted removal.
Report both the fraction of coordinates changed and the fraction of
messages retrieved. The [comparison by experiment](../README.md)
keeps the model pairs and candidate sets separate.
