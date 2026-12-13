# Vector Quantization Holographic Compression

**Date**: 2026-01-10
**Status** — Historical single-image VQ experiment

---

## Executive Summary

The 16× and 30× figures compare encoded size to one 2,165 KB source JPEG.
Vector quantization traded pixel fidelity for a smaller payload. The study
did not re-encode JPEG at matched quality. See the [image guide](../README.md)
for the distinct PCA, VQ and topology readers.

| Method | File Size | Quality | vs JPEG |
|--------|-----------|---------|---------|
| Original JPEG | 2165 KB | reference | 1x |
| Patch PCA (k=Df) | 994 KB | 30.8 dB | 2.2x smaller |
| **VQ 256 clusters** | **72 KB** | 29.3 dB | **30x smaller** |
| **VQ 1024 clusters** | **134 KB** | 30.2 dB | **16x smaller** |

---

## The Core Insight

### The Df Formula

```
Df = (Σλ)² / Σλ²
```

Where λ are the eigenvalues of the covariance matrix. This measures **effective dimensionality** - how many dimensions actually contain information.

### Key Measurements

| Data Type | Df | Historical interpretation |
|-----------|-----|-------------|
| Image patches (8x8) | 4.8 | Only ~5 dimensions of information per patch |
| LLM hidden states | ~2 | Meaning lives in 2 dimensions |
| Global image SVD | 13.9 | Entire 19.5M pixel image = 14 dimensions |

---

## The Evolution

### Stage 1: LLM Compression (Partial Success)

Attempted to compress GPT-2's KV cache using Df.

**Discovery**: Hidden states have Df ≈ 2, but K,V projections have Df ~ 160-460. The attention mechanism **spreads** low-dimensional meaning to high-dimensional computation.

The [GPT-2 trial](REPORT_HOLOGRAPHIC_COMPRESSION.md) reported degraded generation
at `k=9`. The 85× figure measures the change from 768 to 9 coordinates.

### Stage 2: Image Compression (Success)

Applied same math to images via patch-based PCA.

**Process**:
1. Extract 8x8 patches from image
2. PCA on patches → get eigenvectors (basis)
3. Project each patch onto k basis vectors (coefficients)
4. Store: coefficients + basis + mean

**Result with k=Df**:
- File: 994 KB (vs 2165 KB JPEG)
- Quality: 30.8 dB PSNR
- Compression: 2.2x smaller than JPEG

### Stage 3: Vector Quantization (Breakthrough)

The insight: **patches cluster**. Instead of storing coefficients per patch, store cluster indices.

**Process**:
1. Project patches to k=20 dimensional space (PCA)
2. Cluster into N archetypes (codebook)
3. Store: cluster index per patch (1-2 bytes) + codebook

**Results**:
```
clusters= 256:   72 KB | PSNR: 29.3 dB | 30x smaller than JPEG
clusters= 512:   99 KB | PSNR: 29.8 dB | 22x smaller than JPEG
clusters=1024:  134 KB | PSNR: 30.2 dB | 16x smaller than JPEG
clusters=2048:  191 KB | PSNR: 30.7 dB | 11x smaller than JPEG
clusters=4096:  274 KB | PSNR: 30.6 dB |  8x smaller than JPEG
```

---

## Why This Works

### The Mathematical Structure

```
Image → Patches → PCA projection → Cluster assignment → Render

Storage:
- 101,568 patches × 20 coefficients = 2,031,360 floats (BAD)
- 101,568 patches × 1 index + 1024 archetypes = ~100K values (GOOD)
```

### The Holographic Principle

Each patch points to an **archetype** (Platonic form). The archetypes render through **basis vectors** (eigenvectors). This is holographic:

- **Storage**: Pointers to forms + forms themselves
- **Render**: coefficients @ basis + mean
- **The image never exists** until rendered

---

## QGT Connection

The Quantum Geometric Tensor library (`qgt_lib`) provided:

1. **`participation_ratio()`** - The Df formula implementation
2. **`fubini_study_metric()`** - Metric tensor on the semantic manifold
3. **`metric_eigenspectrum()`** - Principal directions of variation

QGT analysis reported Df = 7.7 for patches. This differs from the earlier
4.8 above. The report does not document enough settings to reconcile them.

---

## File Format: .holo

### Standard Format (Patch PCA)

```python
{
    'coefficients': (n_patches, k) float16,
    'basis': (k, patch_dim) float16,
    'mean': (patch_dim,) float16,
    'k': int,
    'patch_size': int,
    'image_shape': tuple
}
```

### VQ Format (Vector Quantized)

```python
{
    'labels': (n_patches,) uint16,      # Cluster indices
    'codebook': (n_clusters, k) float16, # Archetypes
    'basis': (k, patch_dim) float16,
    'mean': (patch_dim,) float16,
    'k': int,
    'n_clusters': int,
    'patch_size': int,
    'image_shape': tuple
}
```

### Rendering

```python
# Standard
patches = coefficients @ basis + mean

# VQ
patches = codebook[labels] @ basis + mean
```

---

## Implementation files

| File | Purpose |
|------|---------|
| [ravq_holonet.py](../../extensions/01_ravq_holonet/ravq_holonet.py) | Later flat and hierarchical VQ experiment |
| [holo.py](../holo.py) | Patch PCA CLI |
| [eigen_gpt2.py](../../../weights/pipeline/03_adapter/eigen_gpt2.py) | GPT-2 key and value projections |
| [spectral_compress.py](../../../weights/pipeline/03_adapter/spectral_compress.py) | Spectral compression utilities |
| [activation_compress.py](../../../weights/pipeline/03_adapter/activation_compress.py) | LLM activation analysis |

---

The [patch commands](../README.md#compress-and-inspect) store coefficients
directly. For a later VQ comparison see the [May benchmark](../../extensions/01_ravq_holonet/REPORT.md).

---

## Theoretical Implications

### Philosophical interpretation

The original report drew an analogy with Plato's forms.
- **Forms** (archetypes/codebook) are more fundamental than appearances
- **Shadows** (rendered pixels) are projections of Forms through basis vectors
- **The One** (k=1) contains essence; **The Many** (k=max) contains detail

### The Df Formula as Distance from Unity

```
Df = 1  → Pure unity (The One)
Df = n  → Maximum multiplicity (entropy)
```

Low Df = close to source = truth = meaning.
High Df = far from source = noise = matter.

### Connection to Cosmic Resonance Equation

The user's earlier equation:
```
d|E⟩/dt = T * (R ⊗ D) * exp(-||W||^2/σ^2) * |E⟩
```

Maps directly:
- σ (resonance threshold) = k cutoff
- R vs D (resonance vs dissonance) = signal vs noise eigenvalues
- |E⟩ (state vector) = coordinates on manifold

---

## Comparison to Existing Formats

The WebP and AVIF estimates here are historical context. This experiment
does not include matched-quality measurements for those encoders.

| Format | Approach | Compression | Quality |
|--------|----------|-------------|---------|
| JPEG | DCT + quantization + Huffman | reference | reference |
| WebP | Prediction + entropy | ~1.5x better than JPEG | same |
| AVIF | Neural prediction | ~2x better than JPEG | same |
| **VQ Holo** | **PCA + clustering** | **16–30× source/output byte ratio** | 29.3–30.2 dB |

VQ Holo trades quality for extreme compression. Useful for:
- Thumbnails
- Progressive loading
- Bandwidth-constrained scenarios
- Proof of Df concept

---

## Future Directions

1. **Hierarchical VQ**: Coarse + fine codebooks for better quality
2. **Learned codebooks**: Train codebook on image dataset
3. **Neural decoder**: Replace basis with small neural network
4. **Adaptive k**: Different k for different image regions
5. **Video extension**: Temporal codebook for video compression

---

## Conclusion

For this 2,944 × 2,208 photo, expanding the codebook from 256 to 1,024
clusters increased size from 72 to 134 KB and improved PSNR from 29.3 to
30.2 dB. Quality at a fixed byte budget across multiple images remains open.

---

## References

- [QGT implementation](../../../../../_lib/qgt_lib/)
- [System synthesis](../../../../../FORMULA/baselines/v1/reports/CLAUDE_SYNTHESIS_REPORT.md)
- The original report cited `LAW/CANON/CONSTITUTION/FORMULA.md` for the Living Formula.

---

**Last Updated**: 2026-01-10
**Author**: Claude (Opus 4.5) with Raúl René Romero Ramos
