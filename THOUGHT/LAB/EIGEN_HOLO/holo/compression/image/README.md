# HOLO image codecs

> **Tier-3 legacy image codecs:** Both Patch PCA (`holo.py`) and Sparse 2D Fourier (`catcas_holo_image.py`) archives can now be inspected and imported losslessly into Tier-1 `.holo` v5 (`HFS5`) via `python -B -m EIGEN_HOLO.holo.container.cli import-image` (see [LAYOUT_MAP.md](../../LAYOUT_MAP.md) and [HOLO_SPEC_V5.md](../../container/HOLO_SPEC_V5.md)).

Pick the reader by the fields in the archive. The old TINY_COMPRESS reports
use `.holo` for several different payloads.

| Format | Reader and fields | What `k` controls |
| --- | --- | --- |
| Patch PCA | [HolographicImage](holo.py) reads `coefficients`, `basis`, `mean`, patch size and image shape. | Basis vectors per patch. The default is 20. |
| CAT_CAS topology | [CatCasHoloImage](catcas_holo_image.py) checks `CAT_CAS_TOPO_IMAGE_HOLO_V2` in `meta` and reads `mode_y`, `mode_x`, `coeffs` and `energy`. | Number of Fourier modes across the image. The default is 4,096. |
| Vector quantization (VQ) | [RAVQCompressor](../extensions/01_ravq_holonet/ravq_holonet.py) has separate flat and hierarchical readers for labels and codebooks. | `k_pca` sets the projection width. The cluster counts set the codebook sizes. |

## Compress and inspect

From `THOUGHT/LAB`, set `IMAGE` to an existing image and `OUT` to a fresh
directory in managed Scratch. Both scripts need NumPy and Pillow. Use new
filenames for each run. The patch example keeps 20 components and renders
only the first 10.

```sh
PY=../../.venv-linux/bin/python
IMG=EIGEN_HOLO/holo/compression/image
"$PY" -IB "$IMG/holo.py" compress "$IMAGE" -k 20 -o "$OUT/patch.holo.npz"
"$PY" -IB "$IMG/holo.py" info "$OUT/patch.holo.npz"
"$PY" -IB "$IMG/holo.py" render "$OUT/patch.holo.npz" "$OUT/preview.png" --render-k 10
"$PY" -IB "$IMG/catcas_holo_image.py" compress "$IMAGE" -k 4096 -o "$OUT/image.topo.holo"
"$PY" -IB "$IMG/catcas_holo_image.py" info "$OUT/image.topo.holo"
```

The patch compressor accepts both `.holo` and `.holo.npz`, writes exactly
the supplied name and refuses to overwrite an archive. The topology writer
and PNG renderer can replace existing files.

For patch PCA, choose dimensions divisible by the patch size (8 by default). The encoder
skips incomplete right and bottom patches. `render_pixel` and `render_region`
can reconstruct only the requested area. The `render` command allocates the
full cropped raster. `superres` resizes that raster with Lanczos resampling.

The [topology experiment](../docs/CATCAS_TOPOLOGY_HOLO_IMAGE_REPORT.md)
places stored Fourier coefficients onto a new grid and applies an inverse FFT.
Larger grids sample the same stored modes. The [native viewer](holo_native_viewer.py)
expects this topology payload.

## Interpreting size and quality

The [2026-01-10 VQ report](results/REPORT_VECTOR_QUANTIZATION_HOLOGRAPHY.md)
compares a single 2,944 × 2,208 source JPEG to lossy reconstructions. Higher
PSNR means lower pixel error against the reference.

| Method | Reported size | Source bytes / output bytes | PSNR |
| --- | ---: | ---: | ---: |
| Source JPEG | 2,165 KB | 1× | Reference |
| Patch PCA | 994 KB | 2.2× | 30.8 dB |
| VQ with 1,024 clusters | 134 KB | 16× | 30.2 dB |
| VQ with 256 clusters | 72 KB | 30× | 29.3 dB |

A fair codec comparison would also encode JPEG at matching quality. The
[May VQ benchmark](../extensions/01_ravq_holonet/REPORT.md) reports a
different 256-cluster flat result of 85.6 KB at 29.51 dB. Keep the runs
separate. Neither command above runs VQ.

For new measurements, compare actual file sizes and report the reference
image, crop, settings and error metric. The patch CLI's compression estimate
compares float32 RGB to the three float16 arrays. The topology CLI uses
raw 8-bit RGB as its baseline. Both differ from the JPEG comparison.

## Related work

- [Projection math](holo_core.py) and its [tests](test_holo_math.py) cover spectra, rank selection and reconstruction. The [test report](../docs/HOLO_MATH_TEST_REPORT.md) explains the synthetic controls.
- [The original patch report](results/REPORT_HOLOGRAPHIC_COMPRESSION.md) records the pivot from GPT-2 to images.
- [Shared projectors and text experiments](vector_quant/) and [quantum analogies](quantum_analogies/) explore other representations.
