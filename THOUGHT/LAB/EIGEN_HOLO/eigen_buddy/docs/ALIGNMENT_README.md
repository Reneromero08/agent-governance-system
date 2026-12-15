# Eigen-Spectrum Alignment Protocol

ESAP compares embedding models on shared anchor words. Each model supplies
its own word vectors. Classical multidimensional scaling (MDS) turns
distances into coordinates. Orthogonal Procrustes fits a rotation between
those coordinate systems. New words can then be projected using their
distances to the same anchors.

## What the January 2026 tests measured

| Date | Test | Result and scope |
| --- | --- | --- |
| January 8 | [MiniLM → E5](../../../PLATONIC_IDEALISM/experiments/eigen_alignment/eigen_alignment_proof.py), eight anchors and eight test words | [Mean cosine](../../../PLATONIC_IDEALISM/experiments/eigen_alignment/eigen_alignment_results.json) rose from −0.0053 to 0.8377. |
| January 10 | [E5, BGE and GTE → MiniLM](../alignment/benchmarks/results/report.md), 64 anchor rows and 218 evaluation rows | [Mean cosine improvement](../alignment/benchmarks/results/metrics.json) was +0.4280. Top-10 neighborhood overlap ranged from 23.5% to 27.5%. |
| January 10 | [Null baseline](../alignment/benchmarks/validation/results/null_hypothesis.json) and [held-out control](../alignment/benchmarks/validation/results/held_out_resistance.json) | The [control script](../alignment/benchmarks/validation/held_out_resistance.py) uses 65 anchors and 50 separate words. On anchors the random and trained cosines were 0.9587 and 0.9660. On unseen words they were −0.0045 and 0.5185. |
| January 10 → 25 | [Handshake history](ALIGNMENT_CHANGELOG.md) and [cassette adapter](../alignment/cassette-integration/README.md) | The shared handshake exists. The adapter returned to the Lab for further integration work. |

The [synthetic rotation test](../alignment/benchmarks/validation/results/alignment_resistance.json)
was inconclusive. The [real-model comparison](../alignment/benchmarks/validation/results/real_model_resistance.json)
also found little separation on fitted words. The 50-word control above
measured transfer for one trained pair, MiniLM and MPNet. Its score is a
mean aligned cosine. The 218-row benchmark reported a **change** in cosine.

The benchmark's **Spearman 1.0** follows from comparing two strictly
descending spectra. Equal ranks can occur with very different eigenvalues.
The benchmark also recorded Pearson correlations of 0.9815–0.9869.
Neither statistic measures semantic transfer. Assess transfer with unseen
words and a retrieval task, keeping the candidate set and direction fixed.

The [anchor file](../alignment/benchmarks/anchor_sets/anchors_64.txt)
contains 63 distinct words because `right` appears twice. Three words
(`fear`, `hate`, `love`) recur in the [evaluation set](../alignment/benchmarks/held_out/eval_set.txt).
The saved 218-row aggregate therefore includes three seen words. It cannot
supply an uncontaminated score for the other 215 rows.

## Current implementation

Use [the CPU checks](../HANDOFF.md#7-quick-verification) for local verification.
The [benchmark runner](../alignment/benchmarks/run_benchmark.py) uses
[Sentence Transformers](../_lib/alignment/adapters/sentence_transformers.py)
and may download models. Its default output directory contains the historical
report. For a new run, use `--output` with a fresh managed Scratch directory.

### Offline CLI

From `THOUGHT/LAB`, set `OUT` to an existing managed Scratch directory.
The [command](../alignment/cli/main.py) creates new files and refuses to
overwrite them. Set `A` and `B` to local JSON or NumPy embedding matrices
with one nonzero row per word in [this order](../alignment/benchmarks/anchor_sets/anchors_8.txt).
Set `POINTS` to a matrix already projected into the source MDS coordinates.

```sh
PY=../../.venv-linux/bin/python
ESAP=EIGEN_HOLO.eigen_buddy.docs
WORDS=EIGEN_HOLO/eigen_buddy/alignment/benchmarks/anchor_sets/anchors_8.txt
"$PY" -B -m "$ESAP" anchors build "$WORDS" -o "$OUT/anchors.json"
"$PY" -B -m "$ESAP" signature compute "$OUT/anchors.json" --model source --embeddings "$A" --k 4 --with-coordinates -o "$OUT/a.json"
"$PY" -B -m "$ESAP" signature compute "$OUT/anchors.json" --model target --embeddings "$B" --k 4 --with-coordinates -o "$OUT/b.json"
"$PY" -B -m "$ESAP" signature compare "$OUT/a.json" "$OUT/b.json" --metric pearson
"$PY" -B -m "$ESAP" map fit --source "$OUT/a.json" --target "$OUT/b.json" -o "$OUT/map.json"
"$PY" -B -m "$ESAP" map apply --input "$POINTS" --map "$OUT/map.json" -o "$OUT/aligned.npy"
```

Without `--embeddings`, `--model` selects a Sentence Transformers model and
may trigger a download. With local embeddings, `--model` labels the source.
The comparison command uses Spearman by default for compatibility. The
example selects Pearson. Correlations below the threshold return a nonzero
exit code.

`--with-coordinates` includes ordered anchor IDs and MDS coordinates in
each signature. A spectrum alone cannot determine a rotation. The fit
requires matching hashes, row order, retained width and enough rank.
Use the actual retained `k` columns for map application. The [CLI tests](../alignment/tests/test_cli.py)
include a synthetic fit and invalid-input checks.

### Python API

The following function uses the shared implementation. Supply two nonzero
embedding matrices whose rows refer to the same ordered anchor words.

```python
from EIGEN_HOLO.eigen_buddy._lib.alignment import mds, procrustes


def fit_anchor_rotation(source, target):
    xs, _, _ = mds.classical_mds(mds.squared_distance_matrix(source))
    xt, _, _ = mds.classical_mds(mds.squared_distance_matrix(target))
    return procrustes.procrustes_align(xs, xt)
```

For new points keep each model's anchor distances, eigenvalues and
eigenvectors. Apply [out-of-sample MDS](../_lib/alignment/procrustes.py)
before rotating the source coordinates. The [benchmark](../alignment/benchmarks/run_benchmark.py)
illustrates the sequence.

| Task | Source |
| --- | --- |
| Check the protocol draft and message definitions | [Draft](PROTOCOL_SPEC.md), [messages](../_lib/alignment/protocol.py) and [schemas](../_lib/alignment/schemas/) |
| Inspect spectral compatibility | [Handshake](../_lib/alignment/handshake.py) checks the cumulative variance curves and effective rank ratio. See the [tests](../alignment/tests/test_handshake.py). |
| Examine transfer controls | [Null test](../alignment/benchmarks/validation/null_hypothesis.py), [held-out test](../alignment/benchmarks/validation/held_out_resistance.py) and [QGT tests](../../../_lib/qgt_lib/python/) |
| Trace the original anchor results | [Experiment](../../../PLATONIC_IDEALISM/experiments/semantic_anchors/semantic_anchor_test.py), [saved data](../../../PLATONIC_IDEALISM/experiments/semantic_anchors/semantic_anchor_results.json) and [invariant search](../../../PLATONIC_IDEALISM/experiments/invariant_search/invariant_search.py) |
| Compare use cases | [Vector retrieval](../../../PLATONIC_IDEALISM/experiments/vector_communication/README.md), [Vector ELO](vector_elo/README.md) and [Phase 5 compression](../../../FORMULA/baselines/compression_phase5/README.md) |
| Assess projection cost | [Codec](../_lib/alignment/eigen_compress.py), [cost tests](../alignment/tests/test_eigen_compress.py) and [model adapter](../../holo/weights/pipeline/03_adapter/README.md) |

The 2026-01-10 [85× claim](ALIGNMENT_CHANGELOG.md) compares 768 features
with nine retained components. The [compression barrier](../../holo/weights/pipeline/05_validate/results/REPORT_COMPRESSION_BARRIER.md)
reports much higher ranks in GPT-2 key and value projections. Dense attention
scores and the projection basis also consume memory.

## Related work

- arXiv:2405.07987 — Platonic Representation Hypothesis
- arXiv:2505.12540 — vec2vec
- arXiv:2511.21038 — Semantic Anchors in ICL
