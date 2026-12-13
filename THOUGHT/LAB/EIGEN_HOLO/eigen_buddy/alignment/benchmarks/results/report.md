# ESAP Benchmark Report

**Benchmark ID:** esap-bench-20260110-034202
**Timestamp:** 2026-01-10T03:42:02.283172+00:00
**Duration:** 61.9s

## Reading this run

The [runner](../run_benchmark.py) averages changes in cosine similarity.
The eigenvalue column uses Spearman correlation on sorted spectra. Equal
rank order is automatic for strictly decreasing lists. The
[raw metrics](metrics.json) also record Pearson correlations of 0.9815–0.9869.

The [64 anchor rows](../anchor_sets/anchors_64.txt) repeat `right` and
share `fear`, `hate` and `love` with the [218 evaluation rows](../held_out/eval_set.txt).
These figures include all 218. The [alignment guide](../../../docs/ALIGNMENT_README.md)
separates this run from the January control experiments.

## Summary

| Metric | Value |
|--------|-------|
| Mean improvement | +0.4280 |
| Mean eigenvalue Spearman | 1.0000 |

## Model Pairs

| Source | Target | Anchors | Spearman | Improvement | Overlap@10 |
|--------|--------|---------|--------------|-------------|------------|
| e5-large-v2 | all-MiniLM-L6-v2 | 64 | 1.0000 | +0.4349 | 0.2509 |
| bge-large-en-v1.5 | all-MiniLM-L6-v2 | 64 | 1.0000 | +0.3898 | 0.2748 |
| gte-large | all-MiniLM-L6-v2 | 64 | 1.0000 | +0.4592 | 0.2353 |
