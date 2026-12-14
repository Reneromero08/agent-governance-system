"""Synthetic checks for the XERJ handoff. Run with python3 -B -m _refactor.alignment_control."""
import numpy as np
from scipy.spatial.distance import cdist

from EIGEN_HOLO.eigen_buddy.alignment.benchmarks.run_benchmark import (
    compute_neighborhood_overlap, procrustes,
)


def alignment():
    rng = np.random.default_rng(427)
    train = rng.normal(size=(64, 16))
    held = rng.normal(size=(218, 16))
    rotation = np.linalg.qr(rng.normal(size=(16, 16)))[0]
    shuffle = rng.permutation(len(train))
    for noise in (0, 0.1):
        target, candidates = train @ rotation, held @ rotation
        if noise:
            target += noise * rng.normal(size=target.shape)
            candidates += noise * rng.normal(size=candidates.shape)
        overlaps, hits = [], []
        for name, pairs in (("raw", None), ("fit", target), ("shuffled", target[shuffle])):
            mapped = held if pairs is None else held @ procrustes.procrustes_align(train, pairs)[0]
            overlaps.append([compute_neighborhood_overlap(mapped, candidates, k) for k in (10, 50)])
            nearest = cdist(mapped, candidates).argmin(axis=1)
            hits.append(int(np.sum(nearest == np.arange(len(held)))))
            print(f"noise={noise} {name}  hits@1={hits[-1]}/{len(held)}  "
                  f"overlap@10={overlaps[-1][0]:.6f}  @50={overlaps[-1][1]:.6f}")
        np.testing.assert_allclose(overlaps[1:], [overlaps[0]] * 2, rtol=0, atol=1e-12)
        if hits[1] != len(held) or max(hits[0], hits[2]) >= hits[1]:
            raise AssertionError("The synthetic fit must recover every pair and beat both controls")


def dimension():
    # Compare formulas on identical preprocessed data, independent of the two experiment loaders.
    rows = np.random.default_rng(427).normal(size=(128, 16))
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    rows -= rows.mean(axis=0)
    cov = rows.T @ rows / len(rows)
    trace_df = np.trace(cov) ** 2 / np.sum(cov * cov)
    spectrum = np.maximum(np.linalg.eigvalsh(np.cov(rows.T)), 1e-10)
    spectral_df = spectrum.sum() ** 2 / np.sum(spectrum**2)
    np.testing.assert_allclose(trace_df, spectral_df, atol=1e-10, rtol=0)
    print(f"Matched preprocessing  trace Df={trace_df:.8f}  spectral Df={spectral_df:.8f}")


if __name__ == "__main__":
    alignment()
    dimension()
