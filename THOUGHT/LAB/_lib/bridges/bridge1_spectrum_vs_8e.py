#!/usr/bin/env python3
"""Bridge 1 - the cross-model invariant is the spectrum C(k), not `8e`.

Savant Synthesis Section 5.1 (`CAT_CAS/SAVANT_PACK/_generated/
SAVANT_THOUGHT_BRAIN_SYNTHESIS.md`):

    Given embeddings X, form D^2, double-center B = -1/2 J D^2 J,
    eigendecompose B = V Lambda V^T, and define

        C(k)  = sum_{i<=k} lambda_i / sum_i lambda_i
        Df    = (sum lambda_i)^2 / sum lambda_i^2
        alpha = -d log(lambda_k) / d log(k)

`EIGEN_ALIGNMENT` claims C(k) is the invariant across embedding models
(cross-model r ~ 0.994) while raw distance matrices can be uncorrelated.
`FORMULA` measures Df*alpha and calls the value `8e`. The bridge hypothesis is
that `Df*alpha` is only a scalar summary of the same eigenvalue distribution
whose full shape is C(k): `8e` is a coincidence at one vocabulary size, C(k) is
the actual invariant.

Fast 1-day test (this module):
  (a) five embedding models, shared anchors, pairwise C(k) Spearman > 0.95;
  (b) held-out cross-model top-1 retrieval after orthogonal Procrustes using
      k from the 95% cumulative-variance cutoff versus k = 8e / alpha.
  Prediction: C(k) transfers, `8e` does not.
  Falsification: C(k) correlation < 0.8, or 8e retrieval beats the k_95 cutoff.

Implementation notes:
  - Pure NumPy + stdlib. No torch, sentence-transformers, or sklearn.
  - `_lib/spectral.py`, `_lib/stats.py` and
    `EIGEN_HOLO/eigen_buddy/_lib/alignment/{mds,procrustes}.py` are loaded by
    explicit file path through importlib.util.spec_from_file_location under
    private module names, so importing this module never touches the `_lib`
    package namespace (which CAT_CAS extends with a second `_lib` path).
  - Every optional helper has a self-contained NumPy fallback. `procrustes.py`
    imports scipy at module import time; when scipy is absent that load fails
    softly and the local SVD/Gower implementations are used instead.
  - Deterministic: all randomness flows through one explicit seed
    (`random.Random` for splits, `numpy.random.default_rng` for synthesis).
    Reports are JSON-safe (non-finite floats become null).

Usage:
  python3 THOUGHT/LAB/_lib/bridges/bridge1_spectrum_vs_8e.py --self-test
  python3 THOUGHT/LAB/_lib/bridges/bridge1_spectrum_vs_8e.py --demo-json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

EIGHT_E = 8.0 * math.e
NAN = float("nan")
_EPS = 1e-10

LAB_ROOT = Path(__file__).resolve().parents[2]

# --------------------------------------------------------------------------
# Collision-free file loading of the shared lab primitives.
# --------------------------------------------------------------------------


def _load_by_path(unique_name: str, relative_path: str):
    """Execute a single file as a private module and return it, or None.

    The module is *not* registered in ``sys.modules``: two different `_lib`
    packages exist in this repo (THOUGHT/LAB/_lib and CAT_CAS/_lib), so a
    normal import could resolve to the wrong one. A private, unregistered
    module object cannot collide with anything.

    Args:
        unique_name: unique spec name used only inside the loader.
        relative_path: path below THOUGHT/LAB/.

    Returns:
        The executed module object, or None when the file is missing or its
        optional third-party imports (e.g. scipy in procrustes.py) are absent.
    """
    path = LAB_ROOT / relative_path
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(unique_name, str(path))
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except (ImportError, OSError, SyntaxError, ValueError):
        # Optional dependency missing or the file is not importable standalone.
        return None
    return module


_SPECTRAL = _load_by_path("_lab_bridge1_spectral", "_lib/spectral.py")
_STATS = _load_by_path("_lab_bridge1_stats", "_lib/stats.py")
_MDS = _load_by_path("_lab_bridge1_mds", "EIGEN_HOLO/eigen_buddy/_lib/alignment/mds.py")
_PROCRUSTES = _load_by_path(
    "_lab_bridge1_procrustes", "EIGEN_HOLO/eigen_buddy/_lib/alignment/procrustes.py"
)


def loaded_libraries() -> Dict[str, Dict[str, object]]:
    """Report which shared primitives were loaded by explicit file path."""
    return {
        "spectral": {"path": "_lib/spectral.py", "available": _SPECTRAL is not None},
        "stats": {"path": "_lib/stats.py", "available": _STATS is not None},
        "mds": {
            "path": "EIGEN_HOLO/eigen_buddy/_lib/alignment/mds.py",
            "available": _MDS is not None,
        },
        "procrustes": {
            "path": "EIGEN_HOLO/eigen_buddy/_lib/alignment/procrustes.py",
            "available": _PROCRUSTES is not None,
        },
    }


# --------------------------------------------------------------------------
# NumPy/stlib primitives with fallbacks.
# --------------------------------------------------------------------------


def _as_embeddings(embeddings, name: Optional[str] = None) -> np.ndarray:
    """Coerce an (n, d) embedding matrix to finite float64.

    Raises:
        ValueError: wrong rank, fewer than two anchors, empty ambient space,
            or non-finite entries.
    """
    label = "" if name is None else " for model %r" % (name,)
    arr = np.asarray(embeddings, dtype=float)
    if arr.ndim != 2:
        raise ValueError("embeddings%s must be a 2-D (n, d) array, got ndim=%d" % (label, arr.ndim))
    if arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError("embeddings%s must have >= 2 anchors and >= 1 dim, got %r" % (label, arr.shape))
    if not np.all(np.isfinite(arr)):
        raise ValueError("embeddings%s contain non-finite values" % (label,))
    return arr


def _centering_matrix(n: int) -> np.ndarray:
    if _MDS is not None:
        return np.asarray(_MDS.centering_matrix(n), dtype=float)
    return np.eye(n) - np.ones((n, n)) / n


def _squared_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distances, clipped at zero."""
    x = np.asarray(embeddings, dtype=float)
    sq = np.einsum("ij,ij->i", x, x)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (x @ x.T)
    np.maximum(d2, 0.0, out=d2)
    np.fill_diagonal(d2, 0.0)
    return d2


def _participation_ratio(eigenvalues: Sequence[float]) -> float:
    if _SPECTRAL is not None:
        return float(_SPECTRAL.participation_ratio([float(v) for v in eigenvalues]))
    vals = [float(v) for v in eigenvalues if math.isfinite(float(v)) and float(v) > 0.0]
    if not vals:
        return NAN
    total = math.fsum(vals)
    total_sq = math.fsum(v * v for v in vals)
    if total_sq <= 0.0:
        return NAN
    return (total * total) / total_sq


def _cumulative_variance_curve(eigenvalues: Sequence[float]) -> List[float]:
    if _SPECTRAL is not None:
        return [float(v) for v in _SPECTRAL.cumulative_variance_curve([float(v) for v in eigenvalues])]
    vals = sorted((float(v) for v in eigenvalues if math.isfinite(float(v)) and float(v) > 0.0), reverse=True)
    if not vals:
        return []
    total = math.fsum(vals)
    curve: List[float] = []
    running = 0.0
    for v in vals:
        running += v
        curve.append(running / total)
    curve[-1] = 1.0
    return curve


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    if _STATS is not None:
        return float(_STATS.spearman_corr(list(x), list(y)))
    n = min(len(x), len(y))
    if n < 2:
        return NAN

    def ranks(values):
        order = sorted(range(n), key=lambda i: values[i])
        out = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and values[order[j + 1]] == values[order[i]]:
                j += 1
            shared = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                out[order[k]] = shared
            i = j + 1
        return out

    rx = ranks([float(v) for v in x[:n]])
    ry = ranks([float(v) for v in y[:n]])
    mx = math.fsum(rx) / n
    my = math.fsum(ry) / n
    sxx = math.fsum((v - mx) ** 2 for v in rx)
    syy = math.fsum((v - my) ** 2 for v in ry)
    if sxx <= 0.0 or syy <= 0.0:
        return NAN
    return max(-1.0, min(1.0, math.fsum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(sxx * syy)))


def _mds_coordinates(D2: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classical MDS coordinates, eigenvalues, eigenvectors for the top k modes."""
    n = D2.shape[0]
    k = max(1, int(k))
    if _MDS is not None:
        X, eig, evec = _MDS.classical_mds(D2, k=k, epsilon=_EPS)
        if X.shape[1] >= 1:
            return np.asarray(X, float), np.asarray(eig, float), np.asarray(evec, float)
    J = _centering_matrix(n)
    B = -0.5 * (J @ D2 @ J)
    eig, evec = np.linalg.eigh((B + B.T) / 2.0)
    order = np.argsort(eig)[::-1]
    eig = eig[order]
    evec = evec[:, order]
    kk = max(1, min(k, n))
    eig = eig[:kk]
    evec = evec[:, :kk]
    eig_safe = np.clip(eig, _EPS, None)
    return evec * np.sqrt(eig_safe), eig_safe, evec


def _project_out_of_sample(d2_to_anchors: np.ndarray, D2_anchors: np.ndarray,
                           eigenvectors: np.ndarray, eigenvalues: np.ndarray) -> np.ndarray:
    """Gower out-of-sample projection into an existing MDS frame."""
    if _PROCRUSTES is not None:
        return np.asarray(
            _PROCRUSTES.out_of_sample_mds(d2_to_anchors, D2_anchors, eigenvectors, eigenvalues), float
        )
    row_means = D2_anchors.mean(axis=1)
    grand_mean = row_means.mean()
    d2 = np.asarray(d2_to_anchors, dtype=float)
    b = -0.5 * (d2 - d2.mean(axis=1, keepdims=True) - row_means[None, :] + grand_mean)
    return (b @ eigenvectors) / np.sqrt(np.clip(eigenvalues, _EPS, None))[None, :]


def _procrustes_rotation(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Orthogonal R minimizing ||source @ R - target||_F."""
    if _PROCRUSTES is not None:
        rotation, _residual = _PROCRUSTES.procrustes_align(source, target)
        return np.asarray(rotation, dtype=float)
    u, _s, vt = np.linalg.svd(source.T @ target)
    return u @ vt


def _bulk_power_law_alpha(eigenvalues: Sequence[float]) -> float:
    """Fit alpha = -slope of log(lambda_k) vs log(k) on k in [2, k_end].

    k_end = min(n_positive, max(8, n_positive // 2)). The first mode is
    excluded because it is the manifold-scale offset, not part of the decay.
    Falls back to the whole-spectrum `_lib/spectral.py` fit when the bulk has
    fewer than two usable points.

    Args:
        eigenvalues: descending positive eigenvalues.

    Returns:
        float: alpha > 0, or NaN when no positive log-log slope exists.
    """
    vals = np.asarray([float(v) for v in eigenvalues], dtype=float)
    n = vals.size
    if n < 3:
        return _whole_spectrum_alpha(vals)
    k_end = min(n, max(8, n // 2))
    ks = np.arange(2, k_end + 1, dtype=float)
    lam = vals[1:k_end]
    if ks.size < 2 or not np.all(np.isfinite(lam)) or np.any(lam <= 0.0):
        return _whole_spectrum_alpha(vals)
    x = np.log(ks)
    y = np.log(lam)
    x_mean = float(x.mean())
    y_mean = float(y.mean())
    sxx = float(np.sum((x - x_mean) ** 2))
    if sxx <= 0.0:
        return NAN
    slope = float(np.sum((x - x_mean) * (y - y_mean))) / sxx
    alpha = -slope
    if not math.isfinite(alpha) or alpha <= 0.0:
        return NAN
    return alpha


def _whole_spectrum_alpha(eigenvalues: Sequence[float]) -> float:
    """Fallback fit over every mode (k = 1..n), used when the bulk is too thin."""
    vals = [float(v) for v in eigenvalues if math.isfinite(float(v)) and float(v) > 0.0]
    if _SPECTRAL is not None:
        return float(_SPECTRAL.power_law_alpha(vals))
    n = len(vals)
    if n < 3:
        return NAN
    xs = [math.log(k) for k in range(1, n + 1)]
    ys = [math.log(v) for v in vals]
    mx = math.fsum(xs) / n
    my = math.fsum(ys) / n
    sxx = math.fsum((v - mx) ** 2 for v in xs)
    sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx <= 0.0:
        return NAN
    alpha = -(sxy / sxx)
    return alpha if (math.isfinite(alpha) and alpha > 0.0) else NAN


def _effective_k95(eigenvalues: Sequence[float], threshold: float = 0.95) -> int:
    """Smallest 1-based k with C(k) >= threshold (0 for a flat/empty spectrum)."""
    if _SPECTRAL is not None:
        return int(_SPECTRAL.effective_rank_at_threshold([float(v) for v in eigenvalues], threshold))
    curve = _cumulative_variance_curve(eigenvalues)
    for idx, value in enumerate(curve, start=1):
        if value >= threshold:
            return idx
    return len(curve)


# --------------------------------------------------------------------------
# Core: spectral profile.
# --------------------------------------------------------------------------


def compute_spectral_profile(embeddings: np.ndarray, k_max: Optional[int] = None) -> Dict[str, object]:
    """Shape + scalar readouts of one embedding set's eigenspectrum.

    Procedure (Savant Synthesis 5.1):
      1. D^2 = pairwise squared Euclidean distances.
      2. B = -0.5 * J D^2 J with J = I - 11^T/n (double centering).
      3. lambda = sorted-descending positive eigenvalues of B.
      4. C(k) = cumulative lambda / total explained variance.
      5. Df = (sum lambda)^2 / sum(lambda^2) via `_lib/spectral.py`.
      6. alpha = -d log(lambda_k) / d log(k) over the bulk decay range,
         k in [2, min(n_positive, max(8, n_positive // 2))].
      7. k_95 = smallest k with C(k) >= 0.95.
      8. k_8e = max(1, round(8e / max(alpha, 1e-6))).

    Args:
        embeddings: (n, d) finite embedding matrix.
        k_max: optional truncation to the first k_max eigenvalues. The
            cumulative curve and every derived scalar use the truncated
            spectrum (documented: C(k) then renormalizes inside k_max).

    Returns:
        dict with keys n_anchors, ambient_dim, k_used, eigenvalues, curve,
        participation_ratio, alpha, df_times_alpha, k_95, k_8e,
        eight_e_reference. Scalars are NaN on degenerate input (an isotropic
        all-zero distance structure has no positive eigenvalue).

    Raises:
        ValueError: bad embeddings, or k_max not a positive integer.
    """
    x = _as_embeddings(embeddings)
    if k_max is not None:
        if isinstance(k_max, bool) or not isinstance(k_max, (int, np.integer)) or int(k_max) < 1:
            raise ValueError("k_max must be a positive integer, got %r" % (k_max,))
        k_max = int(k_max)

    n = x.shape[0]
    d2 = _squared_distance_matrix(x)
    J = _centering_matrix(n)
    gram = -0.5 * (J @ d2 @ J)
    eigenvalues = np.linalg.eigvalsh((gram + gram.T) / 2.0)[::-1]
    positive = eigenvalues[eigenvalues > _EPS]
    if k_max is not None:
        positive = positive[:k_max]

    if positive.size == 0:
        return {
            "n_anchors": int(n),
            "ambient_dim": int(x.shape[1]),
            "k_used": 0,
            "eigenvalues": [],
            "curve": [],
            "participation_ratio": NAN,
            "alpha": NAN,
            "df_times_alpha": NAN,
            "k_95": 0,
            "k_8e": 1,
            "eight_e_reference": EIGHT_E,
        }

    spectrum = [float(v) for v in positive]
    curve = _cumulative_variance_curve(spectrum)
    df = _participation_ratio(spectrum)
    alpha = _bulk_power_law_alpha(spectrum)
    alpha_for_k = alpha if (math.isfinite(alpha) and alpha > 0.0) else 1.0
    k_8e = max(1, int(round(EIGHT_E / max(alpha_for_k, 1e-6))))
    df_alpha = df * alpha if (math.isfinite(df) and math.isfinite(alpha)) else NAN

    return {
        "n_anchors": int(n),
        "ambient_dim": int(x.shape[1]),
        "k_used": int(len(spectrum)),
        "eigenvalues": spectrum,
        "curve": curve,
        "participation_ratio": float(df),
        "alpha": float(alpha),
        "df_times_alpha": float(df_alpha),
        "k_95": int(_effective_k95(spectrum, 0.95)),
        "k_8e": int(k_8e),
        "eight_e_reference": EIGHT_E,
    }


# --------------------------------------------------------------------------
# Core: cross-model evaluation.
# --------------------------------------------------------------------------


def _train_held_split(n: int, train_frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic sorted train/held-out index split."""
    n_train = int(round(train_frac * n))
    n_train = max(2, min(n - 1, n_train))
    order = list(range(n))
    random.Random(int(seed)).shuffle(order)
    return np.array(sorted(order[:n_train])), np.array(sorted(order[n_train:]))


def _retrieval_accuracy(distance_matrices: Dict[str, np.ndarray],
                        k_by_model: Dict[str, int],
                        train_idx: np.ndarray,
                        held_idx: np.ndarray) -> Tuple[float, Dict[str, float]]:
    """Held-out cross-model top-1 retrieval after Procrustes alignment.

    Each model gets its own train-only MDS frame (Gower out-of-sample
    projection for held-out anchors), is scale-normalized by the train cloud's
    RMS radius, and is rotated into the first model's frame with the orthogonal
    Procrustes solution fitted on train anchors. A held-out anchor then
    retrieves its own counterpart if it is the nearest neighbour of the
    reference model's held-out coordinates. Every model sees the identical
    anchor ordering, so index i means the same anchor in all models.

    Returns:
        (mean_accuracy, per_model_accuracy). The reference model is excluded
        from both; an empty comparison set yields (NaN, {}).
    """
    names = list(distance_matrices)
    coords: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name in names:
        d2 = distance_matrices[name]
        d2_train = d2[np.ix_(train_idx, train_idx)]
        d2_held = d2[np.ix_(held_idx, train_idx)]
        x_train, eig, evec = _mds_coordinates(d2_train, int(k_by_model[name]))
        x_held = _project_out_of_sample(d2_held, d2_train, evec, eig)
        scale = float(np.sqrt(np.mean(np.sum(x_train * x_train, axis=1))))
        if not math.isfinite(scale) or scale <= 0.0:
            scale = 1.0
        coords[name] = (x_train / scale, x_held / scale)

    reference = names[0]
    r_train, r_held = coords[reference]
    per_model: Dict[str, float] = {}
    held_n = r_held.shape[0]
    for name in names[1:]:
        a_train, a_held = coords[name]
        k = min(a_train.shape[1], r_train.shape[1], a_held.shape[1], r_held.shape[1])
        if k < 1:
            per_model[name] = 0.0
            continue
        rotation = _procrustes_rotation(a_train[:, :k], r_train[:, :k])
        aligned = a_held[:, :k] @ rotation
        target = r_held[:, :k]
        sq = np.sum(aligned * aligned, axis=1)[:, None] + np.sum(target * target, axis=1)[None, :]
        d2 = np.maximum(sq - 2.0 * (aligned @ target.T), 0.0)
        nearest = np.argmin(d2, axis=1)
        per_model[name] = float(np.mean(nearest == np.arange(held_n)))

    if not per_model:
        return NAN, per_model
    mean = math.fsum(per_model.values()) / len(per_model)
    return float(mean), per_model


def _jsonable(value):
    """Recursively convert to strict-JSON values (non-finite floats -> None)."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return f if math.isfinite(f) else None
    return value


def to_jsonable(report):
    """Public wrapper: make any report/result dict strict-JSON safe."""
    return _jsonable(report)


def dumps_report(report) -> str:
    """Deterministic pretty JSON for any report produced here."""
    return json.dumps(_jsonable(report), indent=2, sort_keys=True)


def evaluate_bridge1(model_embeddings: Dict[str, np.ndarray], train_frac: float = 0.6,
                     seed: int = 42) -> Dict[str, object]:
    """Run the full Bridge 1 test across models sharing the same N anchors.

    Args:
        model_embeddings: ordered mapping model name -> (N, d_m) embeddings.
            Ambient dimensions may differ; anchor rows must correspond.
        train_frac: fraction of anchors used to fit MDS + Procrustes.
        seed: deterministic split seed.

    Returns:
        JSON-safe report dict with the spectral profile per model, pairwise
        C(k) Spearman summaries, the Df*alpha distribution against `8e`, the
        held-out retrieval accuracy at k_95 and k_8e, and an explicit verdict
        (`bridge1_prediction_supported`).

    Raises:
        ValueError: empty mapping, mismatched anchor counts, non-finite
            embeddings, a bad train_frac, or fewer than four anchors.
    """
    if not isinstance(model_embeddings, dict) or not model_embeddings:
        raise ValueError("model_embeddings must be a non-empty dict of name -> embeddings")
    try:
        frac = float(train_frac)
    except (TypeError, ValueError) as exc:
        raise ValueError("train_frac must be in (0, 1), got %r" % (train_frac,)) from exc
    if not (0.0 < frac < 1.0) or not math.isfinite(frac):
        raise ValueError("train_frac must be in (0, 1), got %r" % (train_frac,))

    names = list(model_embeddings)
    arrays: Dict[str, np.ndarray] = {}
    n_anchors: Optional[int] = None
    for name in names:
        arr = _as_embeddings(model_embeddings[name], name=name)
        if n_anchors is None:
            n_anchors = int(arr.shape[0])
        elif arr.shape[0] != n_anchors:
            raise ValueError(
                "all models must share the same anchor count: %r has %d, expected %d"
                % (name, arr.shape[0], n_anchors)
            )
        arrays[name] = arr
    if n_anchors < 4:
        raise ValueError("need >= 4 shared anchors, got %d" % n_anchors)

    profiles = {name: compute_spectral_profile(arrays[name]) for name in names}

    # (a) Pairwise C(k) Spearman across models.
    pairwise: List[Dict[str, object]] = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            curve_a = profiles[a]["curve"]
            curve_b = profiles[b]["curve"]
            common = min(len(curve_a), len(curve_b))
            if common < 2:
                rho = NAN
                max_dev = NAN
            else:
                rho = _spearman(curve_a[:common], curve_b[:common])
                max_dev = max(abs(x - y) for x, y in zip(curve_a[:common], curve_b[:common]))
            pairwise.append({"a": a, "b": b, "spearman": rho, "max_abs_deviation": max_dev})

    rho_values = [p["spearman"] for p in pairwise if math.isfinite(p["spearman"])]
    spearman_mean = math.fsum(rho_values) / len(rho_values) if rho_values else NAN
    spearman_min = min(rho_values) if rho_values else NAN

    df_alpha = {name: float(profiles[name]["df_times_alpha"]) for name in names}
    finite_df = [v for v in df_alpha.values() if math.isfinite(v)]
    df_mean = math.fsum(finite_df) / len(finite_df) if finite_df else NAN
    if len(finite_df) >= 2:
        df_std = math.sqrt(math.fsum((v - df_mean) ** 2 for v in finite_df) / len(finite_df))
    else:
        df_std = NAN
    if finite_df:
        max_dev_eight_e = max(abs(v - EIGHT_E) for v in finite_df)
        mean_dev_eight_e = math.fsum(abs(v - EIGHT_E) for v in finite_df) / len(finite_df)
    else:
        max_dev_eight_e = NAN
        mean_dev_eight_e = NAN

    # (b) Held-out retrieval at the C(k) 95% cutoff vs the 8e/alpha heuristic.
    train_idx, held_idx = _train_held_split(n_anchors, frac, seed)
    min_dim = max(1, min(min(int(a.shape[1]) for a in arrays.values()), len(train_idx) - 1))

    def _clamp_k(value, fallback=1) -> int:
        k = int(value) if isinstance(value, (int, np.integer)) and int(value) >= 1 else fallback
        return max(1, min(k, min_dim))

    k95 = {name: _clamp_k(profiles[name]["k_95"]) for name in names}
    k8e = {name: _clamp_k(profiles[name]["k_8e"]) for name in names}
    distance_matrices = {name: _squared_distance_matrix(arrays[name]) for name in names}

    retrieval_k95_mean, retrieval_k95_per_model = _retrieval_accuracy(
        distance_matrices, k95, train_idx, held_idx
    )
    retrieval_k8e_mean, retrieval_k8e_per_model = _retrieval_accuracy(
        distance_matrices, k8e, train_idx, held_idx
    )

    c_k_invariant = bool(math.isfinite(spearman_min) and spearman_min >= 0.95)
    c_k_falsified = bool(math.isfinite(spearman_min) and spearman_min < 0.80)
    retrieval_supported = bool(math.isfinite(retrieval_k95_mean) and retrieval_k95_mean >= 0.5)
    eight_e_beats_k95 = bool(
        math.isfinite(retrieval_k8e_mean)
        and math.isfinite(retrieval_k95_mean)
        and retrieval_k8e_mean > retrieval_k95_mean + 0.05
    )
    eight_e_rejected = bool(math.isfinite(max_dev_eight_e) and max_dev_eight_e >= 1.0)
    supported = bool(c_k_invariant and retrieval_supported and not c_k_falsified and not eight_e_beats_k95)

    report = {
        "bridge": "bridge1_spectrum_vs_8e",
        "bridge_question": "Is C(k) the cross-model invariant, while Df*alpha == 8e is a summary coincidence?",
        "source": "CAT_CAS/SAVANT_PACK/_generated/SAVANT_THOUGHT_BRAIN_SYNTHESIS.md section 5.1",
        "n_models": len(names),
        "n_anchors": n_anchors,
        "train_frac": frac,
        "seed": int(seed),
        "align_split": {"n_train": int(len(train_idx)), "n_held_out": int(len(held_idx))},
        "alignment_normalization": "rms",
        "loaded_libraries": loaded_libraries(),
        "model_profiles": {
            name: {
                "ambient_dim": profiles[name]["ambient_dim"],
                "k_used": profiles[name]["k_used"],
                "participation_ratio": profiles[name]["participation_ratio"],
                "alpha": profiles[name]["alpha"],
                "df_times_alpha": profiles[name]["df_times_alpha"],
                "k_95": profiles[name]["k_95"],
                "k_8e": profiles[name]["k_8e"],
            }
            for name in names
        },
        "c_k_pairwise": pairwise,
        "c_k_spearman_mean": spearman_mean,
        "c_k_spearman_min": spearman_min,
        "df_alpha_values": df_alpha,
        "df_alpha_mean": df_mean,
        "df_alpha_std": df_std,
        "df_alpha_max_deviation_from_8e": max_dev_eight_e,
        "df_alpha_mean_deviation_from_8e": mean_dev_eight_e,
        "eight_e_reference": EIGHT_E,
        "retrieval_k": {"k_95": k95, "k_8e": k8e},
        "retrieval_k95_mean": retrieval_k95_mean,
        "retrieval_k95_per_model": retrieval_k95_per_model,
        "retrieval_k8e_mean": retrieval_k8e_mean,
        "retrieval_k8e_per_model": retrieval_k8e_per_model,
        "c_k_invariant": c_k_invariant,
        "c_k_falsification_triggered": c_k_falsified,
        "retrieval_at_k95_supported": retrieval_supported,
        "eight_e_retrieval_beats_k95": eight_e_beats_k95,
        "eight_e_constant_rejected": eight_e_rejected,
        "bridge1_prediction_supported": supported,
        "verdict": _verdict_text(
            supported=supported,
            spearman_min=spearman_min,
            retrieval_k95=retrieval_k95_mean,
            retrieval_k8e=retrieval_k8e_mean,
            df_mean=df_mean,
            max_dev=max_dev_eight_e,
            falsified=c_k_falsified,
            eight_e_beats=eight_e_beats_k95,
        ),
    }
    return _jsonable(report)


def _verdict_text(supported: bool, spearman_min: float, retrieval_k95: float,
                  retrieval_k8e: float, df_mean: float, max_dev: float,
                  falsified: bool, eight_e_beats: bool) -> str:
    def fmt(value: float, digits: int = 3) -> str:
        if not math.isfinite(value):
            return "n/a"
        return ("%." + str(digits) + "f") % value

    head = "SUPPORTED" if supported else "NOT SUPPORTED"
    bits = [
        "C(k) min pairwise Spearman %s" % fmt(spearman_min),
        "k_95 held-out retrieval %s vs k_8e %s" % (fmt(retrieval_k95), fmt(retrieval_k8e)),
        "Df*alpha mean %s, max deviation %s from 8e=%s" % (fmt(df_mean), fmt(max_dev), fmt(EIGHT_E, 2)),
    ]
    if falsified:
        bits.append("falsified: C(k) correlation below 0.80")
    if eight_e_beats:
        bits.append("falsified: 8e retrieval beats the k_95 cutoff")
    return head + ": " + "; ".join(bits) + "."


# --------------------------------------------------------------------------
# Synthetic benchmark: shared latent, power-law spectrum, per-model frames.
# --------------------------------------------------------------------------

_LATENT_RANK = 40
_SYNTHETIC_AMBIENT_DIMS = (64, 96, 128, 192, 256)
# Mild decay variation: C(k) shape stays invariant while Df*alpha spreads.
_SYNTHETIC_ALPHAS = (1.20, 1.05, 1.00, 0.90, 0.80)
_SYNTHETIC_SCALES = (0.8, 1.0, 1.4, 1.9, 2.5)
_SYNTHETIC_NOISE = (0.002, 0.006, 0.015, 0.035, 0.080)


def generate_synthetic_benchmark(n_anchors: int = 128, seed: int = 42) -> Dict[str, np.ndarray]:
    """Five deterministic near-isometric "models" over one latent manifold.

    Construction, per model m:
      latent   Z  ~ N(0, 1) of shape (n_anchors, 40), shared by all models so
                  anchor row i is the same point everywhere;
      spectrum lambda_k = k ** -alpha_m, a power-law decay whose mild per-model
                  variation keeps the *shape* of C(k) invariant;
      rotation Q_m (d_m x 40) with orthonormal columns, so each model lives in
                  its own ambient frame d_m in {64, 96, 128, 192, 256};
      scale    s_m, a global magnitude with no cross-model meaning;
      noise    eps_m * N(0, I), slight isotropic jitter.

    Result: C(k) matches across models (pairwise Spearman > 0.95), k_95
    Procrustes retrieval is strong, but Df*alpha spreads far from 8e because
    participation ratio and decay slope are ambient-dimension dependent.

    Args:
        n_anchors: shared anchor count, must be >= 16.
        seed: seed for both the shared latent and per-model frames.

    Returns:
        dict name -> (n_anchors, d_m) float64 array, insertion-ordered.

    Raises:
        ValueError: n_anchors < 16.
    """
    if isinstance(n_anchors, bool) or not isinstance(n_anchors, (int, np.integer)):
        raise ValueError("n_anchors must be an integer, got %r" % (n_anchors,))
    n = int(n_anchors)
    if n < 16:
        raise ValueError("n_anchors must be >= 16, got %d" % n)

    rng = np.random.default_rng(int(seed))
    latent = rng.standard_normal((n, _LATENT_RANK))
    models: Dict[str, np.ndarray] = {}
    for idx, ambient in enumerate(_SYNTHETIC_AMBIENT_DIMS):
        alpha = _SYNTHETIC_ALPHAS[idx]
        scale = _SYNTHETIC_SCALES[idx]
        noise = _SYNTHETIC_NOISE[idx]
        spectrum = np.array([(k + 1) ** -alpha for k in range(_LATENT_RANK)])
        weights = np.sqrt(spectrum / spectrum.sum())
        frame, _ = np.linalg.qr(rng.standard_normal((ambient, _LATENT_RANK)))
        signal = (latent * weights[None, :]) @ frame.T
        jitter = rng.standard_normal((n, ambient))
        models["model_%d" % idx] = scale * signal + noise * jitter
    return models


# --------------------------------------------------------------------------
# CLI + self-test.
# --------------------------------------------------------------------------


def _approx(a: float, b: float, tol: float = 1e-9) -> bool:
    if a is None or b is None:
        return a is b
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _power_law_embeddings(n: int = 64, rank: int = 40, alpha: float = 1.5, seed: int = 7):
    """Embeddings whose Gram spectrum is exactly lambda_k = k ** -alpha."""
    rng = np.random.default_rng(seed)
    j = np.eye(n) - np.ones((n, n)) / n
    q, _ = np.linalg.qr(j @ rng.standard_normal((n, rank)))
    spectrum = np.array([(k + 1) ** -alpha for k in range(rank)])
    return q * np.sqrt(spectrum)[None, :], spectrum


def _self_test() -> int:
    checks: List[Tuple[str, bool]] = []

    def check(name: str, cond: bool) -> None:
        checks.append((name, bool(cond)))

    libs = loaded_libraries()
    check("load.spectral", libs["spectral"]["available"])
    check("load.stats", libs["stats"]["available"])
    check("load.mds", libs["mds"]["available"])
    # procrustes.py imports scipy; absence must degrade to the NumPy fallback.
    check("load.procrustes_optional", isinstance(libs["procrustes"]["available"], bool))

    # Exact power-law geometry: known spectrum, known alpha, known Df and k95.
    embeddings, spectrum = _power_law_embeddings()
    profile = compute_spectral_profile(embeddings)
    recovered = np.asarray(profile["eigenvalues"], dtype=float)
    check("profile.k_used", profile["k_used"] == spectrum.size)
    check("profile.spectrum_matches", bool(np.allclose(recovered, spectrum, rtol=1e-9, atol=1e-12)))
    check("profile.curve_len", len(profile["curve"]) == spectrum.size)
    curve = profile["curve"]
    check("profile.curve_monotone", all(curve[i] <= curve[i + 1] + 1e-15 for i in range(len(curve) - 1)))
    check("profile.curve_ends_at_one", _approx(curve[-1], 1.0, 1e-12))
    expected_curve = np.cumsum(spectrum) / spectrum.sum()
    check("profile.curve_exact", bool(np.allclose(np.asarray(curve), expected_curve, rtol=1e-9, atol=1e-12)))
    analytic_df = float(spectrum.sum() ** 2 / np.sum(spectrum ** 2))
    check("profile.df_matches_analytic", _approx(profile["participation_ratio"], analytic_df, 1e-9))
    check("profile.alpha_exact", _approx(profile["alpha"], 1.5, 1e-6))
    check("profile.df_alpha_product", _approx(profile["df_times_alpha"], analytic_df * 1.5, 1e-9))
    analytic_k95 = int(np.searchsorted(expected_curve, 0.95) + 1)
    check("profile.k95_matches_analytic", profile["k_95"] == analytic_k95)
    check("profile.k8e_formula", profile["k_8e"] == max(1, int(round(EIGHT_E / 1.5))))
    check("profile.eight_e_constant", _approx(profile["eight_e_reference"], 8.0 * math.e, 1e-15))

    truncated = compute_spectral_profile(embeddings, k_max=10)
    check("profile.k_max_truncates", len(truncated["eigenvalues"]) == 10)
    check("profile.k_max_curve_renormalizes", _approx(truncated["curve"][-1], 1.0, 1e-12))
    check("profile.k95_within_kmax", 1 <= truncated["k_95"] <= 10)

    # Degenerate spectrum: identical rows -> zero Gram -> NaN Df, no crash.
    flat = compute_spectral_profile(np.ones((16, 8)))
    check("degenerate.no_eigenvalues", flat["k_used"] == 0 and flat["eigenvalues"] == [])
    check("degenerate.df_nan", math.isnan(flat["participation_ratio"]))
    check("degenerate.alpha_nan", math.isnan(flat["alpha"]))
    check("degenerate.k95_zero", flat["k_95"] == 0)
    check("degenerate.k8e_floor", flat["k_8e"] >= 1)

    raised = False
    try:
        compute_spectral_profile(np.zeros((4, 3)), k_max=0)
    except ValueError:
        raised = True
    check("profile.k_max_guard", raised)
    raised = False
    try:
        compute_spectral_profile(np.array([[1.0, np.nan], [2.0, 3.0]]))
    except ValueError:
        raised = True
    check("profile.finite_guard", raised)

    # Synthetic five-model benchmark.
    models = generate_synthetic_benchmark(n_anchors=128, seed=42)
    check("synthetic.five_models", len(models) == 5)
    dims = {name: arr.shape for name, arr in models.items()}
    check("synthetic.shared_anchor_count", all(shape[0] == 128 for shape in dims.values()))
    check("synthetic.distinct_ambient_dims", len({shape[1] for shape in dims.values()}) == 5)
    check("synthetic.all_finite", all(np.all(np.isfinite(arr)) for arr in models.values()))

    report = evaluate_bridge1(models, train_frac=0.6, seed=42)
    check("report.json_serializable", isinstance(dumps_report(report), str))
    check("report.eight_e_reference", _approx(report["eight_e_reference"], EIGHT_E, 1e-15))
    check("report.df_alpha_all_models", set(report["df_alpha_values"]) == set(models))
    check("report.df_alpha_spread", report["df_alpha_std"] > 0.5)
    check("report.df_alpha_away_from_8e", report["df_alpha_max_deviation_from_8e"] > 1.0)
    check("report.c_k_spearman_mean", report["c_k_spearman_mean"] > 0.95)
    check("report.c_k_spearman_min", report["c_k_spearman_min"] > 0.95)
    check("report.retrieval_k95_strong", report["retrieval_k95_mean"] >= 0.95)
    check("report.retrieval_k8e_strong", report["retrieval_k8e_mean"] >= 0.90)
    check("report.supported", report["bridge1_prediction_supported"] is True)
    check("report.not_falsified", report["c_k_falsification_triggered"] is False)
    check("report.verdict_text", isinstance(report["verdict"], str) and report["verdict"].startswith("SUPPORTED"))
    check("report.deterministic", evaluate_bridge1(models, train_frac=0.6, seed=42) == report)
    check("synthetic.deterministic", all(
        np.array_equal(models[name], generate_synthetic_benchmark(n_anchors=128, seed=42)[name])
        for name in models
    ))

    # Single-model evaluation must not crash and must report the missing pairs.
    solo = evaluate_bridge1({"only": models["model_0"]})
    check("solo.no_pairs", solo["c_k_spearman_mean"] is None and solo["c_k_spearman_min"] is None)
    check("solo.retrieval_none", solo["retrieval_k95_mean"] is None)
    check("solo.not_supported", solo["bridge1_prediction_supported"] is False)
    check("solo.profile_present", solo["df_alpha_values"]["only"] is not None)

    raised = False
    try:
        evaluate_bridge1({"a": models["model_0"], "b": models["model_1"][:-1]})
    except ValueError:
        raised = True
    check("evaluate.anchor_guard", raised)
    raised = False
    try:
        evaluate_bridge1({})
    except ValueError:
        raised = True
    check("evaluate.empty_guard", raised)

    failed = [name for name, ok in checks if not ok]
    if failed:
        for name in failed:
            print("BRIDGE1_SELF_TEST_FAIL: " + name)
        return 1
    print("BRIDGE1_SELF_TEST_PASS")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Bridge 1: is the cross-model invariant C(k) rather than 8e?"
    )
    parser.add_argument("--self-test", action="store_true", help="run built-in invariant checks")
    parser.add_argument("--demo-json", action="store_true", help="print the synthetic benchmark report")
    parser.add_argument("--n-anchors", type=int, default=128, help="shared anchors for --demo-json")
    parser.add_argument("--seed", type=int, default=42, help="seed for --demo-json")
    args = parser.parse_args(argv)

    status = 0
    if args.self_test:
        status = _self_test()
    if args.demo_json:
        models = generate_synthetic_benchmark(n_anchors=args.n_anchors, seed=args.seed)
        print(dumps_report(evaluate_bridge1(models, seed=args.seed)))
    if not args.self_test and not args.demo_json:
        parser.print_help()
        return 2
    return status


if __name__ == "__main__":
    sys.exit(main())
