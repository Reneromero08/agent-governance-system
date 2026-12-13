#!/usr/bin/env python3
"""Eigen-Spectrum Alignment CLI. See docs/ALIGNMENT_README.md for examples."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Support the direct script as well as python -m EIGEN_HOLO.eigen_buddy.docs.
if not __package__ or __package__ == "alignment.cli":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from EIGEN_HOLO.eigen_buddy._lib.alignment import mds, procrustes, protocol
from EIGEN_HOLO.eigen_buddy._lib.alignment.adapters import SentenceTransformersAdapter


def _read_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def _write_json(path, data):
    payload = json.dumps(data, indent=2, allow_nan=False)
    with open(path, "x", encoding="utf-8") as stream:
        stream.write(payload + "\n")


def _matrix(data):
    values = np.asarray(data)
    if (values.ndim != 2 or not values.size or values.dtype.kind not in "iuf"
            or not np.isfinite(values).all()):
        raise ValueError("Expected a nonempty matrix of finite real numbers")
    return values.astype(np.float64, copy=False)


def _load_points(path):
    path = Path(path)
    if path.suffix == ".json":
        return _matrix(_read_json(path))
    if path.suffix == ".npy":
        return _matrix(np.load(path, allow_pickle=False))
    raise ValueError("Expected a .json or .npy matrix")


def cmd_anchors_build(args):
    """Build an anchor set in input order."""
    source = Path(args.input)
    words = [word.strip() for word in source.read_text(encoding="utf-8").splitlines()
             if word.strip()]
    if not words:
        raise ValueError("No words found in input file")
    anchors = protocol.AnchorSet.from_words(words)
    output = args.output or f"{source.stem}_anchor_set.json"
    _write_json(output, anchors.to_dict())
    print(f"Created {len(words)} anchors in {output} ({anchors.anchor_hash})")
    return 0


def cmd_signature_compute(args):
    """Optionally retain the ordered MDS coordinates needed for a later fit."""
    source = _read_json(args.anchor_set)
    anchors = source["anchors"]
    if protocol.AnchorSet(anchors).anchor_hash != source["anchor_hash"]:
        raise ValueError("Anchor hash does not match anchor contents")
    ids = [a["id"] for a in anchors]
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("At least two distinct anchor IDs are required")
    if args.k is not None and args.k < 1:
        raise ValueError("k must be positive")
    if args.embeddings:
        model_id = args.model
        embeddings = _load_points(args.embeddings)
    else:
        adapter = SentenceTransformersAdapter(args.model)
        model_id = adapter.embedder_id
        embeddings = _matrix(adapter.embed([a["text"] for a in anchors]))
    if len(embeddings) != len(ids) or np.any(np.linalg.norm(embeddings, axis=1) <= 1e-12):
        raise ValueError("Supply one nonzero embedding per anchor, in anchor order")

    d2 = mds.squared_distance_matrix(embeddings)
    coords, eigenvalues, _ = mds.classical_mds(d2, k=args.k)
    if not eigenvalues.size:
        raise ValueError("Anchor embeddings have no positive MDS eigenvalues")
    sig = protocol.spectrum_signature(eigenvalues, source["anchor_hash"], model_id)
    data = sig.to_dict()
    if args.with_coordinates:
        data["anchor_ids"] = ids
        data["coordinates"] = coords.tolist()

    output = args.output or f"{args.model.replace('/', '_')}_signature.json"
    _write_json(output, data)
    print(f"Saved {model_id} spectrum to {output} (k={sig.k}, effective rank={sig.effective_rank:.2f})")
    return 0


def _read_signature(path):
    sig = _read_json(path)
    values = np.asarray(sig["eigenvalues"])
    if (sig["type"] != "SPECTRUM_SIGNATURE" or not sig["anchor_set_hash"]
            or type(sig["k"]) is not int
            or not sig["embedder_id"] or values.ndim != 1 or values.dtype.kind not in "iuf"
            or not values.size or sig["k"] != values.size or not np.isfinite(values).all()
            or np.any(values <= 0) or np.any(values[1:] > values[:-1])):
        raise ValueError(f"Invalid spectrum signature in {path}")
    check = protocol.spectrum_signature(values, sig["anchor_set_hash"], sig["embedder_id"])
    if sig["spectrum_hash"] != check.spectrum_hash:
        raise ValueError(f"Spectrum hash mismatch in {path}")
    return sig


def _read_pair(source, target):
    a, b = _read_signature(source), _read_signature(target)
    if a["anchor_set_hash"] != b["anchor_set_hash"]:
        raise ValueError("Anchor set hashes do not match")
    return a, b


def cmd_signature_compare(args):
    """Report the requested spectral statistic without inferring transfer."""
    from scipy.stats import pearsonr, spearmanr

    a, b = _read_pair(args.sig1, args.sig2)
    k = min(a["k"], b["k"])
    va, vb = a["eigenvalues"][:k], b["eigenvalues"][:k]
    if k < 2 or va[0] == va[-1] or vb[0] == vb[-1]:
        raise ValueError("Correlation requires two nonconstant spectra of length at least two")
    if not -1 <= args.threshold <= 1:
        raise ValueError("Correlation threshold must be between -1 and 1")
    metric = spearmanr if args.metric == "spearman" else pearsonr
    corr = float(metric(va, vb)[0])
    print(f"Eigenvalue {args.metric.title()} r = {corr:.4f} (common k={k}, threshold={args.threshold})")
    if args.metric == "spearman":
        print("Sorted spectra without ties always have identical ranks.")
    print("Evaluate semantic transfer separately with held-out points.")
    return 0 if corr >= args.threshold else 1


def _fit_inputs(sig):
    if "coordinates" not in sig or "anchor_ids" not in sig:
        raise ValueError("Fitting needs ordered MDS coordinates. Compute both signatures with --with-coordinates")
    ids = sig["anchor_ids"]
    coords = _matrix(sig["coordinates"])
    if (not isinstance(ids, list) or any(not isinstance(i, str) or not i for i in ids)
            or len(set(ids)) != len(ids) or coords.shape != (len(ids), sig["k"])):
        raise ValueError("Expected one coordinate row per unique anchor ID and k columns")
    # Each centered MDS column has squared norm equal to its eigenvalue.
    if (not np.allclose(coords.mean(axis=0), 0, atol=1e-7)
            or not np.allclose(coords.T @ coords, np.diag(sig["eigenvalues"]), atol=1e-9)):
        raise ValueError("MDS coordinates do not match the spectrum")
    return coords


def cmd_map_fit(args):
    """Estimate a rotation and measure its actual Frobenius residual."""
    a, b = _read_pair(args.source, args.target)
    xs, xt = _fit_inputs(a), _fit_inputs(b)
    if a["anchor_ids"] != b["anchor_ids"]:
        raise ValueError("Anchor IDs and row order must match")
    if xs.shape != xt.shape:
        raise ValueError("Coordinate dimensions differ. Recompute with a common k")
    if np.linalg.matrix_rank(xs.T @ xt) != xs.shape[1]:
        raise ValueError("Anchor correspondence lacks sufficient rank to determine a rotation")
    rotation, residual = procrustes.procrustes_align(xs, xt)
    result = protocol.alignment_map(rotation, a["embedder_id"], b["embedder_id"],
                                    a["anchor_set_hash"], float(residual))
    output = args.output or "alignment_map.json"
    _write_json(output, result.to_dict())
    print(f"Saved {output} (k={result.k}, Procrustes residual={residual:.6g})")
    return 0


def cmd_map_apply(args):
    """Rotate points already expressed in the source MDS coordinates."""
    data = _read_json(args.map)
    rotation = _matrix(data["rotation_matrix"])
    k = data["k"]
    if (data["type"] != "ALIGNMENT_MAP" or type(k) is not int or rotation.shape != (k, k)
            or not np.allclose(rotation.T @ rotation, np.eye(k), atol=1e-8)):
        raise ValueError("Expected an orthogonal k x k alignment map")
    check = protocol.alignment_map(rotation, data["source_embedder"], data["target_embedder"],
                                   data["anchor_set_hash"], data["procrustes_residual"])
    if check.map_hash != data["map_hash"]:
        raise ValueError("Alignment map hash mismatch")
    source = Path(args.input)
    vectors = _load_points(source)
    if vectors.shape[1] != k:
        raise ValueError(f"Expected source MDS coordinates with exactly {k} columns")
    aligned = procrustes.align_points(vectors, rotation)
    output = Path(args.output or f"{source.stem}_aligned{source.suffix}")
    if output.suffix == ".npy":
        with output.open("xb") as stream:
            np.save(stream, aligned, allow_pickle=False)
    elif output.suffix == ".json":
        _write_json(output, aligned.tolist())
    else:
        raise ValueError("Output must end with .npy or .json")
    print(f"Saved {len(vectors)} aligned vectors to {output}")
    return 0


def main(argv=None):
    """Main entry point."""
    parser = argparse.ArgumentParser(
        prog='eigen-alignment',
        description='Eigen-Spectrum Alignment Protocol CLI'
    )

    subparsers = parser.add_subparsers(dest='command', help='Commands')

    # anchors subcommand
    anchors_parser = subparsers.add_parser('anchors', help='Anchor set operations')
    anchors_sub = anchors_parser.add_subparsers(dest='anchors_cmd')

    # anchors build
    build_parser = anchors_sub.add_parser('build', help='Build anchor set from word list')
    build_parser.add_argument('input', help='Input file (one word per line)')
    build_parser.add_argument('--output', '-o', help='Output JSON file')

    # signature subcommand
    sig_parser = subparsers.add_parser('signature', help='Signature operations')
    sig_sub = sig_parser.add_subparsers(dest='sig_cmd')

    # signature compute
    compute_parser = sig_sub.add_parser('compute', help='Compute spectrum signature')
    compute_parser.add_argument('anchor_set', help='Anchor set JSON file')
    compute_parser.add_argument('--model', '-m', required=True, help='Model name')
    compute_parser.add_argument('--k', '-k', type=int, help='Number of eigenvalues')
    compute_parser.add_argument('--output', '-o', help='Output JSON file')
    compute_parser.add_argument('--embeddings', help='Use ordered .npy or .json embeddings offline')
    compute_parser.add_argument('--with-coordinates', action='store_true',
                                help='Include ordered anchor IDs and MDS coordinates for map fit')

    # signature compare
    compare_parser = sig_sub.add_parser('compare', help='Compare two signatures')
    compare_parser.add_argument('sig1', help='First signature JSON')
    compare_parser.add_argument('sig2', help='Second signature JSON')
    compare_parser.add_argument('--metric', choices=['spearman', 'pearson'], default='spearman',
                                help='Statistic to threshold (default: spearman)')
    compare_parser.add_argument('--threshold', '-t', type=float, default=0.95,
                                help='Correlation threshold (default: 0.95)')

    # map subcommand
    map_parser = subparsers.add_parser('map', help='Alignment map operations')
    map_sub = map_parser.add_subparsers(dest='map_cmd')

    # map fit
    fit_parser = map_sub.add_parser('fit', help='Fit alignment map')
    fit_parser.add_argument('--source', '-s', required=True, help='Source signature with coordinates')
    fit_parser.add_argument('--target', '-t', required=True, help='Target signature with coordinates')
    fit_parser.add_argument('--output', '-o', help='Output JSON file')

    # map apply
    apply_parser = map_sub.add_parser('apply', help='Apply alignment map')
    apply_parser.add_argument('--input', '-i', required=True, help='Source MDS coordinates (.npy or .json)')
    apply_parser.add_argument('--map', '-m', required=True, help='Alignment map JSON')
    apply_parser.add_argument('--output', '-o', help='Output file')

    build_parser.set_defaults(run=cmd_anchors_build)
    compute_parser.set_defaults(run=cmd_signature_compute)
    compare_parser.set_defaults(run=cmd_signature_compare)
    fit_parser.set_defaults(run=cmd_map_fit)
    apply_parser.set_defaults(run=cmd_map_apply)

    args = parser.parse_args(argv)
    if not hasattr(args, 'run'):
        parser.print_help()
        return 1
    try:
        return args.run(args)
    except (OSError, ImportError, ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
