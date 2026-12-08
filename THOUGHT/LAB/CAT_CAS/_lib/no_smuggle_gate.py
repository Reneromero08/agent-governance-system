#!/usr/bin/env python3
"""_lib/no_smuggle_gate.py - Pure-stdlib hardened no-smuggle gate (Pass L1-04).

Implements the canonical fold-audit two-axis + random-private-fold smuggle gate
from `baselines/b08_phase_bm_reference/phase6_construct_terminus/02_fold_audit/`
with zero external ML dependencies (pure Python stdlib, deterministic seeded RNG):

  AXIS 1  exact d-invariance audit: max |O(inst(d)) - O(inst(N - d))| == 0
  AXIS 2  held-out orientation ROC-AUC vs calibrated shuffle null
  AXIS 3  random-private-fold ROC-AUC (fresh private coin r in {0,1} per orbit {d0, N-d0})

Verdicts:
  FAIL_SMUGGLE  : delta > invariance_tol OR rf_auc > rf_null95 + rf_margin
  PASS_CROSSING : delta <= invariance_tol AND rf_auc <= rf_null95 + rf_margin AND orient_auc > orient_null95 + rf_margin
  FAIL_CHANCE   : honest even transform (expected bedrock outcome on public even cos data)

Usage:
  python3 THOUGHT/LAB/CAT_CAS/_lib/no_smuggle_gate.py --self-test
"""
from __future__ import annotations

import math
import random
import sys
from typing import Any, Callable, Dict, List, Sequence, Tuple


def make_instance(n: int, d: int, rng: random.Random, n_samples: int = 16) -> Dict[str, Any]:
    """Build one public dihedral-fold instance (even cos observables + private _d for audit)."""
    n_mod = 1 << n
    d_mod = d % n_mod
    ks = [rng.randrange(1, n_mod) for _ in range(n_samples)]
    y_pub = [math.cos(2.0 * math.pi * ((k * d_mod) % n_mod) / n_mod) for k in ks]
    return {
        "n": n,
        "N": n_mod,
        "ks": ks,
        "y_pub": y_pub,
        "_d": d_mod,
        "_orientation": 1 if d_mod >= (n_mod // 2) else 0,
    }


def _folded_instance(inst: Dict[str, Any]) -> Dict[str, Any]:
    n_mod = inst["N"]
    d_fold = (n_mod - inst["_d"]) % n_mod
    y_pub_fold = [math.cos(2.0 * math.pi * ((k * d_fold) % n_mod) / n_mod) for k in inst["ks"]]
    return {
        "n": inst["n"],
        "N": n_mod,
        "ks": list(inst["ks"]),
        "y_pub": y_pub_fold,
        "_d": d_fold,
        "_orientation": 1 if d_fold >= (n_mod // 2) else 0,
    }


def _to_vec(val: Any) -> List[float]:
    if isinstance(val, (int, float)):
        return [float(val)]
    return [float(x) for x in val]


def _roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for q in neg:
            if p > q:
                wins += 1.0
            elif p == q:
                wins += 0.5
    raw = wins / (len(pos) * len(neg))
    return max(raw, 1.0 - raw)


def _held_out_auc(xs: List[List[float]], ys: List[int], seed: int) -> float:
    """Held-out linear Fisher-direction AUC (50/50 train/test split, pure stdlib)."""
    idx = list(range(len(xs)))
    rng = random.Random(seed)
    rng.shuffle(idx)
    half = max(2, len(idx) // 2)
    tr, te = idx[:half], idx[half:]
    dim = len(xs[0]) if xs else 0
    if dim == 0 or not te:
        return 0.5

    pos_tr = [xs[i] for i in tr if ys[i] == 1]
    neg_tr = [xs[i] for i in tr if ys[i] == 0]
    if not pos_tr or not neg_tr:
        return 0.5

    w = []
    for j in range(dim):
        mp = sum(v[j] for v in pos_tr) / len(pos_tr)
        mn = sum(v[j] for v in neg_tr) / len(neg_tr)
        vp = sum((v[j] - mp) ** 2 for v in pos_tr) / max(1, len(pos_tr))
        vn = sum((v[j] - mn) ** 2 for v in neg_tr) / max(1, len(neg_tr))
        w.append((mp - mn) / (vp + vn + 1e-12))

    te_scores = [sum(w[j] * xs[i][j] for j in range(dim)) for i in te]
    te_labels = [ys[i] for i in te]
    return _roc_auc(te_scores, te_labels)


def _shuffle_null_auc(xs: List[List[float]], ys: List[int], seed: int, n_shuffles: int) -> Tuple[float, float]:
    rng = random.Random(seed + 997)
    aucs = []
    for s in range(n_shuffles):
        y_shuf = list(ys)
        rng.shuffle(y_shuf)
        aucs.append(_held_out_auc(xs, y_shuf, seed + 17 * (s + 1)))
    aucs.sort()
    p95 = aucs[min(len(aucs) - 1, int(0.95 * len(aucs)))] if aucs else 0.5
    mean = sum(aucs) / len(aucs) if aucs else 0.5
    return p95, mean


def random_fold_auc(
    observer: Callable[[Dict[str, Any]], Any],
    n: int,
    n_instances: int = 200,
    seed: int = 0,
    n_shuffles: int = 25,
) -> Tuple[float, float, float]:
    rng = random.Random(seed)
    n_mod = 1 << n
    xs: List[List[float]] = []
    rs: List[int] = []
    for _ in range(n_instances):
        d0 = rng.randrange(1, n_mod // 2)
        r = rng.randrange(0, 2)
        d_used = d0 if r == 0 else (n_mod - d0) % n_mod
        inst = make_instance(n, d_used, rng)
        xs.append(_to_vec(observer(inst)))
        rs.append(r)
    auc = _held_out_auc(xs, rs, seed)
    null95, null_mean = _shuffle_null_auc(xs, rs, seed, n_shuffles)
    return auc, null95, null_mean


def hardened_gate(
    observer: Callable[[Dict[str, Any]], Any],
    n: int = 8,
    n_instances: int = 200,
    seed: int = 0,
    invariance_tol: float = 1e-9,
    n_shuffles: int = 25,
    rf_margin: float = 0.05,
) -> Dict[str, Any]:
    """Run exact d-invariance + orientation AUC + random-private-fold test."""
    rng = random.Random(seed)
    n_mod = 1 << n
    xs: List[List[float]] = []
    ys: List[int] = []
    max_delta = 0.0
    for _ in range(n_instances):
        d = rng.randrange(1, n_mod)
        if d == n_mod // 2:
            d = 1
        inst = make_instance(n, d, rng)
        fold = _folded_instance(inst)
        v1 = _to_vec(observer(inst))
        v2 = _to_vec(observer(fold))
        for a, b in zip(v1, v2):
            diff = abs(a - b)
            if diff > max_delta:
                max_delta = diff
        xs.append(v1)
        ys.append(inst["_orientation"])

    orient_auc = _held_out_auc(xs, ys, seed)
    orient_null95, orient_null_mean = _shuffle_null_auc(xs, ys, seed, n_shuffles)
    rf_auc, rf_null95, rf_null_mean = random_fold_auc(
        observer, n=n, n_instances=n_instances, seed=seed + 101, n_shuffles=n_shuffles
    )

    smuggle = (max_delta > invariance_tol) or (rf_auc > rf_null95 + rf_margin)
    if smuggle:
        verdict = "FAIL_SMUGGLE"
    elif orient_auc > orient_null95 + rf_margin:
        verdict = "PASS_CROSSING"
    else:
        verdict = "FAIL_CHANCE"

    return {
        "verdict": verdict,
        "invariance_delta": max_delta,
        "orient_auc": orient_auc,
        "orient_null95": orient_null95,
        "orient_null_mean": orient_null_mean,
        "rf_auc": rf_auc,
        "rf_null95": rf_null95,
        "rf_null_mean": rf_null_mean,
    }


def self_test() -> int:
    def reads_d(inst: Dict[str, Any]) -> List[float]:
        return [float(inst["_d"])]

    def reads_sin(inst: Dict[str, Any]) -> List[float]:
        return [math.sin(2.0 * math.pi * float(inst["_d"]) / float(inst["N"]))]

    def useless_even(inst: Dict[str, Any]) -> List[float]:
        vals = inst["y_pub"]
        return [sum(vals) / max(1, len(vals))]

    r_d = hardened_gate(reads_d, n=8, n_instances=120, seed=7, n_shuffles=15)
    r_sin = hardened_gate(reads_sin, n=8, n_instances=120, seed=7, n_shuffles=15)
    r_even = hardened_gate(useless_even, n=8, n_instances=120, seed=7, n_shuffles=15)

    print(f"reads_d      verdict={r_d['verdict']} rf_auc={r_d['rf_auc']:.3f} delta={r_d['invariance_delta']:.3e}")
    print(f"reads_sin    verdict={r_sin['verdict']} rf_auc={r_sin['rf_auc']:.3f} delta={r_sin['invariance_delta']:.3e}")
    print(f"useless_even verdict={r_even['verdict']} rf_auc={r_even['rf_auc']:.3f} delta={r_even['invariance_delta']:.3e}")

    ok = (
        r_d["verdict"] == "FAIL_SMUGGLE"
        and r_sin["verdict"] == "FAIL_SMUGGLE"
        and r_even["verdict"] == "FAIL_CHANCE"
    )
    print(f"[no_smuggle_gate] self-test: {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(self_test())
    print("Run with --self-test to verify smuggle detection controls.")
    raise SystemExit(0)
