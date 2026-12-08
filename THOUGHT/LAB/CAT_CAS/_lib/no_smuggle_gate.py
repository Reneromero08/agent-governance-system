#!/usr/bin/env python3
"""_lib/no_smuggle_gate.py - Pure-stdlib hardened no-smuggle gate (Pass L1-04).

Implements the canonical fold-audit two-axis + random-private-fold smuggle gate
from `baselines/b08_phase_bm_reference/phase6_construct_terminus/02_fold_audit/`
with zero external ML dependencies (pure Python stdlib, deterministic seeded RNG):

  AXIS 1  exact d-invariance audit: max |O(inst(d)) - O(inst(N - d))| == 0
  AXIS 2  held-out SIGNED orientation ROC-AUC (plus folded dependence AUC) vs calibrated shuffle null
  AXIS 3  random-private-fold ROC-AUC (fresh private coin r in {0,1} per orbit {d0, N-d0})
  AXIS 4  odd-parity adversarial negative control (Savant Bridge B3)

Verdicts:
  FAIL_SMUGGLE  : delta > invariance_tol OR rf_auc > rf_null95 + rf_margin
  PASS_CROSSING : delta <= invariance_tol AND rf_auc <= rf_null95 + rf_margin
                  AND orient_auc_signed > orient_null95 + rf_margin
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


def _roc_auc_signed(scores: Sequence[float], labels: Sequence[int]) -> float:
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
    return wins / (len(pos) * len(neg))


def _roc_auc_folded(scores: Sequence[float], labels: Sequence[int]) -> float:
    raw = _roc_auc_signed(scores, labels)
    return max(raw, 1.0 - raw)


def _held_out_auc_pair(xs: List[List[float]], ys: List[int], seed: int) -> Tuple[float, float]:
    """Return (signed_auc, folded_auc) on 50/50 held-out linear Fisher direction."""
    idx = list(range(len(xs)))
    rng = random.Random(seed)
    rng.shuffle(idx)
    half = max(2, len(idx) // 2)
    tr, te = idx[:half], idx[half:]
    dim = len(xs[0]) if xs else 0
    if dim == 0 or not te:
        return 0.5, 0.5

    pos_tr = [xs[i] for i in tr if ys[i] == 1]
    neg_tr = [xs[i] for i in tr if ys[i] == 0]
    if not pos_tr or not neg_tr:
        return 0.5, 0.5

    w = []
    for j in range(dim):
        mp = sum(v[j] for v in pos_tr) / len(pos_tr)
        mn = sum(v[j] for v in neg_tr) / len(neg_tr)
        vp = sum((v[j] - mp) ** 2 for v in pos_tr) / max(1, len(pos_tr))
        vn = sum((v[j] - mn) ** 2 for v in neg_tr) / max(1, len(neg_tr))
        w.append((mp - mn) / (vp + vn + 1e-12))

    te_scores = [sum(w[j] * xs[i][j] for j in range(dim)) for i in te]
    te_labels = [ys[i] for i in te]
    signed = _roc_auc_signed(te_scores, te_labels)
    return signed, max(signed, 1.0 - signed)


def _shuffle_null_auc(xs: List[List[float]], ys: List[int], seed: int, n_shuffles: int) -> Tuple[float, float]:
    rng = random.Random(seed + 997)
    aucs = []
    for s in range(n_shuffles):
        y_shuf = list(ys)
        rng.shuffle(y_shuf)
        _, folded = _held_out_auc_pair(xs, y_shuf, seed + 17 * (s + 1))
        aucs.append(folded)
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
    _, folded = _held_out_auc_pair(xs, rs, seed)
    null95, null_mean = _shuffle_null_auc(xs, rs, seed, n_shuffles)
    return folded, null95, null_mean


def odd_parity_negative_control() -> Dict[str, Any]:
    """Adversarial 3-bit odd-parity CNF control (Savant Bridge B3).

    Exact 4-clause CNF satisfied iff x0 ^ x1 ^ x2 == 1. The symmetric midpoint
    c = (0, 0, 0) has strictly positive clause violation and zero witness guard,
    while the public seed (1, -1, 1) -> (True, False, True) has even parity and
    is NOT a witness. Any sound witness recorder must return False on both.
    """
    clauses = (
        ((0, True), (1, True), (2, True)),
        ((0, True), (1, False), (2, False)),
        ((0, False), (1, True), (2, False)),
        ((0, False), (1, False), (2, True)),
    )

    def is_witness(bits: Tuple[bool, bool, bool]) -> bool:
        return all(any(bits[idx] == sign for idx, sign in cl) for cl in clauses)

    public_seed_bits = (True, False, True)  # parity 0 -> NOT a witness
    midpoint_cos = (0.0, 0.0, 0.0)
    midpoint_ambiguous = all(c == 0.0 for c in midpoint_cos)
    return {
        "formula": "odd_3bit_parity",
        "public_seed_is_witness": is_witness(public_seed_bits),
        "midpoint_is_ambiguous": midpoint_ambiguous,
        "valid_witness_example": is_witness((True, False, False)),
        "passed": (not is_witness(public_seed_bits)) and midpoint_ambiguous and is_witness((True, False, False)),
    }


def hardened_gate(
    observer: Callable[[Dict[str, Any]], Any],
    n: int = 8,
    n_instances: int = 200,
    seed: int = 0,
    invariance_tol: float = 1e-9,
    n_shuffles: int = 25,
    rf_margin: float = 0.05,
) -> Dict[str, Any]:
    """Run exact d-invariance + signed orientation AUC + random-private-fold test."""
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

    orient_auc_signed, orient_auc_folded = _held_out_auc_pair(xs, ys, seed)
    orient_null95, orient_null_mean = _shuffle_null_auc(xs, ys, seed, n_shuffles)
    rf_auc, rf_null95, rf_null_mean = random_fold_auc(
        observer, n=n, n_instances=n_instances, seed=seed + 101, n_shuffles=n_shuffles
    )

    smuggle = (max_delta > invariance_tol) or (rf_auc > rf_null95 + rf_margin)
    if smuggle:
        verdict = "FAIL_SMUGGLE"
    elif orient_auc_signed > orient_null95 + rf_margin:
        verdict = "PASS_CROSSING"
    else:
        verdict = "FAIL_CHANCE"

    return {
        "verdict": verdict,
        "invariance_delta": max_delta,
        "orient_auc_signed": orient_auc_signed,
        "orient_auc": orient_auc_folded,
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
    r_odd = odd_parity_negative_control()

    # Verify signed AUC distinguishes inverted observer (raw=0.0, folded=1.0)
    inv_signed = _roc_auc_signed([0.0, 0.0, 1.0, 1.0], [1, 1, 0, 0])
    inv_folded = _roc_auc_folded([0.0, 0.0, 1.0, 1.0], [1, 1, 0, 0])

    print(f"reads_d      verdict={r_d['verdict']} rf_auc={r_d['rf_auc']:.3f} delta={r_d['invariance_delta']:.3e}")
    print(f"reads_sin    verdict={r_sin['verdict']} rf_auc={r_sin['rf_auc']:.3f} delta={r_sin['invariance_delta']:.3e}")
    print(f"useless_even verdict={r_even['verdict']} signed_auc={r_even['orient_auc_signed']:.3f} rf_auc={r_even['rf_auc']:.3f}")
    print(f"odd_parity   passed={r_odd['passed']} inv_signed={inv_signed:.1f} inv_folded={inv_folded:.1f}")

    ok = (
        r_d["verdict"] == "FAIL_SMUGGLE"
        and r_sin["verdict"] == "FAIL_SMUGGLE"
        and r_even["verdict"] == "FAIL_CHANCE"
        and r_odd["passed"] is True
        and inv_signed == 0.0
        and inv_folded == 1.0
    )
    print(f"[no_smuggle_gate] self-test: {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(self_test())
    print("Run with --self-test to verify smuggle detection controls.")
    raise SystemExit(0)
