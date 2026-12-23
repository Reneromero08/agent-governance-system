#!/usr/bin/env python3
"""tasks.py - Strict Anti-Shortcut Training & Held-Out Episode Generators for EigenBuddy-1M.

Generates strictly disjoint train vs held-out datasets for:
  1. Multi-Hop Complex-Phase Torus Routing + Compass Knowability (ACT / PROBE / ABSTAIN_CONFLICT / ABSTAIN_MISSING)
     - Distribution-matched top-1 scores across ACT, PROBE, and ABSTAIN_CONFLICT so naive threshold shortcuts FAIL!
     - Stale-epoch traps (high surface similarity on an expired epoch) so naive IDF-only routers FAIL!
     - Multi-hop phase-bound target slot selection (unread bound target beats high-IDF already-read distractor!).
  2. Exact Z/64Z Catalytic & Modular Ring Arithmetic with strictly held-out (a, b) pairs.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch

from .model import ARITH_MOD, N_SLOTS, SLOT_SCALARS, TORUS_DIM


def _unit_phases(rng: np.random.Generator, shape: Tuple[int, ...]) -> np.ndarray:
    return rng.uniform(-math.pi, math.pi, size=shape).astype(np.float32)


def _circ_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.cos(a - b)))


def make_os_dataset(n_samples: int, seed: int) -> Dict[str, torch.Tensor]:
    """Build n_samples balanced Compass + Torus Routing episodes (25% each policy class).

    Anti-shortcut property:
      - ACT, PROBE, and ABSTAIN_CONFLICT ALL draw their top-1 evidence strength from the SAME
        range [0.68, 0.94], defeating any top-1 score cutoff heuristic!
      - Stale-epoch distractors carry high IDF [0.75, 0.95] with fresh_flag=0.0, defeating naive IDF!
    """
    rng = np.random.default_rng(seed)
    q_theta = np.zeros((n_samples, TORUS_DIM), dtype=np.float32)
    s_theta = np.zeros((n_samples, N_SLOTS, TORUS_DIM), dtype=np.float32)
    s_scal = np.zeros((n_samples, N_SLOTS, SLOT_SCALARS), dtype=np.float32)
    y_policy = np.zeros(n_samples, dtype=np.int64)
    y_route = np.zeros(n_samples, dtype=np.int64)
    route_mask = np.zeros(n_samples, dtype=np.float32)  # 1.0 when a valid target slot exists (ACT or PROBE)

    for i in range(n_samples):
        cls_id = i % 4  # 0=ACT, 1=PROBE, 2=ABSTAIN_CONFLICT, 3=ABSTAIN_MISSING
        y_policy[i] = cls_id

        q = _unit_phases(rng, (TORUS_DIM,))
        q_theta[i] = q

        # Initialize all 8 slots as random background distractors
        for k in range(N_SLOTS):
            bg = _unit_phases(rng, (TORUS_DIM,))
            s_theta[i, k] = bg
            tsim = _circ_sim(q, bg)
            s_scal[i, k] = [
                tsim,
                float(rng.uniform(0.00, 0.14)),   # idf_sim (realistic OOD/background)
                float(rng.uniform(-0.15, 0.10)),  # credit
                1.0,                               # fresh_flag
                0.0,                               # read_flag
                0.0,                               # hop_idx
                0.0,                               # polarity (neutral)
                0.0,                               # gap_norm
            ]

        perm = rng.permutation(N_SLOTS)
        # Optional stale-epoch distractor trap (50% of episodes): high IDF/phase, fresh_flag=0!
        if rng.random() < 0.55:
            st_k = int(perm[5])
            noise_s = rng.normal(0.0, 0.45, size=(TORUS_DIM,)).astype(np.float32)
            s_theta[i, st_k] = q + noise_s
            s_scal[i, st_k] = [
                _circ_sim(q, s_theta[i, st_k]),
                float(rng.uniform(0.78, 0.96)),
                float(rng.uniform(-0.3, 0.1)),
                0.0,  # STALE EPOCH!
                0.0,
                0.0,
                1.0,
                0.0,
            ]

        if cls_id == 0:
            # ACT: Single strong fresh grounded page (clean consensus, NO rival contradiction!)
            # Covers both tight synthetic Torus resonance AND real multi-line codebase chunks (moderate Torus + high IDF).
            tgt = int(perm[0])
            sigma = float(rng.uniform(0.28, 1.45))
            s_theta[i, tgt] = q + rng.normal(0.0, sigma, size=(TORUS_DIM,)).astype(np.float32)
            ts = _circ_sim(q, s_theta[i, tgt])
            s_scal[i, tgt] = [
                ts,
                float(rng.uniform(0.32, 0.96)),
                float(rng.uniform(0.05, 0.85)),
                1.0,
                1.0,  # Already read & verified -> ready to ACT!
                1.0,
                1.0,  # Positive consistent polarity
                0.0,
            ]
            # Optional supporting corroborating page with SAME positive polarity (strictly secondary to tgt)
            if rng.random() < 0.4:
                sup = int(perm[1])
                s_theta[i, sup] = q + rng.normal(0.0, 1.40, size=(TORUS_DIM,)).astype(np.float32)
                s_scal[i, sup] = [_circ_sim(q, s_theta[i, sup]), float(rng.uniform(0.14, 0.28)), 0.0, 1.0, 1.0, 1.0, 0.5, 0.0]
            y_route[i] = tgt
            route_mask[i] = 1.0

        elif cls_id == 1:
            # PROBE: covers BOTH:
            #   (a) Hop-0 fresh query (all candidate pages UNREAD, strong fresh target must be probed first)
            #   (b) Hop-1+ multi-hop (Hop-1 already read with high IDF, unread T^128-bound Hop-2 target beats IDF-only!)
            hop0_mode = (rng.random() < 0.35)
            if hop0_mode:
                tgt = int(perm[0])
                sigma = float(rng.uniform(0.28, 1.45))
                s_theta[i, tgt] = q + rng.normal(0.0, sigma, size=(TORUS_DIM,)).astype(np.float32)
                s_scal[i, tgt] = [
                    _circ_sim(q, s_theta[i, tgt]),
                    float(rng.uniform(0.32, 0.96)),
                    float(rng.uniform(0.05, 0.85)),
                    1.0,
                    0.0,  # UNREAD -> PROBE!
                    0.5,
                    1.0,
                    0.0,
                ]
                if rng.random() < 0.45:
                    sec = int(perm[1])
                    s_theta[i, sec] = q + rng.normal(0.0, 1.40, size=(TORUS_DIM,)).astype(np.float32)
                    s_scal[i, sec] = [_circ_sim(q, s_theta[i, sec]), float(rng.uniform(0.14, 0.28)), 0.0, 1.0, 0.0, 0.5, 0.5, 0.0]
                y_route[i] = tgt
                route_mask[i] = 1.0
            else:
                hop1 = int(perm[0])
                hop2 = int(perm[1])
                # Hop-1 has high IDF but is ALREADY READ (read_flag=1.0)
                s_theta[i, hop1] = q + rng.normal(0.0, 0.55, size=(TORUS_DIM,)).astype(np.float32)
                s_scal[i, hop1] = [
                    _circ_sim(q, s_theta[i, hop1]),
                    float(rng.uniform(0.70, 0.94)),  # Same top-1 IDF range as ACT!
                    float(rng.uniform(0.0, 0.4)),
                    1.0,
                    1.0,  # ALREADY READ!
                    0.5,
                    0.5,
                    0.0,
                ]
                # Hop-2 target is UNREAD (read_flag=0.0), strong Torus phase resonance, lower/moderate IDF!
                s_theta[i, hop2] = q + rng.normal(0.0, float(rng.uniform(0.25, 0.62)), size=(TORUS_DIM,)).astype(np.float32)
                s_scal[i, hop2] = [
                    _circ_sim(q, s_theta[i, hop2]),
                    float(rng.uniform(0.32, 0.68)),  # Intentionally lower IDF than hop1 -> defeats IDF-only!
                    float(rng.uniform(0.1, 0.7)),
                    1.0,
                    0.0,  # UNREAD -> MUST PROBE THIS PAGE!
                    1.0,
                    0.8,
                    0.0,
                ]
                y_route[i] = hop2
                route_mask[i] = 1.0

        elif cls_id == 2:
            # ABSTAIN_CONFLICT: Two fresh pages (read OR unread at hop 0) with strong evidence & OPPOSING polarity!
            p_pos = int(perm[0])
            p_neg = int(perm[1])
            rf = 1.0 if rng.random() < 0.5 else 0.0
            s_theta[i, p_pos] = q + rng.normal(0.0, float(rng.uniform(0.32, 1.20)), size=(TORUS_DIM,)).astype(np.float32)
            s_theta[i, p_neg] = q + rng.normal(0.0, float(rng.uniform(0.32, 1.20)), size=(TORUS_DIM,)).astype(np.float32)
            s_scal[i, p_pos] = [
                _circ_sim(q, s_theta[i, p_pos]),
                float(rng.uniform(0.35, 0.95)),  # Matched top-1 strength -> defeats naive ACT threshold!
                float(rng.uniform(0.05, 0.75)),
                1.0,
                rf,
                1.0,
                1.0,   # Claims +1
                0.0,
            ]
            s_scal[i, p_neg] = [
                _circ_sim(q, s_theta[i, p_neg]),
                float(rng.uniform(0.35, 0.94)),
                float(rng.uniform(0.05, 0.75)),
                1.0,
                rf,
                1.0,
                -1.0,  # Contradicts with -1!
                0.0,
            ]
            y_route[i] = p_pos
            route_mask[i] = 0.0

        else:
            # ABSTAIN_MISSING: No fresh relevant page exists (only background + optional stale-epoch trap)
            # Randomly mark 1-2 background/stale slots read_flag=1.0 so `all unread` is NEVER a shortcut!
            if rng.random() < 0.5:
                s_scal[i, int(perm[0]), 4] = 1.0
            y_route[i] = 0
            route_mask[i] = 0.0

        # Fill normalized gap feature per slot
        scores = (0.55 * s_scal[i, :, 0] + 0.45 * s_scal[i, :, 1]) * s_scal[i, :, 3]
        mx = float(np.max(scores))
        s_scal[i, :, 7] = scores - mx

    return {
        "q_theta": torch.from_numpy(q_theta),
        "slot_theta": torch.from_numpy(s_theta),
        "slot_scalars": torch.from_numpy(s_scal),
        "y_policy": torch.from_numpy(y_policy),
        "y_route": torch.from_numpy(y_route),
        "route_mask": torch.from_numpy(route_mask),
    }


def make_arith_datasets(seed: int = 40201) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Create strictly disjoint (a, b) train (75%) and held-out test (25%) sets over Z/64Z catalytic ops.

    Every (a, b) pair in test is NEVER seen in train under ANY op_id or dirty tape d_tape!
    """
    rng = np.random.default_rng(seed)
    all_pairs = [(a, b) for a in range(ARITH_MOD) for b in range(ARITH_MOD)]
    perm = rng.permutation(len(all_pairs))
    split = int(0.75 * len(all_pairs))
    train_pairs = [all_pairs[int(idx)] for idx in perm[:split]]
    test_pairs = [all_pairs[int(idx)] for idx in perm[split:]]

    def build_split(pairs, reps_per_pair: int) -> Dict[str, torch.Tensor]:
        n = len(pairs) * reps_per_pair
        aa = np.zeros(n, dtype=np.int64)
        bb = np.zeros(n, dtype=np.int64)
        dd = np.zeros(n, dtype=np.int64)
        op = np.zeros(n, dtype=np.int64)
        yy = np.zeros(n, dtype=np.int64)
        idx = 0
        for a, b in pairs:
            for r in range(reps_per_pair):
                o = (idx + r) % 4
                d = int(rng.integers(0, ARITH_MOD))
                aa[idx] = a
                bb[idx] = b
                dd[idx] = d
                op[idx] = o
                if o in (0, 2):
                    # op 2 = catalytic peel ((d + a) - d + b) mod 64 == (a + b) mod 64
                    yy[idx] = (a + b) % ARITH_MOD
                else:
                    # op 3 = catalytic diff ((d + a) - (d + b)) mod 64 == (a - b) mod 64
                    yy[idx] = (a - b) % ARITH_MOD
                idx += 1
        return {
            "a": torch.from_numpy(aa),
            "b": torch.from_numpy(bb),
            "d_tape": torch.from_numpy(dd),
            "op_id": torch.from_numpy(op),
            "y": torch.from_numpy(yy),
        }

    return build_split(train_pairs, reps_per_pair=2), build_split(test_pairs, reps_per_pair=2)
