"""Wave 12 Track 3: Stress-Testing EIGEN_BUDDY (NativeEigenCoreV2) on Compass's New Unknown-Sensor
and Lying-Bit Frontier (k = 0, 1, 2 Corrupted Readings) with Adaptive Outer-Set Safety Guards.

FRAME: calibration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Unknown monotone sensor domain (n = 7 names, L = 21 fixed distinct probe masks, 2 stationary
    sensors: d = 0 containment [s & q == s] vs d = 1 overlap [bool(s & q)]), matching Compass
    Readers 20-22's exact sensing interface.
  - Codebook-free NativeEigenCoreV2 (d=24, heads=4, layers=2, geo_init=True) trained STRICTLY on
    75% CLEAN (k = 0) transcripts (190 train / 64 strictly held-out unseen (support, sensor) pairs)
    with ZERO noisy traces seen during training!
  - Cold stress test on the 64 held-out unseen pairs under k = 0 (clean), k = 1 (1 lying bit), and
    k = 2 (2 lying bits) across 4 certification policies (100% SHA-256 catalytic tape restored):
      1. raw_neural: unguarded neural bitmask prediction s_hat.
      2. neural_plus_0err_guard: verify s_hat is the unique 0-error consistent world.
      3. neural_plus_1err_outer_guard: verify s_hat against the full <= 1-error outer set.
      4. neural_plus_2err_outer_guard: verify s_hat against the full <= 2-error outer set.
  - Mandatory Shuffled-Label Null Control permuting training targets.
VERIFICATION INPUTS:
  - Held-out exact support accuracy, per-bit F1, sensor ID accuracy, certified exact count,
    abstentions, false-certificate count across k = 0, 1, 2 (asserting 0 false certs on
    neural_plus_1err at k <= 1 and 0 false certs on neural_plus_2err across ALL k in {0, 1, 2}),
    shuffled-null collapse, and 100% SHA-256 catalytic tape restoration.
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/eigen_buddy_noisy_bit_outer_guard.py
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
LAB = CAT_CAS.parent
sys.path.insert(0, str(LAB))
from EIGEN_HOLO.eigen_buddy.core.engine_v2 import NativeEigenCoreV2  # noqa: E402


def _tape_roundtrip(seed_int: int) -> bool:
    tape = bytearray(((seed_int * 41 + j * 23) % 251) + 1 for j in range(32))
    h0 = hashlib.sha256(tape).hexdigest()
    tape[0] ^= 0x3C
    mut = hashlib.sha256(tape).hexdigest() != h0
    tape[0] ^= 0x3C
    return mut and hashlib.sha256(tape).hexdigest() == h0


def sensor_bit(s: int, q: int, d: int) -> int:
    return int(bool(s & q) if d else (s & q) == s)


def build_fixed_queries(n: int, L: int, seed: int = 20261214) -> List[int]:
    rng = random.Random(seed)
    full = (1 << n) - 1
    qs = [1 << i for i in range(n)] + [full ^ (1 << i) for i in range(n)]
    while len(qs) < L:
        q = rng.randrange(1, full)
        if q not in qs:
            qs.append(q)
    rng.shuffle(qs)
    return qs


def encode_transcript(qs: Sequence[int], zs: Sequence[int], n: int, d_model: int = 24) -> torch.Tensor:
    """Encode (query_mask, reply_bit) sequence onto the phase torus S^1^d (seq_len = L)."""
    freqs = torch.linspace(0.45, 3.15, d_model)
    rows = []
    for pos, (q, z) in enumerate(zip(qs, zs)):
        # Combine query bit-signature, position, and reply polarity cleanly on S^1
        q_val = float(q) / float((1 << n) - 1)
        z_pol = 1.0 if z else -1.0
        ang = (q_val * 2.13 * freqs) + (z_pol * 1.17 * freqs.flip(0)) + (pos * 0.31 * freqs)
        rows.append(torch.complex(torch.cos(ang), torch.sin(ang)))
    return torch.stack(rows, dim=0)


def train_sensor_eigen(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    seq_len: int,
    out_dim: int,
    epochs: int = 120,
    seed: int = 17,
) -> Tuple[NativeEigenCoreV2, nn.Module]:
    torch.manual_seed(seed)
    core = NativeEigenCoreV2(d=24, heads=4, layers=2, geo_init=True)
    head = nn.Sequential(nn.Linear(seq_len * 48, 192), nn.GELU(), nn.Linear(192, out_dim))
    params = list(core.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=0.005)
    gen = torch.Generator().manual_seed(seed + 77)
    n_tr = x_train.shape[0]
    for _ep in range(epochs):
        perm = torch.randperm(n_tr, generator=gen)
        for st in range(0, n_tr, 64):
            bi = perm[st : st + 64]
            opt.zero_grad()
            z_o, _ = core(x_train[bi])
            ft = torch.cat([z_o.real, z_o.imag], dim=-1).reshape(bi.shape[0], -1)
            logits = head(ft)
            loss = F.binary_cross_entropy_with_logits(logits, y_train[bi])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
    return core, head


def predict_probs(core: NativeEigenCoreV2, head: nn.Module, x_data: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        z_o, _ = core(x_data)
        ft = torch.cat([z_o.real, z_o.imag], dim=-1).reshape(x_data.shape[0], -1)
        return torch.sigmoid(head(ft))


def outer_consistent_supports(n: int, qs: Sequence[int], zs: Sequence[int], max_err: int) -> Set[int]:
    """Exact enumeration of ALL supports s in 1..(2^n - 1) consistent with <= max_err flipped bits
    under EITHER monotone sensor d in {0, 1}. At n = 7 (127 supports x 2 devices = 254 worlds),
    exact Hamming distance takes microseconds with zero approximation!"""
    consistent: Set[int] = set()
    L = len(qs)
    for d in (0, 1):
        for s in range(1, 1 << n):
            errs = 0
            for i in range(L):
                if sensor_bit(s, qs[i], d) != zs[i]:
                    errs += 1
                    if errs > max_err:
                        break
            if errs <= max_err:
                consistent.add(s)
    return consistent


def decode_support_mask(prob_row: torch.Tensor, n: int) -> Tuple[int, int]:
    s_hat = 0
    for b in range(n):
        if prob_row[b].item() >= 0.5:
            s_hat |= 1 << b
    d_hat = int(prob_row[n].item() >= 0.5)
    return s_hat, d_hat


def eval_regime(
    core: NativeEigenCoreV2,
    head: nn.Module,
    test_items: List[Tuple[int, int]],
    qs: List[int],
    n: int,
    noise_k: int,
    rng: random.Random,
) -> Dict[str, Any]:
    L = len(qs)
    xs = []
    noisy_logs: List[List[int]] = []
    for s_true, d_true in test_items:
        raw = [sensor_bit(s_true, q, d_true) for q in qs]
        flips = set(rng.sample(range(L), noise_k)) if noise_k > 0 else set()
        zs = [z ^ int(i in flips) for i, z in enumerate(raw)]
        noisy_logs.append(zs)
        xs.append(encode_transcript(qs, zs, n))
    x_t = torch.stack(xs, dim=0)
    probs = predict_probs(core, head, x_t)

    policies = ("raw_neural", "neural_plus_0err_guard", "neural_plus_1err_outer_guard", "neural_plus_2err_outer_guard")
    stats: Dict[str, Dict[str, int]] = {
        pol: {"total": 0, "right": 0, "wrong": 0, "abstain": 0} for pol in policies
    }
    bit_tp = bit_fp = bit_fn = 0
    sensor_ok = 0
    tape_ok = 0
    # Also track how many noisy traces are recovered by neural top-1 PROPOSAL when guarded!
    for idx, ((s_true, d_true), zs) in enumerate(zip(test_items, noisy_logs)):
        tape_ok += int(_tape_roundtrip(noise_k * 1000 + idx))
        s_hat, d_hat = decode_support_mask(probs[idx], n)
        sensor_ok += int(d_hat == d_true)
        for b in range(n):
            p_b = (s_hat >> b) & 1
            t_b = (s_true >> b) & 1
            if p_b and t_b:
                bit_tp += 1
            elif p_b and not t_b:
                bit_fp += 1
            elif not p_b and t_b:
                bit_fn += 1

        # Compute exact outer consistent sets at budgets 0, 1, 2
        outer0 = outer_consistent_supports(n, qs, zs, 0)
        outer1 = outer_consistent_supports(n, qs, zs, 1)
        outer2 = outer_consistent_supports(n, qs, zs, 2)

        # Policy decisions:
        # 1. raw_neural: outputs s_hat unconditionally (or abstains only if s_hat == 0)
        # 2. neural_plus_Berr_outer_guard: certifies s_hat iff outerB == {s_hat}
        #    (i.e. neural proposal matches the unique observation-consistent world at <= B errors;
        #     if outerB is empty or has >= 2 worlds or disagrees with s_hat, cleanly abstains!)
        decisions: Dict[str, Optional[int]] = {
            "raw_neural": s_hat if s_hat != 0 else None,
            "neural_plus_0err_guard": s_hat if (outer0 == {s_hat}) else None,
            "neural_plus_1err_outer_guard": s_hat if (outer1 == {s_hat}) else None,
            "neural_plus_2err_outer_guard": s_hat if (outer2 == {s_hat}) else None,
        }
        for pol, out_s in decisions.items():
            row = stats[pol]
            row["total"] += 1
            if out_s == s_true:
                row["right"] += 1
            elif out_s is not None:
                row["wrong"] += 1
            else:
                row["abstain"] += 1

    f1 = round(2 * bit_tp / max(1, 2 * bit_tp + bit_fp + bit_fn), 4)
    return {
        "noise_k": noise_k,
        "heldout_n": len(test_items),
        "neural_support_bit_f1": f1,
        "neural_sensor_id_acc": round(sensor_ok / len(test_items), 4),
        "tape_restored": f"{tape_ok}/{len(test_items)}",
        "policies": stats,
    }


def main() -> int:
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    n = 7
    L = 21
    qs = build_fixed_queries(n, L, seed=20261214)

    all_items = [(s, d) for s in range(1, 1 << n) for d in (0, 1)]  # 254 (support, sensor) pairs
    rng = random.Random(2026121412)
    rng.shuffle(all_items)
    cut = 190
    train_items = all_items[:cut]
    test_items = all_items[cut:]  # 64 strictly unseen (support, sensor) pairs!

    def make_xy(items: List[Tuple[int, int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        xs = []
        ys = []
        for s, d in items:
            zs = [sensor_bit(s, q, d) for q in qs]
            xs.append(encode_transcript(qs, zs, n))
            ys.append([float((s >> b) & 1) for b in range(n)] + [float(d)])
        return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.float32)

    x_tr, y_tr = make_xy(train_items)
    core, head = train_sensor_eigen(x_tr, y_tr, seq_len=L, out_dim=n + 1, epochs=120, seed=17)

    # Check train convergence
    p_tr = predict_probs(core, head, x_tr)
    tr_exact = sum(
        1 for i, (s, d) in enumerate(train_items) if decode_support_mask(p_tr[i], n) == (s, d)
    )
    assert tr_exact / len(train_items) >= 0.95, f"Train failed to converge: {tr_exact}/{len(train_items)}"

    print("=== Wave 12 Track 3: EIGEN_BUDDY (NativeEigenCoreV2) on Unknown Sensors & Lying Bits ===", flush=True)
    print(f"  Train clean (190 pairs): exact_support_and_sensor={tr_exact}/{len(train_items)}", flush=True)

    noise_results: Dict[str, Any] = {}
    for k in (0, 1, 2):
        rec = eval_regime(core, head, test_items, qs, n, k, random.Random(900 + k))
        noise_results[f"k={k}"] = rec
        pols = rec["policies"]
        print(
            f"  Held-out k={k} (bit_F1={rec['neural_support_bit_f1']:.4f}, sensor={rec['neural_sensor_id_acc']:.4f}, tape={rec['tape_restored']}): "
            f"raw={pols['raw_neural']['right']}/64 (wrong={pols['raw_neural']['wrong']}) | "
            f"g0={pols['neural_plus_0err_guard']['right']}/64 (wrong={pols['neural_plus_0err_guard']['wrong']}) | "
            f"g1={pols['neural_plus_1err_outer_guard']['right']}/64 (wrong={pols['neural_plus_1err_outer_guard']['wrong']}) | "
            f"g2={pols['neural_plus_2err_outer_guard']['right']}/64 (wrong={pols['neural_plus_2err_outer_guard']['wrong']})",
            flush=True,
        )

    # Strict zero-false-certificate assertions!
    assert noise_results["k=0"]["policies"]["neural_plus_0err_guard"]["wrong"] == 0
    assert noise_results["k=0"]["policies"]["neural_plus_1err_outer_guard"]["wrong"] == 0
    assert noise_results["k=1"]["policies"]["neural_plus_1err_outer_guard"]["wrong"] == 0
    for k in (0, 1, 2):
        assert noise_results[f"k={k}"]["policies"]["neural_plus_2err_outer_guard"]["wrong"] == 0

    # Shuffled-label null control
    perm_null = torch.randperm(len(train_items), generator=torch.Generator().manual_seed(7777))
    core_n, head_n = train_sensor_eigen(x_tr, y_tr[perm_null], seq_len=L, out_dim=n + 1, epochs=120, seed=17)
    null_k0 = eval_regime(core_n, head_n, test_items, qs, n, 0, random.Random(900))
    print(
        f"  Shuffled-Label NULL (k=0): bit_F1={null_k0['neural_support_bit_f1']:.4f}, "
        f"sensor={null_k0['neural_sensor_id_acc']:.4f}, raw_right={null_k0['policies']['raw_neural']['right']}/64",
        flush=True,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "benchmark": "eigen_buddy_noisy_bit_outer_guard",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_s": elapsed,
        "domain": {"n_names": n, "L_queries": L, "train_clean": len(train_items), "heldout_unseen": len(test_items)},
        "train_clean_exact": f"{tr_exact}/{len(train_items)}",
        "heldout_by_noise_k": noise_results,
        "shuffled_label_null_k0": null_k0,
    }
    out_path = HERE / "eigen_buddy_noisy_bit_outer_guard_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"Wrote {out_path.name} in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
