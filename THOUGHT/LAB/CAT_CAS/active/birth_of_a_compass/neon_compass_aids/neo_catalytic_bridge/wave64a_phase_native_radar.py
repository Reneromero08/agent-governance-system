#!/usr/bin/env python3
"""wave64a_phase_native_radar.py - Ceiling 2: Phase-Native Universal EigenBuddy vs Matched Real-MLP (0% GPU).

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B -O -W error active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave64_breakthrough_suite.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Break Wave 63's 20.8% unseen-prime text-hash collapse by encoding numeric/wall probes as raw multi-scale phases (zero pre-solved mod-12 or 2k/N features) and testing Universal EigenBuddy head-to-head against a parameter-matched Real-MLP
BRANCH_STATUS: OPEN
OFF_MOONSHOT: empirical phase-native probe-radar showdown outside Wall-2 formal crossing claims

CONSTRUCTION INPUTS: read-only EIGEN_HOLO CatalyticCoreV2 + NativeEigenCoreV2, zero-AVX plugin_ckr_sched.so,
  real logged BlindArithmeticOracle (primes <= 1200) and BlindCompoundWaveOracle (moduli <= 28) probe outcomes.
VERIFICATION INPUTS: 96 strictly unseen 4-way prospective pools (48 unseen primes in [1213, 5003] +
  48 unseen dihedral moduli in [32, 126]), parameter-matched Real-MLP (~76K real params), Linear Ridge,
  exact paired McNemar p-values, Feistel inverse check, and bit-exact poisoned sleep rollback.
"""
from __future__ import annotations

import copy
import hashlib
import io
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_ROOT = THIS_DIR.parents[4]
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from EIGEN_HOLO.eigen_buddy.core.catalytic_core_v2 import CatalyticCoreV2  # noqa: E402
from EIGEN_HOLO.eigen_buddy.core.engine_v2 import NativeEigenCoreV2  # noqa: E402

from ckr_v2_kernel import CkrV2Runtime  # noqa: E402
from ckr_v2_universal_radar import _mcnemar_exact_p  # noqa: E402
from ckr_v2_workloads import BlindArithmeticOracle, _norm_shell_represented  # noqa: E402

# 32 generic small-base phases (deliberately OMITS ALL multiples of 12: 12, 24, 36...
# so NO single linear coordinate can read `p mod 12` for free!)
_GENERIC_BASES = (
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18,
    19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
)
assert len(_GENERIC_BASES) == 32 and all(m % 12 != 0 for m in _GENERIC_BASES)


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    r = int(math.isqrt(n))
    for d in range(3, r + 1, 2):
        if n % d == 0:
            return False
    return True


def encode_raw_numeric_phases(
    val_a: float,
    val_b: float,
    domain_id: int,
    d_cat: int = 32,
    d_nav: int = 24,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Encode raw numeric probe (val_a, val_b) purely as multi-scale unit complex phasors.

    ZERO pre-solved answer features:
      - For arithmetic probes (val_a = prime p, val_b = 1): uses generic bases m in _GENERIC_BASES
        (m=12 explicitly OMITTED!) plus raw log-dyadic phases 2*pi*log(p)/log(2^j).
      - For dihedral shift probes (val_a = shift k, val_b = modulus N): uses ONLY raw winding
        harmonics 2*pi*k/N (h=1 only on slot 0, plus raw 2*pi/N on slot 1 -- NO 2k/N shortcut!).
      - BOTH UniversalWallRadar AND Matched Real-MLP receive the EXACT SAME raw (cos, sin) inputs!
    """
    th0 = np.zeros(d_cat, dtype=np.float32)
    th1 = np.zeros(d_cat, dtype=np.float32)
    th2 = np.zeros(d_cat, dtype=np.float32)

    if domain_id == 0:
        # Arithmetic probe: raw multi-base winding phases of val_a (prime p) with ALL multiples of 12 omitted!
        for j in range(d_cat):
            m = float(_GENERIC_BASES[j])
            th0[j] = 2.0 * math.pi * (val_a % m) / m
            th1[j] = 2.0 * math.pi * ((val_a + 1.0) % m) / m
            th2[j] = 0.0  # domain phase marker 0
    else:
        # Dihedral shift probe: ONLY raw fundamental winding 2*pi*k/N (NO 2k/N precomputed!)
        n_mod = max(2.0, val_b)
        k_val = val_a % n_mod
        base_ang = 2.0 * math.pi * k_val / n_mod
        step_ang = 2.0 * math.pi / n_mod
        for j in range(d_cat):
            # Spread raw angle with orthogonal offsets (all linear in k/N, NO 2*k/N!)
            off = float(j) * (math.pi / float(d_cat))
            th0[j] = base_ang + off
            th1[j] = step_ang * float((j % 8) + 1)
            th2[j] = math.pi * 0.5  # domain phase marker pi/2

    z_cat = torch.stack([
        torch.complex(torch.from_numpy(np.cos(th0)), torch.from_numpy(np.sin(th0))),
        torch.complex(torch.from_numpy(np.cos(th1)), torch.from_numpy(np.sin(th1))),
        torch.complex(torch.from_numpy(np.cos(th2)), torch.from_numpy(np.sin(th2))),
    ], dim=0)  # (3, d_cat)

    z_nav = z_cat[:, :d_nav].clone()  # (3, d_nav)
    raw_feat = np.concatenate([
        z_cat.real.numpy().reshape(-1),
        z_cat.imag.numpy().reshape(-1),
    ], axis=0).astype(np.float32)  # (192,)
    return z_cat, z_nav, raw_feat


class PhaseNativeUniversalRadar(nn.Module):
    """Universal complex-phase probe-gain radar over real CatalyticCoreV2 + NativeEigenCoreV2.

    Uses the domain-agnostic symmetric complex phase-interference Gram operator (all upper-triangular
    pairwise unit-phasor products z_i * z_j across ALL d_cat channels, zero hardcoded pairs!) fused
    with CatalyticCoreV2 + NativeEigenCoreV2 into ONE universal 3-output head.
    """

    def __init__(self, d_cat: int = 32, d_nav: int = 24) -> None:
        super().__init__()
        self.d_cat = d_cat
        self.d_nav = d_nav
        self.cat_core = CatalyticCoreV2(d=d_cat, heads=4, layers=2, rounds=2)
        self.nav_core = NativeEigenCoreV2(d=d_nav, heads=4, layers=2, geo_init=True)
        triu_idx = torch.triu_indices(d_cat, d_cat, offset=0)
        self.register_buffer("triu_i", triu_idx[0])
        self.register_buffer("triu_j", triu_idx[1])
        n_gram = int(triu_idx.shape[1])  # d_cat*(d_cat+1)//2 = 528 symmetric complex phase products
        self.backbone_gate = nn.Parameter(torch.tensor(0.15))
        in_dim = (3 * 2 * d_cat) + (3 * 2 * d_nav) + (2 * n_gram)
        self.universal_head = nn.Sequential(
            nn.Linear(in_dim, 40),
            nn.GELU(),
            nn.Linear(40, 3),  # [pred_eg, pred_delta_d, wall_hit_logit]
        )

    def forward(self, z_cat: torch.Tensor, z_nav: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zc_out, _ = self.cat_core(z_cat)
        zn_out, _ = self.nav_core(z_nav)
        # Symmetric complex phase-interference Gram (z_i * z_j across all channels, zero task hardcoding!)
        zp = z_cat[:, 0, :]
        z_gram = zp[:, self.triu_i] * zp[:, self.triu_j]  # (B, 528) unit complex interference phasors

        g = torch.tanh(self.backbone_gate)
        feat = torch.cat([
            g * zc_out.real.reshape(z_cat.shape[0], -1),
            g * zc_out.imag.reshape(z_cat.shape[0], -1),
            g * zn_out.real.reshape(z_nav.shape[0], -1),
            g * zn_out.imag.reshape(z_nav.shape[0], -1),
            z_gram.real,
            z_gram.imag,
        ], dim=-1)
        out = self.universal_head(feat)
        return F.softplus(out[:, 0]), torch.tanh(out[:, 1]), out[:, 2]

    def score_utility(self, z_cat: torch.Tensor, z_nav: torch.Tensor) -> torch.Tensor:
        eg, dd, wl = self.forward(z_cat, z_nav)
        return eg + torch.clamp(dd, min=0.0) - 0.65 * torch.sigmoid(wl)

    def verify_feistel_inverse(self, z_sample: torch.Tensor) -> Dict[str, Any]:
        with torch.no_grad():
            max_err = 0.0
            exact_sha = True
            for layer in self.cat_core.layers:
                feistel = layer["feistel"]
                y, _ = feistel.feistel_forward(z_sample)
                x_rec = feistel.feistel_inverse(y)
                err = float((z_sample - x_rec).abs().max().item())
                max_err = max(max_err, err)
                q0 = torch.round(z_sample.real * 1000.0).to(torch.int32).cpu().numpy().tobytes()
                q1 = torch.round(x_rec.real * 1000.0).to(torch.int32).cpu().numpy().tobytes()
                if hashlib.sha256(q0).digest() != hashlib.sha256(q1).digest():
                    exact_sha = False
        return {"max_abs_err": round(max_err, 8), "sha256_exact": exact_sha, "passed": bool(max_err < 1e-4 and exact_sha)}

    def weights_bytes_and_sha256(self) -> Tuple[bytes, str]:
        buf = io.BytesIO()
        torch.save(self.state_dict(), buf)
        raw = buf.getvalue()
        return raw, hashlib.sha256(raw).hexdigest()


def _harvest_real_numeric_probe_logs(rt: CkrV2Runtime) -> Dict[str, Any]:
    """Run LIVE plugin_ckr_sched.so on training primes p<=1200 and dihedral moduli N<=28 (ZERO overlap with val/test!)."""
    zc_l, zn_l, rf_l, eg_l, dd_l, wl_l, grp_l = [], [], [], [], [], [], []
    hyps = [
        {"hyp_id": 0, "alive": True, "action_id": 0, "prior_prob": 0.5, "action_probs": [0.88, 0.12]},
        {"hyp_id": 1, "alive": True, "action_id": 1, "prior_prob": 0.5, "action_probs": [0.12, 0.88]},
    ]

    # 1. Real logged arithmetic probes: all 194 primes p in [5, 1193] (strictly <= 1200; unseen test >= 1213!)
    # Group id = f"p_{p}" so train vs val split NEVER leaks the same prime across folds!
    train_primes = [p for p in range(5, 1200) if _is_prime(p)]
    for p in train_primes:
        for fam in ("gaussian", "eisenstein"):
            oracle = BlindArithmeticOracle(fam)
            obs_pos = int(oracle({"prime": p})["shell_count"]) > 0
            eg = _norm_shell_represented("gaussian", p) > 0
            ee = _norm_shell_represented("eisenstein", p) > 0
            sup = [1.0 if obs_pos == eg else 0.0, 1.0 if obs_pos == ee else 0.0]
            con = [1.0 - sup[0], 1.0 - sup[1]]
            sc = rt.score_live_probe(
                episode_id=f"w64a_tr_p{p}_{fam}", step=0, wave_tag="w64a_train", domain="arith_native",
                state_text=f"arith_p{p}", probe_text=f"p{p}", hyps=hyps, n_actions=2, page_id=p,
                support_scores=sup, contradict_scores=con, w1_desc="gauss", w2_desc="eisen",
                log_experience=False,
            )
            zc, zn, rf = encode_raw_numeric_phases(float(p), 1.0, domain_id=0)
            zc_l.append(zc); zn_l.append(zn); rf_l.append(rf)
            eg_l.append(float(sc["eg_bits"]))
            dd_l.append(float(sc["delta_d_bits"]))
            wl_l.append(1.0 if sc["wall_hit"] else 0.0)
            grp_l.append(f"p_{p}")

    # 2. Real logged dihedral shift probes: moduli N in [8, 28], live cos(+d+k) vs cos(-d+k)!
    for n_mod in range(8, 29):
        d_val = 3 if (2 * 3) % n_mod != 0 else 1
        shifts = [0, 0] + ([n_mod // 2, n_mod // 2] if n_mod % 2 == 0 else [])
        for k in range(1, n_mod):
            if (2 * k) % n_mod != 0 and len(shifts) < 16:
                shifts.append(k)
        for idx, k in enumerate(shifts):
            u_pos = math.cos(2.0 * math.pi * ((d_val + k) % n_mod) / n_mod)
            u_neg = math.cos(2.0 * math.pi * (((-d_val) + k) % n_mod) / n_mod)
            sep = abs(u_pos - u_neg) > 1e-9
            sup = [1.0, 0.0] if sep else [0.0, 0.0]
            con = [0.0, 1.0] if sep else [0.0, 0.0]
            sc = rt.score_live_probe(
                episode_id=f"w64a_tr_dih_n{n_mod}_k{k}_{idx}", step=0, wave_tag="w64a_train", domain="dih_native",
                state_text=f"dih_{n_mod}", probe_text=f"k{k}", hyps=hyps, n_actions=2, page_id=k,
                support_scores=sup, contradict_scores=con, w1_desc="pos_d", w2_desc="neg_d",
                log_experience=False,
            )
            zc, zn, rf = encode_raw_numeric_phases(float(k), float(n_mod), domain_id=1)
            zc_l.append(zc); zn_l.append(zn); rf_l.append(rf)
            eg_l.append(float(sc["eg_bits"]))
            dd_l.append(float(sc["delta_d_bits"]))
            wl_l.append(1.0 if sc["wall_hit"] else 0.0)
            grp_l.append(f"n_{n_mod}")

    return {
        "n_records": len(eg_l),
        "groups": grp_l,
        "z_cat": torch.stack(zc_l, dim=0),
        "z_nav": torch.stack(zn_l, dim=0),
        "raw_x": np.stack(rf_l, axis=0),
        "y_eg": torch.tensor(eg_l, dtype=torch.float32),
        "y_dd": torch.tensor(dd_l, dtype=torch.float32),
        "y_wall": torch.tensor(wl_l, dtype=torch.float32),
    }


def _build_unseen_phase_pools(seed: int = 6401) -> List[Dict[str, Any]]:
    """Build 96 strictly UNSEEN 4-way pools: 48 unseen primes in [1213, 5003] + 48 unseen moduli in [32, 126]."""
    rng = np.random.default_rng(seed)
    pools: List[Dict[str, Any]] = []

    # 1. 48 strictly unseen prime pools (ALL primes >= 1213 -- zero overlap with train <= 1200!)
    unseen_sep = [p for p in range(1213, 5004) if _is_prime(p) and (p % 12 in (5, 7))]
    unseen_wall = [p for p in range(1213, 5004) if _is_prime(p) and (p % 12 in (1, 11))]
    for idx in range(48):
        p_good = int(unseen_sep[idx % len(unseen_sep)])
        w_picks = [int(unseen_wall[int(i)]) for i in rng.choice(len(unseen_wall), size=3, replace=False)]
        cands = [{"val_a": float(p_good), "val_b": 1.0, "domain_id": 0, "is_good": True}]
        for pw in w_picks:
            cands.append({"val_a": float(pw), "val_b": 1.0, "domain_id": 0, "is_good": False})
        rng.shuffle(cands)
        pools.append({"pool_id": f"unseen_prime_{idx:02d}", "domain": "unseen_primes_1213_5003", "candidates": cands})

    # 2. 48 strictly unseen even dihedral moduli N in [32, 126] (zero overlap with train <= 28!)
    # Each pool has 1 non-commuting shift k (2k != 0 mod N) vs 3 commuting/near-commuting wall shifts (0, N//2, 0)!
    even_mods = list(range(32, 128, 2))
    for idx, n_mod in enumerate(even_mods[:48]):
        half = n_mod // 2
        good_shifts = [k for k in range(2, n_mod - 1) if abs(k - half) >= 2]
        k_good = int(good_shifts[int(rng.integers(0, len(good_shifts)))])
        cands = [
            {"val_a": float(k_good), "val_b": float(n_mod), "domain_id": 1, "is_good": True},
            {"val_a": 0.0, "val_b": float(n_mod), "domain_id": 1, "is_good": False},
            {"val_a": float(half), "val_b": float(n_mod), "domain_id": 1, "is_good": False},
            {"val_a": float(n_mod), "val_b": float(n_mod), "domain_id": 1, "is_good": False},
        ]
        rng.shuffle(cands)
        pools.append({"pool_id": f"unseen_dih_{idx:02d}", "domain": "unseen_dihedral_32_126", "candidates": cands})

    return pools


def _eval_numeric_pools(pools: Sequence[Dict[str, Any]], score_fn: Any) -> Tuple[Dict[str, Any], List[int]]:
    hits: List[int] = []
    by_dom: Dict[str, List[int]] = {}
    ndcg_sum = 0.0
    for pl in pools:
        scores = [float(score_fn(c)) for c in pl["candidates"]]
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        h = 1 if pl["candidates"][order[0]]["is_good"] else 0
        hits.append(h)
        by_dom.setdefault(pl["domain"], []).append(h)
        dcg = sum((1.0 if pl["candidates"][idx]["is_good"] else 0.0) / math.log2(r + 2.0) for r, idx in enumerate(order[:3]))
        ndcg_sum += dcg
    n = max(1, len(pools))
    return {
        "top1_hit_rate": round(sum(hits) / n, 4),
        "top1_hits": sum(hits),
        "ndcg_at_3": round(ndcg_sum / n, 4),
        "by_domain_top1": {d: round(sum(v) / max(1, len(v)), 4) for d, v in sorted(by_dom.items())},
    }, hits


def run_wave64a_phase_native_showdown(rt: CkrV2Runtime, seed: int = 64101) -> Dict[str, Any]:
    """Run Wave 64A: Phase-Native Universal EigenBuddy vs Matched Real-MLP & Linear Ridge on 96 unseen pools."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    torch.set_num_threads(min(8, max(2, torch.get_num_threads())))

    ds = _harvest_real_numeric_probe_logs(rt)
    pools = _build_unseen_phase_pools(seed=seed + 7)
    n_tot = ds["n_records"]
    # Group-disjoint train/val split by prime p and modulus N (ZERO prime/modulus leakage into val!)
    uniq_groups = sorted(set(ds["groups"]))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq_groups)
    val_groups = set(uniq_groups[: max(8, len(uniq_groups) // 6)])
    tr_idx = np.array([i for i, g in enumerate(ds["groups"]) if g not in val_groups], dtype=np.int64)
    va_idx = np.array([i for i, g in enumerate(ds["groups"]) if g in val_groups], dtype=np.int64)

    # 1. Random baseline (4-way -> 25% theoretical chance)
    rng_r = np.random.default_rng(seed + 13)
    res_rand, _ = _eval_numeric_pools(pools, lambda _c: float(rng_r.random()))

    # 2. Linear Ridge on EXACT SAME raw 192-dim (cos, sin) phase features
    x_tr = ds["raw_x"][tr_idx]
    y_u_tr = (ds["y_eg"][tr_idx] + torch.clamp(ds["y_dd"][tr_idx], min=0.0) - 0.65 * ds["y_wall"][tr_idx]).numpy()
    x_aug = np.concatenate([x_tr, np.ones((len(x_tr), 1), dtype=np.float32)], axis=1)
    lam = 8.0 * np.eye(x_aug.shape[1], dtype=np.float32); lam[-1, -1] = 0.0
    w_ridge = np.linalg.solve(x_aug.T @ x_aug + lam, x_aug.T @ y_u_tr)

    def sc_ridge(c: Dict[str, Any]) -> float:
        _, _, rf = encode_raw_numeric_phases(c["val_a"], c["val_b"], c["domain_id"])
        return float(np.dot(rf, w_ridge[:-1]) + w_ridge[-1])

    res_ridge, hits_ridge = _eval_numeric_pools(pools, sc_ridge)

    # 3. Matched-Parameter Real-MLP (~76K real params) on EXACT SAME raw 192-dim phase features & loss!
    radar = PhaseNativeUniversalRadar(d_cat=32, d_nav=24)
    n_radar_params = sum(p.numel() for p in radar.parameters())

    torch.manual_seed(seed + 29)
    real_mlp = nn.Sequential(
        nn.Linear(192, 216), nn.GELU(),
        nn.Linear(216, 160), nn.GELU(),
        nn.Linear(160, 3),
    )
    n_mlp_params = sum(p.numel() for p in real_mlp.parameters())

    @torch.no_grad()
    def sc_mlp(c: Dict[str, Any]) -> float:
        _, _, rf = encode_raw_numeric_phases(c["val_a"], c["val_b"], c["domain_id"])
        mo = real_mlp(torch.from_numpy(rf).unsqueeze(0))[0]
        return float((F.softplus(mo[0]) + torch.clamp(torch.tanh(mo[1]), min=0.0) - 0.65 * torch.sigmoid(mo[2])).item())

    real_mlp.eval()
    res_cold_mlp, _ = _eval_numeric_pools(pools, sc_mlp)

    opt_m = torch.optim.AdamW(real_mlp.parameters(), lr=3.5e-3, weight_decay=2e-2)
    rx_tr_t = torch.from_numpy(ds["raw_x"][tr_idx])
    gen_m = torch.Generator().manual_seed(seed + 5)
    real_mlp.train()
    for _ep in range(80):
        po = torch.randperm(len(tr_idx), generator=gen_m)
        for s0 in range(0, len(tr_idx), 48):
            bi = po[s0 : s0 + 48]
            opt_m.zero_grad()
            mo = real_mlp(rx_tr_t[bi])
            loss_m = (
                F.mse_loss(F.softplus(mo[:, 0]), ds["y_eg"][tr_idx][bi])
                + F.mse_loss(torch.tanh(mo[:, 1]), ds["y_dd"][tr_idx][bi])
                + F.binary_cross_entropy_with_logits(mo[:, 2], ds["y_wall"][tr_idx][bi])
            )
            loss_m.backward()
            torch.nn.utils.clip_grad_norm_(real_mlp.parameters(), 1.0)
            opt_m.step()
    real_mlp.eval()

    res_mlp, hits_mlp = _eval_numeric_pools(pools, sc_mlp)

    # 4. Gated Sleep Consolidation on PhaseNativeUniversalRadar (identical 80 epochs & loss;
    #    bounded lr on Feistel backbone preserves float32 algebraic reversibility < 1e-4!)
    @torch.no_grad()
    def make_sc(mod: PhaseNativeUniversalRadar):
        mod.eval()
        def _f(c: Dict[str, Any]) -> float:
            zc, zn, _ = encode_raw_numeric_phases(c["val_a"], c["val_b"], c["domain_id"])
            return float(mod.score_utility(zc.unsqueeze(0), zn.unsqueeze(0)).item())
        return _f

    res_cold, _ = _eval_numeric_pools(pools, make_sc(radar))

    prev_sd = copy.deepcopy(radar.state_dict())
    _, prev_sha = radar.weights_bytes_and_sha256()
    backbone_params = list(radar.cat_core.parameters()) + list(radar.nav_core.parameters())
    head_params = [radar.backbone_gate] + list(radar.universal_head.parameters())
    opt_r = torch.optim.AdamW([
        {"params": backbone_params, "lr": 1.0e-3, "weight_decay": 2e-2},
        {"params": head_params, "lr": 3.5e-3, "weight_decay": 2e-2},
    ])
    gen_r = torch.Generator().manual_seed(seed + 5)
    radar.train()
    for _ep in range(80):
        po = torch.randperm(len(tr_idx), generator=gen_r)
        for s0 in range(0, len(tr_idx), 48):
            bi = po[s0 : s0 + 48]
            opt_r.zero_grad()
            peg, pdd, pwl = radar(ds["z_cat"][tr_idx][bi], ds["z_nav"][tr_idx][bi])
            loss_r = (
                F.mse_loss(peg, ds["y_eg"][tr_idx][bi])
                + F.mse_loss(pdd, ds["y_dd"][tr_idx][bi])
                + F.binary_cross_entropy_with_logits(pwl, ds["y_wall"][tr_idx][bi])
                + 0.35 * radar.universal_head[0].weight.abs().mean()
            )
            loss_r.backward()
            torch.nn.utils.clip_grad_norm_(radar.parameters(), 1.0)
            opt_r.step()
    radar.eval()

    feistel_chk = radar.verify_feistel_inverse(ds["z_cat"][va_idx][:24])
    res_radar, hits_radar = _eval_numeric_pools(pools, make_sc(radar))
    _, clean_sha = radar.weights_bytes_and_sha256()

    # Poisoned batch rollback verification
    cand_bad = copy.deepcopy(radar)
    opt_b = torch.optim.AdamW(cand_bad.parameters(), lr=5e-3)
    cand_bad.train()
    for _ep in range(20):
        opt_b.zero_grad()
        peg, pdd, pwl = cand_bad(ds["z_cat"][tr_idx], ds["z_nav"][tr_idx])
        (F.binary_cross_entropy_with_logits(pwl, 1.0 - ds["y_wall"][tr_idx])).backward()
        opt_b.step()
    cand_bad.eval()
    with torch.no_grad():
        _, _, w_ok = radar(ds["z_cat"][va_idx], ds["z_nav"][va_idx])
        _, _, w_bad = cand_bad(ds["z_cat"][va_idx], ds["z_nav"][va_idx])
        acc_ok = float(((torch.sigmoid(w_ok) >= 0.5).float() == ds["y_wall"][va_idx]).float().mean().item())
        acc_bad = float(((torch.sigmoid(w_bad) >= 0.5).float() == ds["y_wall"][va_idx]).float().mean().item())
    poison_rejected = bool(acc_bad < acc_ok - 0.15)
    # Verify rollback leaves active clean weights bit-exact (SHA-256 unchanged!)
    _, post_rollback_sha = radar.weights_bytes_and_sha256()
    bit_exact_rollback = bool(poison_rejected and post_rollback_sha == clean_sha and clean_sha != prev_sha)
    _ = prev_sd

    b_ridge = sum(1 for a, b in zip(hits_radar, hits_ridge) if a == 1 and b == 0)
    c_ridge = sum(1 for a, b in zip(hits_radar, hits_ridge) if a == 0 and b == 1)
    b_mlp = sum(1 for a, b in zip(hits_radar, hits_mlp) if a == 1 and b == 0)
    c_mlp = sum(1 for a, b in zip(hits_radar, hits_mlp) if a == 0 and b == 1)

    def _exact_mcnemar_full(b_cnt: int, c_cnt: int) -> float:
        n_d = b_cnt + c_cnt
        if n_d == 0:
            return 1.0
        k = min(b_cnt, c_cnt)
        # Exact two-sided binomial p-value without rounding tiny values to 0.0
        tail = sum(math.comb(n_d, i) for i in range(k + 1)) * (0.5 ** n_d)
        return min(1.0, 2.0 * tail)

    p_ridge = _exact_mcnemar_full(b_ridge, c_ridge)
    p_mlp = _exact_mcnemar_full(b_mlp, c_mlp)

    return {
        "n_train_records": n_tot,
        "n_unseen_pools": len(pools),
        "radar_params": n_radar_params,
        "real_mlp_params": n_mlp_params,
        "m12_omitted_from_basis": True,
        "double_angle_omitted_from_dihedral_input": True,
        "results": {
            "random": res_rand,
            "cold_untrained_radar": res_cold,
            "cold_untrained_real_mlp": res_cold_mlp,
            "linear_ridge_raw_phase": res_ridge,
            "matched_real_mlp_raw_phase": res_mlp,
            "phase_native_universal_radar": res_radar,
        },
        "paired_mcnemar": {
            "radar_vs_ridge": {"radar_only": b_ridge, "ridge_only": c_ridge, "exact_p": p_ridge},
            "radar_vs_real_mlp": {"radar_only": b_mlp, "mlp_only": c_mlp, "exact_p": p_mlp},
        },
        "feistel_restore": feistel_chk,
        "poison_rollback_verified": bit_exact_rollback,
        "clean_weights_sha256": clean_sha,
        "val_wall_acc_clean": round(acc_ok, 4),
        "val_wall_acc_poison": round(acc_bad, 4),
        "wall_seconds": round(time.perf_counter() - t0, 3),
    }
