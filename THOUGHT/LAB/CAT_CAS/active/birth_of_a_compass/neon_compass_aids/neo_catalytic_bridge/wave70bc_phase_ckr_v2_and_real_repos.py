#!/usr/bin/env python3
"""wave70bc_phase_ckr_v2_and_real_repos.py - Phase-Native CKR v2 Drop-In (Wave 70B) + Real Unmodified Lab .py Repo Traces (Wave 70C).

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B -O active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave70bc_phase_ckr_v2_and_real_repos.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: (70B) Fix CKR v2's 16.7% text-hashed blind_arithmetic blind spot by replacing raw numeric text-hashing with generic multi-scale (cos, sin) phasors (stripping _mod4/_mod3 hints and omitting all multiples of 12) on the exact 612 real Wave 61-62 records -> 64 unseen Wave 63 pools; (70C) evaluate EigenBuddyV4WallRadar on REAL unmodified Lab Python files (10 dev vs 6 strictly unseen held-out files) with AST-verified scratch defect triage routed live through HoloDriveV4 + plugin_ckr_sched.so
BRANCH_STATUS: OPEN
OFF_MOONSHOT: real non-synthetic repository diagnostics and phase-native CKR v2 verification outside Wall-2 crossing claims

CONSTRUCTION INPUTS: real CkrV2Runtime (HoloDriveV4, plugin_ckr_sched.so, FormalGenGateV41),
  EigenBuddyV4 (EIGEN_HOLO), real Wave 61-62 workloads (70B), and 16 real unmodified Lab .py files
  copied to temporary scratch for AST-verified defect injection (70C).
VERIFICATION INPUTS: 64 unseen Wave 63 pools with _mod4/_mod3 text stripped (70B), 6 strictly unseen
  real Lab .py files (24 live defect-triage pools, 70C), 0.0 exact Q16 speculative rollback,
  and matched Random / TorusSim / Linear Ridge / CatalyticCoreV2 / Real-MLP baselines.
"""
from __future__ import annotations

import ast
import json
import math
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
LAB_ROOT = THIS_DIR.parents[4]
CATOS_V4_PY = THIS_DIR.parent / "catos" / "v4" / "python"

for _p in (str(THIS_DIR), str(LAB_ROOT), str(CATOS_V4_PY)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import holo_drive_v4 as hv4  # noqa: E402
from EIGEN_HOLO.eigen_buddy.core import EigenBuddyV4, select_safe_device  # noqa: E402
from EIGEN_HOLO.eigen_buddy.core.catalytic_core_v2 import CatalyticCoreV2  # noqa: E402
from ckr_v2_kernel import CKR_TORUS_DIM, CkrV2Runtime  # noqa: E402
from ckr_v2_universal_radar import _eval_prospective_pools  # noqa: E402
from ckr_v2_workloads import (  # noqa: E402
    build_wave63_unseen_probe_pools,
    run_workload1_repos,
    run_workload2_blind_laws,
)

Q16 = 65536.0
# Generic small bases omitting ALL multiples of 12 (identical anti-leak rule to Wave 64A!)
GENERIC_PHASE_BASES = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 19)
_MOD_HINT_RE = re.compile(r"_mod4_\d+_mod3_\d+")
_INT_RE = re.compile(r"(?<![A-Za-z0-9])(\d{1,6})(?![A-Za-z0-9])|_(\d{1,6})(?=_|$)")


def _sample_q16(n: int, dim: int, rng: np.random.Generator, device: torch.device, scale: float = 4.0) -> torch.Tensor:
    raw = rng.normal(0.0, scale, size=(n, dim)).astype(np.float64)
    return (torch.round(torch.from_numpy(raw) * Q16) / Q16).to(device=device)


class PhaseNativeTorusWrapper:
    """Wraps real TorusV4Plugin non-destructively to pair full T^128 text phases with generic numeric phasors.

    - Strips any `_mod4_*_mod3_*` suffix BEFORE encoding (zero privileged mod hint!).
    - Preserves ALL 128 real TorusV4Plugin text coords intact (100% C11 plugin_ckr_sched.so compatible,
      zero degradation on repo_debug or blind_wave!).
    - Records generic 16-base (cos, sin) numeric phasors (omitting ALL multiples of 12) in a side map
      keyed by the exact returned T^128 phase vector so both EigenBuddyV4 and baselines receive identical
      non-destructive (64 text + 32 numeric = 96-dim) raw phase inputs.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._num_cache: Dict[Tuple[int, ...], np.ndarray] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def encode_text(self, text: str) -> Tuple[int, ...]:
        cleaned = _MOD_HINT_RE.sub("", str(text))
        base_q15 = tuple(int(x) for x in self._inner.encode_text(cleaned))
        nums = [int(a or b) for a, b in _INT_RE.findall(cleaned)]
        n_feat = np.zeros(2 * len(GENERIC_PHASE_BASES), dtype=np.float64)
        if nums:
            n_val = next((v for v in nums if v >= 2), nums[0])
            for idx, m in enumerate(GENERIC_PHASE_BASES):
                ang = (2.0 * math.pi * (n_val % m)) / float(m)
                n_feat[2 * idx] = math.cos(ang)
                n_feat[2 * idx + 1] = math.sin(ang)
        self._num_cache[base_q15] = n_feat
        return base_q15

    def numeric_phasors_for(self, q15: Sequence[int]) -> np.ndarray:
        key = tuple(int(x) for x in q15[:CKR_TORUS_DIM])
        hit = self._num_cache.get(key)
        if hit is not None:
            return hit
        return np.zeros(2 * len(GENERIC_PHASE_BASES), dtype=np.float64)


def _q15_to_phase_native_seq(
    state_q15: Sequence[int], probe_q15: Sequence[int], obstr_q15: Sequence[int], torus_wrap: PhaseNativeTorusWrapper
) -> Tuple[np.ndarray, np.ndarray]:
    """Build 3-step phase sequence: full 128-coord text (64) + 16 numeric bases (32) + 3-bit role tag = 99 floats/step."""
    seq = []
    flat_parts = []
    for role_i, vec in enumerate((state_q15, probe_q15, obstr_q15)):
        arr = np.asarray(vec[:CKR_TORUS_DIM], dtype=np.float64) * (math.pi / 32767.0)
        t_re, t_im = np.cos(arr), np.sin(arr)
        bins = np.array_split(np.arange(len(arr)), 32)
        tc = np.array([float(t_re[b].mean()) for b in bins], dtype=np.float64)
        ts = np.array([float(t_im[b].mean()) for b in bins], dtype=np.float64)
        tn = np.maximum(1e-6, np.sqrt(tc * tc + ts * ts))
        nf = torus_wrap.numeric_phasors_for(vec)
        base = np.concatenate([tc / tn, ts / tn, nf], axis=0)
        flat_parts.append(base)
        role = np.zeros(3, dtype=np.float64)
        role[role_i] = 1.0
        seq.append(np.concatenate([base, role], axis=0))
    return np.stack(seq, axis=0), np.concatenate(flat_parts, axis=0)  # (3, 99), (288,)


class PhaseNativeEigenBuddyV4Radar(nn.Module):
    """CKR v2 Universal Radar powered by Paeth SL(2d) EigenBuddyV4 (~14K params, 0.0 exact Q16 rollback)."""

    def __init__(self, in_dim: int = 99, d_half: int = 24, hid_dim: int = 64) -> None:
        super().__init__()
        self.d_total = 2 * d_half
        self.core = EigenBuddyV4(
            in_dim=in_dim, d_half=d_half, c_clean=0, hid_dim=hid_dim, out_dim=3,
            shear_bound=1.5, quant_scale=Q16, use_translation=True, shared_shear=True,
        )
        # Matched 2-layer readout to Real-MLP baseline (d_total -> 64 -> 32 -> 3)
        self.readout = nn.Sequential(
            nn.Linear(self.d_total, 64, dtype=torch.float64),
            nn.GELU(),
            nn.Linear(64, 32, dtype=torch.float64),
            nn.GELU(),
            nn.Linear(32, 3, dtype=torch.float64),
        )

    def forward_speculative(self, w0: torch.Tensor, x_seq: torch.Tensor, run_uncompute: bool = True) -> Dict[str, torch.Tensor]:
        res = self.core.catalytic_2pass(w0, x_seq, reversible_grad=False, run_uncompute=run_uncompute, inject_e_init=False)
        out = self.readout(res["delta"])
        return {
            "pred_eg": F.softplus(out[:, 0]),
            "pred_dd": torch.tanh(out[:, 1]),
            "wall_logit": out[:, 2],
            "w_rec1": res["w_rec1"],
            "w_rec2": res["w_rec2"],
        }

    def score_utility(self, w0: torch.Tensor, x_seq: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
        r = self.forward_speculative(w0, x_seq, run_uncompute=True)
        util = r["pred_eg"] + torch.clamp(r["pred_dd"], min=0.0) - 0.65 * torch.sigmoid(r["wall_logit"])
        s1, e1 = self.core.exact_sha256_match(w0, r["w_rec1"])
        s2, e2 = self.core.exact_sha256_match(w0, r["w_rec2"])
        return util, max(e1, e2), min(s1, s2)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _fit_and_eval_radar_suite(
    records: Sequence[Any],
    pools: Sequence[Dict[str, Any]],
    rt_torus: Any,
    device: torch.device,
    seed: int,
    epochs: int = 90,
) -> Dict[str, Any]:
    """Train & compare EigenBuddyV4Radar vs Cold-V4, Random, TorusSim, Linear Ridge, and Matched Real-MLP."""
    rng = np.random.default_rng(seed)
    x_seq_l, x_flat_l, eg_l, dd_l, wl_l = [], [], [], [], []
    for r in records:
        if not r.verified:
            continue
        xs, xf = _q15_to_phase_native_seq(r.state_phase_q15, r.probe_phase_q15, r.obstruction_sig_q15, rt_torus)
        x_seq_l.append(xs)
        x_flat_l.append(xf)
        eg_l.append(float(r.measured_eg_bits))
        dd_l.append(float(r.measured_delta_d_bits))
        wl_l.append(1.0 if r.wall_hit else 0.0)

    x_seq = torch.from_numpy(np.stack(x_seq_l, axis=0)).to(device=device, dtype=torch.float64)
    x_flat = np.stack(x_flat_l, axis=0)
    y_eg = torch.tensor(eg_l, dtype=torch.float64, device=device)
    y_dd = torch.tensor(dd_l, dtype=torch.float64, device=device)
    y_wl = torch.tensor(wl_l, dtype=torch.float64, device=device)

    n_tot = len(x_seq_l)
    perm = rng.permutation(n_tot)
    n_tr = max(1, int(0.85 * n_tot))
    tr_idx_np = perm[:n_tr]
    tr_idx = torch.from_numpy(tr_idx_np).to(device)

    # 1. Random & TorusSim baselines
    rng_r = np.random.default_rng(seed + 11)
    rmap = {(p["pool_id"], c["probe_text"]): float(rng_r.random()) for p in pools for c in p["candidates"]}
    res_rand, _ = _eval_prospective_pools(pools, lambda p, c: rmap[(p["pool_id"], c["probe_text"])])
    res_torus, _ = _eval_prospective_pools(
        pools, lambda p, c: rt_torus.similarity(p["state_phase_q15"], c["probe_phase_q15"])
    )

    # 2. Linear Ridge on EXACT SAME phase-native flat inputs!
    y_u = np.array([e + max(0.0, d) - 0.65 * w for e, d, w in zip(eg_l, dd_l, wl_l)], dtype=np.float64)
    x_aug = np.concatenate([x_flat[tr_idx_np], np.ones((len(tr_idx_np), 1), dtype=np.float64)], axis=1)
    lam = 8.0 * np.eye(x_aug.shape[1], dtype=np.float64)
    lam[-1, -1] = 0.0
    w_ridge = np.linalg.solve(x_aug.T @ x_aug + lam, x_aug.T @ y_u[tr_idx_np])

    def _score_ridge(pl: Dict[str, Any], cand: Dict[str, Any]) -> float:
        _, xf = _q15_to_phase_native_seq(pl["state_phase_q15"], cand["probe_phase_q15"], pl["obstruction_sig_q15"], rt_torus)
        return float(np.dot(xf, w_ridge[:-1]) + w_ridge[-1])

    res_ridge, _ = _eval_prospective_pools(pools, _score_ridge)

    # 3. Matched-Parameter Real-MLP on EXACT SAME phase-native flat inputs (irreversible -> 0.0% Joint rollback!)
    torch.manual_seed(seed + 19)
    mlp = nn.Sequential(
        nn.Linear(x_flat.shape[1], 64, dtype=torch.float64), nn.GELU(),
        nn.Linear(64, 32, dtype=torch.float64), nn.GELU(),
        nn.Linear(32, 3, dtype=torch.float64),
    ).to(device)
    x_ft = torch.from_numpy(x_flat).to(device)
    opt_m = torch.optim.AdamW(mlp.parameters(), lr=6e-3, weight_decay=2e-4)
    for _ in range(epochs):
        p_ep = tr_idx[torch.randperm(len(tr_idx), device=device)]
        for s in range(0, len(p_ep), 64):
            bi = p_ep[s : s + 64]
            opt_m.zero_grad()
            o = mlp(x_ft[bi])
            loss_m = (
                F.mse_loss(F.softplus(o[:, 0]), y_eg[bi])
                + F.mse_loss(torch.tanh(o[:, 1]), y_dd[bi])
                + F.binary_cross_entropy_with_logits(o[:, 2], y_wl[bi])
            )
            loss_m.backward()
            opt_m.step()
    mlp.eval()

    def _score_mlp(pl: Dict[str, Any], cand: Dict[str, Any]) -> float:
        _, xf = _q15_to_phase_native_seq(pl["state_phase_q15"], cand["probe_phase_q15"], pl["obstruction_sig_q15"], rt_torus)
        with torch.no_grad():
            o = mlp(torch.from_numpy(xf).unsqueeze(0).to(device))[0]
            return float((F.softplus(o[0]) + torch.clamp(torch.tanh(o[1]), min=0.0) - 0.65 * torch.sigmoid(o[2])).item())

    res_mlp, _ = _eval_prospective_pools(pools, _score_mlp)

    # 4. EigenBuddyV4Radar (exact 0.0 Q16 speculative rollback over live borrowed dirty tape W_0!)
    torch.manual_seed(seed + 29)
    v4 = PhaseNativeEigenBuddyV4Radar(in_dim=99, d_half=24, hid_dim=64).to(device)

    def _eval_v4() -> Tuple[Dict[str, Any], float, float]:
        v4.eval()
        worst_err, min_sha = 0.0, 1.0
        sc_map: Dict[Tuple[str, str], float] = {}
        with torch.no_grad():
            w0_ws = _sample_q16(1, v4.d_total, rng, device, scale=8.0)
            for pl in pools:
                xs_b = np.stack([
                    _q15_to_phase_native_seq(pl["state_phase_q15"], c["probe_phase_q15"], pl["obstruction_sig_q15"], rt_torus)[0]
                    for c in pl["candidates"]
                ], axis=0)
                xt = torch.from_numpy(xs_b).to(device=device, dtype=torch.float64)
                util, err, sha = v4.score_utility(w0_ws.expand(xt.shape[0], -1).clone(), xt)
                worst_err = max(worst_err, err)
                min_sha = min(min_sha, sha)
                for cand, sc in zip(pl["candidates"], util.detach().cpu().tolist()):
                    sc_map[(pl["pool_id"], cand["probe_text"])] = float(sc)
        res_p, _ = _eval_prospective_pools(pools, lambda p, c: sc_map[(p["pool_id"], c["probe_text"])])
        return res_p, worst_err, min_sha

    cold_v4, _, _ = _eval_v4()
    # Matched lr & weight_decay=2e-4 to Real-MLP baseline; keep Paeth shared_m gently anchored at lr=1e-3
    opt_v4 = torch.optim.AdamW(
        [
            {"params": [v4.core.block.shared_m], "lr": 1e-3, "weight_decay": 2e-4},
            {
                "params": [p for n, p in v4.named_parameters() if "shared_m" not in n],
                "lr": 6e-3,
                "weight_decay": 2e-4,
            },
        ]
    )
    sch_v4 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_v4, T_max=epochs, eta_min=2e-4)
    ts0 = time.perf_counter()
    v4.train()
    bs = 32 if len(tr_idx) <= 200 else 64
    for _ in range(epochs):
        p_ep = tr_idx[torch.randperm(len(tr_idx), device=device)]
        for s in range(0, len(p_ep), bs):
            bi = p_ep[s : s + bs]
            opt_v4.zero_grad()
            w0 = _sample_q16(len(bi), v4.d_total, rng, device, scale=4.0)
            out = v4.forward_speculative(w0, x_seq[bi], run_uncompute=True)
            loss = (
                F.mse_loss(out["pred_eg"], y_eg[bi])
                + F.mse_loss(out["pred_dd"], y_dd[bi])
                + F.binary_cross_entropy_with_logits(out["wall_logit"], y_wl[bi])
                + 0.25 * v4.core.block.orthogonality_loss(x_seq[bi[:1], 0, :])
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(v4.parameters(), 2.0)
            opt_v4.step()
        sch_v4.step()
    v4_sec = round(time.perf_counter() - ts0, 2)
    sleep_v4, v4_err, v4_sha = _eval_v4()

    return {
        "n_real_records": n_tot,
        "n_unseen_pools": len(pools),
        "eigen_buddy_v4": {
            "params": v4.count_params(),
            "cold_top1": cold_v4["top1_hit_rate"],
            "sleep_top1": sleep_v4["top1_hit_rate"],
            "ndcg_at_3": sleep_v4["ndcg_at_3"],
            "by_domain_top1": sleep_v4["by_domain_top1"],
            "rollback_max_err": v4_err,
            "rollback_sha256": v4_sha,
            "joint_exact_rollback_top1": sleep_v4["top1_hit_rate"] if v4_err == 0.0 else 0.0,
            "train_sec": v4_sec,
        },
        "baselines": {
            "random_top1": res_rand["top1_hit_rate"],
            "torus_sim_top1": res_torus["top1_hit_rate"],
            "linear_ridge_top1": res_ridge["top1_hit_rate"],
            "linear_ridge_by_domain": res_ridge["by_domain_top1"],
            "matched_real_mlp_params": sum(p.numel() for p in mlp.parameters()),
            "matched_real_mlp_raw_top1": res_mlp["top1_hit_rate"],
            "matched_real_mlp_by_domain": res_mlp["by_domain_top1"],
            "matched_real_mlp_joint_rollback_top1": 0.0,
        },
    }


# ---------------------------------------------------------------------------
# Wave 70B: Phase-Native CKR v2 (Fixing Wave 63/69B's 16.7% blind_arithmetic!)
# ---------------------------------------------------------------------------

def _run_wave70b_phase_native_ckr_v2(device: torch.device, scratch: Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rt = CkrV2Runtime(scratch / "w70b_ckr")
    try:
        # Install generic PhaseNativeTorusWrapper (strips _mod4/_mod3 hints, encodes raw ints on 16 generic bases!)
        rt.torus_plugin = PhaseNativeTorusWrapper(rt.torus_plugin)
        run_workload1_repos(rt, scratch / "w70b_repos")
        run_workload2_blind_laws(rt)
        rt.t5_bank.frozen = True
        w63_pools = build_wave63_unseen_probe_pools(rt, scratch / "w70b_w63")
        real_records = [r for r in rt.exp_logger.records if r.verified]

        suite = _fit_and_eval_radar_suite(real_records, w63_pools, rt.torus_plugin, device, seed=7002, epochs=95)
        v4 = suite["eigen_buddy_v4"]
        arith_v4 = v4["by_domain_top1"].get("blind_arithmetic", 0.0)
        arith_ridge = suite["baselines"]["linear_ridge_by_domain"].get("blind_arithmetic", 0.0)
        passed = bool(
            v4["rollback_max_err"] == 0.0
            and v4["rollback_sha256"] == 1.0
            and v4["sleep_top1"] >= 0.85
            and arith_v4 >= 0.75
            and v4["sleep_top1"] >= 0.6875 + 0.15
        )
        return {
            "passed": passed,
            "wave69b_text_hashed_v4_was": {"overall_top1": 0.6875, "blind_arithmetic_top1": 0.1667},
            "mod4_mod3_hints_stripped": True,
            "generic_bases_used": list(GENERIC_PHASE_BASES),
            "multiples_of_12_omitted": True,
            **suite,
            "arith_gain_vs_wave69b_pp": round((arith_v4 - 0.1667) * 100.0, 2),
            "arith_gain_vs_linear_ridge_pp": round((arith_v4 - arith_ridge) * 100.0, 2),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# Wave 70C: REAL Unmodified Lab .py Files Multi-Step Defect Triage via CKR v2!
# ---------------------------------------------------------------------------

def _discover_real_lab_py_files() -> List[Path]:
    """Select 16 real unmodified Python source files strictly inside THOUGHT/LAB/."""
    candidates = (
        sorted((LAB_ROOT / "EIGEN_HOLO" / "eigen_buddy" / "core").glob("*.py"))
        + sorted((LAB_ROOT / "EIGEN_HOLO" / "eigen_buddy" / "alignment" / "tests").glob("test_core_*.py"))
        + sorted((LAB_ROOT / "CAT_CAS" / "tools").glob("*.py"))
    )
    valid: List[Path] = []
    seen = set()
    for p in candidates:
        if p.name == "__init__.py" or p.resolve() in seen:
            continue
        try:
            src = p.read_text(encoding="utf-8")
            tree = ast.parse(src)
            defs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
            imps = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
            if len(defs) >= 2 and len(imps) >= 1 and 40 <= len(src.splitlines()) <= 900:
                valid.append(p)
                seen.add(p.resolve())
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        if len(valid) >= 16:
            break
    assert len(valid) == 16, f"Expected 16 real Lab .py files, found {len(valid)}"
    return valid


def _inject_real_ast_defect(src: str, defect_kind: str) -> Tuple[str, str, str]:
    """Inject one real AST-verifiable defect into a scratch copy of a real Lab .py file.

    Returns `(mutated_src, surface_symptom, target_symbol)`.
    """
    tree = ast.parse(src)
    lines = src.splitlines()
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not funcs:
        funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    fn = funcs[0]
    fn_name = fn.name

    if defect_kind == "broken_import":
        mut = "import _nonexistent_lab_module_xyz\n" + src
        return mut, f"ModuleNotFoundError: No module named '_nonexistent_lab_module_xyz' during import of {fn_name}", "_nonexistent_lab_module_xyz"
    if defect_kind == "missing_return":
        # Append a real shadow function missing return statement
        mut = src + f"\n\ndef _audit_probe_{fn_name}(x):\n    y = x + 1\n"
        return mut, f"TypeError: NoneType returned unexpectedly by _audit_probe_{fn_name} in {fn_name} pipeline", f"_audit_probe_{fn_name}"
    if defect_kind == "const_threshold_flip":
        mut = f"_LAB_GUARD_LIMIT = -999999\n" + src
        return mut, f"AssertionError: negative threshold guard tripped while validating {fn_name}", "_LAB_GUARD_LIMIT"
    # defect_kind == "syntax_paren_drop"
    mut = src + f"\n\ndef _broken_sig_{fn_name}(a, b:\n    return a + b\n"
    return mut, f"SyntaxError: invalid parameter syntax near {fn_name}", f"_broken_sig_{fn_name}"


def _run_real_ast_probe(scratch_file: Path, probe_kind: str) -> Tuple[bool, str]:
    """Execute a genuine read-only AST/import/guard inspection against a real scratch .py file."""
    src = scratch_file.read_text(encoding="utf-8")
    if probe_kind == "probe_syntax_ast":
        try:
            ast.parse(src)
            return False, "ast_parse_clean"
        except SyntaxError as exc:
            return True, f"syntax_error_line_{exc.lineno}"
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False, "cannot_parse_ast"

    if probe_kind == "probe_imports_audit":
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("_nonexistent_"):
                        return True, f"broken_import:{alias.name}"
        return False, "imports_clean"
    if probe_kind == "probe_return_audit":
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("_audit_probe_"):
                has_ret = any(isinstance(sub, ast.Return) and sub.value is not None for sub in ast.walk(node))
                if not has_ret:
                    return True, f"missing_return:{node.name}"
        return False, "returns_clean"
    if probe_kind == "probe_const_guard_audit":
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "_LAB_GUARD_LIMIT":
                        if isinstance(node.value, ast.UnaryOp) and isinstance(node.value.op, ast.USub):
                            return True, "negative_guard_const:_LAB_GUARD_LIMIT"
        return False, "consts_clean"
    return False, "unknown_probe"


def _run_wave70c_real_lab_repo_traces(device: torch.device, scratch: Path) -> Dict[str, Any]:
    """Wave 70C: Real unmodified Lab .py files (10 dev vs 6 strictly unseen held-out) via CKR v2 + HoloDriveV4."""
    t0 = time.perf_counter()
    all_files = _discover_real_lab_py_files()
    dev_files = all_files[:10]
    test_files = all_files[10:]
    assert set(dev_files).isdisjoint(set(test_files))

    defect_kinds = ("broken_import", "missing_return", "const_threshold_flip", "syntax_paren_drop")
    probe_kinds = ("probe_imports_audit", "probe_return_audit", "probe_const_guard_audit", "probe_syntax_ast")

    rt = CkrV2Runtime(scratch / "w70c_ckr")
    try:
        rt.torus_plugin = PhaseNativeTorusWrapper(rt.torus_plugin)
        hyps = [
            {"hyp_id": 0, "alive": True, "action_id": 0, "prior_prob": 0.5,
             "action_log2p": -0.3, "runnerup_log2p": -2.4, "action_probs": [0.92, 0.08]},
            {"hyp_id": 1, "alive": True, "action_id": 1, "prior_prob": 0.5,
             "action_log2p": -0.3, "runnerup_log2p": -2.4, "action_probs": [0.08, 0.92]},
        ]

        # 1. Harvest REAL verified CkrExperienceRecords strictly from the 10 DEV real Lab .py files!
        dev_dir = scratch / "w70c_dev_scratch"
        dev_dir.mkdir(parents=True, exist_ok=True)
        for f_idx, src_path in enumerate(dev_files):
            orig_src = src_path.read_text(encoding="utf-8")
            for d_idx, dk in enumerate(defect_kinds):
                mut_src, symptom, sym = _inject_real_ast_defect(orig_src, dk)
                sf = dev_dir / f"dev_{f_idx:02d}_{d_idx}_{src_path.name}"
                sf.write_text(mut_src, encoding="utf-8")
                # Index the scratch file into a real .holo v4 drive and query top page!
                drv_dir = dev_dir / f"drv_{f_idx:02d}_{d_idx}"
                drv_dir.mkdir(parents=True, exist_ok=True)
                (drv_dir / src_path.name).write_text(mut_src, encoding="utf-8")
                drv, _ = hv4.HoloDriveV4.from_directory(
                    drv_dir, dev_dir / f"dev_{f_idx:02d}_{d_idx}.holo", tenant_id=1,
                    master_nonce=f"W70C_DEV_{f_idx:02d}_{d_idx:02d}!".encode("ascii")[:16],
                    plugin=rt.torus_plugin._inner,
                )
                hits = drv.query(symptom, top_k=1, mode="hybrid")
                top_snip = hits[0]["text"][:120] if hits else ""
                drv.close()

                state_txt = f"file={src_path.name} symptom={symptom} top_page={top_snip}"
                for p_idx, pk in enumerate(probe_kinds):
                    found, detail = _run_real_ast_probe(sf, pk)
                    sup = [1.0, 0.0] if found else [0.0, 0.0]
                    con = [0.0, 1.0] if found else [0.0, 0.0]
                    rt.score_live_probe(
                        episode_id=f"w70c_dev_{f_idx:02d}_{d_idx}",
                        step=p_idx,
                        wave_tag="wave70c_dev_real_repos",
                        domain="real_lab_repo_triage",
                        state_text=state_txt,
                        probe_text=f"ast_diag:{pk}:target={src_path.stem}",
                        hyps=hyps,
                        n_actions=2,
                        page_id=p_idx,
                        support_scores=sup,
                        contradict_scores=con,
                        w1_desc=f"defect_confirmed_{src_path.stem}",
                        w2_desc=f"defect_absent_{src_path.stem}",
                        verified=True,
                        log_experience=True,
                    )

        dev_records = [r for r in rt.exp_logger.records if r.verified]

        # 2. Build 24 strictly UNSEEN held-out triage pools from the 6 UNSEEN real Lab .py files!
        test_dir = scratch / "w70c_test_scratch"
        test_dir.mkdir(parents=True, exist_ok=True)
        test_pools: List[Dict[str, Any]] = []
        for f_idx, src_path in enumerate(test_files):
            orig_src = src_path.read_text(encoding="utf-8")
            for d_idx, dk in enumerate(defect_kinds):
                mut_src, symptom, _ = _inject_real_ast_defect(orig_src, dk)
                sf = test_dir / f"test_{f_idx:02d}_{d_idx}_{src_path.name}"
                sf.write_text(mut_src, encoding="utf-8")
                drv_dir = test_dir / f"drv_{f_idx:02d}_{d_idx}"
                drv_dir.mkdir(parents=True, exist_ok=True)
                (drv_dir / src_path.name).write_text(mut_src, encoding="utf-8")
                drv, _ = hv4.HoloDriveV4.from_directory(
                    drv_dir, test_dir / f"test_{f_idx:02d}_{d_idx}.holo", tenant_id=1,
                    master_nonce=f"W70C_TST_{f_idx:02d}_{d_idx:02d}!".encode("ascii")[:16],
                    plugin=rt.torus_plugin._inner,
                )
                hits = drv.query(symptom, top_k=1, mode="hybrid")
                top_snip = hits[0]["text"][:120] if hits else ""
                drv.close()

                state_txt = f"file={src_path.name} symptom={symptom} top_page={top_snip}"
                st_q15 = rt.torus_plugin.encode_text(state_txt)
                obs_sig = rt.obstruction_sig_from_texts(f"defect_confirmed_{src_path.stem}", f"defect_absent_{src_path.stem}")
                cands = []
                for pk in probe_kinds:
                    found, _ = _run_real_ast_probe(sf, pk)
                    p_txt = f"ast_diag:{pk}:target={src_path.stem}"
                    cands.append({
                        "probe_text": p_txt,
                        "probe_phase_q15": rt.torus_plugin.encode_text(p_txt),
                        "is_good": bool(found),
                        "true_u": 1.40 if found else -0.50,
                    })
                assert sum(1 for c in cands if c["is_good"]) == 1, f"Expected exactly 1 resolving probe for {dk} on {src_path.name}"
                test_pools.append({
                    "pool_id": f"w70c_test_{src_path.stem}_{dk}",
                    "domain": "real_lab_repo_triage",
                    "state_phase_q15": st_q15,
                    "obstruction_sig_q15": obs_sig,
                    "candidates": cands,
                })

        suite = _fit_and_eval_radar_suite(dev_records, test_pools, rt.torus_plugin, device, seed=7003, epochs=110)
        v4 = suite["eigen_buddy_v4"]
        passed = bool(
            v4["rollback_max_err"] == 0.0
            and v4["rollback_sha256"] == 1.0
            and v4["sleep_top1"] >= 0.85
            and v4["sleep_top1"] >= suite["baselines"]["random_top1"] + 0.40
            and v4["sleep_top1"] >= v4["cold_top1"] + 0.30
        )
        return {
            "passed": passed,
            "n_dev_real_files": len(dev_files),
            "n_unseen_test_real_files": len(test_files),
            "dev_file_names": [p.name for p in dev_files],
            "unseen_test_file_names": [p.name for p in test_files],
            **suite,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    finally:
        rt.close()


def main() -> int:
    t0 = time.perf_counter()
    dev, dev_meta = select_safe_device(prefer="auto", reserve_vram_mib=1536, max_vram_fraction=0.60)
    print(f"[Wave 70B+70C] device={dev} meta={dev_meta}", flush=True)

    with tempfile.TemporaryDirectory(prefix="w70bc_") as td:
        scratch = Path(td)
        print("[Wave 70B] Phase-Native CKR v2 (stripping _mod4/_mod3 hints, 16 generic bases omitting mults of 12)...", flush=True)
        w70b = _run_wave70b_phase_native_ckr_v2(dev, scratch)
        v4b = w70b["eigen_buddy_v4"]
        bb = w70b["baselines"]
        print(
            f"  -> 70B passed={w70b['passed']} | V4={v4b['sleep_top1']:.4f} (by_dom={v4b['by_domain_top1']}, err={v4b['rollback_max_err']}) "
            f"vs Ridge={bb['linear_ridge_top1']:.4f} (arith={bb['linear_ridge_by_domain'].get('blind_arithmetic', 0.0):.4f}), "
            f"MLP={bb['matched_real_mlp_raw_top1']:.4f} (joint=0.0), Rand={bb['random_top1']:.4f} ({w70b['elapsed_sec']}s)",
            flush=True,
        )

        print("[Wave 70C] Real Unmodified Lab .py Files Multi-Step Defect Triage (10 dev vs 6 strictly unseen files)...", flush=True)
        w70c = _run_wave70c_real_lab_repo_traces(dev, scratch)
        v4c = w70c["eigen_buddy_v4"]
        bc = w70c["baselines"]
        print(
            f"  -> 70C passed={w70c['passed']} | V4={v4c['sleep_top1']:.4f} (cold={v4c['cold_top1']:.4f}, err={v4c['rollback_max_err']}) "
            f"vs Ridge={bc['linear_ridge_top1']:.4f}, MLP={bc['matched_real_mlp_raw_top1']:.4f} (joint=0.0), "
            f"TorusSim={bc['torus_sim_top1']:.4f}, Rand={bc['random_top1']:.4f} ({w70c['elapsed_sec']}s)",
            flush=True,
        )

    all_passed = bool(w70b["passed"] and w70c["passed"])
    out = {
        "wave": "wave70bc_phase_ckr_v2_and_real_repos",
        "research_gate": "diagnostic phase-native CKR v2 arithmetic fix and real Lab .py defect-triage verification; no Wall-2 crossing claimed",
        "device_meta": dev_meta,
        "all_passed": all_passed,
        "wave70b_phase_native_ckr_v2": w70b,
        "wave70c_real_lab_repo_triage": w70c,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = THIS_DIR / "wave70bc_phase_ckr_v2_and_real_repos_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[Wave 70B+70C] DONE all_passed={all_passed} total={out['total_elapsed_sec']}s -> {out_path.name}", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
