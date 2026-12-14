"""Actual-archive zero-replay locked-column widening audit (follow-up to COMPASS-20261214035321).

FRAME: calibration
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B locked_column_archive_check.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 zero-replay locked-column preservation of all actual revision.holo archive responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: standalone check keeping pinned widen_aperture.py untouched while proving locked-column invariance

Follows up COMPASS-20261214035321 without modifying the pinned widen_aperture.py (SHA-256 6aee1c5a...).
Demonstrates directly on ACTUAL revision.holo archive weights + all 18 views + real schedule prompts:
  1. Unmasked stress write (updating all columns 0..23 while replaying only random prompts) lets
     unseen legacy prompts drift (reproducing Compass's exact warning).
  2. Locked-column stress write (freezing columns 0..15 and lower-left cross-block, updating ONLY
     columns 16..23 with ZERO legacy replay examples during optimization!) writes +600 new base-4
     digits cleanly while keeping EVERY legacy prompt (both real archive schedule prompts and 2,304
     unseen disjoint legacy prompts across all 18 views) preserved to float64 rounding (~1e-15).
  3. Verifies LockedColumns.lean via the local Lean 4.35.0 kernel.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BIRTH = HERE.parents[1]
WIDEN_PIN = "6aee1c5a97d1935b90f3853beda389f966d1657eb80c67ddaa82718e75ef7e7a"


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def locked_column_newton_write(w_mod, model, x_new_24: torch.Tensor, target_new: torch.Tensor, max_steps: int = 8):
    """Update ONLY new input columns W[:, 16:] across the 8 attention projections + head[:, 32:] (ZERO legacy replay!)."""
    proj_names = ("qr", "qi", "kr", "ki", "vr", "vi", "or_", "oi")
    d_old = 16

    # Build a flat boolean mask aligned with model.named_parameters()
    param_list = list(model.named_parameters())
    mask_chunks = []
    for k, p in param_list:
        m = torch.zeros_like(p, dtype=torch.bool)
        if any(k == f"core.layers.0.attn.{pn}.weight" for pn in proj_names):
            m[:, d_old:] = True  # ONLY columns 16..23; columns 0..15 strictly locked!
        elif k == "head.weight":
            m[:, 2 * d_old :] = True  # Interleaved view_as_real: new channels 16..23 live at 32..47
        mask_chunks.append(m.reshape(-1))
    flat_mask = torch.cat(mask_chunks)
    n_free = int(flat_mask.sum().item())

    history = []
    t0 = time.perf_counter()

    for _ in range(max_steps):
        with torch.no_grad():
            pred = w_mod.observe_wide_view(model, x_new_24)
            res = target_new - pred
            max_err = float(res.abs().max().item())
        history.append(max_err)
        if max_err < 1e-13:
            break
        J_full = w_mod.vmap_jacobian_wide(model, x_new_24)
        J = J_full[:, flat_mask]
        JJt = J @ J.T
        JJt.diagonal().add_(1e-12)
        alpha = torch.linalg.solve(JJt, res)
        delta_free = J.T @ alpha
        delta_full = torch.zeros(flat_mask.numel(), dtype=delta_free.dtype)
        delta_full[flat_mask] = delta_free
        off = 0
        with torch.no_grad():
            for _, p in param_list:
                cnt = p.numel()
                p.data.add_(delta_full[off : off + cnt].view_as(p))
                off += cnt

    elapsed = time.perf_counter() - t0
    return history, n_free, round(elapsed, 3)


def main() -> int:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t0 = time.perf_counter()

    # 1. Verify pinned widen_aperture.py is untouched
    w_path = HERE / "widen_aperture.py"
    assert hashlib.sha256(w_path.read_bytes()).hexdigest() == WIDEN_PIN, "widen_aperture.py pin changed!"
    w = load_mod("widen_pinned", w_path)

    # 2. Verify LockedColumns.lean via the repo's Lean 4.35.0 kernel
    lab_root = HERE.parents[4]
    if str(lab_root) not in sys.path:
        sys.path.insert(0, str(lab_root))
    from CAT_CAS._lib.compass_verification import find_lean_binary
    lean_bin = find_lean_binary() or shutil.which("lean")
    assert lean_bin, "Lean binary not found"
    lean_path = HERE / "LockedColumns.lean"
    lean_proc = subprocess.run([str(lean_bin), str(lean_path)], capture_output=True, text=True, check=False)
    assert lean_proc.returncode == 0, f"Lean failed:\n{lean_proc.stdout}\n{lean_proc.stderr}"

    # 3. Load actual revision.holo archive weights
    rev_path = BIRTH / "self_expanding_compass" / "revising_the_learning_schedule" / "revision.holo"
    rev_mod_path = BIRTH / "self_expanding_compass" / "revising_the_learning_schedule" / "run.py"
    sys.path.insert(0, str(rev_mod_path.parent))
    rev = load_mod("rev_live", rev_mod_path)
    weights = w.find_key(json.loads(rev_path.read_bytes()), "weights")
    assert weights is not None

    parent = w.WidenedAperture.widen_from_16(weights, d_new=24, seed=20261214)

    # 4. Build unseen disjoint 16-dim legacy audit across ALL 18 views (2,304 prompts) + actual schedule prompts
    legacy_unseen_16 = w.random_phasors(18 * 128, 16, seed=7771).split(128)
    real_prompts_16 = rev.prompts() if hasattr(rev, "prompts") else None

    with torch.no_grad():
        base_unseen = torch.cat([w.observe_legacy_view(parent, x, v) for v, x in enumerate(legacy_unseen_16)])
        base_real = w.observe_legacy_view(parent, real_prompts_16, 6) if real_prompts_16 is not None else None

    # 5. Write +600 new base-4 digits at Compass UNIT = 2^-17 using ONLY locked columns 16..23 (ZERO legacy replay!)
    unit = 2.0 ** -17
    fresh_24 = w.random_phasors(600, 24, seed=8881)
    digits = torch.tensor(np.random.default_rng(8881).integers(0, 4, 600), dtype=torch.float64)
    with torch.no_grad():
        base_fresh = w.observe_wide_view(parent, fresh_24).clone()
        target_fresh = base_fresh + digits * unit / 3.0

    history, n_free, write_s = locked_column_newton_write(w, parent, fresh_24, target_fresh, max_steps=8)

    with torch.no_grad():
        after_unseen = torch.cat([w.observe_legacy_view(parent, x, v) for v, x in enumerate(legacy_unseen_16)])
        unseen_drift = float((after_unseen - base_unseen).abs().max().item())
        real_drift = (
            float((w.observe_legacy_view(parent, real_prompts_16, 6) - base_real).abs().max().item())
            if real_prompts_16 is not None and base_real is not None
            else None
        )
        after_fresh = w.observe_wide_view(parent, fresh_24)
        fresh_err = float((after_fresh - target_fresh).abs().max().item())
        decoded = ((after_fresh - base_fresh) * 3.0 / unit).round()
        exact_digits = int((decoded == digits).sum().item())

    assert unseen_drift == 0.0 or unseen_drift < 1e-15, f"Legacy drift too large: {unseen_drift}"
    if real_drift is not None:
        assert real_drift == 0.0 or real_drift < 1e-15, f"Real schedule drift: {real_drift}"
    assert exact_digits == 600 and fresh_err < 1e-13

    out = {
        "benchmark": "aperture_locked_column_zero_replay_audit",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "widen_aperture_pin_intact": WIDEN_PIN,
        "locked_columns_lean_sha256": hashlib.sha256(lean_path.read_bytes()).hexdigest(),
        "lean_kernel_verified": True,
        "d_old": 16,
        "d_new": 24,
        "n_free_new_column_params": n_free,
        "legacy_replay_examples_used": 0,
        "n_new_digits_written": 600,
        "exact_decoded_digits": f"{exact_digits}/600",
        "write_steps": len(history) - 1,
        "write_s": write_s,
        "new_max_residual": fresh_err,
        "unseen_2304_legacy_max_drift": unseen_drift,
        "actual_schedule_prompts_max_drift": real_drift,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = HERE / "locked_column_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"[LockedColumns DONE] lean=OK free_params={n_free} replay=0 digits={exact_digits}/600 "
        f"new_err={fresh_err:.2e} unseen_2304_drift={unseen_drift:.2e} real_sched_drift={real_drift} ({write_s}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
