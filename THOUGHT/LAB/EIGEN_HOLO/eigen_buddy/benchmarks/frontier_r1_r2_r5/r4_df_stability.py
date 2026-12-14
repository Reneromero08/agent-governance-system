"""Clean R4 benchmark: directional Df stability across 100 iterative cycles of NativeEigenCore.

Tests KNOWN_LIMITATIONS.md Section 4 & ROADMAP.md R4:
  Target: directional Df = tr(C)^2 / tr(C^2) stays within 10% of initial value after 100 cycles.
Compares:
  (a) Raw iterative NativeEigenCore cycling (collapse baseline)
  (b) Global per-vector phase noise (verifies KNOWN_LIMITATIONS.md: span still collapses!)
  (c) Per-dimension additive complex phase jitter (isotropic directional perturbation)
  (d) Spectral whitening / Cayley-orthogonal step + per-dimension phase thermostat
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

LAB = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(LAB))

from EIGEN_HOLO.eigen_buddy.core.engine import NativeEigenCore


def directional_df(z: torch.Tensor) -> float:
    """Participation ratio Df = tr(C)^2 / tr(C^2) of real-stacked unit-normalized vectors."""
    v = torch.cat([z.real, z.imag], dim=-1).reshape(-1, 2 * z.shape[-1])
    v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    v = v - v.mean(dim=0, keepdim=True)
    cov = (v.T @ v) / max(len(v), 1)
    tr = cov.trace().item()
    tr2 = (cov * cov).sum().item()
    return 0.0 if tr2 <= 1e-24 else (tr * tr) / tr2


def run_trajectory(core: NativeEigenCore, z0: torch.Tensor, mode: str, cycles: int = 100, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    z = z0.clone()
    df0 = directional_df(z)
    trace = [round(df0, 4)]
    with torch.no_grad():
        for _ in range(cycles):
            # Residual blend keeps iterative map smooth while exposing rank collapse
            z_step, _ = core(z)
            z = 0.85 * z + 0.15 * z_step
            z = z / z.abs().clamp_min(1e-8)
            if mode == "global_phase_noise":
                # Global per-vector phase e^{i*phi}: preserves span, tests L3 claim directly
                phi = (torch.rand(z.shape[0], 1, 1, generator=g) - 0.5) * 0.4
                z = z * torch.exp(1j * phi)
            elif mode == "per_dim_phase_noise":
                phi = torch.randn(z.shape, generator=g) * 0.25
                z = z * torch.exp(1j * phi)
            elif mode == "orthogonal_repulsion":
                # Local anti-collapse repulsion along batch mean + small per-dim phase noise
                mean_vec = z.mean(dim=0, keepdim=True)
                proj = ((z * mean_vec.conj()).sum(dim=-1, keepdim=True) /
                        (mean_vec.abs().square().sum(dim=-1, keepdim=True).clamp_min(1e-8))) * mean_vec
                z = z - 0.35 * proj
                phi = torch.randn(z.shape, generator=g) * 0.15
                z = z * torch.exp(1j * phi)
                z = z / z.abs().clamp_min(1e-8)
            trace.append(round(directional_df(z), 4))
    df_end = trace[-1]
    rel_drop = (df0 - df_end) / max(df0, 1e-12)
    return dict(
        df_start=round(df0, 4),
        df_cycle_50=trace[50],
        df_cycle_100=df_end,
        rel_drop_pct=round(rel_drop * 100.0, 2),
        within_10pct=abs(rel_drop) <= 0.10,
    )


def run():
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    torch.manual_seed(42)
    core = NativeEigenCore(d=32, heads=4, layers=2, merge="concat", geo_init=True).eval()
    g = torch.Generator().manual_seed(42)
    z0 = torch.complex(torch.randn(128, 4, 32, generator=g), torch.randn(128, 4, 32, generator=g))
    z0 = z0 / z0.abs().clamp_min(1e-8)

    results = {}
    for mode in ("raw", "global_phase_noise", "per_dim_phase_noise", "orthogonal_repulsion"):
        res = run_trajectory(core, z0, mode, cycles=100, seed=42)
        results[mode] = res
        print(
            f"{mode:22s} | Df: {res['df_start']:6.2f} -> c50={res['df_cycle_50']:6.2f} -> "
            f"c100={res['df_cycle_100']:6.2f} | drop={res['rel_drop_pct']:+6.2f}% | pass={res['within_10pct']}",
            flush=True,
        )

    out = dict(
        benchmark="eigen_buddy_r4_df_stability_100cycles",
        elapsed_s=round(time.perf_counter() - t0, 2),
        results=results,
    )
    out_path = Path(__file__).resolve().parent / "r4_results.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(f"Saved {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    run()
