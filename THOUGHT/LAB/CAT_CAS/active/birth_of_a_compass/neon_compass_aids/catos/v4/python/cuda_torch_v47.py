#!/usr/bin/env python3
"""cuda_torch_v47.py - CatOS v4.7 Isolated Desktop-Safe RTX 3060 CUDA PyTorch Runtime & Bridge.

Bridges the clean governance `.venv-linux` (CPU PyTorch) seamlessly to the isolated,
gitignored Lab GPU venv (`THOUGHT/LAB/CAT_CAS/storage/venv_gpu`, PyTorch 2.11+cu128)
while enforcing `FairShareGovernorV4` (`--gear auto` 1/N fair-share + >= 1,536 MiB
desktop display VRAM reserve + `torch.cuda.set_per_process_memory_fraction()` + GPU turn lock).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

V4_DIR = Path(__file__).resolve().parents[1]
LAB_ROOT = V4_DIR.parents[5]
REPO_ROOT = V4_DIR.parents[7]
GPU_VENV_PY = LAB_ROOT / "CAT_CAS" / "storage" / "venv_gpu" / "bin" / "python"

for _p in (str(V4_DIR / "python"), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from resource_gears_v4 import DISPLAY_RESERVE_MIB, FairShareGovernorV4, probe_cuda_vram  # noqa: E402


def gpu_venv_available() -> bool:
    return GPU_VENV_PY.is_file() and os.access(str(GPU_VENV_PY), os.X_OK)


def configure_torch_cuda_fair_share(
    gear: str = "auto",
    registry_path: Optional[Path] = None,
) -> Tuple[FairShareGovernorV4, Dict[str, Any]]:
    """Register with FairShareGovernorV4 and enforce hard per-process CUDA VRAM cap."""
    import torch

    gov = FairShareGovernorV4(gear=gear, registry_path=registry_path)
    info = gov.rebalance()
    cfg = gov.last_cfg

    vram_probe = probe_cuda_vram()
    total_mib = max(1, int(vram_probe.get("total_mib", 0)))
    free_mib = int(vram_probe.get("free_mib", 0))
    cuda_ok = bool(cfg.gpu_enabled and torch.cuda.is_available() and cfg.gpu_vram_cap_mib >= 256)

    frac = 0.0
    device = "cpu"
    if cuda_ok:
        # Leave >= DISPLAY_RESERVE_MIB free for the desktop compositor and obey 1/N peer share!
        safe_cap_mib = min(cfg.gpu_vram_cap_mib, max(0, free_mib - DISPLAY_RESERVE_MIB))
        if safe_cap_mib >= 256:
            frac = max(0.05, min(0.82, float(safe_cap_mib) / float(total_mib)))
            torch.cuda.set_per_process_memory_fraction(frac, device=0)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            device = "cuda:0"
        else:
            cuda_ok = False

    meta = {
        "python": sys.executable,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": device,
        "device_name": torch.cuda.get_device_name(0) if cuda_ok else "cpu",
        "gear": cfg.name,
        "active_peers": int(info.get("active_peers", 1)),
        "granted_vram_mib": int(cfg.gpu_vram_cap_mib),
        "total_vram_mib": total_mib,
        "free_vram_before_mib": free_mib,
        "memory_fraction_cap": round(frac, 4),
        "desktop_reserve_mib": DISPLAY_RESERVE_MIB,
    }
    return gov, meta


def run_cuda_torch_benchmark(
    gear: str = "auto",
    force_cpu: bool = False,
) -> Dict[str, Any]:
    """Live benchmark on dense Transformer (d=256, L=128) + O(1)-RAM reversible depth (T=128, d=128)."""
    import torch
    import torch.nn as nn

    from unbounded_depth_v4 import (
        ReversibleComplexLayerV3,
        reversible_depth_apply,
        standard_depth_apply,
    )

    torch.manual_seed(4707)
    gov, meta = configure_torch_cuda_fair_share(gear="eco" if force_cpu else gear)
    try:
        use_cuda = (not force_cpu) and (meta["device"] == "cuda:0")
        dev = torch.device("cuda:0" if use_cuda else "cpu")
        if not use_cuda:
            torch.set_num_threads(min(8, max(1, gov.last_cfg.cpu_threads)))

        def _sync() -> None:
            if use_cuda:
                torch.cuda.synchronize(dev)

        with gov.gpu_turn():
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(dev)

            # --------------------------------------------------------------
            # Bench 1: Dense 4-Layer Transformer (d=256, L=128, B=32) Train Steps
            # --------------------------------------------------------------
            d_model, seq_len, batch_sz, n_steps = 256, 128, 32, 12
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=8, dim_feedforward=1024, dropout=0.0,
                batch_first=True, norm_first=True,
            )
            tf_model = nn.TransformerEncoder(enc_layer, num_layers=4, enable_nested_tensor=False).to(dev)
            tf_head = nn.Linear(d_model, 120).to(dev)
            opt = torch.optim.AdamW(list(tf_model.parameters()) + list(tf_head.parameters()), lr=1e-3)
            x_in = torch.randn(batch_sz, seq_len, d_model, device=dev)
            y_tgt = torch.randint(0, 120, (batch_sz,), device=dev)

            # 2 warmup steps
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                out = tf_head(tf_model(x_in).mean(dim=1))
                loss = nn.functional.cross_entropy(out, y_tgt)
                loss.backward()
                opt.step()
            _sync()

            t0 = time.perf_counter()
            for _ in range(n_steps):
                opt.zero_grad(set_to_none=True)
                out = tf_head(tf_model(x_in).mean(dim=1))
                loss = nn.functional.cross_entropy(out, y_tgt)
                loss.backward()
                opt.step()
            _sync()
            tf_ms = (time.perf_counter() - t0) * 1000.0
            tf_ms_per_step = tf_ms / n_steps
            tf_final_loss = float(loss.item())

            del tf_model, tf_head, opt, x_in, y_tgt
            if use_cuda:
                tf_peak_mib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            else:
                tf_peak_mib = 0.0

            # --------------------------------------------------------------
            # Bench 2: True O(1)-RAM EigenBuddyV3 ReversibleComplexLayerV3 (d=64, T=32 vs T=128)
            # --------------------------------------------------------------
            o1_metrics: Dict[str, Any] = {}
            for depth_t in (32, 128):
                layer = ReversibleComplexLayerV3(d=64, heads=4, rounds=1, geo_init=True, use_cayley=False).to(dev)
                z_base = torch.complex(
                    torch.randn(32, 16, 64, device=dev),
                    torch.randn(32, 16, 64, device=dev),
                )
                # Warmup
                zw = z_base.clone().requires_grad_(True)
                yw = reversible_depth_apply(zw, layer, n_steps=depth_t, quant_scale=0.0)
                (yw.real.pow(2) + yw.imag.pow(2)).mean().backward()
                _sync()
                if use_cuda:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(dev)

                t1 = time.perf_counter()
                for _ in range(3):
                    layer.zero_grad(set_to_none=True)
                    z0 = z_base.clone().requires_grad_(True)
                    y_o = reversible_depth_apply(z0, layer, n_steps=depth_t, quant_scale=0.0)
                    (y_o.real.pow(2) + y_o.imag.pow(2)).mean().backward()
                _sync()
                o1_ms = ((time.perf_counter() - t1) * 1000.0) / 3.0
                o1_peak = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0) if use_cuda else 0.0

                # Standard O(T) comparison
                if use_cuda:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(dev)
                layer.zero_grad(set_to_none=True)
                z_s = z_base.clone().requires_grad_(True)
                y_std = standard_depth_apply(z_s, layer, n_steps=depth_t, quant_scale=0.0)
                (y_std.real.pow(2) + y_std.imag.pow(2)).mean().backward()
                _sync()
                std_peak = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0) if use_cuda else 0.0

                o1_metrics[f"T_{depth_t}"] = {
                    "o1_step_ms": round(o1_ms, 2),
                    "o1_peak_vram_mib": round(o1_peak, 2),
                    "std_peak_vram_mib": round(std_peak, 2),
                    "vram_savings_x": round(std_peak / max(1e-6, o1_peak), 2) if use_cuda else 0.0,
                }
                del layer, z_base, zw, yw, z0, y_o, z_s, y_std
                if use_cuda:
                    torch.cuda.empty_cache()

        vram_after = probe_cuda_vram()
        return {
            "meta": meta,
            "transformer_d256_L128": {
                "steps": n_steps,
                "total_ms": round(tf_ms, 2),
                "ms_per_step": round(tf_ms_per_step, 2),
                "final_loss": round(tf_final_loss, 4),
                "peak_vram_mib": round(tf_peak_mib, 2),
            },
            "reversible_o1_d128": o1_metrics,
            "free_vram_after_mib": int(vram_after.get("free_mib", 0)),
            "desktop_reserve_respected": (
                (not use_cuda)
                or (tf_peak_mib <= float(meta["granted_vram_mib"]) and int(vram_after.get("free_mib", 0)) >= DISPLAY_RESERVE_MIB)
            ),
        }
    finally:
        gov.release()


def dispatch_to_gpu_venv(
    script_path: Path,
    extra_args: Optional[List[str]] = None,
    timeout_s: int = 180,
) -> Dict[str, Any]:
    """Seamless bridge: launch a Python script inside the isolated RTX 3060 CUDA venv and parse JSON."""
    if not gpu_venv_available():
        raise RuntimeError(f"Isolated CUDA PyTorch venv not found at {GPU_VENV_PY}")
    cmd = [str(GPU_VENV_PY), "-B", "-O", str(script_path)] + list(extra_args or [])
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "4")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=env, check=True)
    return json.loads(proc.stdout.strip())


def run_paired_cpu_vs_cuda_benchmark(gear: str = "auto") -> Dict[str, Any]:
    """Run the exact same Transformer + O(1)-RAM benchmark on CPU (.venv-linux) vs RTX 3060 (venv_gpu)."""
    cpu_res = run_cuda_torch_benchmark(gear=gear, force_cpu=True)
    if not gpu_venv_available():
        return {"cpu": cpu_res, "cuda": None, "gpu_venv_available": False}

    cuda_res = dispatch_to_gpu_venv(Path(__file__).resolve(), ["--benchmark", "--gear", gear])
    tf_cpu_ms = float(cpu_res["transformer_d256_L128"]["ms_per_step"])
    tf_gpu_ms = float(cuda_res["transformer_d256_L128"]["ms_per_step"])
    o1_cpu_ms = float(cpu_res["reversible_o1_d128"]["T_128"]["o1_step_ms"])
    o1_gpu_ms = float(cuda_res["reversible_o1_d128"]["T_128"]["o1_step_ms"])

    return {
        "gpu_venv_available": True,
        "gpu_venv_python": str(GPU_VENV_PY),
        "cpu": cpu_res,
        "cuda": cuda_res,
        "speedups": {
            "transformer_d256_L128_x": round(tf_cpu_ms / max(1e-6, tf_gpu_ms), 2),
            "reversible_o1_d128_T128_x": round(o1_cpu_ms / max(1e-6, o1_gpu_ms), 2),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="CatOS v4.7 Isolated RTX 3060 CUDA PyTorch Runtime")
    ap.add_argument("--benchmark", action="store_true", help="Run single-runtime Transformer + O(1) benchmark")
    ap.add_argument("--paired", action="store_true", help="Run paired CPU vs isolated CUDA PyTorch benchmark")
    ap.add_argument("--cpu", action="store_true", help="Force CPU execution")
    ap.add_argument("--gear", default="auto", help="CatOS resource gear (default: auto)")
    args = ap.parse_args()

    if args.paired:
        out = run_paired_cpu_vs_cuda_benchmark(gear=args.gear)
    else:
        out = run_cuda_torch_benchmark(gear=args.gear, force_cpu=args.cpu)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
