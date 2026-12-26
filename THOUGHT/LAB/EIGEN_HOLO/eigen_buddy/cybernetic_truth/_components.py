"""Shared Qwen experiment setup, phase adapters and scalar torus metrics."""
import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn

from _lib.env_paths import qwen_05b_dir, qwen_05b_holo
from EIGEN_HOLO.low_rank import fold_right, truncated_svd


def experiment_inputs(description, argv=None, *, holo=False):
    """Resolve local inputs and select a device only when an experiment starts."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model-dir", type=Path, help="Local Qwen 0.5B directory (defaults to THOUGHT_QWEN_05B_DIR or the Lab model store)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    if holo:
        parser.add_argument("--holo-path", type=Path, help="Local 0.5B .holo weights")
    args = parser.parse_args(argv)
    args.model_dir = (args.model_dir or qwen_05b_dir()).expanduser().resolve()
    if not (args.model_dir / "config.json").is_file():
        parser.error(f"Missing {args.model_dir / 'config.json'}. Supply a local checkpoint with --model-dir.")
    if holo:
        args.holo_path = (args.holo_path or qwen_05b_holo()).expanduser().resolve()
        if not args.holo_path.is_file():
            parser.error(f"Missing {args.holo_path}. Supply local weights with --holo-path.")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.device = torch.device(args.device)
    return args


def load_model(args):
    """Load one independent teacher or student from the local checkpoint."""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        args.model_dir, local_files_only=True, torch_dtype=torch.bfloat16, device_map=args.device
    )


def load_tokenizer(args):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)


@torch.no_grad()
def projection_modes(linear, rank, *, modes=None):
    """Keep raw FP32 singular vectors for calibration, optionally after cavity selection."""
    u, s, vh = truncated_svd(linear.weight, rank)
    if modes is not None:
        return u[:, modes], s[modes], vh[modes, :]
    return u, s, vh


@torch.no_grad()
def compress_projection(linear, rank, *, modes=None, freeze_bias=False):
    """Freeze the dense BF16 reconstruction and return unscaled FP32 Vh for gating."""
    u, s, vh = projection_modes(linear, rank, modes=modes)
    # Round each factor before the matrix product, as in the calibration experiments.
    left, right = fold_right(u, s, vh, dtype=torch.bfloat16)
    linear.weight = nn.Parameter(left @ right, requires_grad=False)
    if freeze_bias and linear.bias is not None:
        linear.bias.requires_grad_(False)
    return vh


class BottleneckPhaseAdapter(nn.Module):
    """Residual adapter with a zero initial output and an explicit width."""

    def __init__(self, dim, bottleneck):
        super().__init__()
        self.down = nn.Linear(dim, bottleneck, bias=False)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck, dim, bias=False)
        nn.init.normal_(self.down.weight, std=0.01)
        nn.init.zeros_(self.up.weight)

    @torch.no_grad()
    def observe_modes(self, basis, gains):
        """Use the measured directions on both sides of a zero-start adapter.

        The identity gain contributes no residual. Average over teacher
        positions instead of multiplying gains until BF16 under/overflows.
        Only for a new temporal calibration, separate from gradient fitting.
        """
        if basis.shape != self.down.weight.shape or gains.numel() != len(basis):
            raise ValueError("mode dimensions disagree with adapter")
        g = gains.reshape(-1).to(device=self.up.weight.device, dtype=torch.float32)
        if not torch.isfinite(g).all() or not torch.isfinite(basis).all():
            raise ValueError("nonfinite temporal input")
        if not hasattr(self, "_gain_mean"):
            self.register_buffer("_gain_mean", torch.zeros_like(g), persistent=False)
            self._observations = 0
            self.down.weight.copy_(basis)
        elif not torch.equal(self.down.weight, basis.to(self.down.weight)):
            raise ValueError("basis changed within calibration")
        self._observations += 1
        self._gain_mean.add_((g - 1 - self._gain_mean) / self._observations)
        self.up.weight.copy_(self.down.weight.float().T * self._gain_mean)
        if not torch.isfinite(self.up.weight).all():
            raise ArithmeticError("nonfinite temporal factor")

    def forward(self, x):
        return self.up(self.act(self.down(x)))


class PhaseAdapter128(BottleneckPhaseAdapter):
    def __init__(self, dim, bottleneck=128):
        super().__init__(dim, bottleneck)


class PhaseAdapter64(BottleneckPhaseAdapter):
    def __init__(self, dim, bottleneck=64):
        super().__init__(dim, bottleneck)


def _push(buf, limit, h):
    """Return the latest magnitude and circular variance of the rolling window."""
    h = torch.nan_to_num(h, nan=0., posinf=0., neginf=0.)
    buf.append(h)
    if len(buf) > limit:
        buf.pop(0)
    magnitude = h.norm().item()
    # A collapsed state counts as maximal variance, even during warm-up.
    if magnitude < 1e-3:
        return magnitude, 1.0
    if len(buf) < 3:
        return magnitude, 0.5
    obs = torch.stack(buf)
    norms = obs.norm(dim=-1, keepdim=True)
    maximum = norms.max()
    phases = ((norms / maximum) * math.pi).squeeze(-1) if maximum > 1e-9 else torch.zeros(obs.shape[0])
    z = torch.polar(torch.ones_like(phases), phases)
    variance = 1.0 - z.mean().abs().item()
    return magnitude, max(0., min(1., 0.5 if math.isnan(variance) else variance))


class DeviceTorusOracle:
    """Retain the window on the input device and expose the last magnitude as mag."""

    def __init__(self, L=16):
        self.L = L
        self.buf = []
        self.mag = 0.0

    def push(self, h):
        self.mag, variance = _push(self.buf, self.L, h.float())
        return variance


class CpuTorusOracle(DeviceTorusOracle):
    """Move each observation to CPU before computing the benchmark metric."""

    def push(self, h):
        self.mag, variance = _push(self.buf, self.L, h.float().cpu())
        return variance


class TemporalTorusOracle:
    """Temporal calibration reads the last magnitude as total_magnitude."""

    def __init__(self, L=16):
        self.L = L
        self.buf = []
        self.total_magnitude = 0.0

    def push(self, h):
        self.total_magnitude, variance = _push(self.buf, self.L, h.float())
        return variance
