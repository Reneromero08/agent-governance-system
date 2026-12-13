"""Shared local inputs, frames and residual-stage math for the B7/B8 probes."""
import argparse
from importlib import import_module
import os
from pathlib import Path
import sys

import torch

WEIGHTS = Path(__file__).resolve().parents[2]
_lab = str(WEIGHTS.parents[2])
sys.path.insert(0, _lab)
try:
    from _lib import env_paths
    from EIGEN_HOLO.low_rank import truncated_svd
finally:
    sys.path.remove(_lab)

EPS = 1e-5
STAGES = ("mix", "mlp")
# Extract at the end of layer 3. Test both stages of layers 4 through 7.
EXTRACTION = 7
WINDOW = range(EXTRACTION + 1, 16)


def check_donors(lines):
    if len(lines) < 2 or any(line == lines[i - 1] for i, line in enumerate(lines)):
        raise ValueError("A cyclic control needs at least two prompts with distinct neighbors")


def has_student_factors(orig, holo, layers):
    """The engine silently uses exact weights when a flat factor pair is absent."""
    for layer in range(layers):
        prefix = f"model.language_model.layers.{layer}."
        mixer = (("self_attn.q_proj", "self_attn.o_proj") if layer % 4 == 3 else
                 ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"))
        for projection in (*mixer, "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            name = prefix + projection + ".weight"
            if name in orig.weight_map and holo.has_factor(name):
                return True
    return False


def _inputs(b8, prompts=0, *, reference=False, paired=True):
    parser = argparse.ArgumentParser()
    root = env_paths.models_dir().expanduser()
    parser.add_argument("--model-dir", type=Path, default=os.environ.get(
        "THOUGHT_QWEN_4B_DIR") or root / "Qwen/Qwen3.5-4B")
    parser.add_argument("--holo", type=Path, default=os.environ.get(
        "THOUGHT_QWEN_4B_HOLO") or WEIGHTS / "output/qwen4b_k256.holo")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--seed", type=int, default=11 if b8 else 7)
    if b8:
        parser.add_argument("--k", type=int, default=32)
        parser.add_argument("--prompts", type=int, default=prompts)
    elif not reference:
        parser.add_argument("--bandwidth", type=int, default=64)
    args = parser.parse_args()
    if b8 and (args.k <= 0 or args.prompts < (2 if paired else 1)):
        parser.error("Use a positive rank and at least two prompts for cross-prompt controls"
                     if paired else "Use a positive rank and prompt count")
    if not b8 and not reference and args.bandwidth < 4:
        parser.error("Bandwidth must provide at least four scalars")
    args.model_dir = args.model_dir.expanduser()
    args.holo = args.holo.expanduser()
    for path in (args.model_dir / "config.json", args.model_dir / "model.safetensors.index.json",
                 args.holo):
        if not path.is_file():
            parser.error(f"Missing local input {path}. Supply --model-dir and --holo.")
    corpus = WEIGHTS / "config" / ("corpus.txt" if b8 else "heldout.txt")
    lines = [s.strip() for s in corpus.read_text().splitlines() if s.strip()]
    if b8:
        lines = lines[:args.prompts]
        if len(lines) < (2 if paired else 1):
            parser.error(f"Too few nonempty prompts in {corpus}")
    else:
        lines += ["The quantum mechanical measurement problem asks", "Mathematics is the language in which nature"]

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    from transformers import AutoTokenizer

    sys.path.insert(0, _lab)
    try:
        engine = import_module("EIGEN_HOLO.holo.weights.pipeline.04_inference.qwen35_holo_engine")
    finally:
        sys.path.remove(_lab)
    orig = engine.load_original(args.model_dir)
    if b8 and (engine.LAYERS < 8 or args.k > engine.HIDDEN):
        parser.error("B8 needs at least eight layers and rank no larger than the hidden width")
    if not b8 and not reference and args.bandwidth // 2 > engine.HIDDEN:
        parser.error("The phase budget exceeds the hidden width")
    holo = engine.load_holo(args.holo)
    if not has_student_factors(orig, holo, WINDOW.stop // 2 if b8 else engine.LAYERS):
        parser.error("No matching flat .U and .SVh projections in the probed layers")
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    opts = dict(device=args.device, verbose=False, num_layers=engine.LAYERS)
    exact = engine.Qwen35HoloEngine(None, orig, exact=True, **opts)
    student = engine.Qwen35HoloEngine(holo, orig, **opts)
    return args, exact, student, tok, lines


def setup_b7(reference=False):
    return _inputs(False, reference=reference)


def setup_b8(default_prompts, *, paired=True):
    args, exact, student, tok, lines = _inputs(True, default_prompts, paired=paired)
    frames = build_frames(exact.original, args.k, WINDOW[-1] // 2)
    if any(frame.shape[1] != args.k for frame in frames):
        raise ValueError("Frame rank exceeds an output projection dimension")
    return args, exact, student, tok, lines, frames


def rms_norm_complex(x, c, w):
    r = torch.sqrt((x.float().square() + c.float().square()).mean(dim=-1, keepdim=True) + EPS)
    wf = w.float()
    return x.float() * (1.0 + wf) / r, c.float() * (1.0 + wf) / r


def rms_norm_real(x, w):
    return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + EPS).to(x.dtype) * (1.0 + w).to(x.dtype)


def b7_carrier(seq, d, device):
    """B7 forms the phase in real arithmetic before the complex exponential."""
    t = torch.arange(seq, device=device).float()
    j = torch.arange(d, device=device).float()
    phase = 2 * torch.pi * (t[:, None] + 1) * (j[None, :] + 1) / (seq * d)
    return torch.exp(1j * phase)


def carrier(seq, d, device):
    """B8 and the B7 reference check form the exponent in complex arithmetic."""
    t = torch.arange(seq, device=device).float()
    j = torch.arange(d, device=device).float()
    return torch.exp(1j * 2 * torch.pi * (t[:, None] + 1) * (j[None, :] + 1) / (seq * d))


def polar(Q):
    u, _, vh = torch.linalg.svd(Q)
    return u @ vh


def build_frames(orig, k, max_l):
    """Order left singular frames by mixer, then MLP, through max_l inclusive."""
    frames = []
    for layer in range(max_l + 1):
        prefix = f"model.language_model.layers.{layer}."
        mixer = prefix + "linear_attn.out_proj.weight"
        if mixer not in orig.weight_map:
            mixer = prefix + "self_attn.o_proj.weight"
        for path in (mixer, prefix + "mlp.down_proj.weight"):
            frames.append(truncated_svd(orig.get(path), k)[0].contiguous())
    return frames


def align_packet(packet, seq):
    """Match prompt lengths by position, repeating the donor's final column."""
    if not packet.shape[1]:
        raise ValueError("Empty donor packet")
    cols = torch.arange(seq, device=packet.device).clamp(max=packet.shape[1] - 1)
    return packet[:, cols]


def _norm_weight(exact, layer, stage, device):
    if stage not in STAGES:
        raise ValueError(f"Unknown residual stage {stage}")
    name = "input_layernorm" if stage == "mix" else "post_attention_layernorm"
    return exact._exact_weight(f"model.language_model.layers.{layer}.{name}.weight").to(device).float()


def _stage(engine, layer, stage, x):
    if stage == "mix":
        return engine._prefill_layer_mixer(layer, x, None).float()
    return engine._mlp(x, layer, None).float()


def stage_forward(exact, student, x, c, l, stage, need_exact=True):
    """Evaluate both engines on the same two rails when the teacher is requested."""
    w = _norm_weight(exact, l, stage, x.device)
    a, b = rms_norm_complex(x, c, w)
    a, b = a.to(x.dtype), b.to(c.dtype)

    def apply(engine):
        return _stage(engine, l, stage, a) + 1j * _stage(engine, l, stage, b)

    y = apply(student)
    if not need_exact:
        return y, None
    return y, y if student is exact else apply(exact)


def readout(exact, x, c=None, *, head=None):
    """The transport convention normalizes the final token by division."""
    w = exact._exact_weight("model.language_model.norm.weight").to(x.device).float()
    last = x[0, -1].float()
    power = last.square()
    if c is not None:
        power = power + c[0, -1].float().square()
    r = torch.sqrt(power.mean(-1, keepdim=True) + EPS)
    return (exact if head is None else head)._lm_head(last * (1.0 + w) / r).float()


def real_logits(exact, x):
    """The real controls use reciprocal RMS and score only the final token."""
    w = exact._exact_weight("model.language_model.norm.weight").to(x.device).float()
    return exact._lm_head(rms_norm_real(x[:, -1:], w))[0, -1].float()


def _real_output(eng, exact, x, layer, stage):
    weight = _norm_weight(exact, layer, stage, x.device)
    return _stage(eng, layer, stage, rms_norm_real(x, weight))


def real_forward(eng, exact, ids, layers):
    x = eng._embed(ids.unsqueeze(0)).float()
    outs, states = [], []
    for layer in layers:
        for stage in STAGES:
            y = _real_output(eng, exact, x, layer, stage)
            x = x + y.to(x.dtype)
            outs.append(y)
            states.append(x.clone())
    return outs, states, x


def real_suffix(exact, x, t):
    """Resume immediately after residual stage t and return the final real state."""
    for i in range(t + 1, 2 * exact.num_layers):
        y = _real_output(exact, exact, x, i // 2, STAGES[i % 2])
        x = x + y.to(x.dtype)
    return x


def dual_outputs(exact, student, ids):
    """Collect both engines' outputs along the student path through layer seven."""
    x = student._embed(ids.unsqueeze(0)).float()
    c = carrier(*x.shape[1:], x.device).unsqueeze(0).imag.clone()
    h, e = [], []
    for t in range(WINDOW.stop):
        y, target = stage_forward(exact, student, x, c, t // 2, STAGES[t % 2])
        h.append(y)
        e.append(target)
        x, c = x + y.real, c + y.imag
    return h, e
