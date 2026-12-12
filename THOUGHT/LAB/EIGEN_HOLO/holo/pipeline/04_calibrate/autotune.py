"""Tune shared LLM projections against an independent, pre-compression teacher.

The teacher is a per-layer .holo file. Only the student and the exported
cassette pass through the wormhole decoder. All model files are local.
"""
import argparse
import gc
import importlib
from pathlib import Path
import sys

import torch
import torch.nn.functional as F


_lab = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, _lab)
try:
    paths = importlib.import_module("CAT_CAS.4_holographic.33_mera_compression._paths")
    decoder = importlib.import_module("CAT_CAS.4_holographic.33_mera_compression.8_modular_decoder")
    patcher = importlib.import_module("CAT_CAS.4_holographic.33_mera_compression.13_patch_model")
    layers = importlib.import_module("CAT_CAS.4_holographic.33_mera_compression._wormhole_loader")
finally:
    sys.path.remove(_lab)


TEXTS = [
    "The quick brown fox jumps over the lazy dog",
    "Artificial intelligence is transforming the world",
    "In the beginning the Universe was created",
    "The meaning of life is to explore and discover",
    "The capital of France is",
    "Mathematics is the language of nature",
    "Science is a way of thinking much more than a body of knowledge",
    "Every great dream begins with a dreamer",
]
PREFIX = "model.language_model.layers"


def _inventory(teacher, groups, shared):
    targets = layers.teacher_layers(teacher)
    expected = {(wt, i) for wt, group in targets.items() for i in group}
    present = {(wt, i) for wt, group in groups.items() for i in layers.layer_ids(group)}
    if not expected or expected != present:
        raise ValueError(f"Independent teacher coverage mismatch. Missing student {sorted(expected-present)}, "
                         f"missing teacher {sorted(present-expected)}")
    for wt, i in expected:
        if wt not in shared or f"{PREFIX}.{i}.{wt}.SVh" not in teacher:
            raise ValueError(f"Missing projection for {wt}.L{i}")
    return expected


def _install_teacher(model, source, expected, device, dtype):
    installed = set()
    for name, module in list(model.named_modules()):
        if not isinstance(module, torch.nn.Linear):
            continue
        parts = name.split(".")
        if "layers" not in parts:
            continue
        pos = parts.index("layers")
        if not parts[pos + 1].isdigit():
            continue
        key = (".".join(parts[pos + 2:]) + ".weight", int(parts[pos + 1]))
        if key not in expected:
            continue
        if key in installed:
            raise ValueError(f"Duplicate teacher target {key}")
        wt, i = key
        base = f"{PREFIX}.{i}.{wt}"
        u, svh = (source[f"{base}.{p}"].to(device=device, dtype=dtype) for p in ("U", "SVh"))
        if (u.shape[0], svh.shape[-1]) != tuple(module.weight.shape):
            raise ValueError(f"Teacher shape mismatch for {base}")
        owner, _, field = name.rpartition(".")
        setattr(model.get_submodule(owner), field, patcher.WormholeLinear(u, svh, module.bias))
        installed.add(key)
    if installed != expected:
        raise ValueError(f"Model missing teacher layers {sorted(expected-installed)}")


def _model(model_dir, dtype):
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(config, dtype=dtype)


def _hidden(model, batch):
    states = model(**batch, output_hidden_states=True, use_cache=False).hidden_states
    if not states or any(t is None for t in states):
        raise ValueError("Missing hidden states")
    return states


def _loss(model, batch, reference):
    states = _hidden(model, batch)
    if len(states) != len(reference) or any(x.shape != y.shape for x, y in zip(states, reference)):
        raise ValueError("Teacher and student hidden states differ in count or shape")
    loss = torch.stack([F.mse_loss(x.float(), y.to(x.device)) for x, y in zip(states, reference)]).mean()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite calibration loss")
    return loss


def _fit(model, batch, reference, projections, shared, epochs, lr):
    # Step float32 master copies even when the deployed model runs in bfloat16.
    params = list(projections.values())
    master = [torch.nn.Parameter(p.detach().float().clone()) for p in params]
    optimizer = torch.optim.Adam(master, lr=lr)
    with torch.no_grad():
        baseline = best = _loss(model, batch, reference).item()
    best_state = {wt: p.detach().cpu().clone() for wt, p in projections.items()}
    best_epoch = 0
    print(f"Baseline MSE {baseline:.8g}")
    for epoch in range(1, epochs + 1):
        model.zero_grad(set_to_none=True)
        loss = _loss(model, batch, reference)
        loss.backward()
        for p, m in zip(params, master):
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise ValueError("Missing or nonfinite projection gradient")
            m.grad = p.grad.float()
        torch.nn.utils.clip_grad_norm_(master, 0.1)
        optimizer.step()
        with torch.no_grad():
            for (wt, p), m in zip(projections.items(), master):
                # Score the representable values, including on a float32 CPU.
                p.copy_(m.to(dtype=shared[wt].dtype))
            candidate = _loss(model, batch, reference).item()
        print(f"Epoch {epoch} MSE {candidate:.8g}")
        if candidate < best:
            best, best_epoch = candidate, epoch
            best_state = {wt: p.detach().cpu().clone() for wt, p in projections.items()}
    return best_state, dict(baseline=baseline, best=best, best_epoch=best_epoch)


def calibrate(model_dir, teacher_path, student_path, output_path, batch, *,
              epochs=5, lr=1e-5, device="cpu"):
    """Fit LLM SVh, retaining the full numbered cassette and all other fields."""
    if epochs < 1 or lr <= 0:
        raise ValueError("Expected positive epochs and learning rate")
    teacher_path, student_path, output_path = map(Path, (teacher_path, student_path, output_path))
    if teacher_path.samefile(student_path):
        raise ValueError("An independent pre-compression teacher is required")
    if output_path.exists():
        raise FileExistsError(output_path)
    device = torch.device(device)
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    batch = {k: v.to(device) for k, v in batch.items()}
    source = torch.load(teacher_path, map_location="cpu", weights_only=True)
    worm = torch.load(student_path, map_location="cpu", weights_only=True)
    groups, shared = layers.parse_groups(worm)
    expected = _inventory(source, groups, shared)
    teacher = _model(model_dir, dtype)
    _install_teacher(teacher, source, expected, device, dtype)
    patcher.load_remaining(teacher, model_dir, device)
    with torch.no_grad():
        reference = [x.float().cpu().clone() for x in _hidden(teacher.eval(), batch)]
    del teacher, source
    gc.collect()

    student = _model(model_dir, dtype)
    student, stats = patcher.patch_model_with_wormhole(student, groups, shared, device, dtype=dtype)
    if stats["patched"] != len(expected):
        raise ValueError("Incomplete student patch coverage")
    patcher.load_remaining(student, model_dir, device)
    student.eval().requires_grad_(False)
    projections = {}
    for module in student.modules():
        if isinstance(module, patcher.WormholeLinear):
            wt, _ = module.wormhole_key
            if projections.setdefault(wt, module.SVh) is not module.SVh:
                raise ValueError(f"Unshared projection for {wt}")
            module.SVh.requires_grad_(True)
    best, report = _fit(student, batch, reference, projections, shared, epochs, lr)
    for wt, value in best.items():
        worm[f"{wt}.SVh"] = value.to(dtype=shared[wt].dtype)
    del student, projections, groups, shared, best, module
    gc.collect()

    # Exclusive creation protects input cassettes and earlier runs. Verify via
    # the public decoder and a fresh model before reporting an exported score.
    with output_path.open("xb") as stream:
        torch.save(worm, stream)
    del worm
    decoded = decoder.decode_module(output_path, "llm", dtype=dtype)
    restored = _model(model_dir, dtype)
    _install_teacher(restored, decoded, expected, device, dtype)
    patcher.load_remaining(restored, model_dir, device)
    with torch.no_grad():
        exported = _loss(restored.eval(), batch, reference).item()
    if not torch.isclose(torch.tensor(exported), torch.tensor(report["best"]), atol=1e-8, rtol=1e-4):
        raise ValueError(f"Reloaded MSE {exported} differs from selected MSE {report['best']}")
    report.update(exported=exported, layers=len(expected))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=paths.CAVITATED_27B)
    parser.add_argument("--student", type=Path, default=paths.LLM_WORMHOLE)
    parser.add_argument("--output", type=Path, default=paths.HOLO_MODELS / "qwen_27b_llm_autotuned_v2.holo")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    batch = tokenizer(TEXTS, return_tensors="pt", padding=True, truncation=True, max_length=48)
    report = calibrate(args.model_dir, args.teacher, args.student, args.output, batch,
                       epochs=args.epochs, lr=args.lr, device=args.device)
    print(f"Verified {report['layers']} layers at epoch {report['best_epoch']}, "
          f"reloaded MSE {report['exported']:.8g} in {args.output}")


if __name__ == "__main__":
    main()
