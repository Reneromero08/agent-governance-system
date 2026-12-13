"""Shared local Qwen attention probes and factorized inference."""
import argparse
from importlib import import_module
import math
from pathlib import Path
import re

import torch

from _lib.env_paths import qwen_05b_dir


_patcher = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.13_patch_model")
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")


def command(argv, description, run, *, steps=None):
    """Resolve input only after parsing, so discovery and --help need no checkpoint."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model-dir", help="Local Qwen directory containing model.safetensors "
                        "(defaults to THOUGHT_QWEN_05B_DIR or the Lab model store)")
    parser.add_argument("--k", type=int, default=128, help="Maximum initial SVD rank (default 128)")
    if steps is not None:
        parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        parser.add_argument("--max-new-tokens", type=int, default=steps)
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("--k must be positive")
    if steps is not None and args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.model_dir is not None and not args.model_dir.strip():
        parser.error("--model-dir requires a non-empty path")
    args.model_dir = (Path(args.model_dir).expanduser().resolve()
                      if args.model_dir else qwen_05b_dir())
    if not (args.model_dir / "model.safetensors").is_file():
        parser.error(f"Missing {args.model_dir / 'model.safetensors'}. Set --model-dir to a local checkpoint.")
    if steps is not None and not (args.model_dir / "config.json").is_file():
        parser.error(f"Missing {args.model_dir / 'config.json'} for inference")

    from safetensors import SafetensorError
    try:
        return run(args)
    except (OSError, SafetensorError, ValueError) as exc:
        parser.error(str(exc))


def read_projection(reader, key):
    if key not in reader.keys():
        raise ValueError(f"Missing attention projection {key}")
    matrix = reader.get_tensor(key)
    validate_matrix(matrix, key)
    return matrix.float()


def validate_matrix(matrix, key):
    if matrix.ndim != 2 or not matrix.is_floating_point() or 0 in matrix.shape:
        raise ValueError(f"Expected a non-empty floating point matrix for {key}")
    if not torch.isfinite(matrix).all():
        raise ValueError(f"Non-finite values in {key}")


def attention_layers(model_dir, *, first_only=False):
    """Stream the diagnostic matrices on CPU without loading a language model."""
    from safetensors import safe_open

    with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as reader:
        keys = reader.keys()
        layers = sorted({int(match[1]) for key in keys
                         if (match := re.fullmatch(r"model\.layers\.(\d+)\.self_attn\.[qkvo]_proj\.weight", key))})
        if not layers or layers[0] != 0:
            raise ValueError("Missing Qwen attention projections in layer 0")
        for expected, index in enumerate(layers[:1] if first_only else layers):
            if index != expected:
                raise ValueError(f"Missing attention layer {expected}")
            yield index, {name: read_projection(reader, f"model.layers.{index}.self_attn.{name}.weight")
                          for name in PROJECTIONS}


def holo_compress(W, k):
    """Clip the requested rank to the number of singular values."""
    U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
    k = min(k, len(S))
    return U[:, :k], S[:k], Vh[:k], k


def reconstruct(U, S, Vh):
    return (U * S.unsqueeze(0)) @ Vh


def fractal_index(i, max_bits):
    reverse = 0
    for _ in range(max_bits):
        reverse = (reverse << 1) | (i & 1)
        i >>= 1
    return reverse


def fractal_reorder(S, U, Vh):
    """Use bit reversal as a sort key, preserving all modes at every rank."""
    bits = (len(S) - 1).bit_length()
    order = sorted(range(len(S)), key=lambda i: fractal_index(i, bits))
    return S[order], U[:, order], Vh[order]


def cosine_sim_fast(Wo, Wr, n_test=20):
    X = torch.randn(n_test, Wo.shape[1], device=Wo.device)
    Yo, Yr = Wo.float() @ X.T, Wr.float() @ X.T
    return ((Yo * Yr).sum(dim=0) / (Yo.norm(dim=0) * Yr.norm(dim=0) + 1e-9)).mean().item()


def phase_cavity_sieve(U, S, Vh, W_orig, n_test=20, *, similarity=cosine_sim_fast):
    """Greedily remove modes only if the probe cosine stays above 0.99."""
    kept = list(range(len(S)))
    discarded = []
    for i in reversed(range(len(S))):
        keep = [j for j in kept if j != i]
        if not keep:
            break
        candidate = reconstruct(U[:, keep], S[keep], Vh[keep])
        if similarity(W_orig, candidate, n_test) > 0.99:
            kept = keep
            discarded.append(i)
    return kept, sorted(discarded)


class CavitatedHoloLinear(_patcher.WormholeLinear):
    """Keep the checkpoint bias when replacing W by U @ diag(S) @ Vh."""

    def __init__(self, U, S, Vh, bias=None):
        super().__init__(U, S.unsqueeze(1) * Vh, bias)


@torch.no_grad()
def patch_attention(model, rank, *, reorder=False):
    """Change only attention projections on the initialized CPU model."""
    total = retained = 0
    for index, block in enumerate(model.model.layers):
        attention = block.self_attn
        summary = []
        for name in PROJECTIONS:
            projection = getattr(attention, name, None)
            if not isinstance(projection, torch.nn.Linear):
                raise ValueError(f"Missing linear projection at layer {index}: {name}")
            W = projection.weight
            validate_matrix(W, f"layer {index} {name}")
            U, S, Vh, k = holo_compress(W, rank)
            if reorder:
                S, U, Vh = fractal_reorder(S, U, Vh)
            kept, _ = phase_cavity_sieve(U, S, Vh, W)
            selected = U[:, kept], S[kept], Vh[kept]
            sim = cosine_sim_fast(W, reconstruct(*selected))
            setattr(attention, name, CavitatedHoloLinear(*selected, projection.bias))
            summary.append(f"{name[0].upper()}={len(kept)}/{k} sim={sim:.3f}")
            total += k
            retained += len(kept)
        print(f"Layer {index:>2}: {' '.join(summary)}", flush=True)
    if not total:
        raise ValueError("No attention layers found")
    print(f"Total: kept {retained}/{total} modes ({100 * retained / total:.0f}%)")
    return retained, total


@torch.no_grad()
def run_inference(args, *, reorder=False):
    """Load the original checkpoint once, retaining embeddings, norms, MLPs and biases."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    model, _ = _patcher.load_local_model(args.model_dir, variant="original", device="cpu")
    patch_attention(model, args.k, reorder=reorder)
    model.to(device=args.device, dtype=torch.bfloat16).eval()

    def hidden(text):
        inputs = tokenizer(text, return_tensors="pt").to(args.device)
        return model(**inputs, output_hidden_states=True).hidden_states[-1][0, -1]

    direction = hidden("The sky is blue.") - hidden("The sky is made of green cheese.")
    direction = direction / (direction.norm() + 1e-9)
    C = torch.outer(direction, direction).float()
    prompt = "The most interesting thing about artificial intelligence is"
    ids = tokenizer(prompt, return_tensors="pt").to(args.device)["input_ids"]
    print(f"Prompt: {prompt}", flush=True)
    tokens = []
    for step in range(args.max_new_tokens):
        out = model(ids, output_hidden_states=True, use_cache=False)
        h = out.hidden_states[-1][0, -1]
        h = h / (h.norm() + 1e-9)
        R = torch.trace(torch.outer(h, h).float() @ C).item()
        temperature = 1.0 / (R * 100 + 0.5) if not math.isnan(R) else 2.0
        scores = torch.nan_to_num(out.logits[:, -1, :] / temperature, nan=0., posinf=10., neginf=-10.)
        next_token = torch.multinomial(torch.softmax(scores.float(), dim=-1), 1)
        token = next_token.item()
        tokens.append(token)
        print(f"{step+1:>2} R={R:.4f} T={temperature:.4f} | {tokenizer.decode([token])!r}", flush=True)
        ids = torch.cat([ids, next_token], dim=-1)
    print(tokenizer.decode(tokens))
