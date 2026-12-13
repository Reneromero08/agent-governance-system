"""Shared model inputs, independent artifacts and randomized SVD for HOLO."""
import os
from pathlib import Path

from _lib import env_paths


def model_file(variable, relative):
    value = os.environ.get(variable)
    path = Path(value) if value else env_paths.models_dir() / relative
    return path.expanduser().absolute()


def gemma_gguf():
    return model_file("THOUGHT_GEMMA_GGUF",
                      "OBLITERATUS/gemma-4-E4B-it-OBLITERATED/gemma-4-E4B-it-OBLITERATED-Q8_0.gguf")


def output_dir(variant):
    """Incompatible writers can produce the same basename. Give each a namespace."""
    return env_paths.outputs_dir("holo") / variant


def flat_qwen_input():
    """Use the indexed flat-v1 writer's output, falling back to old local runs."""
    name = "qwen_27b_k256.holo"
    current = output_dir("run_distill") / name
    legacy = Path(__file__).resolve().parents[1] / "output" / name
    return legacy if not current.exists() and legacy.is_file() else current


def factor_input(legacy, variable, *writers):
    """Honor per-file overrides, then an explicit store, then generated factors."""
    override = os.environ.get(variable)
    if override:
        return Path(override).expanduser().absolute()
    if os.environ.get("THOUGHT_MODELS_DIR") and legacy.is_file():
        return legacy
    for writer in writers:
        generated = output_dir(writer) / legacy.name
        if generated.is_file():
            return generated
    return legacy


def check_new(*paths):
    for location in paths:
        path = Path(location)
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)


def save_new(data, location):
    import torch

    path = Path(location)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(data, stream)


def device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def randomized_svd(W, k, p=10, n_power_iter=2, device=None):
    """Return truncated CPU factors using a seeded local projection and thin QR."""
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    m, n = W.shape
    width = min(k + p, m, n)
    rng = torch.Generator(device=device).manual_seed(42)
    omega = torch.randn(n, width, generator=rng, device=device, dtype=torch.float32)
    source = W.to(device)
    sample = source @ omega
    del omega
    for _ in range(n_power_iter):
        sample, _ = torch.linalg.qr(source @ (source.T @ sample))
    basis, _ = torch.linalg.qr(sample)
    del sample
    if m > 50000:
        projected = torch.zeros(width, n, device=device)
        for start in range(0, m, 4096):
            rows = slice(start, start + 4096)
            projected += basis[rows].T @ source[rows]
    else:
        projected = basis.T @ source
    left, values, right = torch.linalg.svd(projected.cpu(), full_matrices=False)
    return (basis @ left[:, :k].to(device)).cpu(), values[:k], right[:k]
