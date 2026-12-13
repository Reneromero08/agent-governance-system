"""Measure phase locking of per-head norm fluctuations before GPT-2 mixes heads."""
from pathlib import Path
import sys

import torch

_LAB = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(_LAB))
try:
    from EIGEN_HOLO.eigen_buddy.core.phase import unit_phasors
finally:
    sys.path.remove(str(_LAB))


def analytic_heads(output, heads):
    """Hilbert analytic signal along time, centered separately per head and prompt."""
    batch, length, width = output.shape
    if length < 3 or width % heads:
        raise ValueError("Expected at least three tokens and complete heads")
    magnitudes = output.float().reshape(batch, length, heads, -1).norm(dim=-1)
    centered = magnitudes - magnitudes.mean(dim=1, keepdim=True)
    # Keep DC and even-length Nyquist, double positive frequencies, discard negatives.
    weights = output.new_zeros(length, dtype=torch.float32)
    weights[0] = 1
    weights[1:(length + 1) // 2] = 2
    if length % 2 == 0:
        weights[length // 2] = 1
    return torch.fft.ifft(torch.fft.fft(centered, dim=1) * weights[None, :, None], dim=1)


def phase_loss(predicted, reference, heads):
    """Circular error on matched analytic signals. Silent reference bins carry no target."""
    a = unit_phasors(analytic_heads(predicted, heads))
    b = unit_phasors(analytic_heads(reference, heads))
    valid = b != 0
    error = 1 - (a * b.conj()).real.clamp(-1, 1)
    return error.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)


@torch.no_grad()
def locking_report(outputs, heads):
    """Pool cross-products across prompts only after computing each analytic signal."""
    layers = len(outputs)
    if heads < 2 or not layers:
        raise ValueError("Within-layer locking needs two or more heads")
    signals = []
    for group in zip(*(outputs[i] for i in range(layers)), strict=True):
        directions = [unit_phasors(analytic_heads(y, heads)) for y in group]
        signals.append(torch.cat(directions, dim=-1).flatten(0, 1))
    z = torch.cat(signals).to(torch.complex128)
    active = (z != 0).double()
    counts = active.T @ active
    matrix = ((z.mH @ z).abs() / counts.clamp_min(1)).clamp_max(1).cpu()
    valid = counts.cpu().triu(1) > 0
    if not valid.any():
        raise ValueError("No measurable phase pairs")
    threshold = torch.quantile(matrix[valid], .95).item()
    pairs = [[i, j, matrix[i, j].item()] for i, j in valid.nonzero().tolist()]
    pairs.sort(key=lambda p: -p[2])
    by_layer = []
    for layer in range(layers):
        block = slice(layer * heads, (layer + 1) * heads)
        values = matrix[block, block][valid[block, block]]
        if values.numel() == 0:
            raise ValueError(f"No measurable head pairs in layer {layer}")
        by_layer.append(values.mean().item())

    # Keep the original greedy, disjoint groups. The threshold is descriptive.
    clusters, assigned = [], set()
    for i in range(len(matrix)):
        if i in assigned:
            continue
        group = [i] + [j for j in range(i + 1, len(matrix))
                       if j not in assigned and matrix[i, j].item() > threshold]
        if len(group) > 1:
            assigned.update(group)
            clusters.append(group)
    return dict(plv_matrix=matrix.tolist(), top_pairs=pairs[:50], threshold=threshold,
                clusters=clusters, dominant_cluster_size=max(map(len, clusters), default=0),
                per_layer_plv=by_layer, tokens=len(z), measured_pairs=len(pairs))


def _runner():
    directory = str(Path(__file__).resolve().parent)
    sys.path.insert(0, directory)
    try:
        import tasks_345
        return tasks_345
    finally:
        sys.path.remove(directory)


def run_plv_matrix(device="cpu", *, output=None):
    return _runner().run(1, device, output=output)


if __name__ == "__main__":
    _runner().main(task=1)
