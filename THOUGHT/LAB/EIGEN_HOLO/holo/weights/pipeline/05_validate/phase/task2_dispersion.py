"""Held-out, prefix-only dispersion and attention error for a compressed layer."""
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

_LAB = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(_LAB))
try:
    from EIGEN_HOLO.eigen_buddy.core.phase import circular_order
finally:
    sys.path.remove(str(_LAB))

if __package__:
    from .task1_plv import analytic_heads
else:
    _here = str(Path(__file__).resolve().parent)
    sys.path.insert(0, _here)
    try:
        from task1_plv import analytic_heads
    finally:
        sys.path.remove(_here)


@torch.no_grad()
def prefix_trace(candidate, reference, heads, start=5):
    """Re-estimate each endpoint from its own prefix. Never inspect future tokens."""
    if candidate.shape != reference.shape or candidate.size(0) != 1:
        raise ValueError("Expected one matched prompt")
    cosine = F.cosine_similarity(candidate, reference, dim=-1)[0]
    rows = []
    for t in range(start, candidate.size(1)):
        signal = analytic_heads(candidate[:, :t + 1], heads)[0, -1]
        if (signal != 0).sum() < 2:
            continue
        rows.append(dict(token=t, phase_disp=1 - circular_order(signal).item(),
                         attn_cos=cosine[t].item()))
    return rows


def _correlation(x, y):
    if len(x) < 3:
        return None
    a, b = torch.tensor([x, y], dtype=torch.float64)
    a, b = a - a.mean(), b - b.mean()
    scale = a.norm() * b.norm()
    return (a.dot(b) / scale).clamp(-1, 1).item() if scale else None


def error_lags(traces):
    """Use matched token pairs. A positive next-error correlation means larger error."""
    pairs = [(a, b) for rows in traces for a, b in zip(rows, rows[1:])
             if b["token"] == a["token"] + 1]
    dispersion = [a["phase_disp"] for a, _ in pairs]
    now = [1 - a["attn_cos"] for a, _ in pairs]
    later = [1 - b["attn_cos"] for _, b in pairs]
    return dict(pairs=len(pairs), current_error=_correlation(dispersion, now),
                next_error=_correlation(dispersion, later),
                error_change=_correlation(dispersion, [b - a for a, b in zip(now, later)]))


def monitor(calibration, evaluation):
    """Fit thresholds on separate prompts. Record descriptive flags, not predictions."""
    values = [v["phase_disp"] for trace in calibration for v in trace]
    if len(values) < 2:
        raise ValueError("Insufficient calibration tokens")
    std, mean = torch.std_mean(torch.tensor(values, dtype=torch.float64), correction=0)
    warn, crit = (mean + 2 * std).item(), (mean + 3 * std).item()
    flags = []
    for i, trace in enumerate(evaluation):
        for row in trace:
            d = row["phase_disp"]
            flag = "CRIT" if d > crit else "WARN" if d > warn else "OK"
            flags.append(dict(row, prompt=i, flag=flag))
    if not flags:
        raise ValueError("No measurable evaluation tokens")
    return dict(baseline_mean=mean.item(), baseline_std=std.item(), calibration_tokens=len(values),
                warn_threshold=warn, crit_threshold=crit, flags=flags,
                warning_reachable=warn < 1, critical_reachable=crit < 1,
                warnings=sum(f["flag"] != "OK" for f in flags),
                critical=sum(f["flag"] == "CRIT" for f in flags))


def _runner():
    directory = str(Path(__file__).resolve().parent)
    sys.path.insert(0, directory)
    try:
        import tasks_345
        return tasks_345
    finally:
        sys.path.remove(directory)


def task2(device="cpu", **kwargs):
    return _runner().run(2, device, **kwargs)


if __name__ == "__main__":
    _runner().main(task=2)
