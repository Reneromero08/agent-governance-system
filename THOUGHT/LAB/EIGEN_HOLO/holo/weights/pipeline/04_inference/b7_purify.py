"""B7-purify: Sol's factorial source-separation gate for the B7 phase result.

At each layer/stage (complex twin-rail, z = x + i*c as in B7), extract the
fold pair (a, b) and reconstruct with the FOLD-EVEN BRANCH ZEROED
(correction = yH + b_hat only - no fold-even carrier leakage).

Factored sources for b_hat:
  phase_src   : exact (angle of odd residue b) | random | prompt-swapped
                | layer-swapped
  mag_src     : exact (|b|, PAID) | holo (|yH|, FREE decoder-side)
                | unit
  support_src : exact top-k of |b| (PAID bits) | holo top-k of |yH|
                | fixed predeclared strided (FREE)

Sol's decisive comparison:
  A = exact phase + holo mag + fixed support
  B = random phase + holo mag + fixed support   (identical else)
  A > B  ->  the phase packet itself carries the invariant.
  C = prompt-swapped phase + holo mag + fixed support
  A > C  ->  phases are input-conditioned, not a global prior.

Leakage checks: exactmag (exact mag and phase on fixed support), exactsupport (exact
support, random phase), baseline (B7 twin-rail replicant), controls.

Metrics: boundary-logit cosine, top-1 agreement, relative L2, norm ratio.
"""
import torch

if __package__:
    from . import _phase_probe as probe
    from . import b7_complex_fold as fold
else:
    import sys
    from pathlib import Path

    _here = str(Path(__file__).resolve().parent)
    sys.path.insert(0, _here)
    try:
        import _phase_probe as probe
        import b7_complex_fold as fold
    finally:
        sys.path.remove(_here)

EPS = probe.EPS
rms_norm_complex = probe.rms_norm_complex
carrier = probe.b7_carrier


def fixed_support(d: int, nsel: int) -> torch.Tensor:
    """Predeclared strided support, identical for every layer and prompt."""
    if not 1 <= nsel <= d:
        raise ValueError(f"Cannot select {nsel} channels from width {d}")
    return torch.arange(0, d, d // nsel)[:nsel]


def _swap_layer(layer, num_layers):
    """A half-depth rotation pairs each layer with a nonadjacent source."""
    if num_layers < 4:
        raise ValueError("Nonadjacent layer swaps require at least four layers")
    return (layer + num_layers // 2) % num_layers


def _phase_packet(cache, key, target):
    if cache is None or key not in cache:
        raise ValueError(f"Missing swapped phase packet for {key}")
    packet = cache[key].to(target.device)
    if packet.ndim != 2 or packet.shape[0] == 0 or packet.shape[1] != target.shape[1] or packet.is_complex():
        raise ValueError(f"Invalid swapped phase packet for {key}")
    # Preserve the original last-row extension for unequal prompt lengths.
    rows = torch.arange(target.shape[0], device=target.device).clamp(max=packet.shape[0] - 1)
    return packet[rows]


def _purify_stage(yE, yH, mode, B, *, key, generator=None, collected=None, swap=None,
                  num_layers=None):
    if mode in ("baseline", "uncorrected", "full-exact"):
        return fold.fold_stage(yE, yH, "si" if mode == "baseline" else mode, B)
    if mode not in ("pure-exact", "pure-random", "pure-swap", "pure-swapL",
                    "exactmag", "exactsupport", "holosupport", "unit"):
        raise ValueError(f"Unknown purification mode {mode}")
    d, nsel = yH.shape[-1], B // 2
    if not 1 <= nsel <= d:
        raise ValueError(f"Invalid bandwidth {B} for width {d}")
    b = ((yE - yH) / (2**0.5)).reshape(-1, d)
    h = yH.reshape(-1, d)
    if mode == "exactsupport":
        idx = b.abs().topk(nsel, dim=-1).indices
    elif mode == "holosupport":
        idx = h.abs().topk(nsel, dim=-1).indices
    else:
        idx = fixed_support(d, nsel).to(b.device).expand(b.shape[0], -1)

    magnitude = h.abs().gather(-1, idx)
    if mode == "exactmag":
        magnitude = b.abs().gather(-1, idx)
    elif mode == "unit":
        magnitude = torch.ones_like(magnitude)

    if mode in ("pure-random", "exactsupport"):
        phase = fold.random_phase(magnitude, generator)
    elif mode in ("pure-swap", "pure-swapL"):
        layer, stage = key
        if mode == "pure-swapL":
            layer = _swap_layer(layer, num_layers)
        phase = _phase_packet(swap, (layer, stage), magnitude)
    else:
        phase = torch.angle(b.gather(-1, idx))
        if collected is not None:
            collected[key] = phase.detach().cpu()

    bhat = torch.zeros_like(b).scatter_(-1, idx, magnitude * torch.exp(1j * phase))
    return yH + bhat.reshape_as(yH)


def run_path(exact, student, ids, mode: str, B: int, swap_phases: dict | None = None,
             swap_layer_phases: dict | None = None, corrupt_seed: int = 7,
             return_phases: bool = False):
    """Return boundary logits, or pure-exact phase packets keyed by (layer, stage)."""
    if return_phases and mode != "pure-exact":
        raise ValueError("Only pure-exact provides fixed-support phase packets")
    collected = {} if return_phases else None
    generator = None
    if mode in ("pure-random", "exactsupport"):
        generator = torch.Generator(device=student.device).manual_seed(corrupt_seed)
    if mode == "pure-swapL" and swap_layer_phases is None:
        swap_layer_phases = run_path(exact, student, ids, "pure-exact", B, return_phases=True)
    source = swap_layer_phases if mode == "pure-swapL" else swap_phases

    def correct(layer, stage, yE, yH):
        return _purify_stage(yE, yH, mode, B, key=(layer, stage), generator=generator,
                             collected=collected, swap=source, num_layers=exact.num_layers)

    x, _ = fold.run_rails(exact, ids, fold.initial_carrier, student=student, correct=correct)
    if return_phases:
        return collected
    return probe.readout(exact, x, head=student)


def main() -> None:
    args, exact, student, tok, lines = probe.setup_b7()
    B = args.bandwidth
    modes = ["baseline", "pure-exact", "pure-random", "pure-swap", "pure-swapL",
             "exactmag", "exactsupport", "uncorrected", "full-exact"]
    print("B7-purify: Sol's factorial source-separation gate (B=%d, fold-even zeroed except baseline)" % B)
    print("Swaps use the previous prompt cyclically or a half-depth layer shift at the same stage.")
    print("=" * 92)
    acc = {m: {"cos": [], "top1": [], "l2": [], "norm": []} for m in modes}
    probe.check_donors(lines)
    with torch.no_grad():
        prompts = [tok(line, return_tensors="pt")["input_ids"][0] for line in lines]
        cached = [run_path(exact, student, ids, "pure-exact", B, return_phases=True)
                  for ids in prompts]
        for pi, (ln, ids) in enumerate(zip(lines, prompts)):
            el = run_path(exact, student, ids, "full-exact", B)
            norm = el.norm().clamp_min(1e-12)
            el_n = el / norm
            for m in modes:
                out = el if m == "full-exact" else run_path(
                    exact, student, ids, m, B, swap_phases=cached[pi - 1],
                    swap_layer_phases=cached[pi], corrupt_seed=args.seed)
                out_n = out / out.norm().clamp_min(1e-12)
                acc[m]["cos"].append((out_n * el_n).sum().item())
                acc[m]["top1"].append((out.argmax() == el.argmax()).item())
                acc[m]["l2"].append(((out - el).norm().item() / norm.item()))
                acc[m]["norm"].append((out.norm().item() / norm.item()))
            print(f"[{pi}] {ln[:38]:40s} done")
    print("-" * 92)
    for m in modes:
        if not acc[m]["cos"]:
            continue
        n = len(acc[m]["cos"])
        print(f"{m:14s}: cos={sum(acc[m]['cos'])/n:.4f}  top1={sum(acc[m]['top1'])}/{n}  "
              f"relL2={sum(acc[m]['l2'])/n:.4f}  norm={sum(acc[m]['norm'])/n:.4f}")


if __name__ == "__main__":
    main()
