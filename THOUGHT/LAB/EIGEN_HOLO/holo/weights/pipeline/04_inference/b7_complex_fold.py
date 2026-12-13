"""B7: the complex-fold probe - is the phase channel non-degenerate when
the states are genuinely complex?

Construction (EIGEN_BUDDY twin-rail): complex state z = x + i*c where x is
the real trajectory and c is the evolution of a fixed complex phase carrier
(the unconsumed exact source: the exact branch evolves the carrier exactly,
the holo branch scrambles it through truncation).

Fold pair in COMPLEX space at each layer:
    a = (yE + yH)/sqrt2   (fold-even carrier)
    b = (yE - yH)/sqrt2   (fold-odd residue, complex -> NON-degenerate phases)

Equal scalar bandwidth B per layer per stage:
    si      : B/2 PHASES of b, magnitudes borrowed twin-rail from |a|
    direct  : B/4 exact complex components of b (same scalar count)
    corrupt : B/2 random phases + twin-rail magnitudes (control)
    full-exact, uncorrected (controls)

Metrics:
    complex cosine of the corrected final complex state vs exact complex
    real-boundary readout: Re(z) -> norm -> lm_head vs exact real logits
"""
import torch

if __package__:
    from . import _phase_probe as probe
else:
    import sys
    from pathlib import Path

    _here = str(Path(__file__).resolve().parent)
    sys.path.insert(0, _here)
    try:
        import _phase_probe as probe
    finally:
        sys.path.remove(_here)

EPS = probe.EPS
rms_norm_complex = probe.rms_norm_complex
carrier = probe.b7_carrier


def run_rails(exact, ids, initial_c, *, student=None, correct=None, hidden_trace=None):
    """Run the B7 mixer and MLP in order, normalizing each pair of real rails together."""
    source = exact if student is None else student
    x = source._embed(ids.unsqueeze(0)).to(source.device).float()
    c = initial_c(x)
    for layer in range(exact.num_layers):
        for stage in probe.STAGES:
            yH, yE = probe.stage_forward(exact, source, x, c, layer, stage, need_exact=student is not None)
            update = yH if student is None else correct(layer, stage, yE, yH)
            x = x + update.real
            c = c + update.imag
        if hidden_trace is not None:
            hidden_trace[layer] = x[0, -1].detach().cpu().clone()
    return x, c


def initial_carrier(x):
    return carrier(x.shape[1], x.shape[2], x.device).unsqueeze(0).imag.clone()


def random_phase(magnitude, generator):
    """Draw real angles. A complex exponent with an imaginary part would rescale amplitudes."""
    return torch.rand(magnitude.shape, device=magnitude.device, dtype=magnitude.dtype,
                      generator=generator) * 2 * torch.pi


def fold_stage(yE, yH, mode, B, generator=None):
    """Apply the original twin-rail fold, retaining the entire even component."""
    if mode == "full-exact":
        return yE
    if mode == "uncorrected":
        return yH
    if mode not in ("si", "direct", "corrupt"):
        raise ValueError(f"Unknown fold mode {mode}")
    a = (yE + yH) / (2**0.5)
    b = (yE - yH) / (2**0.5)
    nsel = B // 4 if mode == "direct" else B // 2
    if not 1 <= nsel <= b.shape[-1]:
        raise ValueError(f"Invalid bandwidth {B} for width {b.shape[-1]}")
    idx = b.abs().topk(nsel, dim=-1).indices
    selected = b.gather(-1, idx)
    if mode != "direct":
        magnitude = a.abs().gather(-1, idx)
        phase = torch.angle(selected) if mode == "si" else random_phase(magnitude, generator)
        selected = magnitude * torch.exp(1j * phase)
    bhat = torch.zeros_like(b).scatter_(-1, idx, selected)
    return (a + bhat) / (2**0.5)


def _corrected(exact, student, ids, mode, B, corrupt_seed):
    generator = None
    if mode == "corrupt":
        generator = torch.Generator(device=student.device).manual_seed(corrupt_seed or 0)

    def correct(layer, stage, yE, yH):
        return fold_stage(yE, yH, mode, B, generator)

    return run_rails(exact, ids, initial_carrier, student=student, correct=correct)


def fold_correct(exact, student, ids, mode: str, B: int, corrupt_seed: int | None = None):
    """Return corrected and independently evolved exact real and carrier states."""
    x, c = _corrected(exact, student, ids, mode, B, corrupt_seed)
    xE, cE = run_rails(exact, ids, initial_carrier)
    return x, c, xE, cE


def main() -> None:
    args, exact, student, tok, lines = probe.setup_b7()
    B = args.bandwidth
    print("B7: complex-fold probe - is the phase channel real in complex space?")
    print(f"    bandwidth = {B} scalars per layer per stage (si: {B//2} phases, direct: {B//4} complex components)")
    print("=" * 78)
    acc = {m: {"cx": [], "cb": [], "rx": []} for m in ["uncorrected", "si", "direct", "corrupt", "full-exact"]}
    with torch.no_grad():
        for ln in lines:
            ids = tok(ln, return_tensors="pt")["input_ids"][0]
            xE_f, cE = run_rails(exact, ids, initial_carrier)
            xE_l = probe.readout(exact, xE_f)
            for m in ["si", "direct", "corrupt", "uncorrected", "full-exact"]:
                x, c = _corrected(exact, student, ids, m, B, corrupt_seed=args.seed)
                zc = x + 1j * c
                zE = xE_f + 1j * cE
                # complex metric: normalized complex states
                rc = (zc.abs() ** 2).mean(-1, keepdim=True).sqrt() + EPS
                rE = (zE.abs() ** 2).mean(-1, keepdim=True).sqrt() + EPS
                u, v = zc / rc, zE / rE
                ccos = (torch.conj(u) * v).sum().real / (u.norm() * v.norm()).clamp_min(1e-12)
                acc[m]["cx"].append(ccos.item())
                # per-channel complex cosine (last token)
                acc[m]["cb"].append((torch.conj(u[0, -1]) * v[0, -1]).real
                                    .div((u[0, -1].abs() * v[0, -1].abs()).clamp_min(1e-12)).mean().item())
                # real-boundary readout
                xr = probe.readout(exact, x, head=student)
                acc[m]["rx"].append(torch.nn.functional.cosine_similarity(xE_l.view(1, -1), xr.view(1, -1)).item())
    for m in acc:
        a = acc[m]
        print(f"{m:12s}: complex-state cos = {sum(a['cx'])/len(a['cx']):.4f}   "
              f"per-ch cos = {sum(a['cb'])/len(a['cb']):.4f}   "
              f"real-boundary logit = {sum(a['rx'])/len(a['rx']):.4f}   "
              f"per-prompt boundary: {[f'{v:.3f}' for v in a['rx']]}")


if __name__ == "__main__":
    main()
