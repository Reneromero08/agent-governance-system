"""B8-min, transport in the current frame with reversible SU(2) coupling.

The connection is polar(F_current.T @ F_previous). The frame coefficients
and transported packet mix in equal proportions. Borrow magnitudes from
the student at extraction, preserve the orthogonal complement and carry
the second rail into the next stage. Use the full teacher as reference.
"""
import torch

if __package__:
    from . import _phase_probe as probe
    from . import b8_transport as transport
else:
    import sys
    from pathlib import Path

    _here = str(Path(__file__).resolve().parent)
    sys.path.insert(0, _here)
    try:
        import _phase_probe as probe
        import b8_transport as transport
    finally:
        sys.path.remove(_here)

EPS = probe.EPS
rms_norm_complex = probe.rms_norm_complex
carrier = probe.carrier
polar = probe.polar
build_frames = probe.build_frames
stage_forward = probe.stage_forward
readout = probe.readout
exact_trajectory = transport.exact_trajectory

L0 = transport.L0
T0 = transport.T0
TPROP = T0 + 1
TEND = transport.TMAX
VARIANTS = ("correct", "deranged", "random", "carrier", "identity", "haar", "direct", "nopacket")


def exact_suffix(exact, x, c, l, stage):
    """Continue strictly after the completed mixer or MLP stage."""
    start = 2 * l + (1 if stage == "mix" else 2)
    for t in range(start, 2 * exact.num_layers):
        x, c = transport._exact_step(exact, x, c, t)
    return readout(exact, x)


def run_probe(exact, student, ids, frames, k, variant, s0_from, el_states, el_labels, el_logits,
              *, front=None, seed=11, connections=None):
    """Return stage metrics, student boundary logits and packet diagnostics."""
    if front is None:
        front = transport._borrow(exact, ids, student, frames[T0])[0]
    x, c, raw, magnitude = front
    generator = torch.Generator(device=x.device).manual_seed(seed)
    s0 = transport.initial_packet(raw, variant, s0_from, generator)
    # Direct carries paid complex coefficients. Phase-only controls all
    # receive the same amplitudes from this prompt, including deranged.
    if variant != "direct":
        s0 = magnitude * s0
    s = s0
    l4_delta_dist = 0.0
    metrics = {"stage": [], "cos": [], "l2": [], "norm": [], "frame": [],
               "suff_cos": [], "suff_top1": [], "inverse": []}
    for t in range(TPROP, 2 * student.num_layers):
        layer = t // 2
        stage = transport.stage_io(layer, t)
        y_h, _ = stage_forward(exact, student, x, c, layer, stage, need_exact=False)
        if t < TEND and variant != "nopacket":
            current, previous = frames[t].to(x.device), frames[t - 1].to(x.device)
            cached = connections[t] if connections is not None else None
            q = transport.connection(current, previous, variant, generator, cached).to(s.dtype)
            frame = current.to(s.dtype)
            transported = q @ s
            before = previous.to(s.dtype) @ s
            drift = (frame @ transported - before).norm(dim=0) / before.norm(dim=0).clamp_min(EPS)
            metrics["frame"].append(drift.max().item())

            # Apply the same unitary two-rail coupling to every token.
            coeff = frame.T @ y_h[0].T
            mixed = (coeff + 1j * transported) / (2**0.5)
            retained = (1j * coeff + transported) / (2**0.5)
            undo_coeff = (mixed - 1j * retained) / (2**0.5)
            undo_s = q.T @ ((retained - 1j * mixed) / (2**0.5))
            inverse_error = torch.maximum((undo_coeff - coeff).abs().max(), (undo_s - s).abs().max())
            metrics["inverse"].append(inverse_error.item())
            s = retained
            metrics["norm"].append(s.norm().item())
            # Replace the in-frame coefficients only. Dropping the remaining
            # dimensions would measure a rank-k projection in every variant.
            decoded = y_h + (frame @ (mixed - coeff)).T.unsqueeze(0)
            if t == TPROP:
                l4_delta_dist = (decoded - y_h).abs().max().item()
            y_h = decoded

        # The measured state must also feed the next stage and the student suffix.
        x, c = x + y_h.real, c + y_h.imag
        if t < TEND:
            here, target = x[0, -1], el_states[t]
            metrics["stage"].append(el_labels[t])
            metrics["cos"].append(torch.nn.functional.cosine_similarity(here, target, dim=0).item())
            metrics["l2"].append(((here - target).norm() / target.norm().clamp_min(EPS)).item())
        if t == TEND - 1:
            suf = exact_suffix(exact, x, c, layer, stage)
            metrics["suff_cos"].append(torch.nn.functional.cosine_similarity(suf, el_logits, dim=0).item())
            metrics["suff_top1"].append((suf.argmax() == el_logits.argmax()).item())
    return metrics, readout(exact, x), s0, l4_delta_dist, s


@torch.no_grad()
def main() -> None:
    args, exact, student, tok, lines, frames = probe.setup_b8(6)
    frames = [f.to(exact.device) for f in frames]
    connections = {t: polar(frames[t].T @ frames[t - 1]) for t in probe.WINDOW}
    print(f"B8-min: SU(2) covariant transport - k={args.k}, L0={L0}, {TEND-TPROP} stages, {len(lines)} prompts")
    print("=" * 92)
    acc = {v: {"cos": [], "suff": [], "top1": [], "frame": [], "inverse": []} for v in VARIANTS}
    cases = transport.prompt_cases(exact, student, tok, lines, frames)
    for pi, (ids, front, reference, donor) in enumerate(cases):
        el_logits = reference[2]
        for v in VARIANTS:
            metrics, final, _, _, _ = run_probe(
                exact, student, ids, frames, args.k, v, donor, *reference,
                front=front, seed=args.seed + pi, connections=connections)
            acc[v]["cos"].append(torch.nn.functional.cosine_similarity(final, el_logits, dim=0).item())
            acc[v]["top1"].append((final.argmax() == el_logits.argmax()).item())
            acc[v]["suff"].extend(metrics["suff_cos"])
            acc[v]["frame"].extend(metrics["frame"])
            acc[v]["inverse"].extend(metrics["inverse"])
        print(f"[{pi}] {lines[pi][:34]:36s} done", flush=True)
    print("-" * 92)
    for v in VARIANTS:
        n = len(acc[v]["cos"])
        s = f"{v:10s}: boundary cos={sum(acc[v]['cos'])/n:.4f}  top1={sum(acc[v]['top1'])}/{n}  "
        s += f"exact-suffix cos={sum(acc[v]['suff'])/len(acc[v]['suff']):.4f}  "
        if acc[v]["frame"]:
            s += f"frame-cont err={sum(acc[v]['frame'])/len(acc[v]['frame']):.2e}  "
            s += f"inverr={max(acc[v]['inverse']):.2e}"
        else:
            s += "frame n/a"
        print(s)


if __name__ == "__main__":
    main()
