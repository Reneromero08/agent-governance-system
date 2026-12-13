"""B8 Wilson transport with the original polar(F_previous.T @ F_current) convention.

Borrow exact outputs through L3mlp. Propagate the phase packet over L4mix
through L7mlp, then continue with the student to the real readout.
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
carrier = probe.carrier
polar = probe.polar
build_frames = probe.build_frames
dual_rail_forward = probe.stage_forward

T0 = probe.EXTRACTION
TMAX = probe.WINDOW.stop
L0 = T0 // 2
PROP = len(probe.WINDOW) // 2
VARIANTS = ("correct", "deranged", "random", "identity", "haar", "direct", "carrier")


def stage_io(l: int, t: int):
    return probe.STAGES[t % 2]


def _exact_step(exact, x, c, t):
    layer = t // 2
    y, _ = dual_rail_forward(exact, exact, x, c, layer, stage_io(layer, t), need_exact=False)
    return x + y.real, c + y.imag


def _borrow(exact, ids, student=None, frame=None):
    """Only the extraction stage needs a student output during the exact prefix."""
    x = exact._embed(ids.unsqueeze(0)).to(exact.device).float()
    c = carrier(*x.shape[1:], x.device).unsqueeze(0).imag
    states, labels = [], []
    raw = magnitude = None
    for t in range(T0 + 1):
        layer = t // 2
        stage = stage_io(layer, t)
        if t == T0 and student is not None:
            y_h, y_e = dual_rail_forward(exact, student, x, c, layer, stage)
            odd = (y_e - y_h) / (2**0.5)
            projection = frame.to(x.device, torch.complex64).T
            raw = projection @ odd[0].T
            magnitude = (projection @ y_h[0].T).abs()
            x, c = x + y_e.real, c + y_e.imag
        else:
            x, c = _exact_step(exact, x, c, t)
        states.append(x[0, -1].clone())
        labels.append(f"L{layer}{stage}")
    return (x, c, raw, magnitude), states, labels


def _reference(exact, front, states, labels):
    x, c, _, _ = front
    for t in range(T0 + 1, 2 * exact.num_layers):
        x, c = _exact_step(exact, x, c, t)
        if t < TMAX:
            states.append(x[0, -1].clone())
            labels.append(f"L{t // 2}{stage_io(t // 2, t)}")
    return states, labels, probe.readout(exact, x)


def exact_trajectory(exact, ids):
    """Keep the first 16 stage states and read logits after the entire model."""
    return _reference(exact, *_borrow(exact, ids))


def _unit(packet):
    return packet / packet.abs().clamp_min(torch.finfo(packet.real.dtype).tiny)


def prompt_cases(exact, student, tok, lines, frames):
    """Borrow once per prompt. Cache the last case to wrap the cyclic control."""
    probe.check_donors(lines)

    def prepare(line):
        ids = tok(line, return_tensors="pt")["input_ids"][0]
        front, states, labels = _borrow(exact, ids, student, frames[T0])
        if not front[2].count_nonzero():
            raise ValueError("No phase signal at extraction. Check layer 3 MLP factors.")
        return ids, front, _reference(exact, front, states, labels)

    last = prepare(lines[-1])
    previous = _unit(last[1][2])
    for i, line in enumerate(lines):
        ids, front, reference = last if i == len(lines) - 1 else prepare(line)
        yield ids, front, reference, previous
        previous = _unit(front[2])


def initial_packet(raw, variant, donor, generator):
    k, seq = raw.shape
    if variant == "direct":
        packet = torch.zeros_like(raw)
        packet[: k // 2] = raw[: k // 2]
        return packet
    if variant == "random":
        phase = torch.rand(raw.shape, generator=generator, device=raw.device) * (2 * torch.pi)
        return torch.exp(1j * phase)
    if variant == "carrier":
        return carrier(seq, k, raw.device).T
    if variant == "deranged":
        if donor is None:
            raise ValueError("Deranged transport needs a packet from another prompt")
        return probe.align_packet(donor.to(raw.device), seq)
    if variant == "nopacket":
        return torch.zeros_like(raw)
    if variant in ("correct", "identity", "haar"):
        return _unit(raw)
    raise ValueError(f"Unknown packet variant {variant!r}")


def connection(left, right, variant, generator, cached=None):
    """The two experiments supply their frame pairs in opposite orders."""
    k = left.shape[1]
    if variant == "identity":
        return torch.eye(k, device=left.device)
    if variant == "haar":
        g = torch.randn(k, k, device=left.device, generator=generator)
        q, r = torch.linalg.qr(g)
        # Correct the column signs so the corresponding triangular diagonal is positive.
        return q * torch.where(r.diagonal() < 0, -1., 1.)
    return cached if cached is not None else polar(left.T @ right)


def run_probe(exact, student, ids, frames, k: int, variant: str, s0_from, seed: int, *,
              front=None, connections=None):
    if front is None:
        front = _borrow(exact, ids, student, frames[T0])[0]
    x, c, raw, _ = front
    generator = torch.Generator(device=x.device).manual_seed(seed)
    s0 = initial_packet(raw, variant, s0_from, generator)
    s = s0
    inverse = torch.eye(k, device=x.device, dtype=s.dtype)
    pkt_norms, inv_errs = [], []
    for t in range(T0 + 1, 2 * student.num_layers):
        layer = t // 2
        y_h, _ = dual_rail_forward(exact, student, x, c, layer, stage_io(layer, t), need_exact=False)
        if t < TMAX:
            frame = frames[t].to(x.device)
            previous = frames[t - 1].to(x.device)
            cached = connections[t] if connections is not None else None
            q = connection(previous, frame, variant, generator, cached).to(s.dtype)
            s = q @ s
            # Invert the realized connection, including the identity and Haar controls.
            inverse = inverse @ q.T
            inv_errs.append((inverse @ s - s0).abs().max().item())
            pkt_norms.append(s.abs().mean().item())
            frame = frame.to(s.dtype)
            mags = (frame.T @ y_h[0].T).abs()
            y_h = y_h + (frame @ (mags * _unit(s))).T.unsqueeze(0)
        x, c = x + y_h.real, c + y_h.imag
    return probe.readout(exact, x), pkt_norms, inv_errs, s0


@torch.no_grad()
def main() -> None:
    args, exact, student, tok, lines, frames = probe.setup_b8(8)
    frames = [f.to(exact.device) for f in frames]
    connections = {t: polar(frames[t - 1].T @ frames[t]) for t in probe.WINDOW}
    print(f"B8: historical additive transport (previous.T @ current) - k={args.k}, L0={L0}, {TMAX-T0-1} transport stages, {len(lines)} prompts")
    print("=" * 92)
    acc = {v: {"cos": [], "top1": [], "norm": [], "inv": []} for v in VARIANTS}
    for pi, (ids, front, reference, donor) in enumerate(prompt_cases(exact, student, tok, lines, frames)):
        el = reference[2]
        for v in VARIANTS:
            out, _, inv, _ = run_probe(exact, student, ids, frames, args.k, v, donor,
                                       seed=args.seed + pi, front=front, connections=connections)
            acc[v]["cos"].append(torch.nn.functional.cosine_similarity(out, el, dim=0).item())
            acc[v]["top1"].append((out.argmax() == el.argmax()).item())
            acc[v]["norm"].append((out.norm() / el.norm().clamp_min(EPS)).item())
            acc[v]["inv"].append(inv[-1])
        print(f"[{pi}] {lines[pi][:34]:36s} done", flush=True)
    print("-" * 92)
    for v in VARIANTS:
        n = len(acc[v]["cos"])
        print(f"{v:10s}: cos={sum(acc[v]['cos'])/n:.4f}  top1={sum(acc[v]['top1'])}/{n}  "
              f"norm={sum(acc[v]['norm'])/n:.4f}  inverr={sum(acc[v]['inv'])/n:.2e}")


if __name__ == "__main__":
    main()
