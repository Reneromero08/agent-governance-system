"""B8-fresh: Sol's FRESHNESS TRIANGLE - one stage at a time, corrected decode.

From the SAME holo state at each stage t in L4mix..L7mlp (8 stages):
  1. fresh:  matched phase from THAT stage's exact odd residue
  2. stale:  L3 phase transported to that stage (polar chain)
  3. deranged: fresh phases from a DIFFERENT prompt (cyclic predecessor)
  4. random:  uniform phases
  5. nopacket: no coupling (baseline)

CORRECTED decode (per Sol):
  c    = F^+ y_H                 (holo coefficients)
  y_perp = y_H - F c             (orthogonal complement - PRESERVED)
  s    = |c| (.) unit(F^+ b)     (holo-side magnitudes)
  c'   = (c + i s)/sqrt2         (SU(2) coupling)
  s'   = (i c + s)/sqrt2         (retained rail)
  y'   = y_perp + F c'           (complement + coupled frame)

Metrics per stage per variant: local hidden cos vs exact state at t,
exact-suffix boundary logit cos + top1. Interpretation rules per Sol:
  fresh > deranged/random but stale fails  -> local info, transport stales
  fresh fails too                         -> phase packet not boundary-useful
  fresh and stale both work               -> corrected multistage rerun
  all == nopacket                         -> close this construction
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
carrier = probe.carrier
build_frames = probe.build_frames

polar = probe.polar
rms_norm_complex = probe.rms_norm_complex
readout = probe.readout
L0 = 3
T0 = probe.EXTRACTION
TSTART, TEND = probe.WINDOW.start, probe.WINDOW.stop
EXEC = list(probe.WINDOW)


def trajectory(exact, student, ids, student_ok=True):
    """The original comparison advances teacher and student on independent states."""
    x = (student if student_ok else exact)._embed(ids.unsqueeze(0)).float()
    c = carrier(*x.shape[1:], x.device).unsqueeze(0).imag.clone()
    xE = exact._embed(ids.unsqueeze(0)).float()
    cE = c.clone()
    outH, outE, statesH, statesE = [], [], [], []
    for layer in range(exact.num_layers):
        for stage in probe.STAGES:
            yH, _ = probe.stage_forward(exact, student, x, c, layer, stage, need_exact=False)
            yE, _ = probe.stage_forward(exact, exact, xE, cE, layer, stage, need_exact=False)
            x, c = x + yH.real, c + yH.imag
            xE, cE = xE + yE.real, cE + yE.imag
            outH.append(yH)
            outE.append(yE)
            statesH.append(x)
            statesE.append(xE)
    return outH, outE, statesH, statesE, x, c


def exact_suffix_real(exact, x, t):
    return readout(exact, probe.real_suffix(exact, x, t))


def _project(frame, y):
    return frame.T.to(y.dtype) @ y.flatten(0, 1).T


def _lift(frame, coeff, like):
    return (frame.to(coeff.dtype) @ coeff).T.reshape_as(like)


def _unit(z):
    # Exact projections can legitimately appear in a hybrid cassette.
    # Zero residue has no direction. angle(0) would invent a unit packet.
    return torch.where(z == 0, 0, torch.exp(1j * torch.angle(z)))


def _random_unit(coeff, generator):
    angles = torch.rand(coeff.shape, device=coeff.device, generator=generator) * 2 * torch.pi
    return torch.exp(1j * angles)


def _rotate_stale(frames, start):
    """Propagate once from the extraction stage, keeping the column convention."""
    packet = start / start.abs().clamp_min(EPS)
    result = {}
    for t in EXEC:
        rotation = polar(frames[t].T @ frames[t - 1])
        packet = rotation.to(packet.dtype) @ packet
        result[t] = packet
    return result


def freshness_controls(frame, y, teacher, stale, donor, generator, *, oracle=False):
    """A derangement changes phase source only. The receiver supplies magnitudes."""
    c = _project(frame, y)
    magnitude = c.abs()
    complement = y - _lift(frame, c, y)
    direction = _project(frame, (teacher - y) / (2**0.5))
    phases = {"fresh": _unit(direction), "stale": _unit(stale),
              "deranged": _unit(probe.align_packet(donor, c.shape[1])),
              "random": _random_unit(c, generator)}
    outputs = {"nopacket": y}
    for name, phase in phases.items():
        coupled = (c + 1j * (magnitude * phase)) / (2**0.5)
        outputs[name] = complement + _lift(frame, coupled, y)
    error = None
    if oracle:
        target = _project(frame, teacher)
        packet = -1j * ((2**0.5) * target - c)
        decoded = (c + 1j * packet) / (2**0.5)
        error = (decoded - target).abs().max().item()
        outputs["oracle"] = complement + _lift(frame, decoded, y)
    return outputs, error


def gauge_controls(frame, y, teacher, donor, generator):
    """Return gauge-aligned controls, the neutral round-trip error and packet diagnostics."""
    c = _project(frame, y)
    target = _project(frame, teacher)
    complement = y - _lift(frame, c, y)
    neutral = -1j * (2**0.5 - 1) * c
    check = complement + _lift(frame, (c + 1j * neutral) / (2**0.5), y)
    outputs = {"neutral": y, "exactframed": complement + _lift(frame, target, y)}
    packets = {
        "correct": c.abs() * _unit(-1j * (target - c)),
        "deranged": c.abs() * _unit(-1j * probe.align_packet(donor, c.shape[1])),
        "random": c.abs() * _random_unit(c, generator),
    }
    for name, packet in packets.items():
        coupled = (c + 1j * (neutral + packet)) / (2**0.5)
        outputs[name] = complement + _lift(frame, coupled, y)
    return outputs, (check - y).abs().max().item(), packets


def _prompt_pairs(lines, tok, exact, student, frames, *, independent=False, gauge=False):
    """Give prompt zero the last donor, keeping at most two prompt trajectories."""
    probe.check_donors(lines)

    def prepare(line):
        ids = tok(line, return_tensors="pt")["input_ids"][0]
        if independent:
            h, e, states_h, states_e, _, _ = trajectory(exact, student, ids)
            states = states_h, states_e
        else:
            h, e = probe.dual_outputs(exact, student, ids)
            states = None
        directions = {}
        for t in EXEC:
            if gauge:
                directions[t] = _project(frames[t], e[t]) - _project(frames[t], h[t])
            else:
                directions[t] = _project(frames[t], (e[t] - h[t]) / (2**0.5))
        return ids, h, e, states, directions

    last = prepare(lines[-1])
    donor = last[-1]
    for index, line in enumerate(lines):
        current = last if index == len(lines) - 1 else prepare(line)
        yield index, *current[:-1], donor
        donor = current[-1]


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1).item()


def relative_error(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def print_table(title, values, variants):
    print(title)
    print("t    " + "".join(f"{v:>11s}" for v in variants))
    for t in EXEC:
        row = [f"{sum(values[v][t])/len(values[v][t]):11.6f}" for v in variants]
        print(f"t{t:02d}  " + "".join(row))


@torch.no_grad()
def compare(version):
    """1 uses independent rails. 2-4 inject into the real trajectory. 4 is local only."""
    args, exact, student, tok, lines, frames = probe.setup_b8(4)
    frames = [f.to(exact.device) for f in frames]
    generator = torch.Generator(device=exact.device).manual_seed(args.seed)
    gauge = version in (3, 4)
    variants = (["correct", "deranged", "random", "neutral", "exactframed"] if gauge else
                ["fresh", "stale", "deranged", "random", "nopacket"])
    if version == 2:
        variants.append("oracle")
    metrics = {
        1: ("LOCAL hidden cos", "SUFFIX cos", "SUFFIX top1"),
        2: ("LOCAL hidden cos", "OUTPUT cos", "SUFFIX cos"),
        3: ("OUTPUT cos", "OUTPUT relL2", "HIDDEN relL2", "SUFFIX cos"),
        4: ("OUTPUT cos", "OUTPUT relL2", "HIDDEN relL2"),
    }[version]
    results = {m: {v: {t: [] for t in EXEC} for v in variants} for m in metrics}
    diagnostics = {}
    differences = {t: [] for t in EXEC}
    print(f"B8-fresh{version}  k={args.k}  stages {EXEC}  {len(lines)} prompts")
    if version != 4:
        print("Historical suffix diagnostic. Use B8-frame for the real-only control.")
    pairs = _prompt_pairs(lines, tok, exact, student, frames, independent=version == 1, gauge=gauge)
    for index, ids, h, e, states, donor in pairs:
        if version == 1:
            hs, es = states
            h_out = [y.real for y in h]
            ref = readout(exact, probe.real_suffix(exact, exact._embed(ids.unsqueeze(0)).float(), -1))
        else:
            # The local-only control has no use for layers beyond the window.
            layers = range(probe.WINDOW.stop // 2 if version == 4 else exact.num_layers)
            h_out, hs, _ = probe.real_forward(student, exact, ids, layers)
            e_out, es, final = probe.real_forward(exact, exact, ids, layers)
            if version != 4:
                ref = probe.real_logits(exact, final)
        if not gauge:
            stale = _rotate_stale(frames, _project(frames[T0], e[T0] - h[T0]))
        for t in EXEC:
            frame, y, target = frames[t], h[t], e[t]
            if gauge:
                outputs, error, packets = gauge_controls(frame, y, target, donor[t], generator)
                diagnostics.setdefault("neutral round-trip max error", []).append(error)
                diff = (packets["correct"] - packets["deranged"]).abs().max().item()
                differences[t].append(diff)
                signal = _lift(frame, 1j * packets["random"], y).real.norm().item()
                diagnostics.setdefault("random-control real norm", []).append(signal)
                if version == 3:
                    # Both sides refer to the last token and the same neutral baseline.
                    delta = (outputs["exactframed"] - outputs["neutral"])[0, -1].real
                    d = _project(frame, target) - _project(frame, y)
                    expected = (frame.to(d.dtype) @ d[:, -1]).real
                    diagnostics.setdefault("framed identity max error", []).append(
                        (delta - expected).abs().max().item())
            else:
                outputs, error = freshness_controls(frame, y, target, stale[t], donor[t],
                                                    generator, oracle=version == 2)
                if version == 2:
                    diagnostics.setdefault("oracle identity max error", []).append(error)
                    resumed = probe.real_logits(exact, probe.real_suffix(exact, es[t], t))
                    boundary = (torch.nn.functional.normalize(resumed, dim=0)
                                - torch.nn.functional.normalize(ref, dim=0)).abs().max().item()
                    diagnostics.setdefault("real boundary max error", []).append(boundary)
                    residual = (target - y).flatten(0, 1).T
                    f = frame.to(residual.dtype)
                    part = f @ (f.T @ residual)
                    denom = residual.norm().clamp_min(1e-12)
                    for label, value in (("in", part), ("out", residual - part)):
                        diagnostics.setdefault(f"residual {label} of frame", []).append(
                            (value.norm() / denom).item())

            for variant in variants:
                corrected = outputs[variant].real
                state = (hs[t] - h_out[t]) + corrected
                if version in (1, 2):
                    results["LOCAL hidden cos"][variant][t].append(cosine(state[0, -1], es[t][0, -1]))
                if version != 1:
                    a, b = corrected[0, -1], e_out[t][0, -1]
                    results["OUTPUT cos"][variant][t].append(cosine(a, b))
                    if gauge:
                        results["OUTPUT relL2"][variant][t].append(relative_error(a, b))
                        results["HIDDEN relL2"][variant][t].append(
                            relative_error(state[0, -1], es[t][0, -1]))
                if version != 4:
                    suffix = probe.real_suffix(exact, state, t)
                    logits = readout(exact, suffix) if version == 1 else probe.real_logits(exact, suffix)
                    results["SUFFIX cos"][variant][t].append(cosine(logits, ref))
                    if version == 1:
                        results["SUFFIX top1"][variant][t].append((logits.argmax() == ref.argmax()).item())
        print(f"[{index}] {lines[index][:34]:36s} done", flush=True)
    if gauge:
        print("correct vs deranged max difference by stage")
        print(" ".join(f"t{t:02d}={max(values):.5g}" for t, values in differences.items()))
        tied = [f"t{t:02d}" for t, values in differences.items() if max(values) == 0]
        if tied:
            print("No packet contrast for any prompt at", *tied)
    for name, values in diagnostics.items():
        stat = max(values) if "max" in name else sum(values) / len(values)
        print(f"{name} = {stat:.6g}")
    for name, table in results.items():
        print_table(name, table, variants)
    return results


def main():
    compare(1)


if __name__ == "__main__":
    main()
