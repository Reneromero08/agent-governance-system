"""B7-ref: Sol's reference validation for the manual complex loop.

1. Carrier-zero equivalence: manual complex loop with c=0 must reproduce
   the exact engine's real forward, layer by layer (hidden cosine per
   layer + final real-boundary logit agreement).
2. Conjugation equivariance: F(z_bar) = conj(F(z)) for real weights.
3. Radial null: does the pure-exact correction's L2 gain come from norm
   repair alone? y_radial = yH * (||yE||/||yH||) leaves cosine unchanged;
   compare its relL2/norm against pure-exact's.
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
carrier = probe.carrier


def manual_loop(exact, ids, with_carrier: bool = False, hidden_trace: dict | None = None,
                *, conjugate=False):
    """Return both rails and optionally record the real last token after each MLP."""
    def initial(x):
        if not with_carrier:
            return torch.zeros_like(x)
        c = carrier(x.shape[1], x.shape[2], x.device).unsqueeze(0).imag.clone()
        return -c if conjugate else c

    return fold.run_rails(exact, ids, initial, hidden_trace=hidden_trace)


def compare_reference(exact, ids):
    """Compare post-MLP residuals at identical boundaries in both implementations."""
    trace = {}
    x_manual, _ = manual_loop(exact, ids, hidden_trace=trace)
    log_man = probe.readout(exact, x_manual)
    log_eng = exact.prefill(ids, capture_hidden=True)[0, -1].float()
    if len(exact.last_hidden_states) != exact.num_layers:
        raise ValueError("Incomplete reference hidden states")
    layer_cos = [
        torch.nn.functional.cosine_similarity(trace[layer], hidden[0, -1].cpu().float(), dim=0).item()
        for layer, hidden in enumerate(exact.last_hidden_states)
    ]
    cosine = torch.nn.functional.cosine_similarity(log_man, log_eng, dim=0).item()
    relative = (log_man - log_eng).norm().item() / log_eng.norm().item()
    return layer_cos, cosine, relative


def main() -> None:
    _, exact, student, tok, lines = probe.setup_b7(reference=True)
    print("B7-ref: Sol's reference validation")
    print("=" * 78)
    layer_cos = []
    with torch.no_grad():
        for ln in lines:
            ids = tok(ln, return_tensors="pt")["input_ids"][0]
            scores, cosine, relative = compare_reference(exact, ids)
            layer_cos.extend(scores)
            print(f"[{ln[:38]:40s}] logit cos={cosine:.4f} relL2={relative:.4f}")
    print(f"hidden cos across layers: min={min(layer_cos):.4f} mean={sum(layer_cos)/len(layer_cos):.4f}")

    # Compare a carrier with its conjugate on the same input and weights.
    ids = tok(lines[0], return_tensors="pt")["input_ids"][0]
    with torch.no_grad():
        x1, c1 = manual_loop(exact, ids, with_carrier=True)
        x2, c2 = manual_loop(exact, ids, with_carrier=True, conjugate=True)
    z1 = x1 + 1j * c1
    z2 = x2 + 1j * c2
    eq = (torch.conj(z1) - z2).abs().max().item() / z1.abs().max().item()
    print(f"conjugation equivariance: max rel dev = {eq:.2e}")

    # The radial null uses the original real student trajectory and B7 readout.
    with torch.no_grad():
        h = student._embed(ids.unsqueeze(0))
        for l in range(student.num_layers):
            prefix = f"model.language_model.layers.{l}"
            nw = exact._exact_weight(f"{prefix}.input_layernorm.weight").to(h.device)
            n_in = student._rms_offset(h, nw)
            h = h + student._prefill_layer_mixer(l, n_in, None).to(h.dtype)
            post = exact._exact_weight(f"{prefix}.post_attention_layernorm.weight").to(h.device)
            m_in = student._rms_offset(h, post)
            h = h + student._mlp(m_in, l, None).to(h.dtype)
        log_h = probe.readout(exact, h, head=student)
        log_e = exact.prefill(ids)[0, -1].float()
        # radial repair: scale holo logits to exact norm
        log_r = log_h * (log_e.norm() / log_h.norm())
        c_rad = torch.nn.functional.cosine_similarity(log_r.view(1, -1), log_e.view(1, -1)).item()
        c_raw = torch.nn.functional.cosine_similarity(log_h.view(1, -1), log_e.view(1, -1)).item()
        l2_rad = (log_r - log_e).norm().item() / log_e.norm().item()
        l2_raw = (log_h - log_e).norm().item() / log_e.norm().item()
        print(f"radial null (prompt 1): cos raw={c_raw:.4f} -> cos radial={c_rad:.4f} "
              f"(unchanged by construction), relL2 {l2_raw:.4f} -> {l2_rad:.4f}")


if __name__ == "__main__":
    main()
