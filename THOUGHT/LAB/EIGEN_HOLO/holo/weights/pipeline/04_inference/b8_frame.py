"""B8-frame: REAL-world exact framed replacement control (no dual world).

The historical wiring check compared different tokens. Test the real
trajectory directly. Does replacing the k=32 frame component of the real
HOLO output with the exact one move the real boundary at all?

  c_real  = F^+ yH_real          (real frame coefficients)
  c_Ereal = F^+ yE_real
  y_corr  = yH_real + F (c_Ereal - c_real)
  h'      = h_real - yH_real + y_corr

Variants: framed (exact frame replacement) | nopacket.
Metrics: OUTPUT cos + relL2 vs exact output (PRIMARY), hidden relL2,
real exact suffix logit cos. If framed == nopacket -> the k=32 frame is
not a boundary-control surface, closing this frame regardless of any
phase packet content.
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
build_frames = probe.build_frames

EXEC = list(probe.WINDOW)
rms_norm_real = probe.rms_norm_real


def real_forward(eng, exact, ids):
    outputs, states, x = probe.real_forward(eng, exact, ids, range(eng.num_layers))
    return outputs, states, probe.real_logits(exact, x)


def main():
    args, exact, student, tok, lines, frames = probe.setup_b8(4, paired=False)
    k = args.k
    print(f"B8-frame: real-world exact framed replacement - k={k}, stages {EXEC}, {len(lines)} prompts")
    print("=" * 92)
    res = {v: {t: {"cos": [], "l2": [], "hl2": [], "suf": []} for t in EXEC}
           for v in ["framed", "nopacket"]}
    resid_in, resid_out = [], []
    with torch.no_grad():
        for pi, ln in enumerate(lines):
            ids = tok(ln, return_tensors="pt")["input_ids"][0]
            e_out, e_states, el = real_forward(exact, exact, ids)
            h_out, h_states, _ = real_forward(student, exact, ids)
            for t in EXEC:
                F = frames[t].to(exact.device)
                yH, yE = h_out[t], e_out[t]
                d_ = yH.shape[-1]
                cH = F.T @ yH.reshape(-1, d_).T  # k x seq (real)
                cE = F.T @ yE.reshape(-1, d_).T
                # residual energy split on the REAL residue
                flat = (yE - yH).reshape(-1, d_).T  # d x seq
                Fproj = F @ (F.T @ flat)
                resid_in.append((Fproj ** 2).sum().sqrt().item() / flat.norm().clamp_min(1e-12).item())
                resid_out.append(((flat - Fproj) ** 2).sum().sqrt().item() / flat.norm().clamp_min(1e-12).item())
                corr = (F @ (cE - cH)).T.reshape_as(yH)
                for v in ["framed", "nopacket"]:
                    y_corr = yH + corr if v == "framed" else yH
                    cos_y = torch.nn.functional.cosine_similarity(
                        y_corr[0, -1].float().view(1, -1), yE[0, -1].float().view(1, -1)).item()
                    l2_y = (y_corr[0, -1].float() - yE[0, -1].float()).norm().item() / \
                        yE[0, -1].float().norm().clamp_min(1e-12).item()
                    h_corr = (h_states[t] - yH) + y_corr
                    hl2 = (h_corr[0, -1].float() - e_states[t][0, -1].float()).norm().item() / \
                        e_states[t][0, -1].float().norm().clamp_min(1e-12).item()
                    res[v][t]["cos"].append(cos_y)
                    res[v][t]["l2"].append(l2_y)
                    res[v][t]["hl2"].append(hl2)
                    suf = probe.real_logits(exact, probe.real_suffix(exact, h_corr, t))
                    res[v][t]["suf"].append(torch.nn.functional.cosine_similarity(suf, el, dim=0).item())
            print(f"[{pi}] {ln[:34]:36s} done", flush=True)
    print("-" * 92)
    print("REAL-residue norm fractions in/out of F: in=%.4f out=%.4f" %
          (sum(resid_in) / len(resid_in), sum(resid_out) / len(resid_out)))
    for name, key in (("OUTPUT cos", "cos"), ("OUTPUT relL2", "l2"),
                      ("HIDDEN relL2", "hl2"), ("SUFFIX cos", "suf")):
        print(name)
        hdr = "t    " + "".join(f"{v:>11s}" for v in ["framed", "nopacket"])
        print(hdr)
        for t in EXEC:
            row = f"t{t:02d} "
            for v in ["framed", "nopacket"]:
                row += f"{sum(res[v][t][key])/len(res[v][t][key]):11.6f}"
            print(row)


if __name__ == "__main__":
    main()
