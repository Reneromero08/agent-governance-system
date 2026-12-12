if __package__:
    from . import _wormhole_loader as _layers
else:
    import _wormhole_loader as _layers

import torch, numpy as np
if __package__:
    from ._paths import LLM_WORMHOLE
else:
    from _paths import LLM_WORMHOLE


def main():
    worm = torch.load(str(LLM_WORMHOLE), map_location='cpu', weights_only=True)
    groups, _ = _layers.parse_groups(worm)
    print('R = Tr(rho*C) per weight type')
    print('Weight Type                        R_mean   R_min    R_std    Verdict')
    print('-' * 75)
    for wt, g in sorted(groups.items()):
        anchor = g['first_U'].float()
        R_vals = []
        raw_vals = []  # fidelity of U_recon vs original per layer
        for l, U_recon in _layers.iter_layers(g, residuals=False):
            if l in g["anchors"]:
                anchor = U_recon
                continue
            # R = cos(U_recon, U_anchor) — how much anchor subspace survives rotation
            cos_anchor = torch.nn.functional.cosine_similarity(
                anchor.flatten().unsqueeze(0), U_recon.flatten().unsqueeze(0)).item()
            R_vals.append(cos_anchor)

            # Fidelity = how much rotation retains info (proxy for reconstruction quality)
            # If R is near identity: cos ≈ 1. If R rotates aggressively: cos ≈ 0
            # But this is SUBSPACE preservation, not reconstruction quality
            n_dims = anchor.shape[1]
            raw_vals.append(U_recon.norm().item() / anchor.norm().item())

        if R_vals:
            rm, rs = np.mean(R_vals), np.std(R_vals)
            fm = np.mean(raw_vals)  # average energy preservation
            # R-guided verdict: if energy isn't preserved (R < 0.7), the rotation is too aggressive
            v = 'KEEP' if fm > 0.7 else ('NOISY' if fm > 0.5 else 'PRUNE')
            print(f'{wt:<35} R={rm:>6.4f} E={fm:>6.4f} {v:>12}')


if __name__ == "__main__":
    main()
