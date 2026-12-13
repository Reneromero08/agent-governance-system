"""Original training entry point and public names for Native Eigen."""
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    from _lib.native_eigen import ComplexEmbed, NativeAttention, NativeEigen, PhaseRot, load
finally:
    sys.path.pop(0)


if __name__ == "__main__":
    torch.manual_seed(42)
    D = "cuda" if torch.cuda.is_available() else "cpu"
    data, V = load(N=2000)
    model = NativeEigen(V=V, d=2, L=2).to(D)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    P = sum(p.numel() for p in model.parameters())
    print("Native Eigen: V={} seqs={} params={:,}".format(V, len(data), P))
    model.train()
    for ep in range(5):
        tl = 0
        for i in range(0, len(data), 16):
            b = data[i:i+16]
            if not b: continue
            x = torch.tensor([p[0] for p in b], device=D, dtype=torch.long)
            y = torch.tensor([p[1] for p in b], device=D, dtype=torch.long)
            loss = F.cross_entropy(model(x).view(-1, V), y.view(-1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tl += loss.item()
        print("  E{}: ppl={:.0f}".format(ep+1, math.exp(tl/max(1,len(data)//16))), flush=True)

    saved = [l['p'].ang.data.clone() for l in model.layers]
    res = {}
    for mode in ["normal", "ablated"]:
        if mode == "ablated":
            for l in model.layers: l['p'].ang.data.zero_()
        nll, n = 0, 0
        model.eval()
        with torch.no_grad():
            for i in range(0, min(200, len(data)), 16):
                b = data[i:i+16]
                if not b: continue
                x = torch.tensor([p[0] for p in b], device=D, dtype=torch.long)
                y = torch.tensor([p[1] for p in b], device=D, dtype=torch.long)
                lo = model(x)
                nll += F.cross_entropy(lo.view(-1, V), y.view(-1)).item() * y.numel()
                n += y.numel()
        res[mode] = math.exp(nll / max(n, 1))
    for l, s in zip(model.layers, saved): l['p'].ang.data.copy_(s)

    delta = (res["ablated"] - res["normal"]) / res["normal"] * 100
    print("\nNormal: {:.1f}  Ablated: {:.1f}  Delta: {:+.1f}%".format(res["normal"], res["ablated"], delta))
    if delta > 10: print("PHASE CARRIES SEMANTIC INFORMATION")
    elif delta > 3: print("WEAK PHASE SIGNAL")
    else: print("PHASE NOT LOAD-BEARING")
