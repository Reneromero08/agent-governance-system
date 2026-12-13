"""Step 3: PCA-compressed generation on Gemma 4B."""
from pathlib import Path
import sys
import time

import torch

_LAB = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(_LAB))
try:
    from EIGEN_HOLO.holo.weights.lib.gemma import (
        MAX_NEW_TOKENS, calibrate_pca, generate, load_gemma as load_model, save_result, score,
    )
    from FORMULA.baselines.v4.phase4a.phase4a_prompts import TEST_PROMPTS, verify_answer
finally:
    sys.path.pop(0)


def make_compression_hooks(model, proj_k, proj_v, mean_k, mean_v):
    """Install hooks that replace K,V with PCA compressed->decompressed versions."""
    layers = model.model.language_model.layers
    hooks = []
    def mk(li):
        pk, mk = proj_k[li], mean_k[li]
        def h(mod, inp, out):
            c = (out - mk) @ pk.T; out.copy_(c @ pk + mk)
        return h
    def mv(li):
        pv, mv = proj_v[li], mean_v[li]
        def h(mod, inp, out):
            c = (out - mv) @ pv.T; out.copy_(c @ pv + mv)
        return h
    for i in proj_k:
        for name, mod in layers[i].self_attn.named_modules():
            if name == 'k_proj': hooks.append(mod.register_forward_hook(mk(i)))
            elif name == 'v_proj': hooks.append(mod.register_forward_hook(mv(i)))
    return hooks

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("="*60); print("STEP 3: PCA-Compressed Gemma 4B Validation"); print("="*60)

    model, tokenizer = load_model(device)
    print(f"Model loaded on {next(model.parameters()).device}")

    # Calibrate PCA
    print("Calibrating PCA from single text...")
    t0 = time.time()
    proj_k, proj_v, mean_k, mean_v = calibrate_pca(model, tokenizer, 8, 36, device)
    n_active = len(proj_k)
    print(f"  {n_active} layers with PCA projectors ({time.time()-t0:.1f}s)")

    # Baseline (no compression)
    prompts = [p for p in TEST_PROMPTS if p["id"] in ["F1","F2","F3","F5","F6","R1","R2","R3","R5","R6"]]
    print("Baseline")
    base = score(model, tokenizer, prompts, verify_answer, device)
    print("Compressed (K=8, V=36)")
    hooks = make_compression_hooks(model, proj_k, proj_v, mean_k, mean_v)
    try:
        compressed = score(model, tokenizer, prompts, verify_answer, device)
    finally:
        for hook in hooks:
            hook.remove()

    ba, ca = base["accuracy"], compressed["accuracy"]
    print(f"Baseline {ba:.3f}, compressed {ca:.3f}, delta {ca - ba:+.3f}")
    save_result("step3_results", {
        "baseline_acc": ba, "compressed_acc": ca, "delta": ca - ba,
        "baseline": base, "compressed": compressed, "max_new_tokens": MAX_NEW_TOKENS,
    })


if __name__ == "__main__":
    main()
