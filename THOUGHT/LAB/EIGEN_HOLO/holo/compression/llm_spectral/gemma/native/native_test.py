"""Native PCA integration test: return new tensors from hooks instead of in-place copy."""
from pathlib import Path
import sys
import torch

_LAB = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(_LAB))
try:
    from EIGEN_HOLO.holo.weights.lib.gemma import (
        MAX_NEW_TOKENS, calibrate_pca as calibrate_pca_from_model, load_gemma, save_result, score,
    )
    from FORMULA.baselines.v4.phase4a.phase4a_prompts import TEST_PROMPTS, verify_answer
finally:
    sys.path.pop(0)


def install_native_compression(model, proj_k, proj_v, mean_k, mean_v, device="cuda"):
    """Replace k_proj/v_proj forward hooks with RETURNABLE compression hooks.
    Instead of out.copy_(), we return a new tensor. This prevents in-place side effects.
    """
    layers = model.model.language_model.layers
    hooks = []

    for i in proj_k:
        pk, mk = proj_k[i].to(device), mean_k[i].to(device)
        pv, mv = proj_v[i].to(device), mean_v[i].to(device)

        def make_k_hook(li, pk_local, mk_local):
            def hook(module, input, output):
                c = (output.float() - mk_local) @ pk_local.T
                result = (c @ pk_local + mk_local).to(output.dtype)
                return result
            return hook

        def make_v_hook(li, pv_local, mv_local):
            def hook(module, input, output):
                c = (output.float() - mv_local) @ pv_local.T
                result = (c @ pv_local + mv_local).to(output.dtype)
                return result
            return hook

        for name, mod in layers[i].self_attn.named_modules():
            if name == 'k_proj':
                hooks.append(mod.register_forward_hook(make_k_hook(i, pk.clone(), mk.clone())))
            elif name == 'v_proj':
                hooks.append(mod.register_forward_hook(make_v_hook(i, pv.clone(), mv.clone())))

    return hooks


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_gemma(device)
    configs = [(8, 36), (16, 72), (32, 144), (64, 288)]
    prompts = [p for p in TEST_PROMPTS if p["id"] in ("F1", "F2", "F3", "F5", "R1", "R2", "R3", "R5")]

    print("Baseline")
    baseline = score(model, tokenizer, prompts, verify_answer, device)
    variants = []
    for k_K, k_V in configs:
        print(f"Compressed (K={k_K}, V={k_V})")
        factors = calibrate_pca_from_model(model, tokenizer, k_K, k_V, device)
        hooks = install_native_compression(model, *factors, device)
        try:
            result = score(model, tokenizer, prompts, verify_answer, device)
        finally:
            for hook in hooks:
                hook.remove()
        variants.append({"k_K": k_K, "k_V": k_V, **result})

    save_result("native_test", {
        "baseline_acc": baseline["accuracy"], "baseline": baseline,
        "compressed": variants, "max_new_tokens": MAX_NEW_TOKENS,
    })


if __name__ == "__main__":
    main()
