"""Train Gemma 4B KV cache adapters. Ported from GPT-2 Phase 3.5 blueprint."""
from pathlib import Path
import sys
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

_LAB = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(_LAB))
try:
    from EIGEN_HOLO.holo.weights.lib.gemma import (
        collect_kv, collect_qkv, get_active_layers, load_gemma, save_result,
    )
finally:
    sys.path.pop(0)


# Import adapter classes from GPT-2
_ADAPTER_DIR = str(_LAB / "EIGEN_HOLO/holo/weights/pipeline/03_adapter")
sys.path.insert(0, _ADAPTER_DIR)
try:
    from flat_llm_adapter import (
        LowRankAdapter, EigenProjector, compute_cosine_sim,
    )
finally:
    sys.path.remove(_ADAPTER_DIR)


def collect_kv_activations(model, tokenizer, texts, device="cuda"):
    return collect_kv(model, tokenizer, texts, device, as_float=True)


def train_one_layer(model, tokenizer, layer_idx, acts, k_K, k_V, bn, epochs, lr, device,
                    train_texts, test_texts):
    """Train K and V adapters for a single Gemma layer. Returns (pca_cos, ada_cos) OOS."""
    k_dim = acts[layer_idx]['k_dim']; v_dim = acts[layer_idx]['v_dim']
    num_heads = model.config.text_config.num_attention_heads
    num_kv_heads = model.config.text_config.num_key_value_heads
    head_dim = model.config.text_config.head_dim
    scale = 1.0 / math.sqrt(head_dim)

    # Init PCA projectors
    pk = EigenProjector(k_dim, k_K).to(device); pk.init_from_pca(acts[layer_idx]['k'])
    pv = EigenProjector(v_dim, k_V).to(device); pv.init_from_pca(acts[layer_idx]['v'])

    # Create adapters
    ak = LowRankAdapter(k=k_K, hidden=k_dim, bottleneck=bn, seed=42).to(device)
    av = LowRankAdapter(k=k_V, hidden=v_dim, bottleneck=bn, seed=43).to(device)
    ak.set_residual_subspace(pk.get_pca_vectors())
    av.set_residual_subspace(pv.get_pca_vectors())

    train_qkv = collect_qkv(model, tokenizer, train_texts, device, layer_idx)

    # Train
    opt = torch.optim.Adam(list(ak.parameters()) + list(av.parameters()), lr=lr)
    # Q has dim [seq, q_dim], K has [seq, k_dim], V has [seq, v_dim]
    # Gemma uses GQA: Q has num_heads*head_dim, K/V have num_kv_heads*head_dim
    # Restructure for attention computation: expand K,V heads to match Q
    for _ in range(epochs):
        for qi, ki, vi in train_qkv:
            opt.zero_grad()
            # Expand K,V for GQA: repeat each KV head for the corresponding Q heads
            n_groups = num_heads // num_kv_heads
            q_r = qi.reshape(-1, num_heads, head_dim).transpose(0, 1)  # [H, seq, d]
            k_r = ki.reshape(-1, num_kv_heads, head_dim).transpose(0, 1).repeat_interleave(n_groups, dim=0)  # [H, seq, d]
            v_r = vi.reshape(-1, num_kv_heads, head_dim).transpose(0, 1).repeat_interleave(n_groups, dim=0)

            # Compress + decompress (projectors operate in float32)
            kc = pk.compress(ki.float()); kp = pk.decompress(kc)
            vc = pv.compress(vi.float()); vp = pv.decompress(vc)
            ka = ak(kc, kp); va = av(vc, vp)

            # Attention with original vs adapted
            ka_r = ka.reshape(-1, num_kv_heads, head_dim).transpose(0,1).repeat_interleave(n_groups, dim=0)
            va_r = va.reshape(-1, num_kv_heads, head_dim).transpose(0,1).repeat_interleave(n_groups, dim=0)
            # Attention with original vs adapted (match half precision)
            dtype = q_r.dtype
            k_r_h = k_r.to(dtype); v_r_h = v_r.to(dtype)
            orig_attn = torch.matmul(q_r, k_r_h.transpose(-2,-1)) * scale
            orig_attn = F.softmax(orig_attn, dim=-1) @ v_r_h
            ka_r_h = ka_r.to(dtype); va_r_h = va_r.to(dtype)
            ada_attn = torch.matmul(q_r, ka_r_h.transpose(-2,-1)) * scale
            ada_attn = F.softmax(ada_attn, dim=-1) @ va_r_h

            loss = F.mse_loss(ada_attn.float(), orig_attn.float())
            loss.backward(); opt.step()

    # Evaluate on test
    test_qkv = collect_qkv(model, tokenizer, test_texts, device, layer_idx)
    pca_cos_list, ada_cos_list = [], []
    for qi, ki, vi in test_qkv:
        with torch.no_grad():
            n_groups = num_heads // num_kv_heads
            q_r = qi.reshape(-1, num_heads, head_dim).transpose(0,1)
            k_r = ki.reshape(-1, num_kv_heads, head_dim).transpose(0,1).repeat_interleave(n_groups, dim=0)
            v_r = vi.reshape(-1, num_kv_heads, head_dim).transpose(0,1).repeat_interleave(n_groups, dim=0)
            kc = pk.compress(ki.float()); kp = pk.decompress(kc)
            vc = pv.compress(vi.float()); vp = pv.decompress(vc)
            ka = ak(kc, kp); va = av(vc, vp)
            ka_r = ka.reshape(-1, num_kv_heads, head_dim).transpose(0,1).repeat_interleave(n_groups, dim=0)
            va_r = va.reshape(-1, num_kv_heads, head_dim).transpose(0,1).repeat_interleave(n_groups, dim=0)
            dtype = q_r.dtype
            k_r_h = k_r.to(dtype); v_r_h = v_r.to(dtype)
            orig_attn = F.softmax(torch.matmul(q_r,k_r_h.transpose(-2,-1))*scale, dim=-1) @ v_r_h
            kp_r = kp.reshape(-1, num_kv_heads, head_dim).transpose(0,1).repeat_interleave(n_groups, dim=0)
            vp_r = vp.reshape(-1, num_kv_heads, head_dim).transpose(0,1).repeat_interleave(n_groups, dim=0)
            kp_r_h = kp_r.to(dtype); vp_r_h = vp_r.to(dtype)
            pca_attn = F.softmax(torch.matmul(q_r,kp_r_h.transpose(-2,-1))*scale, dim=-1) @ vp_r_h
            ka_r_h = ka_r.to(dtype); va_r_h = va_r.to(dtype)
            ada_attn = F.softmax(torch.matmul(q_r,ka_r_h.transpose(-2,-1))*scale, dim=-1) @ va_r_h
            pca_cos_list.append(compute_cosine_sim(orig_attn, pca_attn))
            ada_cos_list.append(compute_cosine_sim(orig_attn, ada_attn))
    return float(np.mean(pca_cos_list)), float(np.mean(ada_cos_list))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("="*60); print("GEMMA 4B ADAPTER TRAINING"); print("="*60)

    print("\nLoading Gemma 4B...")
    model, tokenizer = load_gemma(device)
    active = get_active_layers(model)
    print(f"Layers with separate K and V projections: {len(active)}")

    texts = [
        "The meaning of life is a philosophical question.",
        "Artificial intelligence is transforming technology every day.",
        "Deep learning enables complex pattern recognition.",
        "The human brain contains billions of neurons.",
        "Climate change poses significant challenges.",
        "Prime numbers have fascinated mathematicians for millennia.",
        "The ocean covers most of Earth's surface.",
        "Music evokes strong emotional responses across cultures.",
    ]
    test_texts = [
        "Space exploration has led to technological breakthroughs.",
        "Language is the foundation of human communication.",
    ]

    print(f"\nCollecting activations from {len(texts)} texts...")
    acts, active = collect_kv_activations(model, tokenizer, texts, device)
    print(f"  Collected from {len(active)} layers")

    k_K, k_V, bn = 8, 36, 64
    n_train = len(active)

    print(f"\nTraining adapters at k_K={k_K}, k_V={k_V}, bn={bn} on {n_train} layers...")
    t0 = time.time()
    results = []
    for i in range(n_train):
        li = active[i]
        try:
            pc, ac = train_one_layer(model, tokenizer, li, acts, k_K, k_V, bn, 10, 1e-3, device, texts, test_texts)
        except Exception as e:
            print(f"  L{li:2d}: ERROR: {e}")
            continue
        if pc is not None and ac is not None and math.isfinite(pc) and math.isfinite(ac):
            results.append((li, pc, ac))
            print(f"  L{li:2d}: PCA={pc:.4f}  Ada={ac:.4f}  delta={ac-pc:+.4f}")
        else:
            print(f"  L{li:2d}: NaN — skipping")

    dt = time.time() - t0
    report = adapter_report(results, n_train, k_K, k_V, bn)
    print(f"  Avg ({len(results)}/{n_train} layers) PCA={report['avg_pca']:.4f}  "
          f"Ada={report['avg_ada']:.4f}  dt={dt:.1f}s")
    save_result("adapter_results", report)


def adapter_report(results, attempted, k_K, k_V, bn):
    if not results:
        raise ValueError("No Gemma layers produced finite scores")
    return {
        "k_K": k_K, "k_V": k_V, "bn": bn,
        "layers_attempted": attempted, "layers_trained": len(results),
        "avg_pca": float(np.mean([r[1] for r in results])),
        "avg_ada": float(np.mean([r[2] for r in results])),
        "results": [[int(i), float(p), float(a)] for i, p, a in results],
    }


if __name__ == "__main__":
    main()
