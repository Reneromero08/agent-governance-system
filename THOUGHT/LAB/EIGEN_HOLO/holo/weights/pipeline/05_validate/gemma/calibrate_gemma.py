"""Port PCA KV cache compression to Gemma 4B. Calibration only.

Collects K,V activations from Gemma 4B, computes PCA per layer,
measures reconstruction at several nominal projection widths.
"""

from pathlib import Path
import sys

import numpy as np
import torch

_LAB = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(_LAB))
try:
    from EIGEN_HOLO.holo.weights.lib.gemma import collect_kv, load_gemma, save_result
finally:
    sys.path.pop(0)


def collect_kv_activations(model, tokenizer, texts, device="cuda"):
    data, active = collect_kv(model, tokenizer, texts, device)
    return data, active, model.config.text_config.hidden_size


def compute_pca_quality(k_data, v_data, k_K, k_V):
    """Compute PCA reconstruction quality (cosine similarity)."""
    # K: [n_samples, kv_dim]
    k_centered = k_data - k_data.mean(dim=0, keepdim=True)
    v_centered = v_data - v_data.mean(dim=0, keepdim=True)

    # SVD
    _, _, Vt_k = torch.linalg.svd(k_centered, full_matrices=False)
    _, _, Vt_v = torch.linalg.svd(v_centered, full_matrices=False)

    # PCA basis
    k_proj = Vt_k[:k_K]  # [k_K, kv_dim]
    v_proj = Vt_v[:k_V]

    # Project and reconstruct
    k_compressed = k_centered @ k_proj.T
    v_compressed = v_centered @ v_proj.T
    k_recon = k_compressed @ k_proj + k_data.mean(dim=0, keepdim=True)
    v_recon = v_compressed @ v_proj + v_data.mean(dim=0, keepdim=True)

    # Cosine similarity
    k_cos = torch.nn.functional.cosine_similarity(
        k_data.reshape(-1), k_recon.reshape(-1), dim=0)
    v_cos = torch.nn.functional.cosine_similarity(
        v_data.reshape(-1), v_recon.reshape(-1), dim=0)

    # Compression ratio
    kv_dim = k_data.shape[-1]
    original = 2 * kv_dim
    compressed = k_K + k_V
    ratio = original / compressed

    return float(k_cos), float(v_cos), ratio, k_proj, v_proj


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print("GEMMA 4B PCA KV CACHE CALIBRATION")
    print("=" * 60)

    # Load model
    print("\n[1/3] Loading Gemma 4B E4B-it...")
    model, tokenizer = load_gemma(device)
    print(f"  Device: {next(model.parameters()).device}")

    # Calibration texts
    texts = [
        "The meaning of life is a philosophical question that has puzzled humanity for centuries.",
        "Artificial intelligence is transforming the way we interact with technology every day.",
        "Deep learning enables complex pattern recognition in vast amounts of data.",
        "The human brain contains approximately eighty-six billion neurons.",
        "Climate change poses significant challenges for future generations.",
        "In mathematics, prime numbers have fascinated researchers for millennia.",
        "The ocean covers more than seventy percent of Earth's surface.",
        "Music has the power to evoke strong emotional responses across cultures.",
        "Space exploration has led to many technological breakthroughs.",
        "Language is the foundation of human communication and collective knowledge.",
        "Quantum mechanics describes behavior at the smallest scales of existence.",
        "Evolution by natural selection explains the diversity of life.",
        "The internet has revolutionized how information is shared globally.",
        "Mathematics provides language for describing universal patterns.",
        "Democracy depends on informed citizenry and free exchange of ideas.",
        "Technology advances through accumulation of knowledge across generations.",
        "The scientific method relies on observation and experimentation.",
        "Art reflects cultural values and emotional landscapes of society.",
        "Economic systems explain resource allocation in complex societies.",
        "The history of science is ideas evolving through observation.",
    ]

    # Collect
    print(f"\n[2/3] Collecting K,V activations from {len(texts)} texts...")
    acts, valid_layers, hidden_dim = collect_kv_activations(model, tokenizer, texts, device)

    # PCA quality at various k
    n_layers_active = len(valid_layers)
    print(f"\n[3/3] PCA reconstruction quality ({n_layers_active} layers)")
    print(f"  {'k_K':>5s} {'k_V':>5s} {'Compress':>10s} {'K_cos':>8s} {'V_cos':>8s}")
    print(f"  {'-'*45}")

    k_configs = [(8, 36), (4, 18), (2, 9), (16, 72), (8, 8)]
    results = {}

    for k_K, k_V in k_configs:
        k_cos_list, v_cos_list = [], []
        for l in valid_layers:
            kc, vc, ratio, _, _ = compute_pca_quality(
                acts[l]['k'].float(), acts[l]['v'].float(), k_K, k_V)
            k_cos_list.append(kc)
            v_cos_list.append(vc)

        avg_k = np.mean(k_cos_list)
        avg_v = np.mean(v_cos_list)
        avg_ratio = hidden_dim * 2 / (k_K + k_V)
        print(f"  {k_K:5d} {k_V:5d} {avg_ratio:10.1f}x {avg_k:8.4f} {avg_v:8.4f}")
        results[f"k{k_K}_v{k_V}"] = {"k_cos": float(avg_k), "v_cos": float(avg_v),
                                       "compression": float(avg_ratio)}

    save_result("gemma_pca_calibration", {
        "n_layers_active": n_layers_active, "hidden_dim": hidden_dim, "results": results,
    })


if __name__ == "__main__":
    main()
