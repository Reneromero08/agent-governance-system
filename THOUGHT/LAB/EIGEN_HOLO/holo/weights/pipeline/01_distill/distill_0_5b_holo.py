"""
0.5B Holographic Distiller
==========================
Rapid prototyping script to test the holographic engine on the 0.5B model.
"""

import argparse
from pathlib import Path
import sys

import torch
from safetensors import safe_open

_lab = str(Path(__file__).resolve().parents[5])
sys.path.insert(0, _lab)
try:
    from _lib.env_paths import qwen_05b_dir, qwen_05b_holo
finally:
    sys.path.remove(_lab)

MODEL_FILE = str(qwen_05b_dir() / "model.safetensors")
OUTPUT_PATH = str(qwen_05b_holo())

RANK_K = 128  # Even smaller rank for 0.5B

def compress_tensor(tensor: torch.Tensor, k: int) -> tuple:
    if tensor.ndim != 2:
        return tensor
    
    orig_dtype = tensor.dtype
    t_f32 = tensor.to(torch.float32)
    U, S, Vh = torch.linalg.svd(t_f32, full_matrices=False)
    
    k = min(k, U.size(1))
    U_k = U[:, :k]
    S_k = S[:k]
    Vh_k = Vh[:k, :]
    
    SVh_k = (S_k.unsqueeze(1) * Vh_k).to(orig_dtype)
    U_k = U_k.to(orig_dtype)
    return U_k, SVh_k

def main(*, output=None):
    source = Path(MODEL_FILE)
    target = Path(output or OUTPUT_PATH)
    if not source.is_file():
        raise FileNotFoundError(f"Missing {source}. Set THOUGHT_QWEN_05B_DIR to the checkpoint directory.")
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {target}. Choose a new --output file.")
    print(f"[*] Compressing {source}")
    holo_state_dict = {}

    with safe_open(source, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        print(f"[*] Found {len(keys)} tensors.")
        
        for i, key in enumerate(keys):
            tensor = f.get_tensor(key)
            if tensor.ndim == 2:
                U_k, SVh_k = compress_tensor(tensor, RANK_K)
                holo_state_dict[key + ".U"] = U_k.clone()
                holo_state_dict[key + ".SVh"] = SVh_k.clone()
            else:
                holo_state_dict[key] = tensor.clone()
                
            if i % 50 == 0:
                print(f"  Processed {i}/{len(keys)}")
                
    print(f"[*] Saving holographic dict to {target}...")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        torch.save(holo_state_dict, stream)

    final_size = target.stat().st_size / 1024**2
    print(f"[*] Distillation Complete! Final Holo Size: {final_size:.2f} MB")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New Holo file. Existing files are never overwritten.")
    main(output=parser.parse_args().output)
