"""
Out-of-Core Holographic Distillation for Qwen 27B
=================================================
This script reads the massive 27B safetensors model layer-by-layer,
applies Holographic SVD compression (dropping rank), and saves the
tiny resulting eigenvectors to a `.holo` file.
This guarantees minimal RAM usage.
"""

from pathlib import Path

import os
import json
import torch
from safetensors import safe_open

import sys
_lab = str(Path(__file__).resolve().parents[5])
sys.path.insert(0, _lab)
try:
    from EIGEN_HOLO.low_rank import compress_tensor
    from EIGEN_HOLO.holo.weights.lib import distillation as shared
finally:
    sys.path.remove(_lab)


MODEL_DIR = str(shared.env_paths.qwen_27b_dir())
INDEX_PATH = os.path.join(MODEL_DIR, "model.safetensors.index.json")
OUTPUT_DIR = shared.output_dir("distill_27b_holo")
OUTPUT_PATH = str(OUTPUT_DIR / "qwen_27b_k256.holo")
RANK_K = 256  # Massive rank drop to fit in 2GB-4GB total


def main():
    shared.check_new(OUTPUT_PATH)
    print(f"Loading index from: {INDEX_PATH}")
    with open(INDEX_PATH, 'r', encoding='utf-8') as f:
        index = json.load(f)
        
    weight_map = index.get("weight_map", {})
    
    holo_state_dict = {}
    
    # Identify unique files
    unique_files = list(set(weight_map.values()))
    
    # To be extremely memory efficient, we process file by file.
    # We will open one safetensor file, process all weights in it, and then close it.
    print(f"Found {len(unique_files)} safetensor files to process.")
    
    
    for i, file_name in enumerate(unique_files):
        file_path = os.path.join(MODEL_DIR, file_name)
        print(f"[{i+1}/{len(unique_files)}] Processing {file_name}...")
        
        with safe_open(file_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                # Skip vision or MTP if they exist to save space (we just want language model)
                if "vision" in key or "mtp" in key:
                    continue
                
                tensor = f.get_tensor(key)
                
                if tensor.ndim == 2:
                    # Compress
                    U_k, SVh_k = compress_tensor(tensor, RANK_K)
                    holo_state_dict[key + ".U"] = U_k.clone()
                    holo_state_dict[key + ".SVh"] = SVh_k.clone()
                    # Calculate savings
                    orig_size = tensor.numel() * tensor.element_size()
                    new_size = (U_k.numel() + SVh_k.numel()) * U_k.element_size()
                    print(f"  {key}: Compressed {(orig_size - new_size) / 1024**2:.1f} MB (to {new_size/1024**2:.1f} MB)")
                else:
                    holo_state_dict[key] = tensor.clone()
                    
    print(f"Saving holographic dict to {OUTPUT_PATH}...")
    shared.save_new(holo_state_dict, OUTPUT_PATH)
    
    final_size = os.path.getsize(OUTPUT_PATH) / 1024**3
    print(f"Distillation Complete! Final Holo Size: {final_size:.2f} GB")

if __name__ == "__main__":
    main()
