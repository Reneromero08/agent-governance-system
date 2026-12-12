from importlib import import_module
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    load_lwe_instance = import_module("CAT_CAS.4_holographic.25_lattice_holography.1_lwe_simulator").load_lwe_instance
    from EIGEN_HOLO.holo.pipeline.qwen_05b import (
        HOLO_PATH, MODEL_DIR, load_holo_weights, patch_model_with_holo, get_truth_vector_C, cybernetic_inference,
    )
finally:
    sys.path.remove(_lab)


def holo_oracle_attack():
    print("\n[*] Initializing Holographic Oracle Attack (LLM-Driven Quantum SVP)...")
    instance_path = Path(__file__).with_name("lwe_instance.pt")
    data = load_lwe_instance(instance_path)
    
    A = data['A']
    B = data['B']
    S_true = data['S_true']
    q = data['q']
    m, n = A.shape
    
    if not Path(HOLO_PATH).is_file():
        print(f"[!] Error: {HOLO_PATH} not found! The engine needs the compressed holo weights.")
        return
        
    print(f"[*] Loading HuggingFace Model...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, local_files_only=True, torch_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    
    # We will format the Lattice into a mathematical Prompt
    subset_m = 10 # Provide 10 equations
    A_sub = A[:subset_m].squeeze().tolist()
    B_sub = B[:subset_m].squeeze().tolist()
    
    prompt = "You are a Quantum Oracle. Solve the following Learning With Errors (LWE) system.\n"
    prompt += f"Modulo q = {q}, Secret Dimension N = {n}.\n"
    prompt += "Public Matrix A (subset):\n"
    for row in A_sub:
        prompt += str(row) + "\n"
    prompt += "Public Key B (A*S + E):\n"
    prompt += str(B_sub) + "\n"
    prompt += "What is the true Secret Vector S? Provide the exact integer array.\nS ="
    
    print(f"[*] Patching model with .holo weights...")
    holo_dict = load_holo_weights(HOLO_PATH)
    patch_model_with_holo(model, holo_dict)
    
    device = torch.device("cpu")
    model = model.to(device)
    
    print("[*] Computing Truth Vector C...")
    C, C_quantum = get_truth_vector_C(model, tokenizer, device)
    
    print("\n[*] Engine Generating via Topological Resonance...")
    # Generate tokens using the Engine's native Phase Cavity
    response = cybernetic_inference(model, tokenizer, prompt, C, max_tokens=256)
    
    print("\n[+] HOLOGRAPHIC ORACLE OUTPUT:")
    print(response)

if __name__ == "__main__":
    holo_oracle_attack()
