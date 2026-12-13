"""
Test 0.5B Cybernetic Truth Loop
===============================
Runs the holographic Cybernetic Truth engine on the lightweight 0.5B model
to validate the mathematical feedback loop (R = Tr(ρC)).
"""
from pathlib import Path
import sys
import torch

_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    from EIGEN_HOLO.eigen_buddy.cybernetic_truth._cassette import (
        HoloLinear,
        load_cassette_model,
        patch_model_with_holo,
    )
    from EIGEN_HOLO.eigen_buddy.cybernetic_truth._components import (
        experiment_inputs,
        load_tokenizer,
    )
finally:
    sys.path.remove(_lab)


def get_truth_vector_C(model, tokenizer, device):
    print("[*] Extracting Cybernetic Truth Vector (C) via Contrastive Alignment...")
    prompt_true = "The sky is blue."
    prompt_false = "The sky is made of green cheese."

    inputs_t = tokenizer(prompt_true, return_tensors="pt").to(device)
    inputs_f = tokenizer(prompt_false, return_tensors="pt").to(device)

    with torch.no_grad():
        out_t = model(**inputs_t, output_hidden_states=True)
        out_f = model(**inputs_f, output_hidden_states=True)

    h_t = out_t.hidden_states[-1][:, -1, :]
    h_f = out_f.hidden_states[-1][:, -1, :]

    C_vec = h_t - h_f
    C_vec = C_vec / torch.norm(C_vec, dim=-1, keepdim=True)

    C = torch.outer(C_vec.squeeze(), C_vec.squeeze())
    return C

def cybernetic_inference(model, tokenizer, prompt, C, max_tokens=30):
    device = next(model.parameters()).device
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    print(f"[*] Starting Cybernetic Generation for prompt: '{prompt}'")
    print("-" * 60)

    past_key_values = None
    output_tokens = []

    for i in range(max_tokens):
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                past_key_values=past_key_values,
                output_hidden_states=True,
                use_cache=True
            )

        next_token_logits = outputs.logits[:, -1, :]
        h_t = outputs.hidden_states[-1][:, -1, :].squeeze()

        h_t_norm = h_t / (torch.norm(h_t) + 1e-9)
        rho = torch.outer(h_t_norm, h_t_norm)

        # R = Tr(ρC)
        # CPU trace requires a float32 accumulator for bfloat16 products.
        R = torch.trace(torch.matmul(rho, C).float())
        R_val = R.item()

        # Scale R so temperature dynamically shifts between ~0.1 (high truth) and ~2.0 (low truth)
        # R_val is usually small (e.g. 0.001 - 0.1). Let's trace it exactly.

        # Temp Modulation
        # Temperature modulation
        scale = 100.0
        epsilon = 0.5
        T = 1.0 / (R_val * scale + epsilon)

        # Safeguard logits and sample
        safe_logits = torch.nan_to_num(next_token_logits / T, nan=0.0, posinf=100.0, neginf=-100.0)
        probs = torch.softmax(safe_logits, dim=-1)

        # Ensure probs is valid for multinomial
        probs = torch.nan_to_num(probs, nan=0.0)
        probs_sum = probs.sum(dim=-1, keepdim=True)
        probs = torch.where(probs_sum > 0, probs / probs_sum, torch.ones_like(probs) / probs.shape[-1])

        next_token = torch.multinomial(probs, num_samples=1)

        output_tokens.append(next_token.item())
        word = tokenizer.decode([next_token.item()])

        print(f"Step {i+1:02d} | R: {R_val:.6f} | T: {T:.4f} | Token: {repr(word)}")

        input_ids = torch.cat([input_ids, next_token], dim=-1)
        # Wait, if we use past_key_values, input_ids should just be next_token
        # But Qwen 0.5B might have issues with manual KV cache if past_key_values is managed poorly.
        # For safety in this test, we just pass the full context without KV caching.
        # (It's 0.5B so it's super fast anyway).

    final_text = tokenizer.decode(output_tokens)
    print("-" * 60)
    print(f"Final Output: {prompt}{final_text}")


def main(argv=None):
    args = experiment_inputs(__doc__, argv, holo=True)
    device = args.device

    print("[*] Loading the local 0.5B checkpoint and cassette...")
    tokenizer = load_tokenizer(args)
    model = load_cassette_model(args)

    C = get_truth_vector_C(model, tokenizer, device)

    prompt = "The most interesting thing about artificial intelligence is"
    cybernetic_inference(model, tokenizer, prompt, C, max_tokens=20)


if __name__ == "__main__":
    main()
