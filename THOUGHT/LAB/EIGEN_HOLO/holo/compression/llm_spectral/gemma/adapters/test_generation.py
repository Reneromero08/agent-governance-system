"""Summarize saved Gemma adapter scores. This entry point runs no generation."""
import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent


def load_gemma():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        "google/gemma-4-E4B-it", quantization_config=quant, device_map="auto",
        dtype=torch.float16, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-4-E4B-it", trust_remote_code=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token_id = tokenizer.eos_token_id
    model.eval()
    return model, tokenizer


def main():
    with (OUT_DIR / "adapter_results.json").open() as stream:
        res = json.load(stream)
    print(f"Saved attention cosine over {len(res['results'])} reported layers "
          f"(K={res['k_K']}, V={res['k_V']})")
    print(f"PCA={res['avg_pca']:.4f}, adapter={res['avg_ada']:.4f}, "
          f"delta={res['avg_ada']-res['avg_pca']:+.4f}")
    print("No generation ran. See ADAPTER_REPORT.md for the separate generation check.")


if __name__ == "__main__":
    main()
