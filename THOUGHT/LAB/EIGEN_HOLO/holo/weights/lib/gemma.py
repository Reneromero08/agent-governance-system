"""Shared 4-bit Gemma setup and reporting. Model dependencies load on demand."""
from contextlib import ExitStack
import json
from pathlib import Path
from uuid import uuid4

from _lib import env_paths


MODEL_ID = "google/gemma-4-E4B-it"
MAX_NEW_TOKENS = 150


def load_gemma(device="cuda"):
    """Keep the legacy device argument. Transformers handles automatic placement."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=quant, device_map="auto",
        dtype=torch.float16, trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model.eval()
    return model, tokenizer


def get_active_layers(model):
    """Shared-KV layers have no independent K/V projections to capture."""
    layers = model.model.language_model.layers
    return [i for i, layer in enumerate(layers)
            if all(getattr(layer.self_attn, key, None) is not None for key in ("k_proj", "v_proj"))]


def _capture(model, tokenizer, texts, device, indices, keys, max_length, *, cpu=False):
    """One tensor per prompt and projection. Always detach hooks, even on failure."""
    import torch

    layers = model.model.language_model.layers
    data = {i: {key: [] for key in keys} for i in indices}
    if not data:
        raise ValueError("No Gemma layers with separate K/V projections")

    def capture(rows):
        def hook(module, inputs, output):
            tensor = output.detach()
            rows.append(tensor.cpu() if cpu else tensor)
        return hook

    with ExitStack() as stack, torch.no_grad():
        for i, projections in data.items():
            for key, rows in projections.items():
                module = getattr(layers[i].self_attn, key + "_proj")
                stack.enter_context(module.register_forward_hook(capture(rows)))
        for n, text in enumerate(texts, 1):
            messages = [{"role": "user", "content": text}]
            chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(chat, return_tensors="pt", truncation=True, max_length=max_length)
            model(**inputs.to(device))
            for i, projections in data.items():
                if any(len(rows) != n for rows in projections.values()):
                    raise ValueError(f"Expected one capture per projection at layer {i}, prompt {n}")
                if len({rows[-1].shape[:-1] for rows in projections.values()}) != 1:
                    raise ValueError(f"Misaligned projections at layer {i}, prompt {n}")
    if not data[indices[0]]["k"]:
        raise ValueError("Expected at least one Gemma prompt")
    return data


def collect_qkv(model, tokenizer, texts, device, layer):
    data = _capture(model, tokenizer, texts, device, [layer], "qkv", 128)[layer]
    return list(zip(data["q"], data["k"], data["v"], strict=True))


def collect_kv(model, tokenizer, texts, device, *, as_float=False):
    import torch

    active = get_active_layers(model)
    data = _capture(model, tokenizer, texts, device, active, "kv", 256, cpu=True)
    result = {}
    for i, projections in data.items():
        result[i] = {}
        for key, rows in projections.items():
            packed = torch.cat([x.reshape(-1, x.shape[-1]) for x in rows])
            result[i][key] = packed.float() if as_float else packed
            result[i][key + "_dim"] = packed.shape[-1]
    return result, active


def calibrate_pca(model, tokenizer, k_K=8, k_V=36, device="cuda"):
    """Fit both generation probes on the same single calibration prompt."""
    import torch

    texts = ["The meaning of life is a philosophical question that has puzzled humanity."]
    data = _capture(model, tokenizer, texts, device, get_active_layers(model), "kv", 256)
    proj_k, proj_v, mean_k, mean_v = {}, {}, {}, {}
    for i, projections in data.items():
        for key, rank, basis, mean in (("k", k_K, proj_k, mean_k), ("v", k_V, proj_v, mean_v)):
            x = projections[key][0]
            x = x.reshape(-1, x.shape[-1]).float()
            mean[i] = x.mean(dim=0, keepdim=True)
            _, _, vh = torch.linalg.svd(x - mean[i], full_matrices=False)
            basis[i] = vh[:rank]
    return proj_k, proj_v, mean_k, mean_v


def generate(model, tokenizer, prompt, T=0.7, max_t=MAX_NEW_TOKENS, device="cuda"):
    import torch

    messages = [{"role": "user", "content": prompt}]
    chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(chat, return_tensors="pt", truncation=True, max_length=4096).to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_t, do_sample=True, temperature=T,
                             top_p=0.9, pad_token_id=tokenizer.eos_token_id)
    ids = out.sequences[0] if hasattr(out, "sequences") else out[0]
    return tokenizer.decode(ids[inputs.input_ids.shape[1]:], skip_special_tokens=True)


def score(model, tokenizer, prompts, verify_answer, device):
    """Use identical sampling settings and fresh counters for each condition."""
    correct = total = 0
    for entry in prompts:
        text = generate(model, tokenizer, entry["prompt"], device=device)
        verdict = None
        if entry.get("verification_type", "none") != "none" and entry.get("ground_truth"):
            verdict, _ = verify_answer(text, entry)
        if verdict is not None:
            total += 1
            correct += int(bool(verdict))
        print(f"  {entry['id']} verified={verdict}  {text[:60]}")
    if not total:
        raise ValueError("No verifiable Gemma outputs")
    return {"correct": correct, "total": total, "accuracy": correct / total}


def save_result(stem, data):
    """Keep historical measurements read-only and give each run a fresh file."""
    if not stem.isidentifier():
        raise ValueError("Expected a Gemma report name")
    folder = env_paths.outputs_dir("holo/gemma").resolve()
    if folder.is_relative_to(Path(__file__).resolve().parents[6]):
        raise ValueError("Gemma results require an output directory outside the checkout")
    payload = json.dumps(data, indent=2, allow_nan=False)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}-{uuid4().hex}.json"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(f"Saved {path}")
    return path
