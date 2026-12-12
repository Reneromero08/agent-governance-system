"""Load numbered V2 cassettes using the shared shape-checked patcher."""
from importlib import import_module
import os
from pathlib import Path

import torch

if __package__:
    from . import _wormhole_loader as _layers
    _patcher = import_module(".13_patch_model", __package__)
else:
    import _wormhole_loader as _layers
    _patcher = import_module("13_patch_model")


WH_PATH = str(Path(__file__).with_name("qwen_27b_wormhole_v2.holo"))
MODEL_DIR = os.environ.get(
    "THOUGHT_GGUF_MODEL_DIR", r"F:\LLM_Models\lmstudio-models\Qwen\Qwen3.6-27B"
)
HoloLinear = _patcher.WormholeLinear


def load_v2(path, model_dir, device):
    from transformers import AutoConfig, AutoModelForCausalLM

    groups, svh = _layers.parse_groups(torch.load(path, weights_only=True, map_location="cpu"))
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    model, stats = _patcher.patch_model_with_wormhole(model, groups, svh, device)
    _patcher.load_remaining(model, model_dir, device)
    return model.eval(), stats


def main(path=WH_PATH, model_dir=MODEL_DIR):
    from transformers import AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, stats = load_v2(path, model_dir, device)
    print(f"Patched {stats['patched']} layers, {stats['skipped']} skipped")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
    ids = tokenizer("The catalytic computing paradigm demonstrates that", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        out = model(ids.to(device), output_hidden_states=True)
        top5 = torch.topk(out.logits[:, -1, :].float(), 5).indices[0]
        print(f"Top-5: {[tokenizer.decode([t]) for t in top5]}")
        print(f"Hidden norm: {out.hidden_states[-1].norm():.2f}")


if __name__ == "__main__":
    main()
