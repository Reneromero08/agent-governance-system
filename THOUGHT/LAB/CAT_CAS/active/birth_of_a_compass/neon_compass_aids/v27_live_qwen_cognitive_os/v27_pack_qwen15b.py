#!/usr/bin/env python3
"""Pack official HuggingFace Qwen/Qwen2.5-1.5B-Instruct BF16 safetensors losslessly into flat binary
and record a stock HuggingFace transformers CPU reference logit/token witness for GPU PTX parity."""
from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import time

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

V27_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = V27_DIR.parents[6]
MODEL_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v27_qwen_model"
PACKED_PATH = MODEL_DIR / "qwen15b_packed.bin"
REF_PATH = MODEL_DIR / "hf_reference_witness.json"

N_LAYERS = 28
D_MODEL = 1536
N_Q_HEADS = 12
N_KV_HEADS = 2
HEAD_DIM = 128
D_FF = 8960
VOCAB_SIZE = 151936
BORROW_MLP_BYTES = 3 * D_FF * D_MODEL * 2  # 82,575,360 bytes (78.75 MiB)
LAYER_STRIDE_BYTES = (
    BORROW_MLP_BYTES
    + (2 * D_MODEL * D_MODEL + 2 * (N_KV_HEADS * HEAD_DIM) * D_MODEL) * 2
    + (D_MODEL + 2 * (N_KV_HEADS * HEAD_DIM) + 2 * D_MODEL) * 2
)  # 93,595,648 bytes


def tensor_raw_bf16(f: object, name: str) -> bytes:
    t = f.get_tensor(name).contiguous()
    if t.dtype != torch.bfloat16:
        raise RuntimeError(f"Expected bfloat16 for {name}, got {t.dtype}")
    return t.view(torch.uint16).numpy().tobytes()


def pack_weights() -> dict:
    sf_path = MODEL_DIR / "model.safetensors"
    if not sf_path.is_file():
        raise FileNotFoundError(f"Missing {sf_path}; download Qwen/Qwen2.5-1.5B-Instruct first")

    t0 = time.monotonic()
    if not PACKED_PATH.is_file() or PACKED_PATH.stat().st_size != (
        64 + N_LAYERS * LAYER_STRIDE_BYTES + D_MODEL * 2 + VOCAB_SIZE * D_MODEL * 2
    ):
        with safe_open(str(sf_path), framework="pt", device="cpu") as f, open(PACKED_PATH, "wb") as out:
            hdr = struct.pack(
                "<10I3Q",
                0x51574E37,
                N_LAYERS,
                D_MODEL,
                N_Q_HEADS,
                N_KV_HEADS,
                HEAD_DIM,
                D_FF,
                VOCAB_SIZE,
                0,
                0,
                LAYER_STRIDE_BYTES,
                BORROW_MLP_BYTES,
                0,
            )
            assert len(hdr) == 64
            out.write(hdr)

            for L in range(N_LAYERS):
                p = f"model.layers.{L}"
                chunks = [
                    tensor_raw_bf16(f, f"{p}.mlp.gate_proj.weight"),
                    tensor_raw_bf16(f, f"{p}.mlp.up_proj.weight"),
                    tensor_raw_bf16(f, f"{p}.mlp.down_proj.weight"),
                    tensor_raw_bf16(f, f"{p}.self_attn.q_proj.weight"),
                    tensor_raw_bf16(f, f"{p}.self_attn.k_proj.weight"),
                    tensor_raw_bf16(f, f"{p}.self_attn.v_proj.weight"),
                    tensor_raw_bf16(f, f"{p}.self_attn.o_proj.weight"),
                    tensor_raw_bf16(f, f"{p}.self_attn.q_proj.bias"),
                    tensor_raw_bf16(f, f"{p}.self_attn.k_proj.bias"),
                    tensor_raw_bf16(f, f"{p}.self_attn.v_proj.bias"),
                    tensor_raw_bf16(f, f"{p}.input_layernorm.weight"),
                    tensor_raw_bf16(f, f"{p}.post_attention_layernorm.weight"),
                ]
                layer_bytes = sum(len(c) for c in chunks)
                if layer_bytes != LAYER_STRIDE_BYTES:
                    raise RuntimeError(f"Layer {L} byte mismatch: {layer_bytes} != {LAYER_STRIDE_BYTES}")
                for c in chunks:
                    out.write(c)

            out.write(tensor_raw_bf16(f, "model.norm.weight"))
            out.write(tensor_raw_bf16(f, "model.embed_tokens.weight"))

    pack_s = round(time.monotonic() - t0, 2)

    # Stock HuggingFace CPU reference on a short real prompt to verify exact PTX forward-pass parity!
    if not REF_PATH.is_file():
        t1 = time.monotonic()
        tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(MODEL_DIR), dtype=torch.bfloat16, local_files_only=True
        )
        model.eval()
        prompt = "Question: What is the capital of France?\nAnswer: The capital of France is"
        ids = tok.encode(prompt, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long)
        gen_ids = list(ids)
        step_top1 = []
        with torch.no_grad():
            for _ in range(4):
                out = model(torch.tensor([gen_ids], dtype=torch.long))
                logits = out.logits[0, -1].float()
                top_v, top_i = logits.topk(5)
                nxt = int(top_i[0].item())
                gen_ids.append(nxt)
                step_top1.append({
                    "token_id": nxt,
                    "token_text": tok.decode([nxt]),
                    "top5_ids": [int(x) for x in top_i.tolist()],
                    "top5_logits": [round(float(x), 4) for x in top_v.tolist()],
                })
        ref = {
            "model_repo": "Qwen/Qwen2.5-1.5B-Instruct",
            "packed_bytes": PACKED_PATH.stat().st_size,
            "layer_stride_bytes": LAYER_STRIDE_BYTES,
            "borrow_mlp_bytes": BORROW_MLP_BYTES,
            "prompt": prompt,
            "prompt_ids": ids,
            "generated_ids": gen_ids[len(ids):],
            "generated_text": tok.decode(gen_ids[len(ids):]),
            "steps": step_top1,
            "hf_cpu_ref_seconds": round(time.monotonic() - t1, 2),
        }
        REF_PATH.write_text(json.dumps(ref, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
    else:
        ref = json.loads(REF_PATH.read_text(encoding="ascii"))

    # Quick SHA-256 of first 16 MB of safetensors for model provenance pinning
    with open(sf_path, "rb") as fh:
        sf_head16_sha = hashlib.sha256(fh.read(16 * 1024 * 1024)).hexdigest()
    return {
        "packed_path": str(PACKED_PATH),
        "packed_bytes": PACKED_PATH.stat().st_size,
        "pack_seconds": pack_s,
        "safetensors_head16mb_sha256": sf_head16_sha,
        "hf_reference": ref,
    }


if __name__ == "__main__":
    print(json.dumps(pack_weights(), indent=2, ensure_ascii=True))
