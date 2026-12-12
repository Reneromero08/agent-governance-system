"""Reproducible CPU benchmark of rotation rank using a seeded three-layer Qwen2."""
import argparse
import importlib
import json
from pathlib import Path
import string
import sys

import torch

LAB = Path(__file__).resolve().parents[3]


def build_fixture(root, *, rank=1, width=2):
    """Write a complete tiny checkpoint. The rank-one student deliberately loses information."""
    import transformers as hf
    from safetensors.torch import save_file

    rotation = torch.block_diag(*([torch.tensor([[0., -1.], [1., 0.]])] * (width // 2)))
    config = hf.Qwen2Config(vocab_size=64, hidden_size=16, num_attention_heads=2,
                            num_key_value_heads=2, num_hidden_layers=3, intermediate_size=32,
                            eos_token_id=0, pad_token_id=0, bos_token_id=0)
    config.save_pretrained(root)
    vocab = {t: i for i, t in enumerate(["<|endoftext|>", *string.ascii_letters, "Ġ", ".", ","])}
    tokenizer = hf.Qwen2Tokenizer(vocab=vocab, merges=[])
    tokenizer.save_pretrained(root)
    teacher = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = hf.AutoModelForCausalLM.from_config(config)
        for name, module in model.model.layers[0].named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            wt = name + ".weight"
            u = torch.eye(module.out_features, width)
            svh = (torch.randn(width, module.in_features) * 0.12).half()
            for i, matrix in enumerate((u, u @ rotation, -u)):
                prefix = f"model.language_model.layers.{i}.{wt}"
                teacher[prefix + ".U"] = matrix.half()
                teacher[prefix + ".SVh"] = svh
                layer = model.model.layers[i].get_submodule(name)
                layer.weight.data.copy_(matrix @ svh.float())
    # Split patched and unpatched weights to distinguish opened and unused shards.
    index = {}
    for patchable, filename in [(True, "projections.safetensors"), (False, "base.safetensors")]:
        state = {k: v.contiguous() for k, v in model.state_dict().items()
                 if (k.replace("model.", "model.language_model.", 1) + ".U" in teacher) == patchable}
        save_file(state, root / filename)
        index.update(dict.fromkeys(state, filename))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    writer = importlib.import_module("CAT_CAS.4_holographic.33_mera_compression.7_modular_compress")
    compressed, _ = writer.compress_holo_modular(teacher, {"llm": writer.MODULES["llm"]}, lora_rank=rank)
    torch.save(teacher, root / "teacher.holo")
    torch.save(compressed, root / "compressed.holo")
    temporal = importlib.import_module("CAT_CAS.4_holographic.33_mera_compression.15_temporal_calibration")
    temporal.calibrate_and_merge(root / "teacher.holo", root / "compressed.holo", root / "calibrated.holo")
    cal = importlib.import_module("EIGEN_HOLO.holo.pipeline.04_calibrate.autotune")
    tokens = tokenizer(cal.TEXTS, return_tensors="pt", padding=True, truncation=True, max_length=48)
    cal.calibrate(root, root / "teacher.holo", root / "compressed.holo", root / "autotuned.holo",
                  tokens, epochs=3, lr=0.01)
    return {name: root / (name + ".holo") for name in ("compressed", "calibrated", "autotuned")}


def sweep(root, *, width=2, ranks=(1, 2), repeats=3, max_new_tokens=12):
    """Use the same seeded source, tokenizer and evaluation sequence for each rank."""
    if (not ranks or len(set(ranks)) != len(ranks) or any(r < 1 or r > width for r in ranks)
            or width < 2 or width > 16 or width % 2 or repeats < 1 or max_new_tokens < 1):
        raise ValueError("Use an even width in [2, 16] and distinct ranks in [1, width]")
    runner = importlib.import_module("EIGEN_HOLO.holo.analysis.bench_compare")
    mtp = importlib.import_module("EIGEN_HOLO.holo.pipeline.03_wormhole.mtp_correction")
    root = Path(root)
    root.mkdir()
    reference = None
    summary = {"seed": 42, "width": width, "ranks": {}}
    for rank in ranks:
        case = root / f"rank-{rank}"
        case.mkdir()
        files = build_fixture(case, rank=rank, width=width)
        teacher = case / "teacher.holo"
        tape = case / "correction.pt"
        mtp.build_tape(teacher, files["compressed"], tape)
        result = runner.compare(case, **files, mtp_corrections=tape, teacher_path=teacher,
                                repeats=repeats, max_new_tokens=max_new_tokens)
        baseline = result["variants"]["original"]
        check = (baseline["state_sha256"], result["input_sha256"], baseline["quality"])
        if reference is not None and reference != check:
            raise ValueError("The dense checkpoint or evaluation changed between ranks")
        reference = check
        saved = torch.load(files["compressed"], weights_only=True, map_location="cpu")
        inventory = {suffix: sum(k.endswith("." + suffix) for k in saved)
                     for suffix in ("U", "R_A", "R", "skip", "res_idx")}
        result.update(rotation_rank=rank, width=width, seed=42, encoding=inventory)
        with (case / "report.json").open("x") as stream:
            json.dump(result, stream, allow_nan=False, indent=2)
        rows = {}
        for name, item in result["variants"].items():
            fidelity = item.get("fidelity", {})
            rows[name] = dict(nll=item["quality"]["nll"],
                              tokens_per_second=item["generation"]["tokens_per_second"],
                              tensor_bytes=item["memory"]["model_tensor_bytes"],
                              file_bytes=sum(f["bytes"] for f in item["files"]
                                             if f["role"] not in {"config", "weights", "index"}),
                              relative_error=fidelity.get("relative_error"),
                              collapsed=len(fidelity.get("collapsed", [])),
                              identical_to=item["identical_to"])
            if rows[name]["collapsed"]:
                raise ValueError(f"Rank {rank} {name} lost signal: {fidelity['collapsed']}")
        summary["ranks"][rank] = dict(encoding=inventory, variants=rows)
    with (root / "summary.json").open("x") as stream:
        json.dump(summary, stream, allow_nan=False, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new directory in managed Scratch")
    parser.add_argument("--width", type=int, default=2)
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    args = parser.parse_args()
    sys.path.insert(0, str(LAB))
    try:
        sweep(args.output, width=args.width, ranks=args.ranks, repeats=args.repeats,
              max_new_tokens=args.max_new_tokens)
    finally:
        sys.path.remove(str(LAB))
    print(f"Verified reports in {args.output}")


if __name__ == "__main__":
    main()
