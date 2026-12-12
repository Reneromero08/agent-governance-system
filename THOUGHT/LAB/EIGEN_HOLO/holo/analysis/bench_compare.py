"""Compare an explicit local checkpoint and three numbered LLM cassettes."""
import argparse
import gc
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    patcher = importlib.import_module("CAT_CAS.4_holographic.33_mera_compression.13_patch_model")
    calibration = importlib.import_module("EIGEN_HOLO.holo.pipeline.04_calibrate.autotune")
finally:
    sys.path.remove(_lab)


VARIANTS = ("original", "compressed", "calibrated", "autotuned")
EVALUATION = (
    "A baker folded the dough before placing it in a warm oven.",
    "During low tide, shallow pools formed between the rocks.",
    "When a train enters a tunnel, the view through the windows changes.",
    "Two notebooks and three more notebooks make five notebooks.",
    "An orchestra tunes its instruments before the conductor arrives.",
    "After the rain stopped, a cyclist crossed the wooden bridge.",
)


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _inputs(tokenizer, texts, device):
    """Reject duplicates and calibration prefixes in text and token space."""
    def keys(text):
        normalized = " ".join(text.casefold().split())
        ids = tuple(tokenizer.encode(text, add_special_tokens=False))
        return normalized, ids

    excluded = [keys(text) for text in calibration.TEXTS]
    batches = []
    for text in texts:
        normalized, ids = keys(text)
        if not normalized or len(ids) < 2:
            raise ValueError(f"Insufficient evaluation tokens for {text!r}")
        for other, previous in excluded:
            common = min(len(ids), len(previous))
            if normalized.startswith(other) or other.startswith(normalized) or (
                    common and ids[:common] == previous[:common]):
                raise ValueError(f"Repeated evaluation input or calibration overlap: {text!r}")
        excluded.append((normalized, ids))
        batches.append(torch.tensor([ids], device=device, dtype=torch.long))
    if not batches:
        raise ValueError("At least one evaluation text is required")
    return batches


def _weights(model):
    """Hash deployed tensors in name order, counting tied storage only once."""
    tensors = dict(model.named_parameters())
    tensors.update(model.named_buffers())
    digest = hashlib.sha256()
    storage = {}
    for name, value in sorted(tensors.items()):
        value = value.detach()
        memory = value.untyped_storage()
        storage[(value.device, memory.data_ptr())] = memory.nbytes()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode() + b"\n")
        # Bound host copies for large embedding matrices.
        flat = value.reshape(-1)
        for chunk in flat.split(1024 * 1024):
            digest.update(chunk.contiguous().cpu().view(torch.uint8).numpy())
    return digest.hexdigest(), sum(storage.values())


@torch.inference_mode()
def _quality(model, batches):
    """Token-weighted next-token loss and accuracy on fixed unseen text."""
    nll = 0.0
    labels, predictions = [], []
    for ids in batches:
        logits = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
        target = ids[0, 1:]
        loss = F.cross_entropy(logits, target, reduction="sum")
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite evaluation loss")
        nll += loss.item()
        labels.extend(target.tolist())
        predictions.extend(logits.argmax(-1).tolist())
    mean = nll / len(labels)
    quality = dict(tokens=len(labels), nll=mean, perplexity=math.exp(mean) if mean < 709 else None,
                   accuracy=sum(x == y for x, y in zip(predictions, labels)) / len(labels))
    return quality, predictions


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def _generate(model, tokenizer, batches, max_new_tokens, repeats, device):
    """Time only greedy generation, including prefill. Count EOS when emitted."""
    def generate(ids, limit):
        return model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, num_beams=1,
            max_new_tokens=limit, use_cache=True, eos_token_id=tokenizer.eos_token_id,
            pad_token_id=(tokenizer.pad_token_id if tokenizer.pad_token_id is not None
                          else tokenizer.eos_token_id),
        )

    generate(batches[0], min(2, max_new_tokens))
    _synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    elapsed, count, samples = 0.0, 0, []
    for ids in batches:
        durations = []
        for attempt in range(repeats):
            _synchronize(device)
            start = time.perf_counter()
            result = generate(ids, max_new_tokens)
            _synchronize(device)
            seconds = time.perf_counter() - start
            new = result[0, ids.shape[-1]:].tolist()
            if not new or len(new) > max_new_tokens or seconds <= 0:
                raise ValueError("Invalid generation length or timing")
            if attempt and new != first:
                raise ValueError("Greedy output changed between repetitions")
            first = new
            elapsed += seconds
            count += len(new)
            durations.append(seconds)
        samples.append(dict(tokens=first, continuation=tokenizer.decode(first, skip_special_tokens=True),
                            seconds=durations))
    return dict(generated_tokens=count, seconds=elapsed, tokens_per_second=count / elapsed,
                samples=samples)


def _memory(model_bytes, device):
    # RSS includes the Python runtime and retained allocator pages.
    info = {"model_tensor_bytes": model_bytes}
    if device.type == "cuda":
        info["peak_generation_cuda_bytes"] = torch.cuda.max_memory_allocated(device)
    try:
        import psutil
    except ImportError:
        pass
    else:
        info["process_rss_bytes"] = psutil.Process().memory_info().rss
    return info


@torch.no_grad()
def _fidelity(model, teacher):
    """Compare installed linear maps (including MTP updates) to independent factors."""
    layers = calibration.layers
    targets = layers.teacher_layers(teacher)
    pending = {(wt, i) for wt, group in targets.items() for i in group}
    errors, collapsed = {}, []
    total = error = 0.0
    for name, module in model.named_modules():
        if not isinstance(module, patcher.WormholeLinear):
            continue
        _, i = module.wormhole_key
        wt = name.split(f".layers.{i}.", 1)[-1] + ".weight"
        if (wt, i) not in pending:
            raise ValueError(f"Missing or duplicate teacher projection for {name}")
        pending.remove((wt, i))
        u, svh = module.U.cpu(), module.SVh.cpu()
        if module.correction_u is not None:
            u = torch.cat((u, module.correction_u.cpu()[:, None]), dim=1)
            svh = torch.cat((svh, module.correction_v.cpu()[None, :]))
        target_svh = teacher.get(f"{calibration.PREFIX}.{i}.{wt}.SVh")
        item = layers.projection_error(targets[wt][i], target_svh, u, svh)
        total += item["target_sq"]
        error += item["error_sq"]
        if item["target_sq"] > 0 and item["actual_sq"] == 0:
            collapsed.append(name)
        errors[name] = item
    if not errors or pending or not total:
        raise ValueError(f"Incomplete or empty reference projection set: {sorted(pending)}")
    return dict(relative_error=math.sqrt(error / total), collapsed=collapsed, projections=errors)


def _run(model_dir, variants, *, texts=EVALUATION, weight_types=None, device="cpu",
         max_new_tokens=20, repeats=1, correction_path=None, resolve=None, teacher_path=None):
    from transformers import AutoTokenizer

    if max_new_tokens < 1 or repeats < 1:
        raise ValueError("max_new_tokens and repeats must be positive")
    paths = {}
    for name, path in variants.items():
        if name == "original" and path is None:
            continue
        if name == "original" or path is None:
            raise ValueError(f"Invalid model selection for {name}")
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} cassette: {path}")
        # A paired MTP run applies the tape to the very same compressed file.
        if name == "mtp" and correction_path and path == paths.get("compressed"):
            continue
        if any(path.samefile(other) for other in paths.values()):
            raise ValueError(f"Repeated input file for {name}")
        paths[name] = path
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use cpu or cuda")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    texts = tuple(texts)
    batches = _inputs(tokenizer, texts, device)
    ids = [batch[0].tolist() for batch in batches]
    report = dict(model_dir=str(Path(model_dir).resolve()), torch_version=str(torch.__version__),
                  device=str(device), texts=texts, input_ids=ids, input_sha256=_digest(ids),
                  calibration_texts_sha256=_digest(calibration.TEXTS),
                  max_new_tokens=max_new_tokens, repeats=repeats, greedy=True, variants={})
    teacher = None
    if teacher_path is not None:
        with Path(teacher_path).open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            teacher = torch.load(stream, map_location="cpu", weights_only=True)
        report["teacher"] = dict(path=str(Path(teacher_path).resolve()), sha256=sha)
    base_files, seen_states = {}, {}
    reference = coverage = None
    for name, path in variants.items():
        gc.collect()
        model, stats = patcher.load_local_model(
            model_dir, variant=name, device=device, resolve=resolve,
            correction_path=correction_path if name in {"corrected", "mtp"} else None,
            wormhole_paths=None if path is None else {"llm": path},
            weight_types=None if path is None else weight_types)
        for source in stats["files"]:
            if source["role"] in {"config", "weights", "index"}:
                if base_files.setdefault(source["path"], source["sha256"]) != source["sha256"]:
                    raise ValueError(f"Base checkpoint changed between runs: {source['path']}")
        if name != "original":
            if coverage is not None and coverage != stats["patched_keys"]:
                raise ValueError(f"Inconsistent projection coverage for {name}")
            coverage = stats["patched_keys"]
            if teacher is not None:
                stats["fidelity"] = _fidelity(model, teacher)
        sha, model_bytes = _weights(model)
        quality, predicted = _quality(model, batches)
        if name == "original":
            reference = predicted
        if reference is not None:
            quality["agreement_with_original"] = sum(
                x == y for x, y in zip(reference, predicted)) / len(reference)
            if name != "original":
                base = report["variants"]["original"]["quality"]
                quality["nll_change"] = quality["nll"] - base["nll"]
        generation = _generate(model, tokenizer, batches, max_new_tokens, repeats, device)
        stats.update(state_sha256=sha, identical_to=seen_states.get(sha), quality=quality,
                     generation=generation, memory=_memory(model_bytes, device))
        seen_states.setdefault(sha, name)
        report["variants"][name] = stats
        del model
    return report


def compare(model_dir, *, compressed, calibrated, autotuned, mtp_corrections=None, **options):
    """Optionally include a fifth run applying full-weight corrections to the student."""
    variants = dict(original=None, compressed=compressed, calibrated=calibrated, autotuned=autotuned)
    if mtp_corrections is not None:
        variants["mtp"] = compressed
    return _run(model_dir, variants, correction_path=mtp_corrections, **options)


def main(argv=None, *, mode="compare", resolve=None):
    parser = argparse.ArgumentParser(description=__doc__ if mode == "compare" else f"Evaluate {mode}")
    parser.add_argument("--model-dir", type=Path, required=True)
    if mode == "compare":
        parser.add_argument("--mtp-corrections", type=Path)
    parser.add_argument("--teacher", type=Path, help="Independent per-layer factors for projection error")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--weight-type", action="append",
                        help="Repeat to explicitly select partial coverage, e.g. mlp.down_proj.weight")
    parser.add_argument("--report", type=Path, help="Create a new JSON report. Defaults to stdout.")
    if mode in ("corrected", "mtp"):
        parser.add_argument("--corrections", type=Path, required=(mode == "corrected"))
    roles = VARIANTS[1:] if mode == "compare" else (("compressed",) if mode == "corrected" else (mode,))
    for role in roles:
        parser.add_argument("--" + role, type=Path, required=True)
    args = parser.parse_args(argv)
    if args.report and args.report.exists():
        parser.error(f"Report already exists: {args.report}")
    options = dict(teacher_path=args.teacher, weight_types=args.weight_type, device=args.device, repeats=args.repeats,
                   max_new_tokens=args.max_new_tokens)
    if mode == "compare":
        report = compare(args.model_dir, compressed=args.compressed, calibrated=args.calibrated,
                         autotuned=args.autotuned, mtp_corrections=args.mtp_corrections, **options)
    else:
        report = _run(args.model_dir, {mode: getattr(args, roles[0])}, resolve=resolve,
                      correction_path=getattr(args, "corrections", None), **options)
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    if args.report:
        with args.report.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
        print(f"Saved {args.report}")
        for name, result in report["variants"].items():
            print(f"{name}  patched {result['patched']}  NLL {result['quality']['nll']:.5f}  "
                  f"{result['generation']['tokens_per_second']:.1f} tokens/s  "
                  f"{result['memory']['model_tensor_bytes'] / 2**20:.2f} MiB tensors")
    else:
        print(text)


if __name__ == "__main__":
    main()
