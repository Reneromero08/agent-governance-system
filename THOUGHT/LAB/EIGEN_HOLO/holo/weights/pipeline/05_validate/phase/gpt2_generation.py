"""Run native GPT-2 with the phase experiment's K/V codecs at every layer.

The cache stores low-rank codes. Only the current attention call sees decoded
keys and values. Score natural held-out tokens separately from greedy samples.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

if __package__:
    from . import tasks_345 as phase
else:
    _here = str(Path(__file__).resolve().parent)
    sys.path.insert(0, _here)
    try:
        import tasks_345 as phase
    finally:
        sys.path.remove(_here)


class ProjectedCache(DynamicCache):
    """Compress across the concatenated heads, exactly as in the fitted PCA."""

    def __init__(self, config, codecs):
        if len(codecs) != config.n_layer:
            raise ValueError("Supply one pair of K/V projectors for every layer")
        super().__init__(config=config)
        self.codecs = codecs

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if self.codecs[layer_idx] is None:
            return super().update(key_states, value_states, layer_idx, *args, **kwargs)
        projectors, adapters = self.codecs[layer_idx]
        batch, heads, _, head_dim = key_states.shape
        codes = []
        for tensor, p in zip((key_states, value_states), projectors, strict=True):
            flat = tensor.transpose(1, 2).flatten(2)
            codes.append(p.compress(flat).unsqueeze(1))
        cached = super().update(*codes, layer_idx, *args, **kwargs)
        decoded = []
        for i, (code, p) in enumerate(zip(cached, projectors, strict=True)):
            z = code.squeeze(1)
            x = p.decompress(z)
            if adapters is not None:
                x = adapters[i](z, x)
            decoded.append(x.reshape(batch, -1, heads, head_dim).transpose(1, 2))
        return tuple(decoded)


def cache_bytes_per_position(cache, config, batch, length):
    """Check all layers were used. Count only persistent K/V tensor storage."""
    if len(cache.layers) != config.n_layer:
        raise ValueError("Incomplete cache")
    total = 0
    for layer in cache.layers:
        for tensor in (layer.keys, layer.values):
            if tensor is None or tensor.shape[0] != batch or tensor.shape[-2] != length:
                raise ValueError("Missing or misaligned cache entry")
            total += tensor.untyped_storage().nbytes()
    return total / (batch * length)


def fit_layers(captured, heads, rank):
    layers = []
    for i in range(len(captured)):
        projectors = phase.fit_projectors(captured[i], rank)
        train = phase.encode_rows(projectors, captured[i], heads)
        layers.append((projectors, train))
    return layers


def codecs_for(layers, heads, *, weight=None, seed=42, epochs=10):
    """None gives PCA alone. Zero trains adapters with attention MSE alone."""
    codecs = []
    for projectors, train in layers:
        adapters = None
        if weight is not None:
            bases = [p.get_pca_vectors() for p in projectors]
            adapters = phase.fit_adapters(bases, train, heads, 64, epochs, weight, seed)
            for a in adapters:
                a.eval().requires_grad_(False)
        codecs.append((projectors, adapters))
    return codecs


def batches(tokenizer, texts, batch_size):
    """Left pad to generate from the final non-padding token in every row."""
    rows = [tokenizer(text, return_tensors="pt")["input_ids"][0] for text in texts]
    if any(len(row) < 2 for row in rows):
        raise ValueError("Scoring requires at least two tokens per prompt")
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
    for start in range(0, len(rows), batch_size):
        group = order[start:start + batch_size]
        ids = torch.full((len(group), len(rows[group[-1]])), tokenizer.eos_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, idx in enumerate(group):
            ids[i, -len(rows[idx]):] = rows[idx]
            mask[i, -len(rows[idx]):] = 1
        yield group, ids, mask


@torch.inference_mode()
def evaluate(model, tokenizer, texts, codecs, *, batch_size=24, steps=12):
    """Score fixed natural text, then free-run with fresh caches on the same prompts."""
    def new_cache():
        if codecs is None:
            return DynamicCache(config=model.config)
        return ProjectedCache(model.config, codecs)

    if model.training:
        raise ValueError("Set the model to eval mode before scoring")
    model_device = next(model.parameters()).device
    results = [None] * len(texts)
    sizes = set()
    eos = tokenizer.eos_token_id
    for indices, ids, mask in batches(tokenizer, texts, batch_size):
        if ids.shape[1] + steps > model.config.n_positions:
            raise ValueError("Generation exceeds the model context")
        ids, mask = ids.to(model_device), mask.to(model_device)
        positions = (mask.cumsum(-1) - 1).clamp_min(0)
        cache = new_cache()
        logits = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                       past_key_values=cache, use_cache=True).logits
        sizes.add(cache_bytes_per_position(cache, model.config, *ids.shape))
        # The first real token has no preceding context. Ignore all padding.
        valid = mask[:, :-1].bool()
        scores = logits[:, :-1][valid].float()
        labels = ids[:, 1:][valid]
        loss = F.cross_entropy(scores, labels, reduction="none")
        if not loss.isfinite().all():
            raise ValueError("Nonfinite held-out log probability")
        top = scores.argmax(-1)
        first = logits[:, -1].argmax(-1)
        del logits, scores, cache
        generation_cache = new_cache()
        output = model.generate(input_ids=ids, attention_mask=mask, past_key_values=generation_cache,
                                use_cache=True, do_sample=False, num_beams=1, max_new_tokens=steps,
                                eos_token_id=eos, pad_token_id=eos)
        tail = output[:, ids.size(1):]
        sizes.add(cache_bytes_per_position(generation_cache, model.config, len(indices), output.size(1) - 1))
        if not torch.equal(first, tail[:, 0]):
            raise ValueError("Greedy first token differs from the final prefill prediction")
        offset = 0
        for i, (idx, count) in enumerate(zip(indices, valid.sum(1).tolist())):
            span = slice(offset, offset + count)
            continuation = tail[i].tolist()
            if eos in continuation:
                continuation = continuation[:continuation.index(eos) + 1]
            results[idx] = dict(nll=loss[span].double().sum().item(), top=top[span].tolist(),
                                correct=int((top[span] == labels[span]).sum()), generated=continuation)
            offset += count
    if len(sizes) != 1:
        raise ValueError("Expected uniform K/V storage per position")
    return results, sizes.pop()


def summarize(rows, reference):
    """Compare like-for-like next tokens and exact greedy continuation prefixes."""
    n = len(rows)
    tokens = correct = agree = first = prefix = same = repeated = 0
    nll = 0.
    continuations = set()
    loops = Counter()
    for row, original in zip(rows, reference, strict=True):
        nll += row["nll"]
        correct += row["correct"]
        tokens += len(row["top"])
        agree += sum(a == b for a, b in zip(row["top"], original["top"], strict=True))
        generated, target = row["generated"], original["generated"]
        continuations.add(tuple(generated))
        if len(generated) > 1 and len(set(generated)) == 1:
            loops[str(generated[0])] += 1
        first += generated[0] == target[0]
        same += generated == target
        for a, b in zip(generated, target):
            if a != b:
                break
            prefix += 1
        trigrams = list(zip(generated, generated[1:], generated[2:]))
        repeated += len(trigrams) != len(set(trigrams))
    return dict(prompts=n, tokens=tokens, mean_nll=nll / tokens,
                perplexity=math.exp(nll / tokens), correct=correct, accuracy=correct / tokens,
                original_top1=agree / tokens, first_match=first, exact_match=same,
                mean_matching_prefix=prefix / n, repeated_trigram_prompts=repeated,
                distinct_continuations=len(continuations), single_token_loops=dict(loops))


def codec_bytes(codecs):
    """Count the fitted tensors, including means and any private copies of the basis."""
    if codecs is None:
        return 0
    return sum(t.untyped_storage().nbytes()
               for projectors, adapters in filter(None, codecs)
               for module in [*projectors, *(adapters or ())]
               for t in module.state_dict().values())


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(*, output=None, batch_size=48, steps=12, ranks=(9, 3), seeds=(42, 77, 121),
        epochs=10, details=False, halves=False):
    """Use the same eight training prompts, rank and seeds as the phase checks."""
    path = phase.sweep._output_path("generation", output, phase=True)
    if min(batch_size, steps, epochs) <= 0 or not ranks or not seeds or min(ranks) < 1:
        raise ValueError("Expected positive sizes, ranks and at least one seed")
    if len(set(ranks)) != len(ranks) or len(set(seeds)) != len(seeds):
        raise ValueError("Ranks and seeds must be unique")
    train, _, initial = phase.split_prompts(False)
    _, _, corpus = phase.split_prompts(True)
    texts = initial + corpus
    splits = {"initial": slice(0, len(initial)), "corpus": slice(len(initial), None)}
    model_dir = phase.sweep._local_gpt2()
    model, tokenizer = phase.load_gpt2("cpu")
    model.requires_grad_(False)
    import transformers

    report = {
        "checkpoint_files": {p.name: _sha(p) for p in sorted(model_dir.iterdir())
                             if p.is_file() and p.suffix in (".safetensors", ".bin", ".json", ".txt")},
        "corpus_sha256": _sha(Path(__file__).resolve().parents[3] / "config/corpus.txt"),
        "engine": {"torch": str(torch.__version__), "transformers": transformers.__version__,
                   "device": "cpu", "threads": torch.get_num_threads()},
        "layers": model.config.n_layer, "heads": model.config.n_head,
        "training_prompts": len(train), "epochs": epochs, "bottleneck": 64,
        "seeds": list(seeds), "ranks": list(ranks), "phase_weight": .001,
        "batch_size": batch_size, "greedy_max_tokens": steps,
        "layout": "halves" if halves else "all", "runs": {},
    }
    if details:
        report["prompts"] = texts

    def measure(name, codecs=None, *, reference=None, control=None):
        rows, size = evaluate(model, tokenizer, texts, codecs, batch_size=batch_size, steps=steps)
        result = dict(kv_bytes_per_position=int(size), extra_codec_bytes=codec_bytes(codecs))
        for split, span in splits.items():
            group = rows[span]
            metrics = summarize(group, (reference if reference is not None else rows)[span])
            if control is not None:
                pairs = list(zip(group, control[span], strict=True))
                metrics["lower_nll_than_mse"] = sum(a["nll"] < b["nll"] for a, b in pairs)
                metrics["different_from_mse"] = sum(a["generated"] != b["generated"] for a, b in pairs)
            result[split] = metrics
        if details:
            result["rows"] = rows
        report["runs"][name] = result
        m = result["corpus"]
        print(f"{name:18} PPL {m['perplexity']:.2f}   next-token {m['accuracy']:.2%}"
              f"   distinct {m['distinct_continuations']}/{m['prompts']}"
              f"   loops {sum(m['single_token_loops'].values())}   KV {int(size)} B/position",
              flush=True)
        return rows

    reference = measure("original")
    captured = phase.collect_qkv_all_layers(model, tokenizer, train, "cpu", max_length=128)
    heads = model.config.n_head
    for rank in ranks:
        layers = fit_layers(captured, heads, rank)
        if not halves:
            measure(f"k{rank}_pca", codecs_for(layers, heads), reference=reference)
        for seed in seeds:
            mse = codecs_for(layers, heads, weight=0., seed=seed, epochs=epochs)
            if halves:
                half, odd = divmod(len(mse), 2)
                if odd:
                    raise ValueError("Equal half-cache budgets require an even layer count")
                for name, subset in (("early", mse[:half] + [None] * half),
                                     ("late", [None] * half + mse[half:])):
                    measure(f"k{rank}_mse_{seed}_{name}", subset, reference=reference)
                continue
            control = measure(f"k{rank}_mse_{seed}", mse, reference=reference)
            paired = codecs_for(layers, heads, weight=.001, seed=seed, epochs=epochs)
            measure(f"k{rank}_phase_{seed}", paired, reference=reference, control=control)
    phase.sweep._write_output(path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New JSON file outside the checkout")
    parser.add_argument("--halves", action="store_true",
                        help="Compare MSE compression on just the early or late half of the layers")
    parser.add_argument("--details", action="store_true", help="Include token IDs for each prompt")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--ranks", type=int, nargs="+", default=[9, 3])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 77, 121])
    args = parser.parse_args(argv)
    try:
        return run(**vars(args))
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
