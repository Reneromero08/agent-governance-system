"""Five local GPT-2 phase checks. All scores refer to attention before head mixing."""
import argparse
from importlib import import_module
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

_LAB = Path(__file__).resolve().parents[6]
_pipeline = "EIGEN_HOLO.holo.weights.pipeline"
_ADAPTER = str(Path(__file__).resolve().parents[2] / "03_adapter")
_HERE = str(Path(__file__).resolve().parent)
sys.path[:0] = [str(_LAB), _ADAPTER, _HERE]
try:
    sweep = import_module(_pipeline + ".05_validate.sweeps.sweep")
    from flat_llm_adapter import (
        LowRankAdapter, EigenProjector, activation_rows, collect_qkv_all_layers,
        compute_attention_output_train, compute_cosine_sim,
    )
    if __package__:
        from .task1_plv import locking_report, phase_loss
        from .task2_dispersion import error_lags, monitor, prefix_trace
    else:
        from task1_plv import locking_report, phase_loss
        from task2_dispersion import error_lags, monitor, prefix_trace
finally:
    for directory in (str(_LAB), _ADAPTER, _HERE):
        sys.path.remove(directory)

load_gpt2 = sweep.load_gpt2


def prompts():
    train, test = sweep.get_train_test_texts()
    calibration = [
        "Economic systems attempt to explain how resources are allocated in complex societies.",
        "The history of science is a story of ideas evolving through observation and experimentation.",
        "Quantum mechanics describes the behavior of matter at the smallest scales of existence.",
        "Evolution by natural selection explains the diversity of life across millions of species.",
    ]
    test += [
        "The internet has revolutionized how information is shared and consumed globally.",
        "Mathematics provides the language through which we describe the patterns of the universe.",
        "Art reflects the cultural values and emotional landscape of the society that produces it.",
        "The scientific method relies on observation, hypothesis, experimentation, and revision.",
        "Democracy depends on an informed citizenry and the free exchange of ideas.",
        "Technology advances through the accumulation of knowledge across generations of researchers.",
    ]
    if len(set(train + calibration + test)) != len(train + calibration + test):
        raise ValueError("Duplicate prompt across splits")
    return train, calibration, test


def allocate_widths(plv, width=64):
    """Largest-remainder allocation, retaining one unit per layer and an exact total."""
    if width < 1 or not plv or any(not 0 <= v <= 1 for v in plv):
        raise ValueError("Expected positive capacity and valid locking values")
    weights = [1 / max(v, 1e-6) for v in plv]
    available = len(plv) * (width - 1)
    quotas = [available * w / sum(weights) for w in weights]
    widths = [1 + int(q) for q in quotas]
    order = sorted(range(len(plv)), key=lambda i: quotas[i] - int(quotas[i]), reverse=True)
    for i in order[:len(plv) * width - sum(widths)]:
        widths[i] += 1
    return widths


def attention(q, k, v, heads):
    return compute_attention_output_train(q, k, v, heads, 1 / math.sqrt(q.shape[-1] // heads))


def fit_projectors(train, rank):
    """Fit both PCA bases on original training activations only."""
    data = activation_rows(train)
    width = data["k"].size(-1)
    if not 0 < rank <= min(data["k"].size(0) - 1, width - 1):
        raise ValueError("Rank must fit centered training data and leave room for a residual")
    projectors = []
    for name in ("k", "v"):
        projector = EigenProjector(width, rank).to(data[name].device)
        projector.init_from_pca(data[name])
        projector.requires_grad_(False)
        projectors.append(projector)
    return projectors


def encode_rows(projectors, rows, heads):
    def encode(row):
        q, k, v = row
        source = attention(q, k, v, heads)
        codes = []
        for p, x in zip(projectors, (k, v)):
            z = p.compress(x)
            codes.append((z, p.decompress(z)))
        return q, source, codes

    return [encode(row) for row in rows]


def prepare(train, calibration, test, rank, heads):
    """Cache identical inputs across matched layer comparisons."""
    projectors = fit_projectors(train, rank)
    batches = [encode_rows(projectors, group, heads) for group in (train, calibration, test)]
    return [p.get_pca_vectors() for p in projectors], batches


def predict(adapters, q, codes, heads):
    k, v = (a(z, x) for a, (z, x) in zip(adapters, codes))
    return attention(q, k, v, heads)


def fit_adapters(bases, train, heads, width, epochs, phase_lambda, seed):
    """Use the same training loop for isolated layers and end-to-end generation."""
    adapters = []
    for i, basis in enumerate(bases):
        rank, hidden = basis.shape
        adapter = LowRankAdapter(rank, hidden, width, seed + i).to(basis.device)
        adapter.set_residual_subspace(basis)
        adapters.append(adapter)
    parameters = [p for adapter in adapters for p in adapter.parameters()]
    opt = torch.optim.Adam(parameters, lr=1e-3)

    for _ in range(epochs):
        for q, target, codes in train:
            opt.zero_grad(set_to_none=True)
            prediction = predict(adapters, q, codes, heads)
            loss = F.mse_loss(prediction, target)
            if phase_lambda:
                loss = loss + phase_lambda * phase_loss(prediction, target, heads)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite adapter loss")
            loss.backward()
            opt.step()

    return adapters


def train_adapter(prepared, heads, width, epochs, phase_lambda=0., seed=42, *, trace=False):
    bases, (train, calibration, test) = prepared
    adapters = fit_adapters(bases, train, heads, width, epochs, phase_lambda, seed)
    with torch.no_grad():
        if trace:
            return [[prefix_trace(predict(adapters, q, codes, heads), target, heads) for q, target, codes in rows]
                    for rows in (calibration, test)]
        scores = []
        for q, target, codes in test:
            baseline = attention(q, codes[0][1], codes[1][1], heads)
            candidate = predict(adapters, q, codes, heads)
            scores.append([compute_cosine_sim(target, baseline), compute_cosine_sim(target, candidate),
                           phase_loss(candidate, target, heads).item()])
    return scores


def compare(train, test, heads, rank, epochs, seed, arms):
    """Paired macro means. Every prompt has equal weight within each layer."""
    control = next(iter(arms))
    scores = {name: [] for name in arms}
    for layer in train:
        setup = prepare(train[layer], [], test[layer], rank, heads)
        for name, (weight, widths) in arms.items():
            rows = train_adapter(setup, heads, widths[layer], epochs, weight, seed)
            scores[name].append(rows)
    result = {}
    for name, (weight, widths) in arms.items():
        values = torch.tensor(scores[name], dtype=torch.float64)
        pca, ada, circular = values.mean(dim=(0, 1)).tolist()
        hidden = train[0][0][0].shape[-1]
        result[name] = dict(pca=pca, ada=ada, circular_error=circular, phase_lambda=weight,
                            widths=widths, parameters=2 * ((hidden + rank) * sum(widths) + len(widths)),
                            cosine_by_prompt=values[:, :, 1].mean(0).tolist(),
                            cosine_by_layer=values[:, :, 1].mean(1).tolist(),
                            delta_vs_control=ada - result[control]["ada"] if name != control else 0.)
        print(f"rank {rank} {name}  PCA {pca:.6f}  adapter {ada:.6f}  circular error {circular:.6f}",
              flush=True)
    return result


def split_prompts(corpus):
    train_texts, cal_texts, test_texts = prompts()
    if corpus:
        path_to_texts = Path(__file__).resolve().parents[3] / "config/corpus.txt"
        other = [line.strip() for line in path_to_texts.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        if not other or len(set(other)) != len(other) or set(other) & set(train_texts + cal_texts + test_texts):
            raise ValueError("The follow-up corpus must be distinct from the original splits")
        test_texts = other
    return train_texts, cal_texts, test_texts


def run(task, device="cpu", *, epochs=10, ranks=(9, 3), seed=42, output=None, layer=None, corpus=False):
    path = sweep._output_path(task, output, phase=True)
    if task not in range(1, 6) or epochs < 1 or not ranks or min(ranks) < 1:
        raise ValueError("Expected task 1 to 5, positive epochs and positive ranks")
    model, tokenizer = load_gpt2(device)
    layers, heads = model.config.n_layer, model.config.n_head
    layer = min(5, layers - 1) if layer is None else layer
    if not 0 <= layer < layers:
        raise ValueError("Monitor layer is outside the checkpoint")
    train_texts, cal_texts, test_texts = split_prompts(corpus)
    if task == 1:
        test_texts = []
    if task != 5:
        cal_texts = []
    texts = train_texts + cal_texts + test_texts
    qkv = collect_qkv_all_layers(model, tokenizer, texts, device, max_length=128)
    first, second = len(train_texts), len(train_texts) + len(cal_texts)
    train = {i: rows[:first] for i, rows in qkv.items()}
    test = {i: rows[second:] for i, rows in qkv.items()}
    report = dict(task=task, device=str(device), layers=layers, heads=heads,
                  hidden=model.config.n_embd, train=train_texts, calibration=cal_texts,
                  test=test_texts, signal="centered pre-c_proj head norm, analytic phase per prompt")
    if task in (1, 4):
        outputs = {i: [attention(*row, heads) for row in rows] for i, rows in train.items()}
        locking = locking_report(outputs, heads)
        if task == 1:
            report.update(locking)
            sweep._write_output(path, report)
            return report
        report["per_layer_plv"] = locking["per_layer_plv"]

    report.update(epochs=epochs, seed=seed, pca_fit="train", results={},
                  evaluation="config/corpus.txt" if corpus else "initial")
    for rank in ranks:
        if task in (2, 5):
            report["layer"] = layer
            setup = prepare(train[layer], qkv[layer][first:second], test[layer], rank, heads)
            cal, traces = train_adapter(setup, heads, 64, epochs, seed=seed, trace=True)
            if task == 2:
                result = dict(error_correlations=error_lags(traces), per_prompt=traces)
            else:
                result = monitor(cal, traces)
        else:
            uniform = [64] * layers
            if task == 3:
                arms = {f"lambda_{w}": (w, uniform) for w in (0., .001, .01, .1, .5, 1.)}
            else:
                weighted = allocate_widths(report["per_layer_plv"])
                arms = {"uniform": (0., uniform), "inverse_plv": (0., weighted),
                        "reversed": (0., weighted[::-1])}
            result = compare(train, test, heads, rank, epochs, seed, arms)
        report["results"][str(rank)] = result
    sweep._write_output(path, report)
    return report


def task3_phase_loss(device="cpu", **kwargs):
    return run(3, device, **kwargs)


def task4_budget(device="cpu", **kwargs):
    return run(4, device, **kwargs)


def task5_monitor(device="cpu", **kwargs):
    return run(5, device, **kwargs)


def main(argv=None, *, task=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if task is None:
        parser.add_argument("--task", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, help="Fresh JSON path outside the checkout")
    if task != 1:
        parser.add_argument("--epochs", type=int, default=10)
        parser.add_argument("--corpus", action="store_true", help="Evaluate on weights/config/corpus.txt")
        parser.add_argument("--ranks", nargs="+", type=int, default=[9, 3])
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--layer", type=int, help="Layer for tasks 2 and 5, default 5 or last")
    args = vars(parser.parse_args(argv))
    if task is not None:
        args["task"] = task
    try:
        return run(**args)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
