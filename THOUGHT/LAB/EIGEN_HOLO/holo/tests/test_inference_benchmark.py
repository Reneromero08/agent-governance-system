"""Exercise the comparison using local CPU weights, a tokenizer and real cassettes."""
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
LAB = Path(__file__).resolve().parents[3]
WT = "mlp.down_proj.weight"


@pytest.fixture(autouse=True)
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(LAB))


@pytest.fixture
def runner():
    return importlib.import_module("EIGEN_HOLO.holo.analysis.bench_compare")


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("qwen")
    sys.path.insert(0, str(LAB))
    try:
        pytest.importorskip("transformers")
        pytest.importorskip("safetensors")
        ranks = importlib.import_module("EIGEN_HOLO.holo.analysis.bench_ranks")
        return root, ranks.build_fixture(root)
    finally:
        sys.path.remove(str(LAB))


def test_four_way_benchmark(checkpoint, runner, tmp_path):
    root, variants = checkpoint
    path = tmp_path / "benchmark.json"
    cli = ["--model-dir", str(root), "--report", str(path), "--max-new-tokens", "3",
           "--repeats", "2"]
    for name, source in variants.items():
        cli += ["--" + name, str(source)]
    runner.main(cli)
    report = json.loads(path.read_text())
    assert tuple(report["variants"]) == runner.VARIANTS
    original = report["variants"]["original"]
    assert original["quality"]["agreement_with_original"] == 1
    assert original["patched"] == 0
    for name, result in report["variants"].items():
        assert len(result["state_sha256"]) == 64
        assert result["quality"]["tokens"] == sum(len(x) - 1 for x in report["input_ids"])
        assert math.isfinite(result["quality"]["perplexity"])
        inputs = set()
        for record in result["files"]:
            source = Path(record["path"])
            assert record["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
            inputs.add(source.name)
        assert {"config.json", "model.safetensors.index.json", "base.safetensors"} <= inputs
        assert ("projections.safetensors" in inputs) == (name == "original")
        if name != "original":
            assert variants[name].name in inputs
            assert result["patched"] == len(result["patched_keys"]) == 21
            assert result["skipped"] == 0
            assert result["memory"]["model_tensor_bytes"] < original["memory"]["model_tensor_bytes"]
            assert result["state_sha256"] != original["state_sha256"]
        gen = result["generation"]
        assert gen["generated_tokens"] == sum(len(s["tokens"]) * 2 for s in gen["samples"])
        assert gen["tokens_per_second"] == pytest.approx(gen["generated_tokens"] / gen["seconds"])
    again = runner.compare(root, **variants, max_new_tokens=3)
    for name, item in again["variants"].items():
        first = report["variants"][name]
        assert item["state_sha256"] == first["state_sha256"]
        assert item["quality"] == first["quality"]
        assert [s["tokens"] for s in item["generation"]["samples"]] == [
            s["tokens"] for s in first["generation"]["samples"]]
    with pytest.raises(SystemExit):
        runner.main(cli)


def test_missing_or_aliased_input_is_never_a_baseline(checkpoint, runner, tmp_path):
    root, variants = checkpoint
    with pytest.raises(FileNotFoundError, match="calibrated"):
        runner.compare(root, **(variants | {"calibrated": tmp_path / "missing"}))
    with pytest.raises(ValueError, match="Repeated"):
        runner.compare(root, **(variants | {"calibrated": variants["compressed"]}))
    with pytest.raises(ValueError, match="cassette"):
        runner.patcher.load_model_patched({}, root)
    with pytest.raises(FileNotFoundError):
        runner.patcher.load_model_patched({"llm": tmp_path / "absent"}, root)


@pytest.mark.parametrize("error", ["group", "layer", "svh", "unknown", "empty", "nonfinite"])
def test_fail_closed_before_dense_fallback(checkpoint, runner, tmp_path, error):
    root, variants = checkpoint
    worm = torch.load(variants["compressed"], weights_only=True)
    if error == "group":
        worm = {k: v for k, v in worm.items() if not k.startswith(WT)}
    elif error == "layer":
        worm = {k: v for k, v in worm.items() if not k.startswith(WT + ".L2.")}
    elif error == "svh":
        worm.pop(WT + ".SVh")
    elif error == "unknown":
        worm["unknown.L2.U"] = torch.eye(2)
    elif error == "empty":
        worm = {}
    else:
        worm[WT + ".SVh"][0, 0] = float("nan")
    path = tmp_path / "bad.holo"
    torch.save(worm, path)
    with pytest.raises(ValueError, match="coverage|SVh|numbered|Invalid projection"):
        runner.patcher.load_model_patched({"llm": path}, root)


def test_partial_requires_explicit_types_and_corrected_uses_all_keys(checkpoint, runner, tmp_path):
    root, variants = checkpoint
    worm = torch.load(variants["compressed"], weights_only=True)
    narrow = {k: v for k, v in worm.items() if k.startswith(WT)}
    cassette = tmp_path / "one.holo"
    torch.save(narrow, cassette)
    model, stats = runner.patcher.load_model_patched({"llm": cassette}, root, weight_types=[WT])
    assert stats["patched"] == 3 and stats["skipped"] == 18
    assert all(f"{WT}.L{i}" in stats["patched_keys"] for i in range(3))
    tape = {f"{WT}.L{i}": {"u": torch.ones(16), "v": torch.ones(2)} for i in range(3)}
    path = tmp_path / "tape"
    torch.save(tape, path)
    corrected, meta = runner.patcher.load_local_model(
        root, variant="corrected", wormhole_paths={"llm": cassette},
        weight_types=[WT], correction_path=path)
    assert hashlib.sha256(path.read_bytes()).hexdigest() in {s["sha256"] for s in meta["files"]}
    assert runner._weights(model)[0] != runner._weights(corrected)[0]
    tape.pop(f"{WT}.L1")
    torch.save(tape, tmp_path / "broken")
    with pytest.raises(ValueError, match="Correction coverage"):
        runner.patcher.load_local_model(root, variant="corrected", wormhole_paths={"llm": cassette},
                                        weight_types=[WT], correction_path=tmp_path / "broken")


def test_eval_rejects_calibration_prompts_and_repeats(checkpoint, runner):
    tokenizer = pytest.importorskip("transformers").AutoTokenizer.from_pretrained(
        checkpoint[0], local_files_only=True)
    for texts in [("The capital of France is",), ("the MEANING of   life is",),
                  ("A new novel", "A new novel"), ("",)]:
        with pytest.raises(ValueError, match="overlap|Insufficient"):
            runner._inputs(tokenizer, texts, torch.device("cpu"))


def test_early_stop_counts_emitted_tokens_after_warmup(runner, monkeypatch):
    class End:
        eos_token_id = 1
        pad_token_id = 0

        def decode(self, tokens, **kwargs):
            return ""

        def generate(self, input_ids, **kwargs):
            assert not kwargs["do_sample"] and kwargs["num_beams"] == 1
            assert kwargs["pad_token_id"] == 0
            return torch.cat((input_ids, torch.tensor([[1]])), dim=1)

    ticks = iter([2.0, 3.0, 5.0, 8.0])
    monkeypatch.setattr(runner.time, "perf_counter", lambda: next(ticks))
    result = runner._generate(End(), End(), [torch.tensor([[9, 8]])], 20, 2, torch.device("cpu"))
    assert result["generated_tokens"] == 2
    assert result["seconds"] == 4
    assert result["tokens_per_second"] == 0.5


def test_statistics_use_token_counts_and_distinct_storage(runner):
    class Uniform:
        def __call__(self, input_ids, **kwargs):
            from types import SimpleNamespace
            return SimpleNamespace(logits=torch.zeros(1, input_ids.shape[1], 4))

    quality, _ = runner._quality(Uniform(), [torch.tensor([[1, 0]]), torch.tensor([[1, 2, 2, 2]])])
    assert quality["accuracy"] == 0.25 and quality["tokens"] == 4
    assert quality["perplexity"] == pytest.approx(4)
    model = torch.nn.Module()
    model.a = torch.nn.Parameter(torch.ones(8))
    model.b = model.a
    model.register_buffer("count", torch.tensor(3))
    digest, nbytes = runner._weights(model)
    assert nbytes == 8 * 4 + 8
    model.count.add_(1)
    assert runner._weights(model)[0] != digest


@pytest.mark.parametrize("entry", [
    "analysis.bench_safe", "tests.test_cal", "tests.test_patcher",
    "pipeline.05_inference.corrected_inference", "pipeline.03_wormhole.mtp_infer",
    "weights.pipeline.02_wormhole._wormhole_v2_patcher",
])
def test_entries_require_explicit_inputs(entry, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unrequested device or file access")

    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    module = importlib.import_module("EIGEN_HOLO.holo." + entry)
    with pytest.raises(SystemExit) as error:
        module.main([])
    assert error.value.code == 2


def test_mtp_weight_corrections_round_trip_gguf_names(checkpoint, runner, tmp_path):
    root, paths = checkpoint
    writer = importlib.import_module("EIGEN_HOLO.holo.pipeline.03_wormhole.mtp_correction")
    infer = importlib.import_module("EIGEN_HOLO.holo.pipeline.03_wormhole.mtp_infer")
    original = torch.load(paths["compressed"], weights_only=True)
    student = tmp_path / "mtp.holo"
    tape = tmp_path / "corrections.pt"
    report = tmp_path / "run.json"
    gguf = {}
    for key, value in original.items():
        base, suffix = key.split(".weight.")
        gguf[writer.NAME_MAP[base] + "." + suffix] = value
    torch.save(gguf, student)
    teacher = root / "teacher.holo"
    writer.main(["--teacher", str(teacher), "--mtp", str(student), "--output", str(tape)])
    args = ["--model-dir", str(root), "--mtp", str(student), "--teacher", str(teacher),
            "--max-new-tokens", "1", "--report", str(report)]
    infer.main(args + ["--corrections", str(tape)])
    corrected = json.loads(report.read_text())["variants"]["mtp"]
    assert corrected["correction_space"] == "weight"
    assert corrected["patched"] == len(corrected["fidelity"]["projections"]) == 21
    assert corrected["fidelity"]["collapsed"] == []
    assert corrected["fidelity"]["relative_error"] < .001
    assert hashlib.sha256(tape.read_bytes()).hexdigest() in {v["sha256"] for v in corrected["files"]}
    load = runner.patcher.load_local_model
    kwargs = dict(variant="mtp", wormhole_paths={"llm": student}, resolve=infer.find_wt_name)
    base, _ = load(root, **kwargs)
    patched, _ = load(root, **kwargs, correction_path=tape)
    layer = patched.model.layers[1].mlp.down_proj
    delta = torch.load(tape, weights_only=True)["ffn_down.weight.L1"]
    assert delta["s"] > 0
    # Direct dense reference including bias. The scale is already in the vectors.
    dense = layer.U @ layer.SVh + torch.outer(delta["u"].float(), delta["v"].float())
    x = torch.arange(64, dtype=torch.float32).reshape(1, 2, 32) / 64
    torch.testing.assert_close(layer(x), torch.nn.functional.linear(x, dense, layer.bias))
    assert not torch.equal(layer(x), base.model.layers[1].mlp.down_proj(x))
    assert runner._weights(patched)[1] > runner._weights(base)[1]
    with pytest.raises(ValueError, match="bound"):
        load(root, **(kwargs | {"wormhole_paths": {"llm": paths["compressed"]}}), correction_path=tape)

    for problem in ("space", "shape", "nonfinite", "coverage"):
        broken = torch.load(tape, weights_only=True)
        entry = broken["ffn_down.weight.L1"]
        if problem == "space":
            entry["space"] = "U"
        elif problem == "shape":
            entry["v"] = torch.ones(2)
        elif problem == "nonfinite":
            entry["u"][0] = float("nan")
        else:
            broken.pop("ffn_down.weight.L1")
        torch.save(broken, tmp_path / problem)
        with pytest.raises(ValueError, match="space|shape|Nonfinite|coverage"):
            load(root, **kwargs, correction_path=tmp_path / problem)


def test_rank_sweep_checks_inputs_and_repeatability(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    ranks = importlib.import_module("EIGEN_HOLO.holo.analysis.bench_ranks")
    dest = tmp_path / "sweep"
    with pytest.raises(ValueError):
        ranks.sweep(dest, width=2, ranks=(1, 3))
    assert not dest.exists()
    summary = ranks.sweep(dest, repeats=1, max_new_tokens=1)
    low, high = (summary["ranks"][i]["variants"] for i in (1, 2))
    assert low["compressed"]["relative_error"] > low["mtp"]["relative_error"]
    assert low["calibrated"]["relative_error"] <= low["compressed"]["relative_error"]
    assert high["compressed"]["relative_error"] == 0
    assert low["original"]["nll"] == high["original"]["nll"]
    assert all(item["collapsed"] == 0 for item in low.values())
    with pytest.raises(FileExistsError):
        ranks.sweep(dest)
