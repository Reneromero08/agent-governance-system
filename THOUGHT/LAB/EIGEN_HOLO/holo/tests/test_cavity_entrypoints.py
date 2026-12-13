"""Offline checks for the four cavity commands, using only small CPU matrices."""
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
save_file = pytest.importorskip("safetensors.torch").save_file
PIPELINE = Path(__file__).resolve().parents[1] / "pipeline"
CAVITY = PIPELINE / "02_cavity"
SINGLE = CAVITY / "phase_cavity_test.py"
UNIFIED = PIPELINE / "03_wormhole/unified_cavity.py"
FULL = CAVITY / "cavity_full.py"
FRACTAL = CAVITY / "fractal_cavity.py"
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")


@pytest.fixture
def store(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("CPU probes should never check or initialize CUDA")

    for method in ("is_available", "empty_cache"):
        monkeypatch.setattr(torch.cuda, method, unexpected)
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "local checkpoint"
    monkeypatch.setenv("THOUGHT_QWEN_05B_DIR", str(root))
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(PIPELINE.parents[2])])
    return root


def entry(script):
    before = sys.path.copy()
    module = runpy.run_path(str(script))
    assert sys.path == before
    return module


def checkpoint(root, *, layers=2):
    tensors = {}
    for i in range(layers):
        for name, dtype in zip(PROJECTIONS, (torch.bfloat16, torch.float16, torch.float32, torch.float32)):
            rows = 2 if name in ("k_proj", "v_proj") else 4
            tensors[f"model.layers.{i}.self_attn.{name}.weight"] = torch.eye(rows, 4, dtype=dtype) * (i+1)
    root.mkdir()
    save_file(tensors, str(root / "model.safetensors"))


@pytest.mark.parametrize("script", [SINGLE, FULL, FRACTAL, UNIFIED], ids=lambda script: script.stem)
def test_import_help_and_missing_input(script, store, monkeypatch, capsys):
    main = entry(script)["main"]
    assert not capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [str(script), "--help"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(script), run_name="__main__")
    assert exit_info.value.code == 0
    assert "--model-dir" in capsys.readouterr().out
    for args, expected in (([], "model.safetensors"), (["--k", "0"], "--k must be positive"),
                           (["--model-dir", ""], "non-empty path")):
        with pytest.raises(SystemExit) as exit_info:
            main(args)
        assert exit_info.value.code == 2
        assert expected in capsys.readouterr().err
    assert not store.exists()


def test_local_weight_probes_cover_expected_layers(store, monkeypatch, capsys):
    checkpoint(store)
    single = entry(SINGLE)
    read = single["load_weight_matrix"]
    for name in PROJECTIONS:
        actual = read(f"model.layers.1.self_attn.{name}.weight")
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, torch.eye(*actual.shape) * 2)
    single["main"](["--k", "3"])
    report = capsys.readouterr().out
    assert "Attention layer 0" in report and "layer 1" not in report
    assert report.count("cosine ") == 4
    monkeypatch.setenv("THOUGHT_QWEN_05B_DIR", str(store / "unused"))
    entry(UNIFIED)["main"](["--model-dir", str(store), "--k", "3"])
    report = capsys.readouterr().out
    assert report.count("Layer ") == 2
    assert "/20 modes" in report  # two layers of Q=3, K=2, V=2, O=3
    assert "nan" not in report.lower()
    assert list(store.iterdir()) == [store / "model.safetensors"]


@pytest.mark.parametrize("script", [FULL, FRACTAL])
def test_inference_needs_local_config(script, store, capsys):
    checkpoint(store)
    with pytest.raises(SystemExit) as exit_info:
        entry(script)["main"](["--device", "cpu"])
    assert exit_info.value.code == 2
    assert "config.json" in capsys.readouterr().err


@pytest.mark.parametrize("rank", [1, 3, 4, 7, 128])
def test_bit_reversal_preserves_every_mode(rank, store):
    fractal = entry(FRACTAL)
    assert fractal["fractal_reorder"] is entry(UNIFIED)["fractal_reorder"]
    values = torch.arange(1, rank + 1, dtype=torch.float32)
    identity = torch.eye(rank)
    S, U, Vh = fractal["fractal_reorder"](values, identity, identity)
    torch.testing.assert_close(S.sort().values, values)
    torch.testing.assert_close((U * S) @ Vh, torch.diag(values))
    if rank == 4:
        assert S.tolist() == [1., 3., 2., 4.]


@pytest.mark.parametrize("reorder", [False, True])
def test_attention_replacement_keeps_bias_and_other_weights(store, reorder):
    cavity = entry(FULL)["_cavity"]
    attention = torch.nn.Module()
    for name in PROJECTIONS:
        layer = torch.nn.Linear(4, 4, bias=name != "o_proj")
        with torch.no_grad():
            layer.weight.copy_(torch.eye(4))
            if layer.bias is not None:
                layer.bias.fill_(2)
        setattr(attention, name, layer)
    untouched = torch.tensor([4., 8.])
    block = SimpleNamespace(self_attn=attention, mlp=untouched)
    model = SimpleNamespace(model=SimpleNamespace(layers=[block]))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(11)
        assert cavity.patch_attention(model, 128, reorder=reorder) == (16, 16)
    assert block.mlp is untouched
    x = torch.eye(4)
    for name in PROJECTIONS:
        projection = getattr(attention, name)
        assert isinstance(projection, cavity.CavitatedHoloLinear)
        torch.testing.assert_close(projection(x), x if name == "o_proj" else x + 2)


def test_invalid_or_incomplete_input_is_rejected(store, capsys):
    store.mkdir()
    key = "model.layers.0.self_attn.q_proj.weight"
    for value, expected in ((torch.eye(2), "k_proj"), (torch.full((2, 2), float("nan")), "Non-finite"),
                            (torch.zeros(2), "matrix")):
        save_file({key: value}, str(store / "model.safetensors"))
        with pytest.raises(SystemExit) as exit_info:
            entry(UNIFIED)["main"]([])
        assert exit_info.value.code == 2
        assert expected in capsys.readouterr().err
