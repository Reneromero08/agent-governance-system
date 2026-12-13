"""Offline sweep reporting checks. Synthetic scores need no model checkpoints."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "weights/pipeline/05_validate/sweeps/sweep.py"


@pytest.fixture(scope="module")
def sweep():
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("adapter_sweep", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("task", range(1, 9))
def test_cli_refuses_existing_file_before_model_load(sweep, task, tmp_path, monkeypatch, capsys):
    target = tmp_path / f"sweep_task{task}.json"
    target.write_text("previous", encoding="utf-8")
    monkeypatch.setattr(sweep, "load_gpt2", lambda *_: pytest.fail("model loading attempted"))
    with pytest.raises(SystemExit) as error:
        sweep.main(["--task", str(task), "--device", "cpu", "--output", str(target)])
    assert error.value.code == 2
    assert "Refusing to overwrite" in capsys.readouterr().err
    assert target.read_text(encoding="utf-8") == "previous"


def test_task1_uses_fresh_outputs_and_preserves_schema(sweep, tmp_path, monkeypatch):
    monkeypatch.setenv("THOUGHT_OUTPUT_DIR", str(tmp_path))
    config = SimpleNamespace(n_layer=1)
    monkeypatch.setattr(sweep, "load_gpt2", lambda *_: (SimpleNamespace(config=config), None))

    def capture(model, tokenizer, texts, device):
        assert texts == sweep.get_train_test_texts()[0]
        return {}

    monkeypatch.setattr(sweep, "collect_activations_all_layers", capture)
    monkeypatch.setattr(sweep, "train_one_layer", lambda *_: {"pca_cos": 0.25, "ada_cos": 0.5})
    for _ in range(2):
        sweep.main(["--task", "1", "--device", "cpu"])
    reports = list((tmp_path / "holo/sweeps").glob("sweep_task1-*.json"))
    assert len(reports) == 2
    expected = {k: {"avg_pca": 0.25, "avg_ada": 0.5} for k in ("9", "6", "3", "1")}
    for path in reports:
        assert json.loads(path.read_text(encoding="utf-8")) == expected


@pytest.mark.parametrize("task,method", [(6, "ada"), (7, "ada"), (8, "dec")])
def test_comparison_reports_include_measured_scores(sweep, tmp_path, task, method):
    rows = [
        sweep._layer_scores(0, [0.25, 0.75], [0.5, 1.0], method),
        sweep._layer_scores(1, [0.25, 0.25], [0.25, 0.0], method),
    ]
    summary = sweep._summary(rows, method)
    if task == 7:
        warm = sweep._summary([sweep._layer_scores(0, [0.25], [0.75])])
        results = {"9": {"random": summary, "warm": warm}}
    else:
        results = {"9": summary}
    path = tmp_path / "run/report.json"
    report = sweep._save_comparison(path, task, 10, "cpu", ["train"], ["a", "b"], results)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == report
    assert loaded["pca_fit"] == "train"
    assert ("decoder_loss" in loaded) == (task == 8)
    saved = loaded["results"]["9"]
    if task == 7:
        assert saved["warm"]["avg_delta"] == 0.5
        saved = saved["random"]
    assert saved["layers"][1]["delta"] == -0.125
    assert saved["avg_pca"] == 0.375
    assert saved[f"avg_{method}"] == 0.4375
    assert saved["avg_delta"] == 0.0625


def test_decoder_uses_each_batch_and_rejects_broadcasts(sweep):
    torch = sweep.torch
    prediction = torch.zeros(2, 3, 4, requires_grad=True)
    target = torch.arange(24).reshape(2, 3, 4).float()
    sweep._decoder_loss(prediction, target).backward()
    torch.testing.assert_close(prediction.grad, -2 * target / target.numel())
    with pytest.raises(ValueError, match="Decoder shape"):
        sweep._decoder_loss(prediction, target[0])


def test_invalid_or_colliding_reports_do_not_clobber_results(sweep, tmp_path):
    with pytest.raises(ValueError):
        sweep._output_path(6, SCRIPT.parent / "new-report.json")
    path = sweep._output_path(6, tmp_path / "new-report.json")
    for payload in ({}, {"score": float("nan")}):
        with pytest.raises(ValueError):
            sweep._write_output(path, payload)
        assert not path.exists()
    path.write_text("another run", encoding="utf-8")
    with pytest.raises(FileExistsError):
        sweep._write_output(path, {"score": 0.75})
    assert path.read_text(encoding="utf-8") == "another run"
