"""Offline CPU checks for the legacy Eigen Buddy phase archive."""
import json
from pathlib import Path
import runpy
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "weights/pipeline/01_distill/distill_qwen.py"
ARCHIVE = "eigenbuddy_distilled.holo.npz"
METADATA = "eigenbuddy_distilled.json"


def command(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), *map(str, args)])
    runpy.run_path(str(SCRIPT), run_name="__main__")


def test_explicit_paths_required(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as info:
        command(monkeypatch, "--help")
    assert info.value.code == 0
    assert "model-*.safetensors" in capsys.readouterr().out
    for args in (("--model", tmp_path), ("--out", tmp_path), ("--model", tmp_path, "--out", "")):
        with pytest.raises(SystemExit) as info:
            command(monkeypatch, *args)
        assert info.value.code == 2
    assert not list(tmp_path.iterdir())


def test_cpu_archive(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    source = tmp_path / "local shards"
    source.mkdir()
    query = "model.layers.0.self_attn.q_proj"
    key = "model.layers.1.self_attn.k_proj"
    save_file({
        query + ".weight": torch.diag(torch.tensor([4., 3., 2., 1.])),
        query + ".bias": torch.zeros(4),
        "model.layers.0.mlp.up_proj.weight": torch.eye(4),
    }, str(source / "model-01.safetensors"))
    save_file({key + ".weight": torch.eye(2, 5, dtype=torch.bfloat16)},
              str(source / "model-02.safetensors"))
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "phase results"
    command(monkeypatch, "--model", source, "--out", out, "--k", 2)

    assert {path.name for path in out.iterdir()} == {ARCHIVE, METADATA}
    meta = json.loads((out / METADATA).read_text())
    assert meta == {
        query: {"k": 2, "dim": 4, "D_pr": pytest.approx(49 / 25)},
        key: {"k": 1, "dim": 2, "D_pr": pytest.approx(1)},
    }
    with np.load(out / ARCHIVE, allow_pickle=False) as archive:
        assert set(archive.files) == set(meta)
        for name, info in meta.items():
            phase = archive[name]
            assert phase.shape == (info["k"], info["dim"])
            assert phase.dtype == np.complex64
            assert np.isfinite(phase).all()
        np.testing.assert_allclose(archive[query][:, 0], [np.sqrt(4 / 7), -np.sqrt(3 / 7)], rtol=1e-5)


@pytest.mark.parametrize("collision", [ARCHIVE, METADATA])
def test_refuses_either_existing_output_before_reading_shards(tmp_path, monkeypatch, capsys, collision):
    model, out = tmp_path / "model", tmp_path / "out"
    model.mkdir()
    (model / "model-bad.safetensors").write_bytes(b"invalid shard")
    out.mkdir()
    (out / collision).write_bytes(b"previous")
    with pytest.raises(SystemExit) as info:
        command(monkeypatch, "--model", model, "--out", out)
    assert info.value.code == 2
    assert "Refusing to overwrite" in capsys.readouterr().err
    assert list(out.iterdir()) == [out / collision]
    assert (out / collision).read_bytes() == b"previous"


def test_invalid_inputs_produce_no_artifacts(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    model, out = tmp_path / "model", tmp_path / "out"

    def reject(message, destination=out, rank=2):
        with pytest.raises(SystemExit) as info:
            command(monkeypatch, "--model", model, "--out", destination, "--k", rank)
        assert info.value.code == 2
        assert message in capsys.readouterr().err
        assert not (destination / ARCHIVE).exists()
        assert not (destination / METADATA).exists()

    reject("--model must be a local directory")
    model.mkdir()
    reject("--out must be outside", model)
    reject("--out must be outside", model / "distilled")
    reject("--k must be positive", rank=0)
    reject("No eligible attention")
    save_file({"mlp.up_proj.weight": torch.eye(2)}, str(model / "model-01.safetensors"))
    reject("No eligible attention")
    assert not out.exists()
    save_file({"attn.q_proj.weight": torch.full((3, 3), float("nan"))},
              str(model / "model-02.safetensors"))
    reject("Non-finite attention")
