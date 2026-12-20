"""Offline checks for shared Qwen paths and non-destructive distillation."""
import json
from pathlib import Path
import runpy
import sys

import pytest


LAB = Path(__file__).resolve().parents[2]
HOLO = LAB / "EIGEN_HOLO/holo"
DISTILL = HOLO / "weights/pipeline/01_distill/distill_0_5b_holo.py"
FILENAME = "qwen_0_5b_k128.holo"


@pytest.fixture
def paths(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(LAB))
    monkeypatch.delenv("THOUGHT_MODELS_DIR", raising=False)
    monkeypatch.delenv("THOUGHT_QWEN_05B_DIR", raising=False)
    from _lib import env_paths

    monkeypatch.setattr(env_paths, "_ENV_CFG_CACHE", None)
    monkeypatch.setattr(env_paths, "lab_root", lambda: tmp_path)
    return env_paths


def test_defaults_do_not_create_anything(paths, tmp_path):
    assert paths.qwen_05b_dir() == (
        tmp_path / "CAT_CAS/3_physics_complexity/16_catalytic_27b_inference/gemini_update/qwen_0.5b")
    assert paths.qwen_05b_holo() == tmp_path / "EIGEN_HOLO/eigen_buddy/cybernetic_truth" / FILENAME
    assert not list(tmp_path.iterdir())


def test_store_precedence(paths, monkeypatch, tmp_path):
    root = tmp_path / "model store"
    student = root / "Qwen/Qwen2.5-0.5B"
    student.mkdir(parents=True)
    nested = root / ".holo/qwen-0.5b" / FILENAME
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"historical")
    (tmp_path / ".env.paths.json").write_text(json.dumps({"models_dir": str(root)}))
    assert paths.qwen_05b_dir() == student
    assert paths.qwen_05b_holo() == nested
    (root / FILENAME).write_bytes(b"flat")
    assert paths.qwen_05b_holo() == root / FILENAME
    monkeypatch.setenv("THOUGHT_MODELS_DIR", str(tmp_path / "elsewhere"))
    monkeypatch.setenv("THOUGHT_QWEN_05B_DIR", str(tmp_path / "explicit"))
    assert paths.qwen_05b_dir() == tmp_path / "explicit"
    assert paths.qwen_05b_holo() == tmp_path / "elsewhere" / FILENAME


def test_missing_checkpoint_creates_no_output(paths, monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    monkeypatch.setenv("THOUGHT_QWEN_05B_DIR", str(tmp_path / "absent"))
    target = tmp_path / "new" / FILENAME
    with pytest.raises(FileNotFoundError, match="THOUGHT_QWEN_05B_DIR"):
        runpy.run_path(str(DISTILL))["main"](output=target)
    assert not target.parent.exists()


def test_external_readers_and_exclusive_writer(paths, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    tensors = pytest.importorskip("safetensors.torch")
    pytest.importorskip("transformers")
    root = tmp_path / "model store"
    monkeypatch.setenv("THOUGHT_MODELS_DIR", str(root))
    student = root / "Qwen/Qwen2.5-0.5B"
    student.mkdir(parents=True)
    source = student / "model.safetensors"
    tensors.save_file({"linear.weight": torch.eye(3)}, source)
    original = source.read_bytes()
    previous = root / ".holo/qwen-0.5b" / FILENAME
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b"historical")
    before = sys.path.copy()
    inference = runpy.run_path(str(HOLO / "pipeline/qwen_05b.py"))
    wormhole = runpy.run_path(str(HOLO / "weights/pipeline/02_wormhole/_paths.py"))
    adapter = LAB / "CAT_CAS/4_holographic/33_mera_compression/_paths.py"
    mera = runpy.run_path(str(adapter))
    distill = runpy.run_path(str(DISTILL))
    assert sys.path == before
    assert Path(inference["MODEL_DIR"]) / source.name == Path(distill["MODEL_FILE"]) == source
    assert Path(inference["HOLO_PATH"]) == Path(distill["OUTPUT_PATH"]) == previous
    assert wormhole["CATALYTIC_05B"] == mera["CATALYTIC_05B"] == previous
    with monkeypatch.context() as changed:
        changed.setenv("THOUGHT_MODELS_DIR", str(tmp_path / "other"))
        alternate = runpy.run_path(str(adapter))
        assert alternate["CATALYTIC_05B"] == tmp_path / "other" / FILENAME
        assert alternate["MODULE_PATHS"]["llm"].parent == tmp_path / "other"
        assert mera["MODULE_PATHS"]["llm"].parent == root
    with pytest.raises(FileExistsError, match="--output"):
        distill["main"]()
    fresh = tmp_path / "new" / FILENAME
    monkeypatch.setattr(sys, "argv", [str(DISTILL), "--output", str(fresh)])
    runpy.run_path(str(DISTILL), run_name="__main__")
    factors = inference["load_holo_weights"](fresh)
    torch.testing.assert_close(factors["linear.weight.U"] @ factors["linear.weight.SVh"], torch.eye(3))
    assert previous.read_bytes() == b"historical" and source.read_bytes() == original


def test_student_preflight(paths, monkeypatch, tmp_path):
    from _lib.qwen_inputs import require_student

    monkeypatch.setenv("THOUGHT_QWEN_05B_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        require_student()
    (tmp_path / "model.safetensors").write_bytes(b"placeholder")
    (tmp_path / "tokenizer.json").touch()
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        require_student()
    (tmp_path / "tokenizer.json").write_bytes(b"{}")
    assert require_student() == tmp_path
    with pytest.raises(FileNotFoundError, match="config.json"):
        require_student(config=True)
    (tmp_path / "config.json").write_bytes(b"{}")
    assert require_student(config=True) == tmp_path
