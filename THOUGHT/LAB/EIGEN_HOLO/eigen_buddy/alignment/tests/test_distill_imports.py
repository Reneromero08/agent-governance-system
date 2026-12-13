"""Offline checks for the historical Eigen Buddy scripts and their local inputs."""

import ast
from pathlib import Path
import re


BUDDY = Path(__file__).resolve().parents[2]


def test_imports_defer_experiment_work():
    """Inspect Python syntax without running any of the historical demos."""
    files = [BUDDY / "core/gpu_distill.py", *(BUDDY / "distill").rglob("*.py")]
    for path in files:
        source = path.read_text(encoding="utf-8")
        assert not re.search(r"\b[A-Za-z]:[\\/]", source), path
        module = ast.parse(source, filename=str(path))
        for node in ast.walk(module):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Defaults and decorators still run on import.
                node.body = []
            if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'":
                node.body = []
        for node in ast.walk(module):
            if isinstance(node, ast.Call):
                name = ast.unparse(node.func)
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Constant):
                    name = node.func.attr
                assert name in {"Path", "Path(__file__).resolve", "str", "strip", "sys.path.insert"}, (
                    f"{path}:{node.lineno} calls {name} during import"
                )


def test_distill_inputs_and_outputs(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(BUDDY.parents[1]))
    from EIGEN_HOLO.eigen_buddy.distill import paths

    monkeypatch.setenv("THOUGHT_OUTPUT_DIR", str(tmp_path / "generated"))
    monkeypatch.delenv("THOUGHT_EIGEN_DISTILL_DIR", raising=False)
    monkeypatch.setattr(paths, "_DISTILL", tmp_path / "legacy")
    monkeypatch.setenv("THOUGHT_QWEN_27B_DIR", str(tmp_path / "model"))
    assert paths.model_dir() == tmp_path / "model"
    legacy = tmp_path / "legacy/train/distilled"
    legacy.mkdir(parents=True)
    name = "eigenbuddy_distilled.holo.npz"
    (legacy / name).touch()
    assert paths.phase_pair() == (legacy / name, legacy / "eigenbuddy_distilled.json")
    assert not (tmp_path / "generated").exists()

    generated = tmp_path / "generated/eigen_buddy/distill"
    paths.output(name).touch()
    assert paths.artifact(name) == generated / name
    override = tmp_path / "inputs"
    monkeypatch.setenv("THOUGHT_EIGEN_DISTILL_DIR", str(override))
    assert paths.phase_pair() == (override / name, override / "eigenbuddy_distilled.json")
    assert paths.output("eigenbuddy_code.pt") == generated / "eigenbuddy_code.pt"
