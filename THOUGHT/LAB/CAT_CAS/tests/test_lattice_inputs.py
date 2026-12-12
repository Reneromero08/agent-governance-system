"""FRAME: calibration. Exercise shared data and import paths offline on CPU."""
from pathlib import Path
import runpy
import sys

import pytest


torch = pytest.importorskip("torch")
LAB = Path(__file__).resolve().parents[2]
LATTICE = LAB / "CAT_CAS/4_holographic/25_lattice_holography"
INFERENCE = LAB / "EIGEN_HOLO/holo/pipeline/05_inference/catalytic_27b.py"
ENTRY = LATTICE / "10_catalytic_eigen_shor.py"
LATTICE_MODELS = [
    LATTICE / "7_holographic_oracle_svp.py", LATTICE / "8_eigenbuddy_lwe_oracle.py",
    LATTICE / "9_recursive_qubit_oracle.py", ENTRY, LATTICE / "11_native_eigen_shor.py", INFERENCE,
]
READERS = [
    LATTICE / "3_test_sieve.py", LATTICE / "4_holographic_borrowing_svp.py",
    LATTICE / "5_complex_pseudo_inverse.py", LATTICE / "6_holo_compress.py", *LATTICE_MODELS,
]
ENGINE_USERS = [
    *LATTICE_MODELS,
    LAB / "CAT_CAS/4_holographic/26b_optical_3sat/2_optical_coherent_solver.py",
    LAB / "CAT_CAS/5_topological_proofs/34_zeta_eigenbasis/34_2_holographic_sieves/7_holo_riemann_oracle.py",
]


def entry(path):
    before = sys.path.copy()
    module = runpy.run_path(str(path))
    assert sys.path == before
    return module


@pytest.mark.parametrize("path", READERS, ids=lambda p: p.name)
def test_saved_and_missing_inputs(path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    load = entry(path)["load_lwe_instance"]
    simulator = sys.modules["CAT_CAS.4_holographic.25_lattice_holography.1_lwe_simulator"]
    assert load is simulator.load_lwe_instance
    saved = tmp_path / "input.pt"
    assert simulator.generate_lwe_instance(n=3, m=5, output_path=saved) == str(saved)
    original = saved.read_bytes()
    data = load(str(saved))
    assert data["A"].shape == (5, 3)
    assert torch.equal(data["A"], torch.load(saved, weights_only=True)["A"])
    missing = tmp_path / "absent.pt"
    generated = load(missing)
    assert generated["A"].shape == (1024, 128)
    assert generated["B"].shape == generated["E_true"].shape == (1024, 1)
    assert generated["S_true"].shape == (128, 1)
    assert saved.read_bytes() == original and not missing.exists()


@pytest.mark.parametrize("invalid", [{"other": 1}, {"A": 1, "B": 2, "S_true": 3, "q": 4}])
def test_bad_dataset_is_never_replaced(tmp_path, invalid):
    load = entry(INFERENCE)["load_lwe_instance"]
    path = tmp_path / "invalid.pt"
    torch.save(invalid, path)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="Invalid lattice dataset"):
        load(path)
    assert path.read_bytes() == original


@pytest.mark.parametrize("path", ENGINE_USERS, ids=lambda p: p.name)
def test_engine_and_student_paths(path):
    module = entry(path)
    engine = sys.modules["EIGEN_HOLO.holo.weights.pipeline.01_distill.holographic_cybernetic_engine"]
    paths = sys.modules["_lib.env_paths"]
    assert module["patch_model_with_holo"] is engine.patch_model_with_holo
    assert Path(module["MODEL_DIR"]) == paths.qwen_05b_dir()
    assert Path(module["HOLO_PATH"]) == paths.qwen_05b_holo()


def test_entry_point_preserves_its_dataset_location(monkeypatch):
    adapter = entry(ENTRY)
    shared = sys.modules["EIGEN_HOLO.holo.pipeline.05_inference.catalytic_27b"]
    assert adapter["QubitLatticeEncoder"] is shared.QubitLatticeEncoder
    monkeypatch.setattr(shared, "main", lambda *, instance_path: instance_path)
    assert adapter["main"]() == ENTRY.with_name("lwe_instance.pt")


def test_weights_override_keeps_the_pinned_student_path(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(LAB))
    monkeypatch.delenv("THOUGHT_QWEN_05B_DIR", raising=False)
    monkeypatch.setenv("THOUGHT_MODELS_DIR", str(tmp_path))
    settings = entry(INFERENCE.parent.parent / "qwen_05b.py")
    assert Path(settings["HOLO_PATH"]) == tmp_path / "qwen_0_5b_k128.holo"
    assert Path(settings["MODEL_DIR"]) == (
        LAB / "CAT_CAS/3_physics_complexity/16_catalytic_27b_inference/gemini_update/qwen_0.5b")


def test_nested_git_marker_does_not_redirect_engine(monkeypatch):
    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda p: p == LAB / ".git" or exists(p))
    engine = entry(LAB / "EIGEN_HOLO/holo/weights/pipeline/01_distill/holographic_cybernetic_engine.py")
    assert Path(engine["HOLO_PATH"]) == LAB / "EIGEN_HOLO/eigen_buddy/cybernetic_truth/qwen_27b_catalytic_k256.holo"


def test_real_engine_on_tiny_model(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = torch.nn.Sequential(torch.nn.Sequential(torch.nn.Linear(4, 2)))
    entry(INFERENCE)["patch_model_with_holo"](model, {
        "0.0.weight.U": torch.eye(2), "0.0.weight.SVh": torch.ones(2, 4),
    })
    out = model(torch.ones(1, 4, dtype=torch.bfloat16))
    assert torch.equal(out, torch.full_like(out, 4))


def test_lattice_compression_does_not_pollute_weight_cache(monkeypatch):
    compress = entry(LATTICE / "6_holo_compress.py")["compress"]
    distill = sys.modules[compress.__module__]
    monkeypatch.setattr(distill, "cache", {})
    private = {}
    left, right = compress(torch.randn(12, 8), k=4, tp="lattice", basis_cache=private)
    assert left.shape == (12, 4) and right.shape == (4, 8)
    assert "lattice" in private and not distill.cache
    compress(torch.randn(12, 8), 4, "weights")
    assert set(distill.cache) == {"weights"}
