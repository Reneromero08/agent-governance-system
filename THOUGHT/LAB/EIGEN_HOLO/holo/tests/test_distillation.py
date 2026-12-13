"""Offline writer and reader contracts, using only tiny CPU factors."""
from importlib import import_module
from pathlib import Path
import runpy
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
PIPELINE = WEIGHTS / "pipeline"
DISTILL = PIPELINE / "01_distill"
shared = import_module("EIGEN_HOLO.holo.weights.lib.distillation")


@pytest.mark.parametrize("shape, rank", [((8, 4), 2), ((4, 8), 1), ((5, 3), 128)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_exact_distillers_share_compact_factors(shape, rank, dtype):
    exact = import_module("EIGEN_HOLO.low_rank")
    cavity = import_module("EIGEN_HOLO.holo.pipeline.02_cavity._cavity")
    source = torch.randn(shape, generator=torch.Generator().manual_seed(831)).to(dtype)
    u, s, vh = torch.linalg.svd(source.float(), full_matrices=False)
    k = min(rank, len(s))
    expected = u[:, :k], s[:k], vh[:k]
    actual = cavity.holo_compress(source, rank)
    torch.testing.assert_close(actual[:3], expected, rtol=0, atol=0)
    assert actual[3] == k
    for factor in actual[:3]:
        assert factor.untyped_storage().nbytes() == factor.numel() * factor.element_size()

    flat = u[:, :k].to(dtype), (s[:k, None] * vh[:k]).to(dtype)
    bias = source[0]
    for name in ("distill_0_5b_holo", "distill_27b_holo"):
        compress = runpy.run_path(str(DISTILL / (name + ".py")))["compress_tensor"]
        assert compress is exact.compress_tensor
        torch.testing.assert_close(compress(source, k=rank), flat, rtol=0, atol=0)
        assert compress(bias, k=rank) is bias


def test_sweep_decomposes_each_distinct_matrix_once(monkeypatch):
    sweep = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._k_sweep")
    generator = torch.Generator().manual_seed(641)
    matrices = {f"layers.{layer}.ffn.experts.0.{wt}.weight": torch.randn(9, 7, generator=generator)
                for layer, wt in [(0, "w1"), (0, "w2"), (0, "w3"), (42, "w1")]}
    ranks = [1, 2, 3, 4, 5, 6, 12]
    loads, decompositions = [], []
    svd = torch.linalg.svd

    def read(key, *, index):
        loads.append(key)
        return matrices[key]

    def count_svd(matrix, **kwargs):
        decompositions.append(matrix.data_ptr())
        return svd(matrix, **kwargs)

    monkeypatch.setattr(sweep, "load_expert", read)
    monkeypatch.setattr(torch.linalg, "svd", count_svd)
    scores, overlaps = sweep._measure_ranks({}, "cpu", ranks)
    assert sorted(loads) == sorted(matrices)
    assert sorted(decompositions) == sorted(m.data_ptr() for m in matrices.values())

    # Independently reproduce the original per-rank computation.
    cosine = torch.nn.functional.cosine_similarity
    for k in ranks:
        for wt in ("w1", "w2", "w3"):
            weight = matrices[f"layers.0.ffn.experts.0.{wt}.weight"]
            u, s, vh = svd(weight, full_matrices=False)
            reconstructed = (u[:, :k] * s[:k].unsqueeze(0)) @ vh[:k]
            score = cosine(weight.flatten(), reconstructed.flatten(), dim=0)
            assert scores[k][wt] == pytest.approx(score.item(), abs=1e-6)
        a, b = [svd(matrices[f"layers.{layer}.ffn.experts.0.w1.weight"],
                    full_matrices=False)[0][:, :k] for layer in (0, 42)]
        score = cosine(b.flatten(), (a @ (a.T @ b)).flatten(), dim=0)
        assert overlaps[k] == pytest.approx(score.item(), abs=1e-6)


def test_shared_svd_is_deterministic_and_preserves_rng():
    matrix = torch.arange(48, dtype=torch.float32).reshape(8, 6)
    before = torch.random.get_rng_state()
    for name in ("distill_flash", "distill_gguf_mtp", "distill_deepseek_flash",
                 "distill_deepseek_flash_2"):
        script = runpy.run_path(str(DISTILL / (name + ".py")))
        assert script["randomized_svd"] is shared.randomized_svd
    factors = shared.randomized_svd(matrix, 2, device="cpu")
    repeat = shared.randomized_svd(matrix, 2, device="cpu")
    assert torch.equal(before, torch.random.get_rng_state())
    assert all(torch.equal(a, b) for a, b in zip(factors, repeat))
    u, s, vh = factors
    torch.testing.assert_close((u * s) @ vh, matrix, atol=5e-5, rtol=1e-5)


@pytest.mark.parametrize("script", ["01_distill/run_distill.py", "02_wormhole/run_wormhole.py",
                                   "04_inference/qwen35_holo_engine.py"])
def test_standalone_entrypoints_find_the_lab(script, tmp_path):
    # Importing in pytest can mask a bad sys.path with an already loaded _lib.
    result = subprocess.run([sys.executable, "-IB", str(PIPELINE / script), "--help"],
                            cwd=tmp_path, capture_output=True, text=True, check=True)
    assert "--model-dir" in result.stdout
    assert shared.env_paths.repo_root() == WEIGHTS.parents[4]


def test_local_inputs(monkeypatch, tmp_path):
    paths = shared.env_paths
    monkeypatch.setenv("THOUGHT_MODELS_DIR", str(tmp_path))
    monkeypatch.delenv("THOUGHT_QWEN_27B_DIR", raising=False)
    monkeypatch.delenv("THOUGHT_GGUF_PATH", raising=False)
    flat = tmp_path / "Qwen3.6-27B"
    nested = tmp_path / "Qwen" / flat.name
    flat.mkdir()
    assert paths.qwen_27b_dir() == flat
    nested.mkdir(parents=True)
    assert paths.qwen_27b_dir() == nested
    monkeypatch.setenv("THOUGHT_QWEN_27B_DIR", str(flat))
    assert paths.qwen_27b_dir() == flat
    gguf = tmp_path / paths.qwen_27b_gguf().name
    gguf.touch()
    assert paths.qwen_27b_gguf() == gguf
    monkeypatch.setenv("THOUGHT_GGUF_PATH", str(tmp_path / "custom.gguf"))
    assert paths.qwen_27b_gguf() == tmp_path / "custom.gguf"


def test_flat_writer_and_readers_agree(monkeypatch, tmp_path):
    monkeypatch.setenv("THOUGHT_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("THOUGHT_QWEN_27B_DIR", str(tmp_path / "model"))
    writer = runpy.run_path(str(DISTILL / "run_distill.py"))
    path = writer["DEFAULT_OUT"]
    assert path == tmp_path / "holo/run_distill/qwen_27b_k256.holo"
    shared.save_new({"x": torch.ones(1)}, path)
    with pytest.raises(FileExistsError):
        shared.save_new({}, path)
    with pytest.raises(FileExistsError):
        shared.check_new(path)
    assert torch.load(path, weights_only=True)["x"].item() == 1
    pack = runpy.run_path(str(PIPELINE / "02_wormhole/run_wormhole.py"))
    engine = runpy.run_path(str(PIPELINE / "04_inference/qwen35_holo_engine.py"))
    assert path == pack["DEFAULT_INPUT"] == engine["DEFAULT_HOLO"]
    assert writer["DEFAULT_MODEL_DIR"] == pack["DEFAULT_MODEL"] == engine["DEFAULT_MODEL"]


def test_catalytic_and_mtp_are_routed_independently(monkeypatch, tmp_path):
    monkeypatch.setenv("THOUGHT_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("THOUGHT_MODELS_DIR", str(tmp_path / "store"))
    monkeypatch.delenv("THOUGHT_CATALYTIC_27B", raising=False)
    monkeypatch.delenv("THOUGHT_MTP_27B", raising=False)
    current = runpy.run_path(str(PIPELINE / "02_wormhole/_paths.py"))["current_model_paths"]
    for writer, key in [("distill_flash", "CATALYTIC_27B"), ("distill_catalytic", "CATALYTIC_27B"),
                        ("distill_gguf_mtp", "MTP_27B")]:
        path = Path(runpy.run_path(str(DISTILL / (writer + ".py")))["OUTPUT_PATH"])
        assert path.parent == tmp_path / "holo" / writer
        path.parent.mkdir(parents=True)
        path.touch()
        assert current()[key] == path
    monkeypatch.setenv("THOUGHT_CATALYTIC_27B", str(tmp_path / "chosen.holo"))
    assert current()["CATALYTIC_27B"] == tmp_path / "chosen.holo"


@pytest.mark.parametrize("name", ["distill_deepseek_flash", "distill_deepseek_flash_2"])
def test_no_matching_shards(monkeypatch, tmp_path, name):
    monkeypatch.setenv("THOUGHT_DEEPSEEK_DIR", str(tmp_path))
    monkeypatch.setenv("THOUGHT_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda n: None)
    monkeypatch.setattr(shared, "device", lambda: "cpu")
    script = runpy.run_path(str(DISTILL / (name + ".py")))
    Path(script["INDEX_PATH"]).write_text('{"weight_map": {}}')
    script["run_full_distill"]()
    assert not script["OUTPUT_DIR"].exists()
