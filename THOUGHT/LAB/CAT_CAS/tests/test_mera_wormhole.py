"""Exercise the MERA and EIGEN_HOLO entry points without model files."""
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


LAB = Path(__file__).resolve().parents[2]
MERA = "CAT_CAS.4_holographic.33_mera_compression"
PIPELINE = "EIGEN_HOLO.holo.weights.pipeline.02_wormhole"


@pytest.mark.parametrize("name", ["9_catalytic_graph_loader", "16_auto_tune",
                                  "18_swarm_tape_comm", "19_er_epr_verify"])
def test_mera_exports_canonical_implementations(name, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(LAB))
    before = sys.path.copy()
    legacy = importlib.import_module(f"{MERA}.{name}")
    shared = importlib.import_module(f"{PIPELINE}.{name}")
    assert sys.path == before
    exports = {k: v for k, v in vars(shared).items()
               if not k.startswith("_") and k != "main" and getattr(v, "__module__", None) == shared.__name__}
    assert exports
    for key, implementation in exports.items():
        assert getattr(legacy, key) is implementation


def test_correction_and_swarm_use_cpu_data(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(LAB))
    tune = importlib.import_module(f"{MERA}.16_auto_tune")
    model = SimpleNamespace(_correction_tape={0: torch.tensor([3.0, 4.0], device="cpu")})
    tape = tune.compress_correction_tape(model)
    assert abs(tune.decompress_correction(model, tape, 0)) == pytest.approx(5.0)
    assert tune.decompress_correction(model, tape, 1) == 0

    verify = importlib.import_module(f"{MERA}.19_er_epr_verify")
    with torch.random.fork_rng(devices=[]):
        stats = verify.test_h7_zero_trace_communication()
    assert stats["cross_agent_reads"] == 9


@pytest.fixture
def cache_demo(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(LAB))
    monkeypatch.chdir(tmp_path)
    before = sys.path.copy()
    demo = importlib.import_module(
        "CAT_CAS.2_substrate_expansion.12_structured_tape_acceleration.eigenmode_caching"
    )
    assert sys.path == before
    shared_paths = importlib.import_module(f"{PIPELINE}._paths")
    monkeypatch.setattr(shared_paths, "HOLO_MODELS", tmp_path)
    for name in ("LLM_WORMHOLE", "LLM_WORMHOLE_LEGACY", "VISUAL_WORMHOLE_LEGACY"):
        monkeypatch.setattr(demo.paths, name, tmp_path / getattr(demo.paths, name).name)
    return demo


def test_empty_store_is_in_memory_only(cache_demo, tmp_path, monkeypatch, capsys):
    sentinel = tmp_path / "dummy_llm.holo"
    sentinel.write_bytes(b"existing data")
    monkeypatch.setattr(cache_demo.torch, "save", lambda *a, **kw: pytest.fail("model write"))
    cache_demo.main()
    output = capsys.readouterr().out
    assert "synthetic tensors in memory" in output
    assert "Completed four cache demonstrations" in output
    assert sentinel.read_bytes() == b"existing data"
    assert list(tmp_path.iterdir()) == [sentinel]


def test_manifest_and_current_model_selection(cache_demo, tmp_path):
    demo = cache_demo
    torch = demo.torch
    manifest = demo.paths.CATALYTIC_MANIFEST
    original = manifest.read_bytes()
    legacy = demo.paths.LLM_WORMHOLE_LEGACY
    current = demo.paths.LLM_WORMHOLE
    assert demo.cgl.manifest_files(manifest) == {
        "llm": legacy, "visual": demo.paths.VISUAL_WORMHOLE_LEGACY,
    }
    wt = "mlp.down_proj.weight"
    data = {wt + ".L0.U": torch.eye(2), wt + ".SVh": torch.eye(2)}
    torch.save(data, current)
    assert demo.demo_graph().nodes["llm"].path == current
    torch.save(data, legacy)
    before = legacy.read_bytes()
    assert demo.demo_graph().nodes["llm"].path == legacy
    graph = demo.load_graph(manifest)
    assert graph.manifest_path == manifest and set(graph.nodes) == {"llm"}
    session = demo.CatalyticSession(graph)
    session.borrow("llm")
    x = torch.tensor([[1.0, 2.0]])
    assert torch.equal(session.forward_linear(x, wt, 0), x)
    session.close()
    assert not session.workspace
    assert legacy.read_bytes() == before and manifest.read_bytes() == original
    export = tmp_path / "generated.json"
    demo.build_manifest({"llm": legacy}, output_path=export)
    assert json.loads(export.read_text())["modules"][0]["path"] == json.loads(original)["modules"][0]["path"]
    assert demo.load_graph(export).nodes["llm"].path == legacy


def test_custom_manifest_is_relative_to_its_directory(cache_demo, tmp_path):
    store = tmp_path / "models"
    store.mkdir()
    manifest = store / "graph.json"
    manifest.write_text('{"modules":[{"name":"llm","path":"model.holo"}]}')
    assert cache_demo.cgl.manifest_files(manifest) == {"llm": store / "model.holo"}


@pytest.mark.parametrize("sign", [1, -1])
def test_identity_shortcut_and_nonidentity_control(cache_demo, sign):
    demo = cache_demo
    torch = demo.torch
    wt = "mlp.down_proj.weight"
    anchor = torch.eye(2)
    graph = demo.cgl.graph_from_tensors("llm", {wt + ".L0.U": anchor, wt + ".L1.R": sign * anchor})
    cache = demo.EigenmodeTapeCache()
    session = demo.CachedCatalyticSession(graph, cache)
    session.borrow("llm")
    session.reconstruct(wt, 0)
    result = session.reconstruct(wt, 1)
    assert torch.equal(result, sign * anchor)
    assert (result.data_ptr() == cache.slots[0].data_ptr()) == (sign == 1)
    session.close()
    assert not session.workspace
