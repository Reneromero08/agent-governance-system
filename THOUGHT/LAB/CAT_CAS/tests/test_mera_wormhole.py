"""Exercise the MERA and EIGEN_HOLO entry points without model files."""
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


LAB = Path(__file__).resolve().parents[2]
MERA = "CAT_CAS.4_holographic.33_mera_compression"
PIPELINE = "EIGEN_HOLO.holo.weights.pipeline.02_wormhole"


@pytest.mark.parametrize("name", ["16_auto_tune", "18_swarm_tape_comm", "19_er_epr_verify"])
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
