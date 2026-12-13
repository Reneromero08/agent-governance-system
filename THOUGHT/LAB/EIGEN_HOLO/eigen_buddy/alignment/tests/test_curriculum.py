"""Offline contract checks for the shared curriculum and retrieval layers."""
from importlib import import_module
import random
import sqlite3

import pytest

torch = pytest.importorskip("torch")
BUDDY = "EIGEN_HOLO.eigen_buddy"


def test_legacy_names_are_shared_and_imports_preserve_rng():
    modules = {
        "BA": "catalytic capstone_fixes generalize close_gaps s3_linear s10_complex "
              "s6_seq s4_poly s8_calc s11_15 s7_system s5_compose unified s9_trig",
        "gen": "atom_sys cat_sys push_s7 rev_sys",
        "gen_sys": "capstone_fixes close_gaps",
        "BidiAttn": "contrastive math",
        "ComplexPositionEncoding": "contrastive math narrow",
    }
    modules["CPE"] = modules["BA"] + " " + modules["gen"] + " cat_retest"
    torch_before, py_before = torch.random.get_rng_state(), random.getstate()
    shared = import_module(BUDDY + ".models._curriculum")
    for name, sources in modules.items():
        for source in sources.split():
            module = import_module(f"{BUDDY}.models.{source}")
            expected = getattr(shared, "gen_sys" if name == "gen" else name)
            assert getattr(module, name) is expected, (name, source)
    assert torch.equal(torch_before, torch.random.get_rng_state())
    assert py_before == random.getstate()


def test_checkpoints_and_gradients():
    shared = import_module(BUDDY + ".models._curriculum")
    short = shared.CPE(d=8, ms=16)
    long = shared.ComplexPositionEncoding(d=8, max_seq=16)
    assert list(short.state_dict()) == ["ph"] and list(long.state_dict()) == ["phase"]
    with torch.random.fork_rng(devices=[]):
        first = shared.BA(d=8, H=2)
        second = shared.BidiAttn(d=8, heads=2)
        second.load_state_dict(first.state_dict(), strict=True)
        x = torch.randn(2, 5, 8, dtype=torch.complex64, requires_grad=True)
        y = x.detach().clone().requires_grad_()
        a, b = first(short(x)), second(long(y))
        torch.testing.assert_close(a, b)
        a.abs().sum().backward()
        b.abs().sum().backward()
        torch.testing.assert_close(x.grad, y.grad)
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


@pytest.mark.parametrize("source", ["gpu_distill", "catalytic_inference", "phase_projection"])
def test_missing_feral_database_stays_absent(source, tmp_path):
    module = import_module(f"{BUDDY}.core.{source}")
    db = tmp_path / "feral_eternal.db"
    with pytest.raises(sqlite3.OperationalError):
        module.load_feral_vectors(db)
    assert not db.exists()


def test_retrieval_preserves_its_four_cycle_default():
    search = import_module(BUDDY + ".retrieval.feral_search")
    hop = import_module(BUDDY + ".retrieval.hop")
    training = import_module(BUDDY + ".training.iterative")
    assert hop.IterativeCore is search.IterativeCore
    assert issubclass(search.IterativeCore, training.IterativeCore)
    with torch.random.fork_rng(devices=[]):
        assert hop.IterativeCore().max_cycles == 4
        assert training.IterativeCore().max_cycles == 3
