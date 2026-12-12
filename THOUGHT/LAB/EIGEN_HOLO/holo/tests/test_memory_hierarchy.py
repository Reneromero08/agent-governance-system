"""CPU regression tests for the shared MERA tape and its forward pass."""
import importlib
from pathlib import Path
import sys

import pytest


torch = pytest.importorskip("torch")
LAB = Path(__file__).resolve().parents[3]


@pytest.fixture
def memory(monkeypatch):
    monkeypatch.syspath_prepend(str(LAB))
    shared = importlib.import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.12_memory_hierarchy")
    mera = importlib.import_module("CAT_CAS.4_holographic.33_mera_compression.12_memory_hierarchy")
    assert mera.CatalyticTape is shared.CatalyticTape
    return shared


def test_mutated_tensor_fails_and_releases_only_its_own_slot(memory):
    tape = memory.CatalyticTape()
    data = torch.ones(2)
    fid = tape.borrow("CPU", "weight:0", data)
    other = tape.borrow("CPU", "weight:1", torch.ones(1))
    first, second = tape.fragments["CPU"]
    assert len(first.original_hash) == 64
    data[0] += 1
    assert tape.return_workspace(fid) is False
    assert not first.in_use and first.data is None
    assert second.in_use and tape.borrowed == {other}
    assert tape.return_workspace(other) is True
    assert not second.in_use and second.data is None
    assert not tape.borrowed and tape.saturation().get("CPU", 0) == 0
    assert data.tolist() == [2, 1]
    audit = tape.entropy_report()
    assert audit["verification_failures"] == 1
    assert audit["bits_verified"] == 32
    assert not audit["catalytic"]
    assert audit["bits_erased"] is None and audit["landauer_heat_J"] is None


def test_audit_counts_bytes_and_rejects_unknown_or_repeated_returns(memory):
    tape = memory.CatalyticTape()
    cpu = tape.borrow("CPU", "x", torch.zeros(2))
    ram = tape.borrow("RAM", "x", b"abc")
    assert tape.return_workspace(ram)
    partial = tape.entropy_report()
    assert (partial["bits_borrowed"], partial["bits_returned"]) == (88, 24)
    assert not partial["catalytic"]
    assert not tape.return_workspace(ram)
    assert not tape.return_workspace("CPU:unknown")
    assert tape.entropy_report() == partial
    assert tape.return_workspace(cpu)
    audit = tape.entropy_report()
    assert audit["bits_verified"] == audit["bits_returned"] == audit["bits_borrowed"] == 88
    assert audit["catalytic"] and audit["bits_erased"] == 0
    assert tape.borrowed_count == tape.returned_count == 2


def test_duplicate_borrow_cannot_replace_the_original_or_reset_its_hash(memory):
    tape = memory.CatalyticTape()
    data = bytearray(b"abc")
    fid = tape.borrow("RAM", "slot", data)
    data[0] = 0
    assert tape.borrow("RAM", "slot", data) == fid
    with pytest.raises(ValueError, match="already borrowed"):
        tape.borrow("RAM", "slot", bytearray(data))
    assert tape.borrowed_count == 1
    assert not tape.return_workspace(fid)
    for _ in range(10):
        assert tape.return_workspace(tape.borrow("RAM", "slot", data))
    assert len(tape.fragments["RAM"]) == 1
    assert not tape.entropy_report()["catalytic"]


def test_unchecked_return_is_never_a_verified_return(memory):
    tape = memory.CatalyticTape()
    data = bytearray(b"x")
    fid = tape.borrow("CPU", "buffer", memoryview(data))
    data[0] = 0
    assert tape.return_workspace(fid, verify=False)
    assert not tape.borrowed
    audit = tape.entropy_report()
    assert audit["unchecked_returns"] == 1 and not audit["catalytic"]
    assert audit["bits_verified"] == 0 and audit["verification_failures"] == 0


def test_unreadable_buffer_fails_closed_without_holding_a_slot(memory):
    tape = memory.CatalyticTape()
    view = memoryview(bytearray(b"abc"))
    fid = tape.borrow("RAM", "buffer", view)
    view.release()
    assert not tape.return_workspace(fid)
    assert not tape.borrowed and tape.fragments["RAM"][0].data is None
    assert tape.entropy_report()["verification_failures"] == 1
    with pytest.raises(TypeError):
        tape.borrow("RAM", "no-buffer", object())
    assert tape.borrowed_count == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_strided_tensor_can_be_restored_before_return(memory, dtype):
    tape = memory.CatalyticTape()
    data = torch.arange(12, dtype=dtype).reshape(3, 4).T.requires_grad_()
    fid = tape.borrow("CPU", "transposed", data)
    with torch.no_grad():
        data[0, 1] += 1
        data[0, 1] -= 1
    assert tape.return_workspace(fid)
    assert tape.entropy_report()["bits_verified"] == data.numel() * data.element_size() * 8
    fid = tape.borrow("CPU", "transposed", data)
    with torch.no_grad():
        data[0, 1] += 1
    assert not tape.return_workspace(fid)


def test_scalar_and_empty_payloads_are_verified_even_at_zero_bytes(memory):
    tape = memory.CatalyticTape()
    assert not tape.entropy_report()["catalytic"]
    scalar = torch.tensor(3, dtype=torch.bfloat16)
    assert tape.return_workspace(tape.borrow("CPU", "scalar", scalar))
    empty = bytearray()
    fid = tape.borrow("CPU", "empty", empty)
    assert not tape.entropy_report()["catalytic"]
    empty.append(1)
    assert not tape.return_workspace(fid)
    assert not tape.entropy_report()["catalytic"]


@pytest.fixture
def forward(memory):
    loader = memory.MemoryAwareLoader()
    loader.cache["llm:proj.SVh"] = (torch.eye(2), "RAM")
    loader.cache["llm:proj.L0.U"] = (torch.eye(2), "RAM")
    return memory.SaturatedForward(loader)


def test_forward_checks_the_actual_borrow_and_stops_prefetch_on_mismatch(forward, monkeypatch):
    tape = forward.loader.tape
    original = tape.borrow

    def corrupt_after_borrow(tier, key, data):
        fid = original(tier, key, data)
        data[0, 0] += 1
        return fid

    monkeypatch.setattr(tape, "borrow", corrupt_after_borrow)
    with pytest.raises(RuntimeError, match="verification failed"):
        forward.forward_chain(torch.eye(2), "llm", "proj", 0, 0)
    assert not forward.loader.running and not tape.borrowed
    assert forward.stats["gpu_forwards"] == 0
    assert not forward.tier_report()["catalytic"]


def test_forward_releases_on_compute_error_and_on_success(forward):
    tape = forward.loader.tape
    with pytest.raises(RuntimeError, match="shapes"):
        forward.forward_chain(torch.eye(3), "llm", "proj", 0, 0)
    assert tape.borrowed_count == tape.returned_count == 1
    assert not tape.borrowed and not forward.loader.running
    x = torch.tensor([[1., 2.]])
    result = forward.forward_chain(x, "llm", "proj", 0, 1)
    assert len(result) == 1  # An absent rotation borrows no workspace.
    assert forward.stats["bytes_streamed"] == 0
    torch.testing.assert_close(result[0][1], x)
    assert forward.tier_report()["catalytic"]
    assert not forward.loader.running and not tape.borrowed
    assert tape.borrowed_count == tape.returned_count == 2
