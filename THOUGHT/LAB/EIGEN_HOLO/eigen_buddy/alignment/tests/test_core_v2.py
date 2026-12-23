"""Regression and invariant tests for opt-in EIGEN_BUDDY core v2 modules."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch

_LAB = Path(__file__).resolve().parents[4]
if str(_LAB) not in sys.path:
    sys.path.insert(0, str(_LAB))

from EIGEN_HOLO.eigen_buddy.core.attention_v2 import MultiHeadComplexAttentionV2
from EIGEN_HOLO.eigen_buddy.core.catalytic_core_v2 import (
    CatalyticCoreV2,
    CatalyticFeistelV2,
    SiCoupledCurvatureV2,
)
from EIGEN_HOLO.eigen_buddy.core.engine_v2 import NativeEigenCoreV2
from EIGEN_HOLO.eigen_buddy.core.forward_adapter_v2 import CatalyticForwardAdapterV2

PINNED_ATTN_SHA256 = "a606fbba789394ed8de24ca9a40cdbb58ae8b0575b2e2a07eb04ca1dfbd98c5f"


def test_pinned_attention_untouched():
    attn_path = Path(__file__).resolve().parents[2] / "core" / "attention.py"
    assert hashlib.sha256(attn_path.read_bytes()).hexdigest() == PINNED_ATTN_SHA256


def test_attention_v2_vr_geo_init_fixed():
    torch.manual_seed(0)
    attn = MultiHeadComplexAttentionV2(d=64, heads=8, geo_init=True)
    # All six Q/K/V projections must have matched geometric scale (~0.015..0.025), never uniform ~0.15
    stds = {
        name: float(getattr(attn, name).weight.std().item())
        for name in ("qr", "qi", "kr", "ki", "vr", "vi")
    }
    for name, s in stds.items():
        assert 0.008 < s < 0.04, f"{name} std out of geometric init range: {s}"
    assert abs(stds["vr"] - stds["vi"]) < 0.01


def test_attention_v2_forward_and_single_pass_metrics():
    torch.manual_seed(1)
    attn = MultiHeadComplexAttentionV2(d=32, heads=4, geo_init=True)
    z = torch.complex(torch.randn(2, 5, 32), torch.randn(2, 5, 32))
    out, si = attn(z)
    assert out.shape == z.shape and si.shape == (2, 4, 5, 5)
    metrics = attn.head_metrics_from_si(si)
    assert len(metrics["si_abs_mean"]) == 4 and len(metrics["si_signed_mean"]) == 4


def test_catalytic_feistel_v2_breaks_parity2_and_is_invertible():
    torch.manual_seed(2)
    f1 = CatalyticFeistelV2(d=32, heads=4, rounds=1)
    f3 = CatalyticFeistelV2(d=32, heads=4, rounds=3)
    f3.load_state_dict(f1.state_dict())
    z = torch.complex(torch.randn(2, 4, 32), torch.randn(2, 4, 32))
    out1, _ = f1(z)
    out3, _ = f3(z)
    # Unlike legacy CatalyticFeistel (where rounds=1 == rounds=3 identically), v2 evolves genuinely
    assert float((out1 - out3).abs().max().item()) > 1e-4
    # Exact algebraic reversibility of feistel_forward / feistel_inverse in float64
    f64 = CatalyticFeistelV2(d=16, heads=4, rounds=3).double()
    z64 = torch.complex(torch.randn(2, 4, 16, dtype=torch.float64), torch.randn(2, 4, 16, dtype=torch.float64))
    y64, _ = f64.feistel_forward(z64)
    z_rec = f64.feistel_inverse(y64)
    assert float((z_rec - z64).abs().max().item()) < 1e-13


def test_si_coupled_curvature_v2_uses_si_and_has_grad():
    torch.manual_seed(3)
    mod = SiCoupledCurvatureV2(d=16)
    z = torch.complex(torch.randn(2, 4, 16), torch.randn(2, 4, 16))
    si_a = torch.ones(2, 4, 4, 4) * 0.5
    si_b = -si_a
    out_a = mod(z, si_a)
    out_b = mod(z, si_b)
    assert float((out_a - out_b).abs().max().item()) > 1e-3
    loss = out_a.real.pow(2).mean()
    loss.backward()
    assert mod.si_gain.grad is not None and abs(float(mod.si_gain.grad.item())) > 1e-6


def test_catalytic_core_v2_end_to_end():
    torch.manual_seed(4)
    core = CatalyticCoreV2(d=32, heads=4, layers=2, rounds=2)
    z = torch.complex(torch.randn(3, 5, 32), torch.randn(3, 5, 32))
    out, sis = core(z)
    assert out.shape == z.shape and len(sis) == 2
    loss = out.abs().mean()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in core.parameters())


def test_native_eigen_core_v2_end_to_end_and_single_pass_metrics():
    torch.manual_seed(5)
    core = NativeEigenCoreV2(d=32, heads=4, layers=2, geo_init=True)
    z = torch.complex(torch.randn(3, 5, 32), torch.randn(3, 5, 32))
    out, coh = core(z)
    assert out.shape == z.shape and 0.0 <= float(coh.item()) <= 1.0001
    # Verify vr init is fixed and si_gain gets gradients
    vr_std = float(core.layers[0]["attn"].vr.weight.std().item())
    vi_std = float(core.layers[0]["attn"].vi.weight.std().item())
    assert abs(vr_std - vi_std) < 0.01
    loss = out.real.pow(2).mean()
    loss.backward()
    assert core.layers[0]["curve"].si_gain.grad is not None
    # Single-pass head_metrics + reinit/prune controls
    m = core.head_metrics(z)
    assert m["head_coh"].shape == (4,) and m["head_si_signed"].shape == (4,)
    mask = torch.tensor([True, False, False, False])
    assert core.prune_heads(mask) == 2
    assert float(core.layers[0]["attn"].qr.weight[:8].abs().sum().item()) == 0.0
    assert core.reinit_heads(mask) == 2
    assert float(core.layers[0]["attn"].qr.weight[:8].abs().sum().item()) > 0.0


def test_catalytic_forward_adapter_v2_no_grad_and_tape_restoration():
    adapter = CatalyticForwardAdapterV2(vocab_size=256, d=16, heads=4, layers=2, seed=7)
    x = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long)
    y = torch.tensor([[2, 3, 4, 5], [6, 7, 8, 9]], dtype=torch.long)
    tape = torch.randint(-100000, 100000, (512,), dtype=torch.int32, generator=torch.Generator().manual_seed(11))
    r1 = adapter.catalytic_dfa_step(x, y, lr=0.25, dirty_tape=tape, corrupt_uncompute=False)
    assert r1["tape_mutated"] is True and r1["tape_restored"] is True
    for p in adapter.parameters():
        assert p.grad is None
    r_bad = adapter.catalytic_dfa_step(x, y, lr=0.25, dirty_tape=tape, corrupt_uncompute=True)
    assert r_bad["tape_restored"] is False


def test_strict_causal_prefix_invariance():
    """Verify NativeEigenCoreV2, CatalyticCoreV2, and CatalyticForwardAdapterV2 have zero future leakage."""
    torch.manual_seed(9)
    z_full = torch.complex(torch.randn(2, 7, 16), torch.randn(2, 7, 16))
    for cls in (NativeEigenCoreV2, CatalyticCoreV2):
        m = cls(d=16, heads=4, layers=2)
        with torch.no_grad():
            y_full = m(z_full)[0]
            y_pref = m(z_full[:, :4])[0]
        assert float((y_full[:, :4] - y_pref).abs().max().item()) < 1e-5

    adapter = CatalyticForwardAdapterV2(vocab_size=256, d=16, heads=4, layers=2, seed=9)
    x_full = torch.tensor([[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14]], dtype=torch.long)
    with torch.no_grad():
        l_full = adapter.forward_states(x_full)[0]
        l_pref = adapter.forward_states(x_full[:, :4])[0]
    assert float((l_full[:, :4] - l_pref).abs().max().item()) < 1e-5


def test_core_v2_package_exports():
    """Verify opt-in v2 classes are cleanly exported from core.__init__ without altering v1 exports."""
    import EIGEN_HOLO.eigen_buddy.core as core_pkg

    for name in (
        "NativeEigenCore",
        "MultiHeadComplexAttention",
        "NativeEigenCoreV2",
        "MultiHeadComplexAttentionV2",
        "CatalyticCoreV2",
        "CatalyticFeistelV2",
        "SiCoupledCurvatureV2",
        "CatalyticForwardAdapterV2",
    ):
        assert hasattr(core_pkg, name), f"Missing core export: {name}"


def test_causal_s_clean_zero_streaming_uncompute():
    """Lock the Wave 65A S_clean=0 catalytic streaming contract on CatalyticFeistelV2.

    For S=2 pairs [step_tok_t, W_t], causal attention guarantees token 0 of feistel_forward
    depends ONLY on step_tok_t (zero dependence on W_t), so carrying ONLY W_{t+1} across T=4
    steps and running feistel_inverse in reverse with recomputed prefix y0 restores W_0 exact!
    """
    torch.manual_seed(65)
    feistel = CatalyticFeistelV2(d=32, heads=4, rounds=2)
    w0 = torch.complex(torch.randn(4, 32), torch.randn(4, 32))
    steps = [torch.complex(torch.randn(4, 32), torch.randn(4, 32)) for _ in range(4)]

    with torch.no_grad():
        # 1. Verify token-0 causal independence from W_t
        y_real, _ = feistel.feistel_forward(torch.stack([steps[0], w0], dim=1))
        y_zero, _ = feistel.feistel_forward(torch.stack([steps[0], torch.zeros_like(w0)], dim=1))
        assert float((y_real[:, 0, :] - y_zero[:, 0, :]).abs().max().item()) < 1e-6

        # 2. Forward borrow->disturb carrying ONLY W_{t+1} (S_clean=0)
        w = w0
        for st in steps:
            yp, _ = feistel.feistel_forward(torch.stack([st, w], dim=1))
            w = yp[:, 1, :]
        assert float((w - w0).abs().max().item()) > 1e-3

        # 3. Reverse uncompute using ONLY read-only stream steps (zero saved W_0 or y0)
        w_rec = w
        zeros_dummy = torch.zeros_like(w_rec)
        for st in reversed(steps):
            y0_only, _ = feistel.feistel_forward(torch.stack([st, zeros_dummy], dim=1))
            x_prev = feistel.feistel_inverse(torch.stack([y0_only[:, 0, :], w_rec], dim=1))
            w_rec = x_prev[:, 1, :]
        assert float((w_rec - w0).abs().max().item()) < 1e-4
