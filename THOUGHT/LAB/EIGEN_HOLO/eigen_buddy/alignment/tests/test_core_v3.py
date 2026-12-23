"""Regression and invariant tests for opt-in EIGEN_BUDDY core v3 modules."""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import torch

_LAB = Path(__file__).resolve().parents[4]
if str(_LAB) not in sys.path:
    sys.path.insert(0, str(_LAB))

from EIGEN_HOLO.eigen_buddy.core import (
    ComplexBilinearCouplingNetV3,
    CyberneticDfThermostatV3,
    DirectFeedbackTrainerV3,
    EigenBuddyV3,
    FusedComplexHermitianAttnV3,
    ReversibleComplexLayerV3,
    UnitaryCayleyMixerV3,
)

PINNED_ATTN_SHA256 = "a606fbba789394ed8de24ca9a40cdbb58ae8b0575b2e2a07eb04ca1dfbd98c5f"


def test_core_v3_package_exports():
    import EIGEN_HOLO.eigen_buddy.core as core_pkg

    for sym in (
        "EigenBuddyV3",
        "ReversibleComplexLayerV3",
        "FusedComplexHermitianAttnV3",
        "ComplexBilinearCouplingNetV3",
        "UnitaryCayleyMixerV3",
        "CyberneticDfThermostatV3",
        "DirectFeedbackTrainerV3",
    ):
        assert hasattr(core_pkg, sym), f"Missing core export: {sym}"
    # Verify pinned v1 attention remains untouched
    attn_path = Path(__file__).resolve().parents[2] / "core" / "attention.py"
    assert hashlib.sha256(attn_path.read_bytes()).hexdigest() == PINNED_ATTN_SHA256


def test_unitary_cayley_mixer_v3_norm_and_exact_inverse():
    torch.manual_seed(301)
    mixer = UnitaryCayleyMixerV3(d=16).double().eval()
    z = torch.complex(
        torch.randn(3, 5, 16, dtype=torch.float64),
        torch.randn(3, 5, 16, dtype=torch.float64),
    )
    y = mixer(z)
    z_rec = mixer.inverse(y)
    assert float((z - z_rec).abs().max().item()) < 1e-13
    norm_diff = float((z.abs().pow(2).sum(dim=-1) - y.abs().pow(2).sum(dim=-1)).abs().max().item())
    assert norm_diff < 1e-12


def test_eigen_buddy_v3_continuous_and_q16_full_stack_reversibility():
    torch.manual_seed(302)
    z = torch.complex(torch.randn(4, 5, 32), torch.randn(4, 5, 32))

    # Continuous Cayley + Feistel mode
    m_cont = EigenBuddyV3(d=32, heads=4, layers=2, rounds=2, use_cayley=True, quant_scale=0.0).eval()
    rep_cont = m_cont.verify_full_stack_reversibility(z)
    assert rep_cont["passed"] and rep_cont["max_abs_err"] < 1e-4

    # Bit-exact Q16 integer-lattice mode
    m_q16 = EigenBuddyV3(d=32, heads=4, layers=2, rounds=2, use_cayley=False, quant_scale=65536.0).eval()
    rep_q16 = m_q16.verify_full_stack_reversibility(z)
    assert rep_q16["passed"] and rep_q16["max_abs_err"] == 0.0 and rep_q16["sha256_exact"]


def test_eigen_buddy_v3_s_clean_zero_streaming_catalytic_uncompute():
    torch.manual_seed(303)
    m = EigenBuddyV3(d=32, heads=4, layers=1, rounds=1, use_cayley=False, quant_scale=65536.0).double().eval()
    ang = torch.empty(4, 32, dtype=torch.float64).uniform_(-math.pi, math.pi)
    w0 = torch.complex(
        torch.round(torch.cos(ang) * 65536.0) / 65536.0,
        torch.round(torch.sin(ang) * 65536.0) / 65536.0,
    )
    toks = [
        torch.complex(
            torch.randn(4, 32, dtype=torch.float64) * 0.4,
            torch.randn(4, 32, dtype=torch.float64) * 0.4,
        )
        for _ in range(8)
    ]
    w = w0
    for tok in toks:
        w = m.catalytic_step_forward(tok, w)
    assert float((w - w0).abs().max().item()) > 1e-2

    w_rec = w
    for tok in reversed(toks):
        w_rec = m.catalytic_step_inverse(tok, w_rec)
    assert float((w_rec - w0).abs().max().item()) == 0.0
    q0 = torch.round(torch.cat([w0.real, w0.imag], dim=-1) * 65536.0).to(torch.int64).numpy().tobytes()
    q1 = torch.round(torch.cat([w_rec.real, w_rec.imag], dim=-1) * 65536.0).to(torch.int64).numpy().tobytes()
    assert hashlib.sha256(q0).digest() == hashlib.sha256(q1).digest()


def test_eigen_buddy_v3_head_metrics_reinit_and_ste_gradients():
    torch.manual_seed(304)
    m = EigenBuddyV3(d=32, heads=4, layers=2, rounds=1, use_cayley=False, quant_scale=65536.0)
    z = torch.complex(torch.randn(3, 4, 32), torch.randn(3, 4, 32))
    out, info = m(z)
    assert out.shape == z.shape and len(info["sis"]) == 2
    loss = (out.real.pow(2) + out.imag.pow(2)).mean()
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in m.parameters())

    metrics = m.head_metrics(z)
    assert metrics["head_coh"].shape == (2,)
    reinit_n = m.reinit_heads(torch.tensor([True, False]))
    assert reinit_n == 4


def test_cybernetic_df_thermostat_v3_recovers_rank_collapse():
    torch.manual_seed(305)
    thermo = CyberneticDfThermostatV3(gain=1.35)
    base = torch.complex(torch.randn(64, 16), torch.randn(64, 16))
    target_df = thermo.measure_df(base)
    # Collapse nearly all energy onto 2 directions
    collapsed = torch.zeros_like(base)
    collapsed[:, :2] = base[:, :2]
    collapsed = collapsed + 0.02 * base
    low_df = thermo.measure_df(collapsed)
    assert low_df < 0.35 * target_df

    cur = collapsed
    for _ in range(4):
        cur, cur_df = thermo.regulate(cur, target_df)
    assert cur_df > low_df * 2.0


def test_direct_feedback_trainer_v3_zero_backward_learns():
    torch.manual_seed(306)
    n, d_in = 128, 8
    x = torch.randn(n, d_in)
    y = ((x[:, 0] * x[:, 1] + 0.5 * x[:, 2]) > 0).long()
    trainer = DirectFeedbackTrainerV3(in_dim=d_in, hid_dim=32, n_classes=2, seed=306)
    loss0 = trainer.step_no_backward(x, y, lr=0.25)
    loss_end = loss0
    for _ in range(180):
        loss_end = trainer.step_no_backward(x, y, lr=0.25)
    assert loss_end < loss0 * 0.6
    assert trainer.alignment_cos() > 0.35
    preds = trainer.predict_logits(x).argmax(dim=-1)
    acc = float((preds == y).float().mean().item())
    assert acc >= 0.85
