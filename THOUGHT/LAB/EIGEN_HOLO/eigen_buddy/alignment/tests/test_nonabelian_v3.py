"""Unit and invariant tests for opt-in NonAbelianGroupFeistelV3 (4-shear SL Q16 core)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

_LAB = Path(__file__).resolve().parents[4]
if str(_LAB) not in sys.path:
    sys.path.insert(0, str(_LAB))

from EIGEN_HOLO.eigen_buddy.core import NonAbelianGroupFeistelV3, ste_quantize_q16


def test_nonabelian_v3_package_export_and_det_one():
    import EIGEN_HOLO.eigen_buddy.core as core_pkg

    assert hasattr(core_pkg, "NonAbelianGroupFeistelV3")
    assert hasattr(core_pkg, "ste_quantize_q16")
    torch.manual_seed(6701)
    mod = NonAbelianGroupFeistelV3(n_tokens=4, d_half=5, out_dim=25)
    mats = mod.generator_matrices()
    assert mats.shape == (4, 10, 10)
    dets = torch.linalg.det(mats)
    assert float((dets - 1.0).abs().max().item()) < 1e-12


def test_nonabelian_v3_q16_exact_restore_and_shadow_cancellation():
    torch.manual_seed(6702)
    mod = NonAbelianGroupFeistelV3(n_tokens=4, d_half=5, out_dim=25)
    w0 = torch.round(torch.randn(16, 10, dtype=torch.float64) * 4.0 * 65536.0) / 65536.0
    words = torch.randint(0, 4, (16, 12), dtype=torch.long)

    delta, w1_dirty, w_rec1, w_rec2 = mod.catalytic_compose_word(w0, words, run_uncompute=True)
    sha1, err1 = mod.exact_sha256_match(w0, w_rec1)
    sha2, err2 = mod.exact_sha256_match(w0, w_rec2)
    assert err1 == 0.0 and err2 == 0.0
    assert sha1 == 1.0 and sha2 == 1.0
    # Dirty tape was genuinely disturbed while shadow cancellation isolates word action
    assert float((w1_dirty - w0).abs().max().item()) > 1.0

    # Verify independence of delta from dirty tape W_0 (up to Q16 lattice rounding)
    w0_alt = torch.round(torch.randn(16, 10, dtype=torch.float64) * 4.0 * 65536.0) / 65536.0
    delta_alt, _, _, _ = mod.catalytic_compose_word(w0_alt, words, run_uncompute=True)
    assert float((delta - delta_alt).abs().max().item()) < 1e-2


def test_nonabelian_v3_noncommuting_order_sensitivity_and_grad():
    torch.manual_seed(6703)
    mod = NonAbelianGroupFeistelV3(n_tokens=4, d_half=4, out_dim=8)
    w0 = torch.round(torch.randn(2, 8, dtype=torch.float64) * 2.0 * 65536.0) / 65536.0
    pair = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.long)
    delta, _, _, _ = mod.catalytic_compose_word(w0, pair, run_uncompute=True)
    # Non-abelian generators must separate reversed orderings
    assert float((delta[0] - delta[1]).abs().max().item()) > 1e-3

    loss = mod.head(delta).pow(2).mean() + mod.orthogonality_loss()
    loss.backward()
    assert mod.s1.grad is not None and float(mod.s1.grad.abs().sum().item()) > 0.0
    assert float(ste_quantize_q16(torch.tensor(0.1234567, dtype=torch.float64)).item()) != 0.0
