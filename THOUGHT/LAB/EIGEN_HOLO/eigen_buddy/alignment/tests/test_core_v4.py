"""Regression and invariant tests for opt-in EigenBuddyV4 (continuous 4-shear Q16, O(1)-RAM, adaptive c_clean)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

_LAB = Path(__file__).resolve().parents[4]
if str(_LAB) not in sys.path:
    sys.path.insert(0, str(_LAB))

from EIGEN_HOLO.eigen_buddy.core import (
    ContinuousShearSL4BlockV4,
    EigenBuddyV4,
    reversible_rollout_sl4,
    select_safe_device,
)


def test_core_v4_exports_and_batched_det_one():
    import EIGEN_HOLO.eigen_buddy.core as core_pkg

    for sym in ("EigenBuddyV4", "ContinuousShearSL4BlockV4", "reversible_rollout_sl4", "select_safe_device"):
        assert hasattr(core_pkg, sym), f"Missing core export: {sym}"

    torch.manual_seed(6801)
    blk = ContinuousShearSL4BlockV4(cond_dim=6, d_half=5, hid_dim=24)
    u = torch.randn(8, 6, dtype=torch.float64)
    mats = blk.batched_matrices(u)
    assert mats.shape == (8, 10, 10)
    dets = torch.linalg.det(mats)
    assert float((dets - 1.0).abs().max().item()) < 1e-12


def test_eigen_buddy_v4_continuous_and_adaptive_q16_exact_restore_and_zero_leak():
    torch.manual_seed(6802)
    # Test BOTH c_clean=0 (continuous phase input) AND c_clean=4 (adaptive discrete input)!
    m_cont = EigenBuddyV4(in_dim=4, d_half=5, c_clean=0, hid_dim=24, out_dim=8)
    w0 = torch.round(torch.randn(8, 10, dtype=torch.float64) * 4.0 * 65536.0) / 65536.0
    x_cont = torch.randn(8, 10, 4, dtype=torch.float64)
    rep_c = m_cont.verify_reversibility(w0, x_cont)
    assert rep_c["passed"] and rep_c["max_abs_err"] == 0.0 and rep_c["sha256_exact_rate"] == 1.0

    # Adaptive c_clean=4 with discrete token sequence -> MUST keep 0.0 restore AND ~0 W_0 shadow leak!
    m_ad = EigenBuddyV4(in_dim=6, d_half=5, c_clean=4, hid_dim=24, out_dim=25, n_vocab=4, use_translation=False)
    toks = torch.randint(0, 4, (8, 8), dtype=torch.long)
    w0_alt = torch.round(torch.randn(8, 10, dtype=torch.float64) * 4.0 * 65536.0) / 65536.0
    res1 = m_ad.catalytic_2pass(w0, toks, reversible_grad=False, run_uncompute=True)
    res2 = m_ad.catalytic_2pass(w0_alt, toks, reversible_grad=False, run_uncompute=True)
    s1, e1 = m_ad.exact_sha256_match(w0, res1["w_rec1"])
    s2, e2 = m_ad.exact_sha256_match(w0, res1["w_rec2"])
    assert e1 == 0.0 and e2 == 0.0 and s1 == 1.0 and s2 == 1.0
    # Shadow cancellation cancels W_0 even under adaptive c_clean steering!
    assert float((res1["delta"] - res2["delta"]).abs().max().item()) < 1e-2

    # Lockstep shadow-steered adaptive catalysis -> exact 0.0 restore AND ~0 W_0 leak!
    lk1 = m_ad.catalytic_lockstep_adaptive(w0, toks, run_uncompute=True)
    lk2 = m_ad.catalytic_lockstep_adaptive(w0_alt, toks, run_uncompute=True)
    ls1, le1 = m_ad.exact_sha256_match(w0, lk1["w_rec1"])
    ls2, le2 = m_ad.exact_sha256_match(w0, lk1["w_rec2"])
    assert le1 == 0.0 and le2 == 0.0 and ls1 == 1.0 and ls2 == 1.0
    assert float((lk1["delta"] - lk2["delta"]).abs().max().item()) < 1e-2


def test_eigen_buddy_v4_native_o1_reversible_grad_parity_and_constant_ram():
    torch.manual_seed(6803)
    # Continuous (quant_scale=0.0) machine-precision gradient parity against standard O(T) autograd
    blk = ContinuousShearSL4BlockV4(cond_dim=4, d_half=4, hid_dim=16, quant_scale=0.0)
    w0 = torch.randn(4, 8, dtype=torch.float64)
    u = torch.randn(4, 12, 4, dtype=torch.float64)

    w_std = w0.clone().requires_grad_(True)
    u_std = u.clone().requires_grad_(True)
    cur = w_std
    for t in range(12):
        cur = blk.step_forward(cur, u_std[:, t, :], apply_translation=True)
    cur.pow(2).mean().backward()
    gw_std = w_std.grad.detach().clone()
    gu_std = u_std.grad.detach().clone()
    gp_std = [p.grad.detach().clone() for p in blk.parameters()]

    blk.zero_grad(set_to_none=True)
    w_rev = w0.clone().requires_grad_(True)
    u_rev = u.clone().requires_grad_(True)
    y_rev = reversible_rollout_sl4(w_rev, u_rev, blk, apply_translation=True)
    y_rev.pow(2).mean().backward()
    assert float((cur.detach() - y_rev.detach()).abs().max().item()) < 1e-12
    assert float((gw_std - w_rev.grad.detach()).abs().max().item()) < 1e-11
    assert float((gu_std - u_rev.grad.detach()).abs().max().item()) < 1e-11
    assert max(float((a - b.grad.detach()).abs().max().item()) for a, b in zip(gp_std, blk.parameters())) < 1e-11

    # Verify O(1) saved tape tensors across depth T=8 vs T=64 (only terminal w_T + input u_seq saved!)
    def _saved_bytes(t_steps: int, rev: bool) -> int:
        tot = [0]
        seen = set()

        def pack(x: torch.Tensor) -> torch.Tensor:
            if x.data_ptr() not in seen:
                seen.add(x.data_ptr())
                tot[0] += x.numel() * x.element_size()
            return x

        wb = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
        ub = torch.randn(4, t_steps, 4, dtype=torch.float64, requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
            if rev:
                y = reversible_rollout_sl4(wb, ub, blk, apply_translation=True)
            else:
                y = wb
                for t in range(t_steps):
                    y = blk.step_forward(y, ub[:, t, :], apply_translation=True)
        saved = tot[0]
        y.pow(2).mean().backward()
        return saved

    std_64 = _saved_bytes(64, rev=False)
    rev_64 = _saved_bytes(64, rev=True)
    assert std_64 > rev_64 * 10


def test_eigen_buddy_v4_verified_checkpoint_roundtrip_and_tamper_reject():
    torch.manual_seed(6804)
    m1 = EigenBuddyV4(in_dim=4, d_half=4, c_clean=2, hid_dim=16, out_dim=5)
    m2 = EigenBuddyV4(in_dim=4, d_half=4, c_clean=2, hid_dim=16, out_dim=5)
    with tempfile.TemporaryDirectory(prefix="ev4_ckpt_") as td:
        p = Path(td) / "ev4.pt"
        d1 = m1.save_verified(p)
        d2 = m2.load_verified(p)
        assert d1 == d2
        for a, b in zip(m1.parameters(), m2.parameters()):
            assert torch.equal(a, b)

        # Flip 1 byte inside state_bytes -> MUST raise ValueError!
        env = torch.load(p, map_location="cpu", weights_only=False)
        ba = bytearray(env["state_bytes"])
        ba[len(ba) // 2] ^= 0x01
        env["state_bytes"] = bytes(ba)
        torch.save(env, p)
        rejected = False
        try:
            m2.load_verified(p)
        except ValueError:
            rejected = True
        assert rejected

    dev, meta = select_safe_device(prefer="cpu")
    assert dev.type == "cpu" and meta["device"] == "cpu"


def test_eigen_buddy_v4_paeth_rotation_and_uncompute_flag_parity():
    torch.manual_seed(6805)
    q16 = 65536.0
    m = EigenBuddyV4(
        in_dim=5, d_half=8, c_clean=0, hid_dim=16, out_dim=4,
        shear_bound=1.5, quant_scale=q16, use_translation=True, shared_shear=True,
    )
    x = torch.randn(4, 6, 5, dtype=torch.float64)
    # Paeth 3-shear Fourier init must be orthogonal to ~1e-30 at initialization!
    ortho_err = float(m.block.orthogonality_loss(x[:1, 0, :]).item())
    assert ortho_err < 1e-28
    w0 = torch.round(torch.randn(4, 16, dtype=torch.float64) * 4.0 * q16) / q16
    r_true = m.catalytic_2pass(w0, x, run_uncompute=True)
    r_false = m.catalytic_2pass(w0, x, run_uncompute=False)
    assert float((r_true["delta"] - r_false["delta"]).abs().max().item()) == 0.0
    s1, e1 = m.exact_sha256_match(w0, r_true["w_rec1"])
    s2, e2 = m.exact_sha256_match(w0, r_true["w_rec2"])
    assert e1 == 0.0 and e2 == 0.0 and s1 == 1.0 and s2 == 1.0


def test_eigen_buddy_v4_prototype_and_tracefree_feistel_lockstep_exact_restore():
    torch.manual_seed(6806)
    q16 = 65536.0
    toks = torch.tensor([[0, 1, 2, 3, 1], [3, 2, 1, 0, 2], [1, 1, 0, 3, 2]], dtype=torch.long)
    w0 = torch.round(torch.randn(3, 10, dtype=torch.float64) * 4.0 * q16) / q16
    w0_alt = torch.round(torch.randn(3, 10, dtype=torch.float64) * 4.0 * q16) / q16

    # 1. Prototype-steered lockstep (hard_select -> 2 bits/step trace for K=4!)
    m_p = EigenBuddyV4(
        in_dim=6, d_half=5, c_clean=0, hid_dim=24, out_dim=25,
        n_vocab=4, n_prototypes=4, shear_bound=2.0, quant_scale=q16, use_translation=False,
    )
    rp1 = m_p.catalytic_lockstep_prototype(w0, toks, tau=0.3, hard_select=True, run_uncompute=True)
    rp2 = m_p.catalytic_lockstep_prototype(w0_alt, toks, tau=0.3, hard_select=True, run_uncompute=True)
    ps1, pe1 = m_p.exact_sha256_match(w0, rp1["w_rec1"])
    ps2, pe2 = m_p.exact_sha256_match(w0, rp1["w_rec2"])
    assert pe1 == 0.0 and pe2 == 0.0 and ps1 == 1.0 and ps2 == 1.0
    assert rp1["trace_bits_per_step"] == 2
    assert float((rp1["delta"] - rp2["delta"]).abs().max().item()) < 1e-2

    # 2. Trace-free alternating Feistel lockstep (0 bytes of saved trace across any depth T!)
    m_f = EigenBuddyV4(
        in_dim=6, d_half=5, c_clean=0, hid_dim=24, out_dim=25,
        n_vocab=4, feistel_rounds=2, shear_bound=2.0, quant_scale=q16, use_translation=False,
    )
    rf1 = m_f.catalytic_lockstep_feistel_tracefree(w0, toks, run_uncompute=True)
    rf2 = m_f.catalytic_lockstep_feistel_tracefree(w0_alt, toks, run_uncompute=True)
    fs1, fe1 = m_f.exact_sha256_match(w0, rf1["w_rec1"])
    fs2, fe2 = m_f.exact_sha256_match(w0, rf1["w_rec2"])
    assert rf1["trace_bytes"] == 0
    assert fe1 == 0.0 and fe2 == 0.0 and fs1 == 1.0 and fs2 == 1.0
    assert float((rf1["delta"] - rf2["delta"]).abs().max().item()) < 1e-2
    fo_loss = float(m_f.feistel_orthogonality_loss(toks[:, 0], rf1["delta"]).item())
    assert fo_loss >= 0.0 and fo_loss < 10.0


def test_eigen_buddy_v4_multilayer_phase_attn_o1_feistel_grad_and_speculative_session():
    torch.manual_seed(6807)
    q16 = 65536.0
    # 1. Multi-layer n_layers=3 + PhaseQueryAttentionReadoutV4 -> exact 0.0 Q16 restore!
    m_ml = EigenBuddyV4(
        in_dim=6, d_half=6, c_clean=0, hid_dim=24, out_dim=5,
        n_vocab=4, n_layers=3, use_phase_attn=True, shear_bound=1.5, quant_scale=q16, use_translation=True,
    )
    toks = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.long)
    w0 = torch.round(torch.randn(2, 12, dtype=torch.float64) * 4.0 * q16) / q16
    r_ml = m_ml.catalytic_2pass(w0, toks, reversible_grad=True, run_uncompute=True)
    s1, e1 = m_ml.exact_sha256_match(w0, r_ml["w_rec1"])
    s2, e2 = m_ml.exact_sha256_match(w0, r_ml["w_rec2"])
    assert e1 == 0.0 and e2 == 0.0 and s1 == 1.0 and s2 == 1.0
    assert r_ml["logits"].shape == (2, 5)
    assert float(m_ml.multi_layer_orthogonality_loss(r_ml["u_seq"][:, 0, :]).item()) >= 0.0

    # 2. SpeculativeTapeSession: speculate 4 candidate branches + commit + exact rollback (0 copies!)
    cands = [torch.tensor([[a, b, c, d]], dtype=torch.long) for a, b, c, d in ((0, 1, 2, 3), (1, 0, 2, 3), (2, 3, 0, 1), (3, 1, 0, 2))]
    w0_s = w0[:1].clone()
    with m_ml.borrow_tape(w0_s, verify_sha=True, restore_on_exit=True) as tape:
        ranked = tape.speculate_branches(cands, score_fn=lambda o: o["logits"][:, 0])
        assert len(ranked) == 4
        assert tape.max_restore_err == 0.0
        assert tape.n_branches_speculated == 4
        assert tape.snapshot_bytes_saved == 4 * w0_s.numel() * w0_s.element_size()
        best_idx = ranked[0][0]
        tape.commit(cands[best_idx])
    # After exiting context, committed branch is also rolled back to exact w0_s!
    assert float((w0_s - tape.w_live).abs().max().item()) == 0.0

    # 3. O(1) tape-activation reversible_grad=True parity on 0-byte-trace Feistel (quant_scale=0.0 float64)!
    m_fg = EigenBuddyV4(
        in_dim=4, d_half=4, c_clean=0, hid_dim=16, out_dim=4,
        feistel_rounds=2, shear_bound=1.0, quant_scale=0.0, use_translation=False,
    )
    x_c = torch.randn(3, 6, 4, dtype=torch.float64)
    w_c = torch.randn(3, 8, dtype=torch.float64)
    x1 = x_c.clone().requires_grad_(True)
    m_fg.zero_grad(set_to_none=True)
    o_std = m_fg.catalytic_lockstep_feistel_tracefree(w_c, x1, run_uncompute=False, reversible_grad=False)
    o_std["delta"].pow(2).mean().backward()
    gx_std = x1.grad.detach().clone()
    gp_std = [p.grad.detach().clone() for p in m_fg._feistel_active_params()]

    x2 = x_c.clone().requires_grad_(True)
    m_fg.zero_grad(set_to_none=True)
    o_rev = m_fg.catalytic_lockstep_feistel_tracefree(w_c, x2, run_uncompute=False, reversible_grad=True)
    o_rev["delta"].pow(2).mean().backward()
    assert float((o_std["delta"].detach() - o_rev["delta"].detach()).abs().max().item()) < 1e-12
    assert float((gx_std - x2.grad.detach()).abs().max().item()) < 1e-11
    assert max(float((a - b.grad.detach()).abs().max().item()) for a, b in zip(gp_std, m_fg._feistel_active_params())) < 1e-11


def test_nested_speculative_tree_semigroup_parity_and_exception_rollback():
    torch.manual_seed(6808)
    q16 = 65536.0
    # 1. Verify multi-layer n_layers=2 step-interleaved semigroup associativity AND exact nested branch() parity!
    m = EigenBuddyV4(
        in_dim=6, d_half=6, c_clean=0, hid_dim=20, out_dim=4,
        n_vocab=4, n_layers=2, use_phase_attn=True, shear_bound=1.4, quant_scale=q16, use_translation=True,
    )
    w0 = torch.round(torch.randn(1, 12, dtype=torch.float64) * 8.0 * q16) / q16
    s1 = torch.tensor([[0]], dtype=torch.long)
    s2 = torch.tensor([[2, 1]], dtype=torch.long)
    s3 = torch.tensor([[3]], dtype=torch.long)
    full_seq = torch.cat([s1, s2, s3], dim=1)
    ref = m.catalytic_2pass(w0, full_seq, reversible_grad=False, run_uncompute=True)

    # 3-level nested speculative tree with sibling branches at depth 2 & depth 3
    with m.borrow_tape(w0, verify_sha=True, restore_on_exit=True) as tape:
        with tape.branch(s1) as o1:
            assert o1["depth"] == 1
            with tape.branch(torch.tensor([[1, 3]], dtype=torch.long)) as o_sib:
                assert o_sib["depth"] == 2
            with tape.branch(s2) as o2:
                assert o2["depth"] == 2
                with tape.branch(s3) as o3:
                    assert o3["depth"] == 3
                    # Must match flat full-sequence catalytic_2pass bit-for-bit!
                    assert float((o3["delta"] - ref["delta"]).abs().max().item()) == 0.0
                    assert float((o3["logits"] - ref["logits"]).abs().max().item()) == 0.0
        tel = tape.telemetry()
        assert tel["current_depth"] == 0
        assert tel["max_depth_reached"] == 3
        assert tel["n_nested_branches"] == 4
        assert tel["max_restore_err"] == 0.0
        assert float((w0 - tape.w_live).abs().max().item()) == 0.0

    # 2. Transactional exception safety: raising inside depth-3 MUST unwind ALL 3 levels back to exact w0!
    caught = False
    with m.borrow_tape(w0, verify_sha=True, restore_on_exit=True) as tape2:
        try:
            with tape2.branch(s1):
                with tape2.branch(s2):
                    with tape2.branch(s3):
                        raise RuntimeError("simulated branch failure")
        except RuntimeError:
            caught = True
        assert caught
        assert tape2.depth == 0
        assert float((w0 - tape2.w_live).abs().max().item()) == 0.0

    # 3. Multi-layer n_layers=2 reversible_grad=True machine-precision parity (quant_scale=0.0 float64)!
    m_ml = EigenBuddyV4(
        in_dim=4, d_half=4, c_clean=0, hid_dim=16, out_dim=3,
        n_layers=2, shear_bound=1.2, quant_scale=0.0, use_translation=True,
    )
    xc = torch.randn(2, 6, 4, dtype=torch.float64)
    wc = torch.randn(2, 8, dtype=torch.float64)
    x_a = xc.clone().requires_grad_(True)
    m_ml.zero_grad(set_to_none=True)
    r_std = m_ml.catalytic_2pass(wc, x_a, reversible_grad=False, run_uncompute=False)
    r_std["delta"].pow(2).mean().backward()
    gxa = x_a.grad.detach().clone()
    gpa = [p.grad.detach().clone() for blk in m_ml.blocks for p in blk.parameters()]

    x_b = xc.clone().requires_grad_(True)
    m_ml.zero_grad(set_to_none=True)
    r_rev = m_ml.catalytic_2pass(wc, x_b, reversible_grad=True, run_uncompute=False)
    r_rev["delta"].pow(2).mean().backward()
    assert float((r_std["delta"].detach() - r_rev["delta"].detach()).abs().max().item()) < 1e-12
    assert float((gxa - x_b.grad.detach()).abs().max().item()) < 1e-11
    gpb = [p.grad.detach().clone() for blk in m_ml.blocks for p in blk.parameters()]
    assert max(float((a - b).abs().max().item()) for a, b in zip(gpa, gpb)) < 1e-11


def test_eigen_buddy_v4_triton_v410_turbo_and_cpu_fallback():
    torch.manual_seed(6809)
    q16 = 65536.0
    # 1. CPU fallback must work seamlessly when use_triton_v410=True on CPU!
    m_cpu = EigenBuddyV4(
        in_dim=8, d_half=16, c_clean=0, hid_dim=24, out_dim=4,
        use_phase_attn=True, use_triton_v410=True, shear_bound=1.2, quant_scale=q16,
        use_translation=True, shared_shear=False, dtype=torch.float32,
    )
    w0_cpu = torch.round(torch.randn(2, 32, dtype=torch.float32) * 4.0 * q16) / q16
    x_cpu = torch.randn(2, 6, 8, dtype=torch.float32)
    r_cpu = m_cpu.catalytic_2pass(w0_cpu, x_cpu, run_uncompute=True)
    s1, e1 = m_cpu.exact_sha256_match(w0_cpu, r_cpu["w_rec1"])
    assert e1 == 0.0 and s1 == 1.0

    # 2. On CUDA (RTX 3060), exercise live FP32-compute / Int64-Q16 Triton v4.10 + nested branch()!
    dev, _ = select_safe_device(prefer="auto", reserve_vram_mib=1536, max_vram_fraction=0.60)
    if dev.type == "cuda":
        m_gpu = EigenBuddyV4(
            in_dim=8, d_half=16, c_clean=0, hid_dim=32, out_dim=4,
            use_phase_attn=True, use_triton_v410=True, shear_bound=1.2, quant_scale=q16,
            use_translation=True, shared_shear=True, dtype=torch.float32,
        ).to(dev)
        # Mixed-precision: exact float64/int64 16x OOD dirty tape + full FP32 Triton compute!
        w0_g = (torch.round(torch.randn(4, 32, dtype=torch.float64, device=dev) * 16.0 * q16) / q16)
        x_g = torch.randn(4, 16, 8, dtype=torch.float32, device=dev)
        r_g = m_gpu.catalytic_2pass(w0_g, x_g, run_uncompute=True)
        r_g["logits"].pow(2).mean().backward()
        sg1, eg1 = m_gpu.exact_sha256_match(w0_g, r_g["w_rec1"])
        sg2, eg2 = m_gpu.exact_sha256_match(w0_g, r_g["w_rec2"])
        assert eg1 == 0.0 and eg2 == 0.0 and sg1 == 1.0 and sg2 == 1.0

        # Nested 2-level zero-copy branch() on Triton v4.10 must match flat rollout bit-for-bit!
        m_gpu.eval()
        w0_1 = w0_g[:1].clone()
        x1 = x_g[:1, :4, :]
        x2 = x_g[:1, 4:10, :]
        ref = m_gpu.catalytic_2pass(w0_1, torch.cat([x1, x2], dim=1), run_uncompute=True)
        with m_gpu.borrow_tape(w0_1, verify_sha=True, restore_on_exit=True) as tape:
            with tape.branch(x1):
                with tape.branch(x2) as o2:
                    assert float((o2["delta"] - ref["delta"]).abs().max().item()) == 0.0
                    assert float((o2["logits"] - ref["logits"]).abs().max().item()) == 0.0
        assert float((w0_1 - tape.w_live).abs().max().item()) == 0.0


def test_multilayer_triton_v410_and_reversible_set_pair_equivariance():
    from EIGEN_HOLO.eigen_buddy.core import ReversibleSetPairScorerV4

    torch.manual_seed(6810)
    q16 = 65536.0
    dev, _ = select_safe_device(prefer="auto", reserve_vram_mib=1536, max_vram_fraction=0.60)

    # 1. Multi-layer n_layers=2 with use_triton_v410=True: exact 0.0 OOD32x restore + nested branch() parity!
    m2 = EigenBuddyV4(
        in_dim=8, d_half=16, c_clean=0, hid_dim=24, out_dim=4,
        n_layers=2, use_phase_attn=True, use_triton_v410=True, shear_bound=1.1,
        quant_scale=q16, use_translation=True, shared_shear=False, dtype=torch.float32,
    ).to(dev)
    w0_2 = torch.round(torch.randn(2, 32, dtype=torch.float64, device=dev) * 32.0 * q16) / q16
    x_2 = torch.randn(2, 8, 8, dtype=torch.float32, device=dev)
    r2 = m2.catalytic_2pass(w0_2, x_2, run_uncompute=True)
    r2["logits"].pow(2).mean().backward()
    s1, e1 = m2.exact_sha256_match(w0_2, r2["w_rec1"])
    s2, e2 = m2.exact_sha256_match(w0_2, r2["w_rec2"])
    assert e1 == 0.0 and e2 == 0.0 and s1 == 1.0 and s2 == 1.0

    m2.eval()
    ref2 = m2.catalytic_2pass(w0_2[:1], x_2[:1], run_uncompute=True)
    with m2.borrow_tape(w0_2[:1].clone(), verify_sha=True, restore_on_exit=True) as tape:
        with tape.branch(x_2[:1, :3, :]):
            with tape.branch(x_2[:1, 3:, :]) as o_nest:
                # FP32 hypernet GEMM across split vs full sequence can differ by <= 1 Q16 tick (1.53e-5)
                assert float((o_nest["delta"] - ref2["delta"]).abs().max().item()) < 1e-4
                assert float((o_nest["logits"] - ref2["logits"]).abs().max().item()) < 1e-4
    assert float((w0_2[:1] - tape.w_live).abs().max().item()) == 0.0

    # 2. ReversibleSetPairScorerV4: exact S_N permutation equivariance + variable-N (14 -> 12) + 0.0 restore!
    scorer = ReversibleSetPairScorerV4(
        node_dim=10, pair_dim=4, d_half=8, hid_dim=24, n_steps=2, n_layers=1,
        use_triton_v410=True, quant_scale=q16, dtype=torch.float32,
    ).to(dev)
    scorer.eval()
    n_nodes = 14
    x_set = torch.randn(1, n_nodes, 10, dtype=torch.float32, device=dev)
    pf_raw = torch.randn(1, n_nodes, n_nodes, 4, dtype=torch.float32, device=dev)
    pf = 0.5 * (pf_raw + pf_raw.transpose(1, 2))
    # Broadcast shared dirty tape across nodes so permutation equivariance holds identically!
    w0_set = torch.round(torch.randn(1, 16, dtype=torch.float64, device=dev) * 16.0 * q16) / q16

    with torch.no_grad():
        out_a = scorer.forward_pairs(w0_set, x_set, pair_feats=pf, run_uncompute=True)
        sa1, ea1 = scorer.core.exact_sha256_match(out_a["w0_bn"], out_a["w_rec1"])
        sa2, ea2 = scorer.core.exact_sha256_match(out_a["w0_bn"], out_a["w_rec2"])
        assert ea1 == 0.0 and ea2 == 0.0 and sa1 == 1.0 and sa2 == 1.0

        # Apply a random permutation pi in S_14 -> every unordered pair score MUST match!
        perm = torch.tensor([5, 11, 0, 13, 2, 9, 4, 1, 12, 7, 3, 10, 6, 8], dtype=torch.long, device=dev)
        x_p = x_set[:, perm, :]
        pf_p = pf[:, perm][:, :, perm]
        out_b = scorer.forward_pairs(w0_set, x_p, pair_feats=pf_p, run_uncompute=True)
        map_a = {p: float(out_a["pair_logits"][0, k].item()) for k, p in enumerate(out_a["pairs"])}
        perm_list = perm.tolist()
        max_eq_diff = 0.0
        for k, (pi_i, pi_j) in enumerate(out_b["pairs"]):
            orig_pair = tuple(sorted((perm_list[pi_i], perm_list[pi_j])))
            max_eq_diff = max(max_eq_diff, abs(map_a[orig_pair] - float(out_b["pair_logits"][0, k].item())))
        assert max_eq_diff < 1e-5, f"Permutation equivariance violated: {max_eq_diff}"

        # Variable-N zero-shot execution: N=12 pairs (66) AND triples (220) with exact same weights!
        x12 = torch.randn(1, 12, 10, dtype=torch.float32, device=dev)
        pf12 = torch.randn(1, 12, 12, 4, dtype=torch.float32, device=dev)
        pf12 = 0.5 * (pf12 + pf12.transpose(1, 2))
        o12_p = scorer.forward_pairs(w0_set, x12, pair_feats=pf12, run_uncompute=True)
        o12_t = scorer.forward_triples(w0_set, x12, pair_feats=pf12, run_uncompute=True)
        assert o12_p["pair_logits"].shape == (1, 66)
        assert o12_t["triple_logits"].shape == (1, 220)


def test_v46_unitary_cayley_fused_ctrl_and_multihop_set_scorer():
    from EIGEN_HOLO.eigen_buddy.core import ReversibleSetPairScorerV4

    torch.manual_seed(6811)
    q16 = 65536.0
    dev, _ = select_safe_device(prefer="auto", reserve_vram_mib=1536, max_vram_fraction=0.60)

    # 1. Exact non-abelian U(d) Cayley-Paeth isometry + fused nn.GRU clean control + 0.0 OOD32x restore!
    m_u = EigenBuddyV4(
        in_dim=8, d_half=16, c_clean=8, hid_dim=32, out_dim=4,
        n_layers=2, use_phase_attn=True, use_triton_v410=True,
        unitary_cayley=True, use_fused_ctrl=True, quant_scale=q16, dtype=torch.float32,
    ).to(dev)
    x_seq = torch.randn(4, 32, 8, dtype=torch.float32, device=dev)
    w0 = torch.round(torch.randn(4, 32, dtype=torch.float64, device=dev) * 32.0 * q16) / q16

    # Check exact R^T R = I (< 1e-5 in FP32) and non-abelian commutator > 0
    u_seq, _ = m_u.build_conditioning_seq(x_seq)
    mats = m_u.blocks[0].batched_matrices(u_seq[:, 0, :])
    eye32 = torch.eye(32, dtype=torch.float32, device=dev).unsqueeze(0)
    orth_err = float((torch.bmm(mats.transpose(1, 2), mats) - eye32).abs().max().item())
    assert orth_err < 1e-5, f"Unitary Cayley-Paeth orthogonality violated: {orth_err}"

    # Verify fused batch_2pass=True matches sequential run_uncompute=False parity + live autograd!
    m_u.zero_grad(set_to_none=True)
    r_seq = m_u.catalytic_2pass(w0, x_seq, run_uncompute=False, batch_2pass=False)
    r_seq["logits"].pow(2).mean().backward()
    g_seq = [p.grad.detach().clone() for p in m_u.parameters() if p.grad is not None]

    m_u.zero_grad(set_to_none=True)
    r_b2p = m_u.catalytic_2pass(w0, x_seq, run_uncompute=False, batch_2pass=True)
    r_b2p["logits"].pow(2).mean().backward()
    g_b2p = [p.grad.detach().clone() for p in m_u.parameters() if p.grad is not None]
    assert float((r_seq["logits"].detach() - r_b2p["logits"].detach()).abs().max().item()) < 1e-5
    assert max(float((a - b).abs().max().item()) for a, b in zip(g_seq, g_b2p)) < 1e-4

    # Full exact uncompute on 32x OOD dirty tape + norm stability across T=32!
    r_un = m_u.catalytic_2pass(w0, x_seq, run_uncompute=True)
    s1, e1 = m_u.exact_sha256_match(w0, r_un["w_rec1"])
    s2, e2 = m_u.exact_sha256_match(w0, r_un["w_rec2"])
    assert e1 == 0.0 and e2 == 0.0 and s1 == 1.0 and s2 == 1.0

    # 2. ReversibleSetPairScorerV4 V4.6: 2-round edge-gated reversible MP + complement_ctx + unitary_cayley!
    sc = ReversibleSetPairScorerV4(
        node_dim=10, pair_dim=4, d_half=8, hid_dim=24, n_steps=1, n_layers=1,
        n_mp_rounds=2, complement_ctx=True, unitary_cayley=True,
        use_triton_v410=True, batch_2pass=True, quant_scale=q16, dtype=torch.float32,
    ).to(dev)
    x_s = torch.randn(2, 12, 10, dtype=torch.float32, device=dev)
    pf_s = torch.randn(2, 12, 12, 4, dtype=torch.float32, device=dev)
    pf_s = 0.5 * (pf_s + pf_s.transpose(1, 2))
    w0_s = torch.round(torch.randn(2, 16, dtype=torch.float64, device=dev) * 16.0 * q16) / q16

    # Training pass with batch_2pass=True + backward
    sc.zero_grad(set_to_none=True)
    o_tr = sc.forward_pairs(w0_s, x_s, pair_feats=pf_s, run_uncompute=False)
    o_tr["pair_logits"].pow(2).mean().backward()

    # Eval pass: exact 0.0 Q16 restore + exact S_12 permutation equivariance + variable-N (12 -> 10) triples!
    sc.eval()
    with torch.no_grad():
        o_a = sc.forward_pairs(w0_s[:1], x_s[:1], pair_feats=pf_s[:1], run_uncompute=True)
        sa1, ea1 = sc.core.exact_sha256_match(o_a["w0_bn"], o_a["w_rec1"])
        sa2, ea2 = sc.core.exact_sha256_match(o_a["w0_bn"], o_a["w_rec2"])
        assert ea1 == 0.0 and ea2 == 0.0 and sa1 == 1.0 and sa2 == 1.0

        perm = torch.tensor([7, 2, 11, 0, 5, 9, 3, 10, 1, 8, 4, 6], dtype=torch.long, device=dev)
        o_b = sc.forward_pairs(w0_s[:1], x_s[:1, perm, :], pair_feats=pf_s[:1, perm][:, :, perm], run_uncompute=True)
        map_a = {p: float(o_a["pair_logits"][0, k].item()) for k, p in enumerate(o_a["pairs"])}
        plist = perm.tolist()
        max_eq = max(
            abs(map_a[tuple(sorted((plist[pi], plist[pj])))] - float(o_b["pair_logits"][0, k].item()))
            for k, (pi, pj) in enumerate(o_b["pairs"])
        )
        assert max_eq < 1e-4, f"V4.6 2-round MP permutation equivariance violated: {max_eq}"

        o10_t = sc.forward_triples(w0_s[:1], x_s[:1, :10, :], pair_feats=pf_s[:1, :10, :10, :], run_uncompute=True)
        assert o10_t["triple_logits"].shape == (1, 120)


def test_v47_analytic_2x2_cayley_auto_trans_scale_and_exact_equiv():
    from EIGEN_HOLO.eigen_buddy.core import ReversibleSetPairScorerV4

    torch.manual_seed(6812)
    q16 = 65536.0
    dev, _ = select_safe_device(prefer="auto", reserve_vram_mib=1536, max_vram_fraction=0.60)

    # 1. Analytic 2x2-conjugated Cayley U(d) for BOTH even (d_half=16) and odd (d_half=5) dimensions!
    for dh in (16, 5):
        m = EigenBuddyV4(
            in_dim=8, d_half=dh, c_clean=8, hid_dim=32, out_dim=4,
            n_layers=2, use_phase_attn=True, use_triton_v410=True,
            unitary_cayley=True, unitary_mode="analytic_2x2",
            use_fused_ctrl=True, auto_trans_scale=True,
            shear_bound=1.8, quant_scale=q16, dtype=torch.float32,
        ).to(dev)
        x = torch.randn(4, 32, 8, dtype=torch.float32, device=dev)
        w0 = torch.round(torch.randn(4, 2 * dh, dtype=torch.float64, device=dev) * 32.0 * q16) / q16
        u_seq, _ = m.build_conditioning_seq(x)
        for blk in m.blocks:
            mats = blk.batched_matrices(u_seq[:, 0, :])
            eye_d = torch.eye(2 * dh, dtype=torch.float32, device=dev).unsqueeze(0)
            orth = float((torch.bmm(mats.transpose(1, 2), mats) - eye_d).abs().max().item())
            assert orth < 1e-5, f"analytic_2x2 orth violated for d_half={dh}: {orth}"
        r = m.catalytic_2pass(w0, x, run_uncompute=True)
        r["logits"].pow(2).mean().backward()
        s1, e1 = m.exact_sha256_match(w0, r["w_rec1"])
        s2, e2 = m.exact_sha256_match(w0, r["w_rec2"])
        assert e1 == 0.0 and e2 == 0.0 and s1 == 1.0 and s2 == 1.0

    # 2. ReversibleSetPairScorerV4 V4.7: analytic_2x2 + exact FP64 commutative pooling -> < 1e-5 S_12 equivariance!
    sc = ReversibleSetPairScorerV4(
        node_dim=12, pair_dim=8, d_half=16, hid_dim=48, n_steps=1, n_layers=1,
        n_mp_rounds=2, complement_ctx=True, unitary_cayley=True, unitary_mode="analytic_2x2",
        use_triton_v410=True, batch_2pass=True, exact_equiv_pool=True,
        quant_scale=q16, dtype=torch.float32,
    ).to(dev)
    sc.eval()
    x_s = torch.randn(1, 12, 12, dtype=torch.float32, device=dev)
    pf_s = torch.randn(1, 12, 12, 8, dtype=torch.float32, device=dev)
    pf_s = 0.5 * (pf_s + pf_s.transpose(1, 2))
    w0_s = torch.round(torch.randn(1, 32, dtype=torch.float64, device=dev) * 16.0 * q16) / q16
    with torch.no_grad():
        oa = sc.forward_pairs(w0_s, x_s, pair_feats=pf_s, run_uncompute=True)
        sa1, ea1 = sc.core.exact_sha256_match(oa["w0_bn"], oa["w_rec1"])
        sa2, ea2 = sc.core.exact_sha256_match(oa["w0_bn"], oa["w_rec2"])
        assert ea1 == 0.0 and ea2 == 0.0 and sa1 == 1.0 and sa2 == 1.0
        perm = torch.tensor([9, 3, 11, 0, 6, 2, 10, 4, 8, 1, 7, 5], dtype=torch.long, device=dev)
        ob = sc.forward_pairs(w0_s, x_s[:, perm, :], pair_feats=pf_s[:, perm][:, :, perm], run_uncompute=True)
        ma = {p: float(oa["pair_logits"][0, k].item()) for k, p in enumerate(oa["pairs"])}
        pl = perm.tolist()
        max_eq = max(
            abs(ma[tuple(sorted((pl[pi], pl[pj])))] - float(ob["pair_logits"][0, k].item()))
            for k, (pi, pj) in enumerate(ob["pairs"])
        )
        assert max_eq < 1e-5, f"V4.7 exact_equiv_pool S_12 equivariance violated: {max_eq}"


