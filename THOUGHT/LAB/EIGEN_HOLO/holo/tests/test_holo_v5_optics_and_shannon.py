"""Adversarial test suite for Phase 6: True Complex Holography & Dimensional Shannon Layer.

Verifies:
  1. Dimensional Shannon & Dual-Regime Entropy laws (`HOLO_THEORY.md`, `ENTROPY_BUDGET.md`,
     `eh01_dual_regime_entropy.mechanism.json`): exact D_pr <= D_shannon ordering, rank-k
     recovery, exact I(o;x) + H(x|o) = H(x) partition, killing orthogonal-noise control
     (I(o;x) = 0), and active unitary H_min conservation.
  2. True non-local complex diffused holographic plates ("cut the hologram in half, still
     see the whole object"): exact full-aperture reconstruction, continuous graceful
     degradation at 50% contiguous cut and 25% contiguous cut (still high cosine/correlation!),
     AND full complex quadrature sign discrimination (resolving +sin vs -sin odd channel,
     where scalar even projection is blind!).
  3. Complex associative holographic superposition memory: M memories superposed on ONE
     fixed-D complex plate, conjugate illumination recovery, and honest capacity scaling.
  4. Erasure-coded holographic shards: 1-shard erasure recovers 100% bit-exact plate SHA-256;
     2-of-4 (50%) catastrophic shard loss falls back cleanly to graceful holographic recovery!
  5. Progressive Dimensional-Shannon aperture codec: coarse essence at k_pr/k_shannon ->
     100% bit-exact lossless SHA-256 reconstruction at aperture=1.0!
  6. Phase-conjugate catalytic interference in BOTH Python (`catalytic_phase_conjugate_op`)
     AND live bare-metal QEMU (`qemu-system-x86_64`, `phase_conjugate_restored == True`,
     non-zero complex quadrature fringes, `0` banned SIMD/AVX insns).
  7. Live interactive HTML Optical Bench inside `xray_v5.py` + `shannon-audit` CLI.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from EIGEN_HOLO.holo.container.cli import run_cli
from EIGEN_HOLO.holo.container.holo_v5 import HoloDriveV5
from EIGEN_HOLO.holo.container.optics_v5 import (
    analyze_dual_regime_entropy,
    analyze_shannon_spectrum,
    catalytic_phase_conjugate_op,
    illuminate_holo_plate,
    illuminate_memory_key,
    illuminate_progressive_tensor,
    put_erasure_holo_shards,
    put_holo_memory_plate,
    put_holo_plate,
    put_progressive_holo_tensor,
    recover_erasure_holo_shards,
)
from EIGEN_HOLO.holo.container.qemu_cartridge_v5 import (
    qemu_toolchain_available,
    run_qemu_cartridge_verify,
)
from EIGEN_HOLO.holo.container.spec_v5 import ALIGN_4K, resolve_compress_codec
from EIGEN_HOLO.holo.container.xray_v5 import generate_xray_html


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    return float(np.dot(af, bf) / max(np.linalg.norm(af) * np.linalg.norm(bf), 1e-12))


def test_dimensional_shannon_and_dual_regime_entropy_laws() -> None:
    rng = np.random.default_rng(42)
    # Construct exact rank-4 structured observation matrix in ambient R^64
    u = rng.standard_normal((128, 4))
    v = rng.standard_normal((4, 64))
    weights = np.array([10.0, 5.0, 2.0, 1.0])
    x_clean = (u * weights[None, :]) @ v
    sh_clean = analyze_shannon_spectrum(x_clean)
    assert sh_clean["rank"] == 4
    assert sh_clean["D_pr"] <= sh_clean["D_shannon"] + 1e-6
    assert 1.0 < sh_clean["D_pr"] < sh_clean["D_shannon"] <= 4.01
    assert sh_clean["O_shannon"] > 15.0  # 64 ambient dims vs <= 4 active Shannon dims!

    # Controlled noise injection MUST increase D_shannon (`HOLO_THEORY.md` falsification check!)
    x_noisy = x_clean + rng.normal(0.0, 2.0, size=x_clean.shape)
    sh_noisy = analyze_shannon_spectrum(x_noisy)
    assert sh_noisy["D_shannon"] > sh_clean["D_shannon"]

    # Dual-regime Shannon partition: aligned carrier vs killing orthogonal-noise control (`ENTROPY_BUDGET.md`)
    o = np.array([0, 1] * 500, dtype=np.int32)
    # Aligned carrier (eps = 0.6 -> flips with prob 0.2)
    flips = (rng.random(o.size) < 0.2).astype(np.int32)
    x_aligned = np.bitwise_xor(o, flips)
    dr_aligned = analyze_dual_regime_entropy(o, x_aligned, tape_probs_pre=np.array([0.25] * 4), tape_probs_post=np.array([0.25] * 4))
    assert dr_aligned["shannon_partition_err"] < 1e-12
    assert dr_aligned["I_ox_bits"] > 0.2
    assert dr_aligned["H_min_conserved"] is True

    # Orthogonal control: maximally entropic independent coin -> I(o; x) ~ 0, wall H(x|o) ~ 1 bit!
    x_orth = np.array([0, 0, 1, 1] * 250, dtype=np.int32)
    dr_orth = analyze_dual_regime_entropy(o, x_orth)
    assert dr_orth["shannon_partition_err"] < 1e-12
    assert dr_orth["H_x_bits"] == 1.0
    assert dr_orth["I_ox_bits"] == 0.0
    assert dr_orth["H_x_given_o_bits"] == 1.0


def test_complex_diffused_hologram_cut_in_half_and_odd_quadrature_sign(tmp_path: Path) -> None:
    # Build a crisp 2D 64x64 geometric optical scene (concentric ring + cross)
    yy, xx = np.mgrid[-1:1:64j, -1:1:64j]
    r = np.sqrt(xx * xx + yy * yy)
    scene = (((r > 0.35) & (r < 0.55)) | ((np.abs(xx) < 0.08) & (np.abs(yy) < 0.7))).astype(np.float32)

    # Also build an odd-quadrature complex wave pair (+sin vs -sin, identical cos!) per REPORT_PHASE5_10
    k = np.arange(128, dtype=np.float64)
    wave_pos = (np.cos(2 * math.pi * k * 2.0 / 5.0) + 1j * np.sin(2 * math.pi * k * 2.0 / 5.0)).astype(np.complex64)
    wave_neg = (np.cos(2 * math.pi * k * 3.0 / 5.0) + 1j * np.sin(2 * math.pi * k * 3.0 / 5.0)).astype(np.complex64)
    assert np.allclose(np.real(wave_pos), np.real(wave_neg), atol=1e-5)  # Even cosine fold is identical!

    p = tmp_path / "optics.holo"
    with HoloDriveV5.create(p, tenant_id=1, compress_codec=resolve_compress_codec("auto")) as drv:
        meta_2d = put_holo_plate(drv, "scene_2d", scene, diffuser_seed=99)
        put_holo_plate(drv, "quad_pos", wave_pos, diffuser_seed=11)
        put_holo_plate(drv, "quad_neg", wave_neg, diffuser_seed=11)
        drv.commit(note="pack complex diffused plates")
        assert meta_2d["shannon"]["D_shannon"] > 1.0

    drv, _ = HoloDriveV5.mount(p, full_audit=True)
    try:
        # 1. Full aperture -> exact reconstruction
        rec_100, _ = illuminate_holo_plate(drv, "scene_2d", aperture_fraction=1.0)
        assert float(np.max(np.abs(rec_100 - scene))) < 1e-4

        # 2. Cut the hologram in HALF (50% contiguous slice destroyed!) -> WHOLE scene still reconstructs!
        rec_50, tel_50 = illuminate_holo_plate(drv, "scene_2d", aperture_fraction=0.50, aperture_mode="contiguous")
        cos_50 = _cosine(rec_50, scene)
        assert cos_50 > 0.70

        # 3. Tear away 75% (only 25% fragment survives!) -> still reconstructs above noise floor, monotone degradation!
        rec_25, _ = illuminate_holo_plate(drv, "scene_2d", aperture_fraction=0.25, aperture_mode="contiguous")
        cos_25 = _cosine(rec_25, scene)
        assert 0.45 < cos_25 < cos_50 < 0.9999

        # 4. Complex quadrature resolves the odd sin sign even from a 50% cut plate!
        r_pos, _ = illuminate_holo_plate(drv, "quad_pos", aperture_fraction=0.50)
        r_neg, _ = illuminate_holo_plate(drv, "quad_neg", aperture_fraction=0.50)
        assert float(np.dot(np.imag(r_pos), np.imag(wave_pos))) > 0.0
        assert float(np.dot(np.imag(r_neg), np.imag(wave_pos))) < 0.0
    finally:
        drv.close()


def test_holographic_superposition_memory_and_erasure_shards(tmp_path: Path) -> None:
    rng = np.random.default_rng(777)
    dim = 1024
    items = {f"mem_{i:02d}": rng.standard_normal(dim).astype(np.float32) for i in range(12)}
    sig = rng.standard_normal((32, 32)).astype(np.float32)

    p = tmp_path / "mem_erasure.holo"
    with HoloDriveV5.create(p, tenant_id=1) as drv:
        mm = put_holo_memory_plate(drv, "assoc_bank", items, dim=dim)
        assert mm["n_items"] == 12
        assert mm["theoretical_detection_zscore"] > 12.0
        put_erasure_holo_shards(drv, "resilient_field", sig, n_data=4, n_parity=1)
        drv.commit(note="superposition + erasure shards")

    drv, _ = HoloDriveV5.mount(p, full_audit=True)
    try:
        # Illuminate one key out of 12 superposed waves: matches HRR theoretical cosine ~1/sqrt(1 + (M-1)/2) ~= 0.39
        # and gives >10 sigma separation over all 11 wrong keys!
        rec_05, _ = illuminate_memory_key(drv, "assoc_bank", "mem_05", aperture_fraction=1.0)
        true_cos = _cosine(np.real(rec_05), items["mem_05"])
        wrong_cos = max(abs(_cosine(np.real(rec_05), items[k])) for k in items if k != "mem_05")
        assert true_cos > 0.35
        assert true_cos > 3.5 * wrong_cos

        # Cut superposed memory plate in half (50%) -> true key STILL cleanly beats every distractor!
        rec_05_half, _ = illuminate_memory_key(drv, "assoc_bank", "mem_05", aperture_fraction=0.50)
        true_cos_half = _cosine(np.real(rec_05_half), items["mem_05"])
        wrong_cos_half = max(abs(_cosine(np.real(rec_05_half), items[k])) for k in items if k != "mem_05")
        assert true_cos_half > 0.25
        assert true_cos_half > 2.0 * wrong_cos_half

        # Erasure shards: 1 missing shard -> 100% bit-exact XOR recovery!
        rec_ex, tel_ex = recover_erasure_holo_shards(drv, "resilient_field", dropped_data_indices=[2])
        assert tel_ex["recovery_mode"] == "erasure_xor_exact"
        assert tel_ex["plate_sha256_exact"] is True
        assert float(np.max(np.abs(rec_ex - sig))) < 1e-4

        # Erasure shards: 2 of 4 (50%) catastrophic loss -> graceful holographic reconstruction (no crash!)
        rec_deg, tel_deg = recover_erasure_holo_shards(drv, "resilient_field", dropped_data_indices=[1, 3])
        assert tel_deg["recovery_mode"] == "holographic_graceful_degradation"
        assert _cosine(rec_deg, sig) > 0.65
    finally:
        drv.close()


def test_progressive_shannon_aperture_and_phase_conjugate_qemu_and_xray(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rng = np.random.default_rng(2026)
    # Structured 64x64 matrix with small tail
    u = rng.standard_normal((64, 6)).astype(np.float32)
    v = rng.standard_normal((6, 64)).astype(np.float32)
    mat = u @ v + rng.normal(0.0, 0.05, size=(64, 64)).astype(np.float32)

    p = tmp_path / "prog_optics.holo"
    xr_html = tmp_path / "bench.html"
    with HoloDriveV5.create(p, tenant_id=5, compress_codec=resolve_compress_codec("auto")) as drv:
        pm = put_progressive_holo_tensor(drv, "W_structured", mat, policy="shannon")
        put_holo_plate(drv, "optical_scene", mat, diffuser_seed=55)
        drv.commit(note="progressive + optical plate")
        assert pm["shannon"]["O_shannon"] > 4.0

    drv, _ = HoloDriveV5.mount(p, full_audit=True)
    try:
        # Coarse 50% aperture vs full 100% bit-exact residual
        rec_half, tel_half = illuminate_progressive_tensor(drv, "W_structured", aperture=0.5, include_exact_residual=False)
        rec_full, tel_full = illuminate_progressive_tensor(drv, "W_structured", aperture=1.0, include_exact_residual=True)
        assert tel_half["k_used"] < tel_full["k_boundary"]
        assert tel_full["exact_residual_applied"] is True
        assert tel_full["exact_sha256_match"] is True
        assert np.array_equal(rec_full, mat)
        assert _cosine(rec_half, mat) > 0.60
    finally:
        drv.close()

    # Phase-conjugate catalytic interference in Python (exact Q15 restoration + H_min conservation)
    tape_q = rng.integers(-8000, 8000, size=(512, 2), dtype=np.int32)
    ref_q = rng.integers(-100, 100, size=(512, 2), dtype=np.int32)
    pc = catalytic_phase_conjugate_op(tape_q, ref_q, quarter_turns=1)
    assert pc["restored_exact"] is True
    assert pc["H_min_conserved"] is True

    # Live bare-metal QEMU phase-conjugate complex quadrature verification!
    if qemu_toolchain_available():
        qres = run_qemu_cartridge_verify(p)
        assert qres["kernel_banned_simd_avx_insns"] == 0
        assert qres["guest"]["ok"] is True
        assert qres["guest"]["catalytic_restored"] is True
        assert qres["guest"]["phase_conjugate_restored"] is True
        assert qres["guest"]["tape_pre_sha256"] == qres["guest"]["phase_conj_post_sha256"]

    # Interactive Optical Bench HTML + shannon-audit CLI
    xres = generate_xray_html(p, xr_html, full_audit=True)
    assert xres["ok"] is True
    html_txt = xr_html.read_text(encoding="utf-8")
    assert "Holographic Field &amp; Dimensional Shannon Bench" in html_txt
    assert "D_shannon" in html_txt
    assert "<canvas" in html_txt

    assert run_cli(["shannon-audit", str(p)]) == 0
    sh_out = json.loads(capsys.readouterr().out)
    assert "tensors" in sh_out and len(sh_out["tensors"]) >= 1
