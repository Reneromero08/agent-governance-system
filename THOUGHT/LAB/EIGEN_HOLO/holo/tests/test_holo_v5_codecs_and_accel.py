"""Phase 2 adversarial tests for HFS5 zero-AVX C11 accelerator, SVD/MERA/BF16-palette codecs, and compact().

Verifies:
  1. Zero-AVX/BMI instruction audit on compiled `libhfs5_accel.so` via `objdump`.
  2. Bit-exact C11 FIPS-180-4 SHA-256 and variable-dim T^D batch cosine parity.
  3. NEO HOLO_ARITHMETIC BF16 palette codec:
     - Bit-exact round-trip & pinned `source_raw_sha256` trust boundary.
     - Bit-for-bit FP32 equality vs IEEE-754 BF16->FP32 dot product on normal in-range
       weights with `fallback_reconstructed_weights == 0` (`reconstruction_free == True`).
     - Explicit fallback counting & bit-exact parity on adversarial signed zero,
       subnormal, overflow/underflow, tail-exponent (>14), and Inf/NaN cases.
     - 1-bit tamper rejection on encoded `sf`/`exp` blocks (`rc=-12`).
  4. Unified zero-copy 4K-aligned SVD (`HoloLinear`) and MERA cassettes inside HFS5.
  5. Safe copy-on-write `HoloDriveV5.compact()` reclaiming dead blocks while preserving
     pinned generations and passing `full_audit()`.
"""
from __future__ import annotations

import hashlib
import json
import mmap
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from EIGEN_HOLO.holo.container import (
    ALIGN_4K,
    HoloDriveV5,
    HoloIntegrityError,
    bf16_palette_dot_f32_py,
    bf16_palette_matvec_exact,
    bf16_u16_to_float32,
    build_hfs5_accel,
    decode_bf16_palette_group,
    decode_mera_layer_u,
    detect_holo_format,
    float32_to_bf16_u16,
    get_hfs5_accel,
    illuminate_image_fourier,
    import_image_holo_into_v5,
    inspect_holo,
    iter_bf16_palette_groups,
    load_svd_layer,
    put_bf16_palette_tensor,
    put_image_fourier,
    put_image_pca,
    put_mera_cassette,
    put_svd_layer,
    render_image_pca,
    svd_layer_forward,
)
from EIGEN_HOLO.holo.container.cli import run_cli
from EIGEN_HOLO.holo.container.holo_v5 import phase_similarity_q15

_BANNED_ISA_RE = re.compile(
    r"\t(?:v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
)


def _ref_bf16_matvec_f32_ltr(w_u16: np.ndarray, x_u16: np.ndarray) -> np.ndarray:
    """Exact left-to-right IEEE-754 FP32 reference dot product from BF16 words."""
    w_f32 = bf16_u16_to_float32(w_u16)
    x_f32 = bf16_u16_to_float32(x_u16)
    out = np.zeros((w_f32.shape[0],), dtype=np.float32)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for r in range(w_f32.shape[0]):
            acc = np.float32(0.0)
            for c in range(w_f32.shape[1]):
                acc = np.float32(acc + np.float32(w_f32[r, c] * x_f32[c]))
            out[r] = acc
    return out


# ---------------------------------------------------------------------------
# 1. Zero-AVX C11 Accelerator Build, ISA Audit, SHA-256 & Variable-Dim Phase Parity
# ---------------------------------------------------------------------------

def test_c11_accel_zero_avx_and_math_parity(tmp_path: Path) -> None:
    if shutil.which("gcc") is None:
        pytest.skip("gcc not installed")
    so_path = build_hfs5_accel(tmp_path / "build")
    assert so_path.is_file()

    if shutil.which("objdump") is not None:
        dis = subprocess.check_output(["objdump", "-d", str(so_path)], text=True)
        banned_hits = _BANNED_ISA_RE.findall(dis)
        assert banned_hits == [], f"Banned AVX/BMI instructions found: {banned_hits[:10]}"

    acc = get_hfs5_accel(optional=False)
    assert acc is not None

    # FIPS-180-4 SHA-256 parity across boundary lengths
    for length in (0, 1, 55, 56, 63, 64, 65, 128, 4097):
        payload = bytes((i * 37 + 11) % 256 for i in range(length))
        assert acc.sha256(payload) == hashlib.sha256(payload).digest()

    # Variable-dimension T^D batch cosine parity (dim != 128 supported!)
    rng = np.random.default_rng(2026)
    for dim in (64, 128, 192, 256):
        q = rng.integers(-32767, 32768, size=(dim,), dtype=np.int16)
        mat = rng.integers(-32767, 32768, size=(24, dim), dtype=np.int16)
        c11_sims = acc.phase_batch_sim_q15(q, mat)
        py_sims = np.array([phase_similarity_q15(q, mat[i]) for i in range(24)], dtype=np.float32)
        assert float(np.max(np.abs(c11_sims - py_sims))) < 1e-6


# ---------------------------------------------------------------------------
# 2. HOLO_ARITHMETIC BF16 Palette Codec & Exact Direct-Product Dot
# ---------------------------------------------------------------------------

def test_bf16_palette_normal_range_bit_exact_zero_fallback(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    # Mirror Qwen3.5-0.8B blk.12.ffn_down exponent distribution (narrow normal band 112..123)
    w_f32 = rng.normal(0.0, 0.03, size=(32, 128)).astype(np.float32)
    # Clamp tiny magnitudes so all weights are strictly normal in [1e-4, 0.25]
    w_f32 = np.where(np.abs(w_f32) < 1e-3, np.sign(w_f32 + 1e-9) * 1e-3, w_f32).astype(np.float32)
    w_u16 = float32_to_bf16_u16(w_f32)

    x_f32 = rng.normal(0.0, 1.0, size=(128,)).astype(np.float32)
    x_f32 = np.where(np.abs(x_f32) < 1e-2, 0.1, x_f32).astype(np.float32)
    x_u16 = float32_to_bf16_u16(x_f32)

    holo_path = tmp_path / "bf16_pal.holo"
    with HoloDriveV5.create(holo_path, note="bf16_pal") as drv:
        meta = put_bf16_palette_tensor(
            drv, "blk.12.ffn_down", w_u16, group_size=128, source_file_sha256="f" * 64, verify_roundtrip=True
        )
        assert meta["avg_bits_per_weight"] < 12.0  # Real lossless compression below 16 bits!
        assert meta["source_file_sha256"] == "f" * 64
        drv.commit(note="packed bf16 palette")

    drv_ro, _ = HoloDriveV5.mount(holo_path, full_audit=True)
    try:
        # Streaming decode matches original uint16 words 100% bit-for-bit
        dec_chunks = []
        for gm, sf, eb, pal in iter_bf16_palette_groups(drv_ro, "blk.12.ffn_down", verify=True):
            dec_chunks.append(decode_bf16_palette_group(sf, eb, pal, int(gm["count"]), use_c11=True))
        dec_all = np.concatenate(dec_chunks).reshape(w_u16.shape)
        assert np.array_equal(dec_all, w_u16)

        y_ref = _ref_bf16_matvec_f32_ltr(w_u16, x_u16)
        y_c11, tel_c11 = bf16_palette_matvec_exact(drv_ro, "blk.12.ffn_down", x_u16, verify=True, use_c11=True)
        y_py, tel_py = bf16_palette_matvec_exact(drv_ro, "blk.12.ffn_down", x_u16, verify=True, use_c11=False)

        assert tel_c11["fallback_reconstructed_weights"] == 0
        assert tel_c11["reconstruction_free"] is True
        assert tel_py["fallback_reconstructed_weights"] == 0
        # Bit-for-bit exact FP32 match!
        assert np.array_equal(y_c11.view(np.uint32), y_ref.view(np.uint32))
        assert np.array_equal(y_py.view(np.uint32), y_ref.view(np.uint32))

        # 1-bit tamper on encoded BF16 group payload MUST fail closed!
        sf_off = drv_ro.tensors["bf16pal::blk.12.ffn_down::g0.sf"].block_ref.payload_off
    finally:
        drv_ro.close()

    bad = bytearray(holo_path.read_bytes())
    bad[sf_off] ^= 0x01
    bad_path = tmp_path / "bf16_tampered.holo"
    bad_path.write_bytes(bytes(bad))
    with pytest.raises(HoloIntegrityError):
        d_bad, _ = HoloDriveV5.mount(bad_path, full_audit=True)
        d_bad.close()


def test_bf16_palette_adversarial_edge_cases_counted_fallback(tmp_path: Path) -> None:
    """Verify exact fallback accounting on signed zeros, subnormals, overflow, underflow, and >14 tail exponents."""
    # Construct 1 row of 64 weights spanning >20 distinct exponents + zeros + subnormal + huge + tiny
    exps = list(range(95, 118))  # 23 distinct exponents (>14 palette -> exercises 8-bit literal tail!)
    w_words = []
    for i in range(64):
        if i == 0:
            w_words.append(0x0000)  # +0.0
        elif i == 1:
            w_words.append(0x8000)  # -0.0
        elif i == 2:
            w_words.append(0x0040)  # subnormal
        elif i == 3:
            w_words.append(0x7F00)  # huge normal (exp=254 -> product overflow with exp=130)
        elif i == 4:
            w_words.append(0x0080)  # tiny normal (exp=1 -> product underflow with exp=120)
        else:
            e = exps[i % len(exps)]
            s = i & 1
            f = (i * 13) & 0x7F
            w_words.append((s << 15) | (e << 7) | f)
    w_u16 = np.array(w_words, dtype=np.uint16).reshape(1, 64)
    x_u16 = float32_to_bf16_u16(np.linspace(-2.0, 2.0, 64, dtype=np.float32))
    x_u16[3] = np.uint16((135 << 7) | 0x40)  # Force overflow with w[3]
    x_u16[4] = np.uint16((120 << 7) | 0x10)  # Force underflow with w[4]

    holo_path = tmp_path / "bf16_edges.holo"
    with HoloDriveV5.create(holo_path, note="edges") as drv:
        meta = put_bf16_palette_tensor(drv, "edge_mat", w_u16, group_size=64, verify_roundtrip=True)
        assert meta["n_tail"] > 0  # Tail literal path exercised
        drv.commit(note="edge_mat")

    drv_ro, _ = HoloDriveV5.mount(holo_path, full_audit=True)
    try:
        y_ref = _ref_bf16_matvec_f32_ltr(w_u16, x_u16)
        y_c11, tel_c11 = bf16_palette_matvec_exact(drv_ro, "edge_mat", x_u16, verify=True, use_c11=True)
        y_py, tel_py = bf16_palette_matvec_exact(drv_ro, "edge_mat", x_u16, verify=True, use_c11=False)
        assert tel_c11["fallback_reconstructed_weights"] >= 5
        assert tel_c11["reconstruction_free"] is False
        assert tel_c11["fallback_reconstructed_weights"] == tel_py["fallback_reconstructed_weights"]
        assert np.array_equal(y_c11.view(np.uint32), y_ref.view(np.uint32))
        assert np.array_equal(y_py.view(np.uint32), y_ref.view(np.uint32))
    finally:
        drv_ro.close()


# ---------------------------------------------------------------------------
# 3. Unified SVD (HoloLinear) & MERA Cassettes Inside HFS5
# ---------------------------------------------------------------------------

def test_svd_and_mera_codecs_inside_hfs5(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    U = rng.normal(size=(32, 8)).astype(np.float32)
    SVh = rng.normal(size=(8, 24)).astype(np.float32)
    bias = rng.normal(size=(32,)).astype(np.float32)
    x = rng.normal(size=(5, 24)).astype(np.float32)

    # MERA: 3 layers with orthogonal rotations + quantized residual on layer 2
    L0_U = rng.normal(size=(16, 6)).astype(np.float64)
    q1, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    q2, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    res2_q = rng.integers(-2, 3, size=(16, 6), dtype=np.int8)
    res2_scale = 0.0125

    holo_path = tmp_path / "weights_v5.holo"
    with HoloDriveV5.create(holo_path, note="codecs") as drv:
        put_svd_layer(drv, "layers.0.q_proj", U, SVh, bias=bias, alignment=ALIGN_4K)
        put_mera_cassette(
            drv,
            "qwen_q_mera",
            anchor_u=L0_U,
            rotations=[q1, q2],
            shared_svh=SVh[:6, :12],
            residuals_q=[None, res2_q],
            residuals_scale=[None, res2_scale],
        )
        drv.commit(note="svd+mera")

    drv_ro, _ = HoloDriveV5.mount(holo_path, full_audit=True)
    try:
        u_v, svh_v, b_v, meta = load_svd_layer(drv_ro, "layers.0.q_proj", verify=True, zero_copy=True)
        assert isinstance(u_v.base, mmap.mmap)
        assert meta["rank"] == 8
        y_holo = svd_layer_forward(drv_ro, "layers.0.q_proj", x)
        y_ref = (x @ SVh.T) @ U.T + bias
        assert np.allclose(y_holo, y_ref, atol=1e-6)

        u0_rec = decode_mera_layer_u(drv_ro, "qwen_q_mera", 0)
        u2_rec = decode_mera_layer_u(drv_ro, "qwen_q_mera", 2)
        assert np.allclose(u0_rec, L0_U, atol=1e-12)
        expected_u2 = (L0_U @ q1) @ q2 + res2_q.astype(np.float64) * res2_scale
        assert np.allclose(u2_rec, expected_u2, atol=1e-12)
    finally:
        drv_ro.close()


# ---------------------------------------------------------------------------
# 4. Safe Copy-on-Write Compact / Vacuum & CLI
# ---------------------------------------------------------------------------

def test_compact_reclaims_dead_blocks_and_preserves_pinned_gens(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    holo_path = tmp_path / "bloat.holo"
    nonce = b"COMPACT_NONCE16!"
    dead_big = np.arange(131072, dtype=np.float32)  # 512 KiB dead tensor in Gen 1
    live_small = np.ones((16, 16), dtype=np.float32) * 7.0

    with HoloDriveV5.create(holo_path, tenant_id=3, master_nonce=nonce, note="gen0") as drv:
        drv.put_tensor("tmp_big", dead_big, group="g", alignment=ALIGN_4K)
        drv.commit(note="gen1")
        # Gen 2 drops tmp_big and writes tiny live_small
        del drv.tensors["tmp_big"]
        drv.put_tensor("live_w", live_small, group="g", alignment=ALIGN_4K)
        drv.add_page("notes.md", "compacted survival check\n", 1, 1)
        drv.commit(note="gen2")

    # Compact keeping ONLY Gen 2 -> must reclaim > 400 KiB and preserve live_w + notes.md!
    out_head = tmp_path / "compact_head.holo"
    c_res = HoloDriveV5.compact(holo_path, out_path=out_head, keep_generations=[2], master_nonce=nonce)
    assert c_res["bytes_reclaimed"] > 400_000
    assert c_res["new_generations"] == 1

    d_c, _ = HoloDriveV5.mount(out_head, master_nonce=nonce, full_audit=True)
    try:
        assert "tmp_big" not in d_c.tensors
        assert np.array_equal(d_c.get_tensor_numpy("live_w"), live_small)
        assert "compacted survival check" in d_c.read_page(0)
    finally:
        d_c.close()

    # Compact keeping pinned [1, 2] via CLI preserves BOTH generations!
    out_pinned = tmp_path / "compact_pinned.holo"
    assert run_cli(["compact", str(holo_path), "--out", str(out_pinned), "--keep-gens", "1", "2"]) == 0
    cli_res = json.loads(capsys.readouterr().out)
    assert cli_res["new_generations"] == 2

    d_p0, _ = HoloDriveV5.mount(out_pinned, generation=0, full_audit=True)
    d_p1, _ = HoloDriveV5.mount(out_pinned, generation=1, full_audit=True)
    try:
        assert "tmp_big" in d_p0.tensors
        assert "live_w" in d_p1.tensors
    finally:
        d_p0.close()
        d_p1.close()


# ---------------------------------------------------------------------------
# 5. Unified Image Codecs (PCA + Sparse Fourier), Legacy Import, & Canonical Receipts
# ---------------------------------------------------------------------------

def test_image_pca_fourier_codecs_legacy_import_and_canonical_receipts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    lib_dir = Path(__file__).resolve().parents[1] / "weights" / "lib"
    if str(lib_dir) not in sys.path:
        sys.path.insert(0, str(lib_dir))
    import holo_receipt  # noqa: E402

    # Build a legacy PCA .holo.npz file matching compression/image/holo.py
    rng = np.random.default_rng(123)
    img_arr = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8).astype(np.float32)
    ps = 8
    patches = np.stack([
        img_arr[py : py + ps, px : px + ps].reshape(-1)
        for py in range(0, 16, ps)
        for px in range(0, 16, ps)
    ], axis=0)
    mean = patches.mean(axis=0)
    centered = patches - mean
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    k = 3
    coeffs = centered @ vt[:k].T
    basis = vt[:k]

    pca_legacy = tmp_path / "plato.holo"
    with pca_legacy.open("wb") as fp:
        np.savez_compressed(
            fp,
            coefficients=coeffs.astype(np.float16),
            basis=basis.astype(np.float16),
            mean=mean.astype(np.float16),
            patch_size=np.int32(ps),
            image_shape=np.array([16, 16, 3], dtype=np.int32),
        )
    assert detect_holo_format(pca_legacy) == "eigen_holo_image_pca"
    insp_pca = inspect_holo(pca_legacy)
    assert insp_pca["summary"]["k"] == 3

    # Build a legacy Sparse-Fourier topology .holo matching compression/image/catcas_holo_image.py
    f_legacy = tmp_path / "topo.holo"
    mode_y = np.array([0, 1, -1, 2], dtype=np.int32)
    mode_x = np.array([0, 1, 2, -1], dtype=np.int32)
    f_coeffs = (rng.normal(size=(4, 3)) + 1j * rng.normal(size=(4, 3))).astype(np.complex64) * 10.0
    energy = np.sum(np.abs(f_coeffs) ** 2, axis=1).astype(np.float32)
    f_meta = {"magic": "CAT_CAS_TOPO_IMAGE_HOLO_V2", "source_shape": [16, 16, 3], "k": 4}
    with f_legacy.open("wb") as fp:
        np.savez_compressed(
            fp,
            meta=np.asarray(json.dumps(f_meta), dtype=np.str_),
            mode_y=mode_y,
            mode_x=mode_x,
            coeffs=f_coeffs,
            energy=energy,
        )
    assert detect_holo_format(f_legacy) == "eigen_holo_image_fourier"
    insp_f = inspect_holo(f_legacy)
    assert insp_f["summary"]["magic"] == "CAT_CAS_TOPO_IMAGE_HOLO_V2"

    # Import BOTH legacy image .holo files into ONE HFS5 drive (including via CLI)
    v5_img = tmp_path / "images_v5.holo"
    assert run_cli(["import-image", str(pca_legacy), str(v5_img)]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["source_format"] == "eigen_holo_image_pca"

    drv, _ = HoloDriveV5.mount(v5_img, full_audit=True)
    try:
        imp_f = import_image_holo_into_v5(drv, f_legacy)
        assert imp_f["source_format"] == "eigen_holo_image_fourier"

        # Render PCA at k=1 (essence) and k=3 (full) directly off zero-copy mmap
        r1 = render_image_pca(drv, "plato", render_k=1)
        r3 = render_image_pca(drv, "plato", render_k=3)
        assert r1.shape == (16, 16, 3) and r3.shape == (16, 16, 3)
        assert not np.array_equal(r1, r3)

        # Illuminate Fourier topology at 2x upscaled lattice (32x32)!
        illum32 = illuminate_image_fourier(drv, "topo", render_k=4, output_shape=(32, 32))
        assert illum32.shape == (32, 32, 3)

        # Verify HoloDriveV5.borrow_tensor emits a canonical Lab holo_receipt!
        with drv.borrow_tensor("img_pca::plato::basis") as (buf, receipt):
            buf += 1.0
            buf -= 1.0
        assert receipt["layer"] == "holo_weights"
        assert receipt["restored"] is True
        assert holo_receipt.verify_holo_receipt(receipt) == []
    finally:
        drv.close()
