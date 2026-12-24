"""Adversarial test suite for all 5 Phase-5 Super-HFS5 Pillars.

Covers:
  1. Pillar 1 (`git_weights_v5.py`): sub-tensor paged O(changed_tiles) delta commits,
     structural `diff_weights`, and cryptographic multi-agent `merge_drives` (including
     fail-closed refusal on tampered input & conflict policies).
  2. Pillar 2 (`spec_v5.py` Zstd + `index_v5.py`): Python 3.14 stdlib Zstd codec round-trip
     and 1-bit tamper rejection; zero-JSON 4K-mmap binary CSR + SimHash multi-probe phase
     index (`N > exact_threshold` pruning); cross-modal query across pages/geometries/tensors.
  3. Pillar 3 (`hfs5_guest.h` + `qemu_cartridge_v5.py`): live bare-metal `qemu-system-x86_64`
     boot of freestanding zero-AVX/zero-SSE ELF mounting a live `.holo` v5 cartridge via
     `-initrd`, verifying exact `super_root_sha256`, catalytic dirty-tape borrow/restore
     (`pre_sha256 == post_sha256`), and fail-closed `rc=-12` on 1-bit tamper.
  4. Pillar 4 (`model_cartridge_v5.py` + `hfs5_simd_opt.c`): pure-Python `.safetensors`
     and `.gguf` v3 cartridge packing with lossless BF16 palettes + embedded assets,
     zero-copy PyTorch tensor streaming, and opt-in AVX2+FMA parity vs zero-AVX C11 oracle.
  5. Pillar 5 (`xray_v5.py` + `cli.py`): self-contained glass-box HTML X-Ray generation,
     Lab `holo doctor` duplicate/integrity diagnostics, and all new CLI subcommands.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from EIGEN_HOLO.holo.container.cli import run_cli
from EIGEN_HOLO.holo.container.codecs_v5 import float32_to_bf16_u16
from EIGEN_HOLO.holo.container.git_weights_v5 import (
    diff_weights,
    get_paged_tensor,
    get_paged_tensor_tile,
    merge_drives,
    patch_paged_tensor_rows,
    put_paged_tensor,
)
from EIGEN_HOLO.holo.container.holo_v5 import HoloDriveV5
from EIGEN_HOLO.holo.container.index_v5 import (
    build_binary_index,
    has_binary_index,
    query_binary_index,
    query_cross_modal,
)
from EIGEN_HOLO.holo.container.model_cartridge_v5 import (
    bf16_palette_matvec_simd_verified,
    pack_gguf_to_hfs5,
    pack_safetensors_to_hfs5,
    stream_cartridge_tensors_torch,
)
from EIGEN_HOLO.holo.container.qemu_cartridge_v5 import (
    qemu_toolchain_available,
    run_qemu_cartridge_verify,
)
from EIGEN_HOLO.holo.container.records_v5 import HoloIntegrityError
from EIGEN_HOLO.holo.container.spec_v5 import (
    ALIGN_4K,
    BLOCK_CODEC_ZSTD,
    HAS_ZSTD,
    HFS5_TAMPER_DETECTED,
    resolve_compress_codec,
)
from EIGEN_HOLO.holo.container.xray_v5 import generate_xray_html, run_holo_doctor


# ---------------------------------------------------------------------------
# Pillar 1: Paged Sub-Tensor Delta Checkpoints, Weight Diff & Cryptographic Merge
# ---------------------------------------------------------------------------

def test_paged_tensor_delta_commits_and_structural_weight_diff(tmp_path: Path) -> None:
    p = tmp_path / "weights_git.holo"
    rng = np.random.default_rng(101)
    w0 = rng.standard_normal((512, 128)).astype(np.float32)  # 8 tiles of 64 rows

    with HoloDriveV5.create(p, tenant_id=1, branch="train", compress_codec=resolve_compress_codec("auto")) as drv:
        man = put_paged_tensor(drv, "layer0.proj", w0, tile_rows=64, alignment=ALIGN_4K)
        assert man["n_tiles"] == 8
        c1 = drv.commit(note="gen1 base weights")
        size_g1 = p.stat().st_size

        # Modify ONLY 4 rows inside tile 3 (rows 200..204) -> only 1 of 8 tiles rewritten!
        new_rows = w0[200:204] + np.float32(0.25)
        pinfo = patch_paged_tensor_rows(drv, "layer0.proj", 200, new_rows)
        assert pinfo["touched_tiles"] == [3]
        assert pinfo["unchanged_tiles"] == 7
        c2 = drv.commit(note="gen2 patch 4 rows")
        delta_bytes = p.stat().st_size - size_g1
        # Delta must be far smaller than full 256 KB tensor (1 tile = 32 KB + headers/manifest)
        assert delta_bytes < int(w0.nbytes * 0.45)

    # Verify exact time-travel checkout and zero-copy tile access
    drv1, _ = HoloDriveV5.mount(p, generation=c1["generation"], full_audit=True)
    drv2, _ = HoloDriveV5.mount(p, generation=c2["generation"], full_audit=True)
    try:
        assert np.array_equal(get_paged_tensor(drv1, "layer0.proj"), w0)
        w_expected = w0.copy()
        w_expected[200:204] = new_rows
        assert np.array_equal(get_paged_tensor(drv2, "layer0.proj"), w_expected)
        t0_view = get_paged_tensor_tile(drv2, "layer0.proj", 0, verify=True, zero_copy=True)
        assert t0_view.base is drv2._mm or isinstance(t0_view.base, memoryview)
    finally:
        drv1.close()
        drv2.close()

    dw = diff_weights(p, gen_a=c1["generation"], gen_b=c2["generation"])
    pd = dw["paged_tensors"]["layer0.proj"]
    assert pd["status"] == "modified"
    assert pd["changed_tiles"] == 1
    assert pd["changed_tile_indices"] == [3]
    assert pd["tile_reuse_pct"] == 87.5
    assert abs(pd["l_inf_delta"] - 0.25) < 1e-5
    assert 0.99 < pd["cosine_sim"] < 1.0


def test_cryptographic_multi_agent_merge_and_tamper_refusal(tmp_path: Path) -> None:
    pa = tmp_path / "compass.holo"
    pb = tmp_path / "eigen.holo"
    pm = tmp_path / "merged.holo"

    shared_tensor = np.arange(512, dtype=np.float32).reshape(16, 32)
    geo_a = {"schema_family": "CAT_CAS_HOLO_GEOMETRY", "schema_version": "1.4.0", "carrier": {"carrier_type": "catalytic_tape"}, "geometry": {"v": 1}, "restoration": {"restored": True}}
    geo_b = {"schema_family": "CAT_CAS_HOLO_GEOMETRY", "schema_version": "1.4.0", "carrier": {"carrier_type": "software_orbit"}, "geometry": {"v": 2}, "restoration": {"restored": True}}

    with HoloDriveV5.create(pa, tenant_id=1, branch="compass") as da:
        da.add_page("compass/note.md", "Compass geometry invariant record.")
        da.add_geometry("geo_shared", geo_a)
        da.put_tensor("shared_w", shared_tensor, group="shared", alignment=ALIGN_4K)
        da.append_verified_episode({"verified": True, "agent": "compass", "step": 1})
        da.commit(note="compass gen1")

    with HoloDriveV5.create(pb, tenant_id=1, branch="eigen") as db:
        db.add_page("eigen/note.md", "EigenBuddy unitary checkpoint record.")
        db.add_geometry("geo_shared", geo_b)  # intentional conflict!
        db.put_tensor("shared_w", shared_tensor, group="shared", alignment=ALIGN_4K)  # identical SHA -> dedup!
        db.append_verified_episode({"verified": True, "agent": "eigen", "step": 2})
        db.commit(note="eigen gen1")

    # Conflict policy 'fail' must reject conflicting geo_shared
    with pytest.raises(ValueError, match="Merge conflict"):
        merge_drives(pa, pb, pm, conflict_policy="fail")

    # Conflict policy 'namespace' preserves BOTH geo_shared and b::geo_shared, and deduplicates shared_w!
    mres = merge_drives(pa, pb, pm, conflict_policy="namespace")
    assert mres["ok"] is True
    assert mres["dedup_hits"] >= 1
    assert len(mres["parents"]) == 2
    assert mres["n_geometries"] == 2

    dm, _ = HoloDriveV5.mount(pm, full_audit=True)
    try:
        assert "geo_shared" in dm.geometries
        assert "b::geo_shared" in dm.geometries
        assert np.array_equal(dm.get_tensor_numpy("shared_w", verify=True), shared_tensor)
        lineage = json.loads(dm.get_slot("__hfs5_merge__", "lineage_json").decode("ascii"))
        assert len(lineage["parents"]) == 2
    finally:
        dm.close()

    # Tamper 1 bit inside a sealed tensor payload in drive B -> merge MUST fail closed!
    db_chk, _ = HoloDriveV5.mount(pb, full_audit=False)
    t_off = db_chk.tensors["shared_w"].block_ref.payload_off
    db_chk.close()
    buf = bytearray(pb.read_bytes())
    buf[t_off + 17] ^= 0x01
    pb.write_bytes(bytes(buf))
    with pytest.raises(HoloIntegrityError) as ei:
        merge_drives(pa, pb, tmp_path / "bad_merge.holo", conflict_policy="namespace")
    assert ei.value.rc == HFS5_TAMPER_DETECTED


# ---------------------------------------------------------------------------
# Pillar 2: Zstd Codec + Zero-JSON Binary mmap CSR & SimHash Index + Cross-Modal
# ---------------------------------------------------------------------------

def test_zstd_codec_and_binary_csr_simhash_cross_modal_index(tmp_path: Path) -> None:
    if HAS_ZSTD:
        p_zstd = tmp_path / "zstd_drive.holo"
        with HoloDriveV5.create(p_zstd, tenant_id=2, compress_codec=BLOCK_CODEC_ZSTD) as drv:
            for i in range(60):
                drv.add_page(f"docs/page_{i:03d}.md", f"Quantum catalytic phase torus record number {i} alpha_{i % 7}.")
            drv.add_geometry(
                "compass_alpha",
                {
                    "schema_family": "CAT_CAS_HOLO_GEOMETRY",
                    "schema_version": "1.4.0",
                    "carrier": {"carrier_type": "catalytic_tape"},
                    "geometry": {"basis": "torus"},
                    "restoration": {"restored": True},
                },
            )
            drv.put_tensor("proj.weight", np.ones((8, 8), dtype=np.float32), group="model_a", alignment=ALIGN_4K)
            drv.append_verified_episode({"verified": True, "event": "torus_alpha_verified"})
            idx_meta = build_binary_index(drv, n_bits=10)
            assert idx_meta["vocab_size"] > 20
            drv.commit(note="zstd + binary index")

        # Verify Zstd codec stored + zero-JSON binary index query + SimHash pruning path (exact_threshold=10)
        dm, _ = HoloDriveV5.mount(p_zstd, full_audit=True)
        try:
            assert has_binary_index(dm) is True
            assert dm.geometries["compass_alpha"].block_ref.codec == BLOCK_CODEC_ZSTD
            hits, tel = query_binary_index(dm, "number 42 alpha_0", top_k=5, mode="hybrid", exact_threshold=10)
            assert tel["zero_json_index"] is True
            assert tel["simhash_pruned"] is True
            assert tel["csr_mmap_backed"] is True
            assert hits[0]["rel_path"] == "docs/page_042.md"

            cm = query_cross_modal(dm, text="alpha", carrier_type="catalytic_tape", restored=True, tensor_group="model_a")
            assert len(cm["pages"]) >= 1
            assert cm["geometries"][0]["geo_id"] == "compass_alpha"
            assert len(cm["episodes"]) == 1
        finally:
            dm.close()

        # 1-bit tamper inside Zstd geometry block fails closed with rc=-12
        dm2, _ = HoloDriveV5.mount(p_zstd, full_audit=False)
        goff = dm2.geometries["compass_alpha"].block_ref.payload_off
        dm2.close()
        buf = bytearray(p_zstd.read_bytes())
        buf[goff + 5] ^= 0x01
        p_zstd.write_bytes(bytes(buf))
        with pytest.raises(HoloIntegrityError) as ei:
            HoloDriveV5.mount(p_zstd, full_audit=True)
        assert ei.value.rc == HFS5_TAMPER_DETECTED


# ---------------------------------------------------------------------------
# Pillar 3: Live Bare-Metal QEMU Hardware-Mounted .holo Cartridge
# ---------------------------------------------------------------------------

def test_live_bare_metal_qemu_hfs5_cartridge_and_tamper_rejection(tmp_path: Path) -> None:
    if not qemu_toolchain_available():
        pytest.skip("qemu-system-x86_64 / clang / ld toolchain unavailable")
    p = tmp_path / "qemu_hw.holo"
    tape = np.linspace(-1.5, 1.5, 2048, dtype=np.float32)  # 8192 bytes, 4K aligned
    with HoloDriveV5.create(p, tenant_id=7, branch="hw_qemu", compress_codec=resolve_compress_codec("auto")) as drv:
        drv.add_page("boot/manifest.md", "QEMU bare-metal dirty tape cartridge.")
        drv.put_tensor("dirty_tape", tape, group="tape", compress=False, alignment=ALIGN_4K)
        cinfo = drv.commit(note="qemu tape gen1")
        expected_root = cinfo["super_root_sha256"]
        pay_off = drv.tensors["dirty_tape"].block_ref.payload_off

    res = run_qemu_cartridge_verify(p)
    assert res["kernel_banned_simd_avx_insns"] == 0
    assert res["image_sha_match"] is True
    assert res["guest"]["ok"] is True
    assert res["guest"]["rc"] == 0
    assert res["guest"]["super_root_sha256"] == expected_root
    assert res["guest"]["catalytic_ran"] is True
    assert res["guest"]["catalytic_restored"] is True
    assert res["guest"]["tape_pre_sha256"] == res["guest"]["tape_post_sha256"]

    # 1-bit tamper in 4K tensor payload -> bare-metal QEMU fails closed with rc=-12
    buf = bytearray(p.read_bytes())
    buf[pay_off + 33] ^= 0x01
    p_bad = tmp_path / "qemu_hw_tampered.holo"
    p_bad.write_bytes(bytes(buf))
    res_bad = run_qemu_cartridge_verify(p_bad)
    assert res_bad["guest"]["ok"] is False
    assert res_bad["guest"]["rc"] == HFS5_TAMPER_DETECTED
    assert res_bad["guest"]["catalytic_ran"] is False


# ---------------------------------------------------------------------------
# Pillar 4: .safetensors & .gguf Cartridges + PyTorch Streaming + AVX2 vs Zero-AVX Oracle
# ---------------------------------------------------------------------------

def _write_synthetic_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    hdr = {"__metadata__": {"format": "pt", "producer": "test_holo_v5"}}
    blobs = []
    cur = 0
    for name, (st_dt, arr) in tensors.items():
        b = np.ascontiguousarray(arr).tobytes(order="C")
        hdr[name] = {"dtype": st_dt, "shape": list(arr.shape), "data_offsets": [cur, cur + len(b)]}
        blobs.append(b)
        cur += len(b)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(blobs))


def _write_synthetic_gguf_v3(path: Path, kv: dict[str, str], tensors: list[tuple[str, int, np.ndarray]]) -> None:
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, v in kv.items():
        out += pack_str(k) + struct.pack("<I", 8) + pack_str(v)

    alignment = 32
    blobs = []
    rel_off = 0
    for name, ggml_type, arr in tensors:
        b = np.ascontiguousarray(arr).tobytes(order="C")
        dims_gguf = list(reversed(arr.shape))
        out += pack_str(name) + struct.pack("<I", len(dims_gguf))
        out += struct.pack(f"<{len(dims_gguf)}Q", *dims_gguf)
        out += struct.pack("<IQ", ggml_type, rel_off)
        blobs.append(b)
        rel_off += len(b)
    pad = (alignment - (len(out) % alignment)) % alignment
    out += b"\x00" * pad
    for b in blobs:
        out += b
    path.write_bytes(bytes(out))


def test_safetensors_and_gguf_cartridges_and_avx2_oracle_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    w_bf16 = float32_to_bf16_u16(rng.normal(0.0, 0.03, size=(64, 256)).astype(np.float32))
    norm_f32 = rng.normal(1.0, 0.1, size=(256,)).astype(np.float32)
    tok_json = tmp_path / "tokenizer_config.json"
    tok_json.write_text('{"tokenizer_class":"DemoFast"}\n', encoding="ascii")

    # 1. Safetensors -> HFS5 Cartridge
    st_path = tmp_path / "mini.safetensors"
    st_holo = tmp_path / "mini_st.holo"
    _write_synthetic_safetensors(st_path, {"blk.0.ffn.weight": ("BF16", w_bf16), "blk.0.norm": ("F32", norm_f32)})
    st_res = pack_safetensors_to_hfs5(st_path, st_holo, bf16_palette=True, extra_files=[tok_json])
    assert st_res["bf16_palette_tensors"] == 1
    assert st_res["raw_4k_tensors"] == 1
    assert st_res["bf16_avg_bits_per_weight"] < 12.0
    assert st_res["embedded_assets"] == ["tokenizer_config.json"]

    # 2. GGUF v3 -> HFS5 Cartridge
    gg_path = tmp_path / "mini.gguf"
    gg_holo = tmp_path / "mini_gg.holo"
    _write_synthetic_gguf_v3(gg_path, {"general.architecture": "qwen2"}, [("blk.0.ffn.weight", 30, w_bf16), ("blk.0.norm", 0, norm_f32)])
    gg_res = pack_gguf_to_hfs5(gg_path, gg_holo, bf16_palette=True)
    assert gg_res["bf16_palette_tensors"] == 1
    assert gg_res["raw_4k_tensors"] == 1

    # 3. Dual-track AVX2+FMA vs zero-AVX C11 oracle parity + zero-copy PyTorch streaming
    x_bf16 = float32_to_bf16_u16(rng.normal(0.0, 1.0, size=(256,)).astype(np.float32))
    drv, _ = HoloDriveV5.mount(st_holo, full_audit=True)
    try:
        y_simd, tel = bf16_palette_matvec_simd_verified(drv, "blk.0.ffn.weight", x_bf16, oracle_check_rows=16)
        assert y_simd.shape == (64,)
        assert tel["oracle_checked_rows"] == 16
        assert tel["oracle_max_abs_diff"] < 1e-4

        torch = pytest.importorskip("torch")
        streamed = list(stream_cartridge_tensors_torch(drv, group="weights_raw", verify=True))
        assert len(streamed) == 1
        assert streamed[0][0] == "blk.0.norm"
        assert torch.equal(streamed[0][1], torch.from_numpy(norm_f32))
    finally:
        drv.close()


# ---------------------------------------------------------------------------
# Pillar 5: Glass-Box HTML X-Ray Inspector, Lab Doctor & New CLI Subcommands
# ---------------------------------------------------------------------------

def test_xray_html_doctor_and_cli_super_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d_a = tmp_path / "a.holo"
    d_b = tmp_path / "b.holo"
    d_dup = tmp_path / "a_copy.holo"
    d_m = tmp_path / "m.holo"
    xr_html = tmp_path / "xray.html"

    with HoloDriveV5.create(d_a, tenant_id=1, compress_codec=resolve_compress_codec("auto")) as drv:
        drv.add_page("doc.md", "Glass-box HFS5 xray inspection test.")
        drv.put_tensor("w", np.arange(32, dtype=np.float32).reshape(4, 8), alignment=ALIGN_4K)
        drv.commit(note="gen1")
    d_dup.write_bytes(d_a.read_bytes())

    with HoloDriveV5.create(d_b, tenant_id=1) as drv:
        drv.add_page("doc2.md", "Second agent branch.")
        drv.commit(note="gen1 b")

    # CLI merge
    assert run_cli(["merge", str(d_a), str(d_b), str(d_m), "--policy", "namespace"]) == 0
    m_out = json.loads(capsys.readouterr().out)
    assert m_out["ok"] is True

    # CLI xray
    assert run_cli(["xray", str(d_m), str(xr_html)]) == 0
    x_out = json.loads(capsys.readouterr().out)
    assert x_out["ok"] is True
    html_txt = xr_html.read_text(encoding="utf-8")
    assert "HFS5 Glass-Box X-Ray" in html_txt
    assert "FULL AUDIT OK" in html_txt
    assert "<svg" in html_txt

    # CLI doctor detects duplicate a.holo == a_copy.holo and verifies all files!
    assert run_cli(["doctor", str(tmp_path)]) == 0
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["ok"] is True
    assert doc_out["total_files"] == 4
    assert doc_out["duplicate_groups"] == 1
    assert doc_out["duplicate_reclaim_bytes"] == d_a.stat().st_size
