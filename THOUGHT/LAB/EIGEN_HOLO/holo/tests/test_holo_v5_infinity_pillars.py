"""Adversarial Phase-8 Infinity HFS5 test suite (2 peer fixes + all 5 Infinity Pillars)."""
from __future__ import annotations

import functools
import http.server
import json
import os
import threading
from pathlib import Path

import numpy as np
import pytest

from EIGEN_HOLO.holo.container import (
    HoloConstellation,
    HoloDriveV5,
    HoloIntegrityError,
    SpcCodebookMismatchError,
    attach_proof_bundle,
    build_erasure_constellation,
    build_spc_codebook,
    generate_ed25519_keypair,
    get_conditional_kv_page,
    illuminate_adapter_skill,
    load_spc_codebook,
    put_conditional_kv_page,
    put_holo_adapter_bank,
    qemu_toolchain_available,
    recover_erasure_constellation,
    run_qemu_cartridge_verify,
    run_qemu_tape_rpc,
    shard_drive_into_constellation,
    sign_holo_drive,
    spc_apply_sync_patch,
    spc_build_sync_patch,
    spc_decode_packet,
    spc_diff_codebooks,
    spc_encode_pointers,
    verify_holo,
    verify_holo_proof_and_signature,
    verify_lean_source_file,
)
from EIGEN_HOLO.holo.container.cli import run_cli
from EIGEN_HOLO.holo.container.spec_v5 import HFS5_TAMPER_DETECTED


class _RangeHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    """Minimal HTTP/1.1 Range-request static server for live O(1)-RAM streaming tests."""

    def do_GET(self) -> None:
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            self.send_error(404)
            return
        fsize = os.path.getsize(path)
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            start_s, end_s = rng[6:].split("-", 1)
            start = int(start_s)
            end = int(end_s) if end_s else fsize - 1
            length = end - start + 1
            with open(path, "rb") as fp:
                fp.seek(start)
                data = fp.read(length)
            self.send_response(206)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Range", f"bytes {start}-{end}/{fsize}")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        super().do_GET()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def test_neo_verified_extents_and_catos_space_safe_qemu(tmp_path: Path) -> None:
    # Directory AND filename with spaces (reproducing CatOS's `CCC 2.0` QEMU `-initrd` report!)
    spaced_dir = tmp_path / "CCC 2.0 Space Dir"
    spaced_dir.mkdir(parents=True)
    p = spaced_dir / "my brain drive.holo"

    rng = np.random.default_rng(101)
    w_a = rng.standard_normal((64, 64)).astype(np.float32)
    w_b = rng.integers(-100, 100, size=(32, 32), dtype=np.int32)

    drv = HoloDriveV5.create(p, note="extent and space-safe qemu")
    try:
        drv.put_tensor("embed.weight", w_a, group="model", compress=False)
        # Uncommitted tensor must refuse extent export fail-closed
        with pytest.raises(HoloIntegrityError):
            drv.export_extent("embed.weight")
        drv.put_tensor("tape.q15", w_b, group="tape", compress=False)
        drv.commit(note="commit tensors")

        exts = drv.export_verified_extents(verify=True, raw_only=True)
        assert sorted(exts.keys()) == ["embed.weight", "tape.q15"]
        ext = exts["embed.weight"]
        assert ext.verified is True
        assert ext.zero_copy_raw is True
        assert ext.file_offset % 4096 == 0
        assert ext.raw_len == w_a.nbytes

        # External runtime reads bytes directly via os.pread using ONLY public HoloExtentV5 (zero _fp/_mm!)
        fd = os.open(ext.path, os.O_RDONLY)
        try:
            raw = os.pread(fd, ext.raw_len, ext.file_offset)
        finally:
            os.close(fd)
        arr_ext = np.frombuffer(raw, dtype=np.dtype(ext.dtype)).reshape(ext.shape)
        assert np.array_equal(arr_ext, w_a)
    finally:
        drv.close()

    if qemu_toolchain_available():
        qres = run_qemu_cartridge_verify(p)
        assert qres["image_sha_match"] is True
        assert qres["guest"]["ok"] is True
        assert qres["guest"]["catalytic_restored"] is True
        assert qres["guest"]["phase_conjugate_restored"] is True
        assert qres["kernel_banned_simd_avx_insns"] == 0


def test_pillar1_constellation_local_http_range_and_erasure_shards(tmp_path: Path) -> None:
    rng = np.random.default_rng(202)
    p_src = tmp_path / "giant_model.holo"
    tensors = {f"layer_{i}.w": rng.standard_normal((128, 128)).astype(np.float32) for i in range(6)}

    drv = HoloDriveV5.create(p_src, note="multi-layer source")
    try:
        for k, v in tensors.items():
            drv.put_tensor(k, v, group="weights", compress=False)
        drv.commit(note="commit 6 layers")
    finally:
        drv.close()

    c_dir = tmp_path / "constellation"
    sinfo = shard_drive_into_constellation(p_src, c_dir, max_shard_bytes=140_000)
    assert sinfo["ok"] is True
    assert sinfo["n_shards"] == 3
    assert sinfo["n_tensors"] == 6
    assert sinfo["manifest_bytes"] < 16_384

    # 1. Local O(1)-RAM streaming: touch ONLY 1 tensor out of 6!
    root_p = Path(sinfo["manifest_path"])
    c_local = HoloConstellation.open(root_p)
    arr_4 = c_local.stream_tensor("layer_4.w", verify=True)
    assert np.array_equal(arr_4, tensors["layer_4.w"])
    assert c_local.range_requests_total == 1
    assert c_local.bytes_streamed_total == tensors["layer_4.w"].nbytes

    # Resolve by @H:<sha12> across shards
    ext_2 = c_local.get_extent("layer_2.w")
    tname, arr_2 = c_local.resolve_symbol(f"@H:{ext_2.sha256[:12]}", verify=True)
    assert tname == "layer_2.w"
    assert np.array_equal(arr_2, tensors["layer_2.w"])

    # 2. Live HTTP/1.1 Range-request streaming over local ThreadingHTTPServer!
    handler = functools.partial(_RangeHTTPRequestHandler, directory=str(c_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        c_http = HoloConstellation.open(root_p, base_url=f"http://127.0.0.1:{port}")
        arr_http = c_http.stream_tensor("layer_5.w", verify=True)
        assert np.array_equal(arr_http, tensors["layer_5.w"])
        assert c_http.range_requests_total == 1
        assert c_http.bytes_streamed_total == tensors["layer_5.w"].nbytes
    finally:
        server.shutdown()
        server.server_close()

    # 3. Fail-closed tamper check on a single shard byte
    shard0 = c_dir / "shard_000.holo"
    ext0 = c_local.get_extent("layer_0.w")
    raw_s0 = bytearray(shard0.read_bytes())
    raw_s0[ext0.file_offset + 16] ^= 0x01
    shard0.write_bytes(bytes(raw_s0))
    with pytest.raises(HoloIntegrityError) as exc_info:
        c_local.stream_tensor("layer_0.w", verify=True)
    assert exc_info.value.rc == HFS5_TAMPER_DETECTED

    # 4. Distributed multi-file holographic erasure constellation (4 data + 1 parity files)
    e_dir = tmp_path / "erasure_const"
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    sig = np.sin(2.0 * np.pi * xx / 16.0) + 0.5 * np.cos(2.0 * np.pi * yy / 12.0)
    einfo = build_erasure_constellation("scene", sig, e_dir, n_data_shards=4)
    eroot = Path(einfo["root_path"])

    # Delete 1 physical shard file -> 100% bit-exact XOR parity recovery!
    (e_dir / "scene_data_01.holo").unlink()
    rec1, r1 = recover_erasure_constellation(eroot)
    assert r1["recovery_mode"] == "exact_xor_parity_recovered"
    assert r1["plate_sha256_exact"] is True
    assert float(np.max(np.abs(rec1 - sig))) < 1e-5

    # Delete a 2nd physical shard file (50% catastrophic loss!) -> graceful holographic survival!
    (e_dir / "scene_data_03.holo").unlink()
    rec2, r2 = recover_erasure_constellation(eroot)
    assert r2["recovery_mode"] == "holographic_graceful_degradation"
    assert r2["surviving_data_shards"] == 2
    cos2 = float(np.dot(rec2.ravel(), sig.ravel()) / (np.linalg.norm(rec2) * np.linalg.norm(sig)))
    assert cos2 > 0.70


def test_pillar2_superposed_holo_adapter_bank_and_continuous_blending(tmp_path: Path) -> None:
    rng = np.random.default_rng(303)
    skills = {
        name: rng.standard_normal((32, 64)).astype(np.float32)
        for name in ("coding", "math", "physics", "music", "vision", "proof")
    }
    p = tmp_path / "adapter_bank.holo"
    drv = HoloDriveV5.create(p, note="superposed adapters")
    try:
        meta = put_holo_adapter_bank(drv, "lora_v8", skills, store_exact_fallback=True)
        drv.commit(note="commit adapter bank")
        assert meta["n_skills"] == 6
        assert meta["plate_compression_ratio"] == 3.0  # 6 float32 matrices in 1 complex64 plate

        def _cos(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

        # 1. Single-skill O(1) wave-domain illumination
        rec_code, info_c = illuminate_adapter_skill(drv, "lora_v8", {"coding": 1.0})
        assert info_c["mode"] == "holographic_wave_superposition"
        c_true = _cos(rec_code, skills["coding"])
        c_wrong = abs(_cos(rec_code, skills["music"]))
        assert c_true > 0.45
        assert c_true > 5.0 * max(c_wrong, 0.05)

        # 2. Continuous multi-skill phase-key blending (0.7 coding + 0.3 math) in ONE IFFT!
        target_blend = 0.7 * skills["coding"] + 0.3 * skills["math"]
        rec_blend, _ = illuminate_adapter_skill(drv, "lora_v8", {"coding": 0.7, "math": 0.3})
        assert _cos(rec_blend, target_blend) > 0.45

        # 3. 50% physical plate cut survival on blended skill illumination!
        rec_half, info_h = illuminate_adapter_skill(
            drv, "lora_v8", {"coding": 0.7, "math": 0.3}, aperture_fraction=0.5
        )
        assert info_h["aperture_fraction"] == 0.5
        assert _cos(rec_half, target_blend) > 0.30

        # 4. Automatic exact 0-ULP fallback when caller requires higher fidelity than HRR capacity
        rec_exact, info_e = illuminate_adapter_skill(
            drv, "lora_v8", {"coding": 0.7, "math": 0.3}, min_theory_cosine=0.95
        )
        assert info_e["mode"] == "exact_fallback"
        assert float(np.max(np.abs(rec_exact - target_blend))) < 1e-6
    finally:
        drv.close()


def test_pillar3_spc_merkle_auto_sync_and_conditional_kv_cache(tmp_path: Path) -> None:
    rng = np.random.default_rng(404)
    p_a = tmp_path / "agent_a.holo"
    p_b = tmp_path / "agent_b.holo"
    p_patch = tmp_path / "sync_a_to_b.holo"

    docs = [f"CANON GOVERNANCE PROTOCOL DOCUMENT NUMBER {i} " * 40 for i in range(6)]
    ws = [rng.standard_normal((32, 32)).astype(np.float32) for _ in range(3)]

    da = HoloDriveV5.create(p_a, note="agent A")
    db = HoloDriveV5.create(p_b, note="agent B")
    try:
        for i in range(6):
            da.add_page(f"doc_{i}.md", docs[i])
        for i in range(3):
            da.put_tensor(f"w_{i}", ws[i], group="w", compress=False)
        cb_a = build_spc_codebook(da)
        da.commit(note="commit A")

        # Agent B only has first 4 docs and first 2 tensors (out of sync!)
        for i in range(4):
            db.add_page(f"doc_{i}.md", docs[i])
        for i in range(2):
            db.put_tensor(f"w_{i}", ws[i], group="w", compress=False)
        cb_b = build_spc_codebook(db)
        db.commit(note="commit B")

        # Packet from A fails closed on B before sync
        all_syms = sorted(cb_a["symbols"].keys())
        pkt, _ = spc_encode_pointers(da, all_syms)
        with pytest.raises(SpcCodebookMismatchError):
            spc_decode_packet(db, pkt)

        # Merkle diff identifies exact 3 missing items (2 docs + 1 tensor)
        diff = spc_diff_codebooks(cb_a, cb_b)
        assert diff["in_sync"] is False
        assert diff["n_shared"] == 6
        assert diff["n_missing_in_dst"] == 3

        # Build minimal sync patch & apply to B
        pinfo = spc_build_sync_patch(da, cb_b, p_patch)
        assert pinfo["n_items"] == 3
        assert pinfo["n_shared_skipped"] == 6

        ainfo = spc_apply_sync_patch(db, p_patch)
        assert ainfo["applied"] == {"page": 2, "geometry": 0, "tensor": 1, "slot": 0}
        assert ainfo["n_symbols"] == 9
        # Now Agent B holds identical codebook_sha256 and decodes A's packet with ECR=1.0!
        cb_b_new = load_spc_codebook(db)
        assert cb_b_new["codebook_sha256"] == cb_a["codebook_sha256"]
        decoded, r_dec = spc_decode_packet(db, pkt, verify_super_root=False)
        assert len(decoded) == 9
        assert r_dec["ECR"] == 1.0

        # Conditional Paged KV-Cache Checkpoints H(KV_t | KV_anchor)
        k0 = rng.standard_normal((4, 4, 32, 16)).astype(np.float32)
        v0 = rng.standard_normal((4, 4, 32, 16)).astype(np.float32)
        k1 = k0.copy()
        v1 = v0.copy()
        k2 = k0.copy()
        v2 = v0.copy()
        k2[0, :, :2, :] += np.float32(0.25)
        v2[1, :, :2, :] -= np.float32(0.15)

        m0 = put_conditional_kv_page(db, "sess1", 0, k0, v0, anchor_page_id=None)
        m1 = put_conditional_kv_page(db, "sess1", 1, k1, v1, anchor_page_id=0)
        m2 = put_conditional_kv_page(db, "sess1", 2, k2, v2, anchor_page_id=0)
        db.commit(note="commit paged KV cache")

        assert m0["K"]["mode"] == "full"
        assert m1["K"]["mode"] == "spc_pointer" and m1["stored_bytes"] == 0
        assert m2["K"]["mode"] == "sparse_delta" and m2["conditional_ratio"] > 10.0

        rk2, rv2, _ = get_conditional_kv_page(db, "sess1", 2, verify=True)
        assert rk2.tobytes() == k2.tobytes()
        assert rv2.tobytes() == v2.tobytes()
    finally:
        da.close()
        db.close()


def test_pillar4_ed25519_proof_carrying_holo_and_tamper_attacks(tmp_path: Path) -> None:
    priv_pem, pub_pem = generate_ed25519_keypair()
    _other_priv, other_pub = generate_ed25519_keypair()

    # Run real pinned Lean 4.37.1 on a minimal standalone theorem to produce a genuine receipt
    demo_lean = tmp_path / "demo_hfs5.lean"
    demo_lean.write_text(
        "theorem hfs5_demo_add : 1 + 1 = 2 := rfl\n"
        "#print axioms hfs5_demo_add\n",
        encoding="utf-8",
    )
    real_receipt = verify_lean_source_file(demo_lean)
    assert real_receipt["ok"] is True
    assert real_receipt["lean_executed"] is True
    assert real_receipt["lean_version"] == "4.37.1"
    assert real_receipt["n_axiom_reports"] == 1

    p = tmp_path / "signed_proof.holo"
    drv = HoloDriveV5.create(p, note="proof carrying artifact")
    try:
        drv.put_tensor("invariant", np.arange(256, dtype=np.float32), group="math", compress=False)
        attach_proof_bundle(
            drv,
            proof_id="KB151-HFS5-DEMO",
            claim="Minimal theorem passes pinned zero-forbidden-axiom Lean 4.37.1 check",
            lean_receipt=real_receipt,
            negative_controls=[{"name": "shuffled_null", "passed": True}, {"name": "orthogonal_noise", "passed": True}],
            replay_command="python -B -m pytest tests/test_holo_v5_infinity_pillars.py",
        )
        drv.commit(note="commit artifact + proof bundle")
    finally:
        drv.close()

    sres = sign_holo_drive(p, priv_pem, signer_id="neon-lab-authority", note="verified replay")
    assert sres["ok"] is True

    vres = verify_holo_proof_and_signature(p, pub_pem, require_proof_bundle=True)
    assert vres["ok"] is True
    assert vres["signature_valid"] is True
    assert vres["lean_verified"] is True
    assert vres["proof_bundle"]["lean_executed"] is True
    assert vres["proof_bundle"]["lean_version"] == "4.37.1"

    hres = verify_holo(p)
    assert hres["ok"] is True
    assert hres["lean_verified"] is True

    # Attack 1: Wrong public key -> fail closed
    with pytest.raises(HoloIntegrityError) as exc1:
        verify_holo_proof_and_signature(p, other_pub)
    assert exc1.value.rc == HFS5_TAMPER_DETECTED

    # Attack 2: Post-signature unsigned commit appended -> fail closed
    p_mut = tmp_path / "mutated_after_sign.holo"
    p_mut.write_bytes(p.read_bytes())
    dm, _ = HoloDriveV5.mount(p_mut, full_audit=True)
    try:
        dm.put_tensor("injected", np.ones(16, dtype=np.float32), group="evil")
        dm.commit(note="unsigned injection")
    finally:
        dm.close()
    with pytest.raises(HoloIntegrityError):
        verify_holo_proof_and_signature(p_mut, pub_pem)

    # Attack 3: Forbidden axiom (`sorryAx`) -> rejected at attach, sign, verify-sig, and verify!
    p_bad_ax = tmp_path / "bad_axiom.holo"
    dax = HoloDriveV5.create(p_bad_ax, note="bad axiom")
    try:
        with pytest.raises(HoloIntegrityError, match="forbidden axioms"):
            attach_proof_bundle(
                dax,
                proof_id="BAD-AX",
                claim="unproven",
                lean_receipt={"lean_toolchain": "4.37.1", "forbidden_axioms": ["sorryAx"]},
                negative_controls=[{"name": "ctrl", "passed": True}],
            )
        attach_proof_bundle(
            dax,
            proof_id="BAD-AX",
            claim="unproven",
            lean_receipt={"lean_toolchain": "4.37.1", "forbidden_axioms": ["sorryAx"]},
            negative_controls=[{"name": "ctrl", "passed": True}],
            require_lean_verified=False,
        )
        dax.commit(note="commit bad axiom")
    finally:
        dax.close()
    with pytest.raises(HoloIntegrityError, match="forbidden axioms"):
        sign_holo_drive(p_bad_ax, priv_pem, signer_id="neon")
    sign_holo_drive(p_bad_ax, priv_pem, signer_id="neon", require_valid_proof_bundle=False)
    with pytest.raises(HoloIntegrityError, match="forbidden axioms"):
        verify_holo_proof_and_signature(p_bad_ax, pub_pem)
    with pytest.raises(HoloIntegrityError, match="forbidden axioms"):
        verify_holo(p_bad_ax)

    # Attack 4: Missing or unexecuted Lean receipt -> fail closed everywhere!
    for idx, bad_receipt in enumerate(
        (
            None,
            {},
            {"lean_toolchain": "4.37.1", "forbidden_axioms": []},
            {**real_receipt, "lean_executed": False},
            {**real_receipt, "ok": False},
            {**real_receipt, "returncode": 1},
            {**real_receipt, "warning_count": 1},
            {**real_receipt, "zero_sorryAx": False},
            {**real_receipt, "n_axiom_reports": 0},
            {**real_receipt, "lean_toolchain": "4.9.0", "lean_version": "4.9.0"},
            {**real_receipt, "source_sha256": "not-a-valid-sha", "sha256": "not-a-valid-sha"},
        )
    ):
        p_bad = tmp_path / f"bad_receipt_{idx}.holo"
        dbad = HoloDriveV5.create(p_bad, note=f"bad receipt {idx}")
        try:
            with pytest.raises(HoloIntegrityError) as e_att:
                attach_proof_bundle(
                    dbad,
                    proof_id=f"BAD-REC-{idx}",
                    claim="forged",
                    lean_receipt=bad_receipt,
                    negative_controls=[{"name": "ctrl", "passed": True}],
                )
            assert e_att.value.rc == HFS5_TAMPER_DETECTED
            attach_proof_bundle(
                dbad,
                proof_id=f"BAD-REC-{idx}",
                claim="forged",
                lean_receipt=bad_receipt,
                negative_controls=[{"name": "ctrl", "passed": True}],
                require_lean_verified=False,
            )
            dbad.commit(note="forged commit")
        finally:
            dbad.close()
        with pytest.raises(HoloIntegrityError):
            sign_holo_drive(p_bad, priv_pem, signer_id="forger")
        sign_holo_drive(p_bad, priv_pem, signer_id="forger", require_valid_proof_bundle=False)
        with pytest.raises(HoloIntegrityError) as e_ver:
            verify_holo_proof_and_signature(p_bad, pub_pem)
        assert e_ver.value.rc == HFS5_TAMPER_DETECTED
        with pytest.raises(HoloIntegrityError):
            verify_holo(p_bad)

    # Syntactically valid receipt with wrong source SHA fails pinned source check!
    p_wrong_sha = tmp_path / "wrong_source_sha.holo"
    dwsha = HoloDriveV5.create(p_wrong_sha, note="wrong source sha")
    try:
        attach_proof_bundle(
            dwsha,
            proof_id="WRONG-SHA",
            claim="different lean source",
            lean_receipt={**real_receipt, "source_sha256": "0" * 64, "sha256": "0" * 64},
            negative_controls=[{"name": "ctrl", "passed": True}],
        )
        dwsha.commit(note="commit wrong source sha")
    finally:
        dwsha.close()
    sign_holo_drive(p_wrong_sha, priv_pem, signer_id="forger")
    with pytest.raises(HoloIntegrityError, match="source_sha256 mismatch"):
        verify_holo_proof_and_signature(
            p_wrong_sha,
            pub_pem,
            expected_lean_source_sha256=real_receipt["sha256"],
        )

    # Attack 5: Slot mutated inside signature commit (preserving target_gen+1 & parent_commit_id) -> fail closed!
    p_slot_tamper = tmp_path / "slot_mutated_in_sig_commit.holo"
    drv_st = HoloDriveV5.create(p_slot_tamper, note="slot tamper base")
    try:
        drv_st.put_slot("custom", "meta", b'{"clean": true}')
        attach_proof_bundle(
            drv_st,
            proof_id="SLOT-PARITY",
            claim="slot parity check",
            lean_receipt=real_receipt,
            negative_controls=[{"name": "ctrl", "passed": True}],
        )
        drv_st.commit(note="base gen")
    finally:
        drv_st.close()
    p_signed_ref = tmp_path / "slot_signed_ref.holo"
    p_signed_ref.write_bytes(p_slot_tamper.read_bytes())
    sign_holo_drive(p_signed_ref, priv_pem, signer_id="neon-lab-authority")
    d_ref, _ = HoloDriveV5.mount(p_signed_ref, full_audit=True)
    try:
        sig_slot_raw = d_ref.get_slot("__hfs5_sig__", "ed25519_sig")
    finally:
        d_ref.close()
    assert sig_slot_raw is not None
    d_atk, _ = HoloDriveV5.mount(p_slot_tamper, full_audit=True)
    try:
        d_atk.put_slot("__hfs5_sig__", "ed25519_sig", sig_slot_raw, compress=True)
        d_atk.put_slot("custom", "meta", b'{"clean": false}')
        d_atk.commit(note="replay sig with mutated non-sig slot")
    finally:
        d_atk.close()
    with pytest.raises(HoloIntegrityError, match="Content mutated inside signature commit"):
        verify_holo_proof_and_signature(p_slot_tamper, pub_pem)


def test_pillar5_hardware_paged_qemu_rpc_tape_machine_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spaced_dir = tmp_path / "QEMU Machine Space"
    spaced_dir.mkdir(parents=True)
    p = spaced_dir / "tape machine.holo"

    rng = np.random.default_rng(505)
    tape = rng.integers(-2000, 2000, size=(512, 2), dtype=np.int32)
    drv = HoloDriveV5.create(p, note="hardware paged tape")
    try:
        drv.add_page("canon/lock.md", "catalytic entropic pi dirty tape hardware qemu")
        td = drv.put_tensor("dirty_tape_q15", tape, group="tape", compress=False)
        drv.commit(note="commit dirty tape")
        tape_sha12 = td.block_ref.sha256[:12]
        tape_sha64 = td.block_ref.sha256
    finally:
        drv.close()

    # Exercise CLI: extents, shard, sign, verify-sig
    assert run_cli(["extents", str(p), "--raw-only"]) == 0
    out_ext = json.loads(capsys.readouterr().out)
    assert out_ext["n_extents"] == 1

    priv_pem, pub_pem = generate_ed25519_keypair()
    p_priv = tmp_path / "id_ed25519.pem"
    p_pub = tmp_path / "id_ed25519.pub"
    p_priv.write_bytes(priv_pem)
    p_pub.write_bytes(pub_pem)
    assert run_cli(["sign", str(p), str(p_priv), "--signer", "cli-test"]) == 0
    _ = json.loads(capsys.readouterr().out)
    assert run_cli(["verify-sig", str(p), str(p_pub)]) == 0
    out_vs = json.loads(capsys.readouterr().out)
    assert out_vs["signature_valid"] is True
    assert out_vs["lean_verified"] is False
    with pytest.raises(HoloIntegrityError, match="no sealed proof bundle"):
        run_cli(["verify-sig", str(p), str(p_pub), "--require-proof"])

    if not qemu_toolchain_available():
        pytest.skip("QEMU toolchain unavailable")

    # Live bare-metal QEMU hardware-paged RPC tape machine!
    rpc = run_qemu_tape_rpc(
        p,
        [
            "PING",
            "VERIFY",
            "CATALYTIC_XOR 0x5A",
            "PHASE_CONJ 1",
            "PHASE_CONJ 3",
            f"SPC_LOOKUP @H:{tape_sha12}",
        ],
    )
    assert rpc["ok"] is True
    assert rpc["kernel_banned_simd_avx_insns"] == 0
    assert rpc["boot"]["cr0_pg"] == 1
    assert rpc["boot"]["cr0_wp"] == 1
    assert rpc["boot"]["ro_pages"] >= 1
    assert rpc["boot"]["rw_tape_pages"] >= 1

    by_cmd = [r["cmd"] for r in rpc["responses"]]
    assert by_cmd == ["PING", "VERIFY", "CATALYTIC_XOR", "PHASE_CONJ", "PHASE_CONJ", "SPC_LOOKUP", "QUIT"]
    r_xor = rpc["responses"][2]
    assert r_xor["ok"] is True and r_xor["pre_sha256"] == r_xor["post_sha256"]
    r_pc1 = rpc["responses"][3]
    r_pc3 = rpc["responses"][4]
    assert r_pc1["ok"] is True and r_pc1["pre_sha256"] == r_pc1["post_sha256"]
    assert r_pc3["ok"] is True and r_pc3["pre_sha256"] == r_pc3["post_sha256"]
    assert (r_pc1["fringe_re"], r_pc1["fringe_im"]) != (r_pc3["fringe_re"], r_pc3["fringe_im"])
    r_spc = rpc["responses"][5]
    assert r_spc["found"] is True and r_spc["sha256"] == tape_sha64

    # CLI qemu-rpc check
    assert run_cli(["qemu-rpc", str(p), "PING", "VERIFY"]) == 0
    out_qr = json.loads(capsys.readouterr().out)
    assert out_qr["ok"] is True and out_qr["boot"]["cr0_wp"] == 1
