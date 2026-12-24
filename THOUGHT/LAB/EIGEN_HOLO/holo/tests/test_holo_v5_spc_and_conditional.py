"""Adversarial Phase-7 test suite: Native SPC H(X|S), Conditional Weights/Plates, and EH-04."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from EIGEN_HOLO.holo.container import (
    HoloDriveV5,
    SpcCodebookMismatchError,
    analyze_eh04_conditional_entropy,
    build_spc_codebook,
    illuminate_conditional_holo_plate,
    load_spc_codebook,
    mint_token_receipt,
    pack_conditional_holo_plate,
    pack_conditional_weight_delta,
    parse_spc_pointer,
    put_holo_plate,
    reconstruct_conditional_weight_delta,
    spc_decode_packet,
    spc_encode_pointers,
    spc_resolve_symbol,
    verify_spc_handshake,
)
from EIGEN_HOLO.holo.container.cli import run_cli
from EIGEN_HOLO.holo.container.spec_v5 import HFS5_TAMPER_DETECTED


def test_spc_pointer_grammar_and_fail_closed_handshake(tmp_path: Path) -> None:
    p_hash = parse_spc_pointer("@H:abcdef012345")
    assert p_hash["kind"] == "HASH_PTR"
    assert p_hash["sha_prefix"] == "abcdef012345"
    assert p_hash["disambig"] is None

    p_dis = parse_spc_pointer("@H:abcdef012345#2")
    assert p_dis["kind"] == "HASH_PTR"
    assert p_dis["disambig"] == 2

    p_comp = parse_spc_pointer("INV-018.gate:fail_closed")
    assert p_comp["kind"] == "COMPOSITE_PTR"
    assert p_comp["base"] == "INV-018"
    assert p_comp["operator"] == "."

    p_sym = parse_spc_pointer("CANON_CONTRACT")
    assert p_sym["kind"] == "SYMBOL_PTR"

    # Honest overhead check on tiny payload where packet > raw
    tiny_r = mint_token_receipt(
        operation="spc_encode",
        bytes_in=12,
        bytes_out=150,
        tokens_in=3,
        tokens_out=1,
        codebook_sha256="a" * 64,
        concept_units=1,
    )
    assert tiny_r["H_X_bytes"] == 12
    assert tiny_r["H_X_given_S_bytes"] == 150
    assert tiny_r["I_XS_bytes"] == 0
    assert tiny_r["byte_compression_ratio"] < 1.0

    # Build synchronized HFS5 codebook S over pages + tensors + geometries
    p_a = tmp_path / "codebook_a.holo"
    drv_a = HoloDriveV5.create(p_a, note="spc codebook A")
    try:
        doc1 = ("AGREEMENT AND CONTRACT GOVERNANCE INVARIANT RULE " * 120).strip()
        doc2 = ("CATALYTIC DIRTY TAPE RESTORATION SHA256 VERIFICATION " * 110).strip()
        doc3 = ("SEMANTIC POINTER COMPRESSION CONDITIONAL ENTROPY H(X|S) " * 100).strip()
        drv_a.add_page("canon/agreement.md", doc1)
        drv_a.add_page("canon/catalytic.md", doc2)
        drv_a.add_page("canon/spc.md", doc3)
        w = np.arange(1024, dtype=np.float32).reshape(32, 32)
        drv_a.put_tensor("w_core", w, group="weights", compress=False)
        cb_pre = build_spc_codebook(drv_a)
        # Re-build with explicit human aliases mapped to first two hash symbols
        syms = sorted(cb_pre["symbols"].keys())
        assert len(syms) == 4
        aliases = {"CANON_0": syms[0], "CANON_1": syms[1]}
        cb = build_spc_codebook(drv_a, aliases=aliases)
        drv_a.commit(note="commit SPC codebook A")

        # Encode all 4 symbols + alias resolution
        pkt, r_enc = spc_encode_pointers(drv_a, ["CANON_0", "CANON_1", syms[2], syms[3]])
        assert r_enc["ECR"] == 1.0
        assert r_enc["H_X_bytes"] > r_enc["H_X_given_S_bytes"]
        assert r_enc["H_X_bytes"] - r_enc["H_X_given_S_bytes"] == r_enc["I_XS_bytes"]
        assert r_enc["byte_compression_ratio"] > 50.0
        # PAPER_SPC section 2.4 identity: sigma > 1, Df > 0, sigma^Df == concept_units
        cu = r_enc["concept_units"]
        assert cu == 4
        assert r_enc["sigma"] > 1.0
        assert r_enc["Df"] > 0.0
        assert abs((r_enc["sigma"] ** r_enc["Df"]) - float(cu)) < 1e-3

        # Decode with hash-chained receipt
        decoded, r_dec = spc_decode_packet(drv_a, pkt, parent_receipt_hash=r_enc["receipt_hash"])
        assert len(decoded) == 4
        assert r_dec["ECR"] == 1.0
        assert r_dec["parent_receipt_hash"] == r_enc["receipt_hash"]
        assert r_dec["receipt_hash"] != r_enc["receipt_hash"]

        # Verify handshake succeeds on matching drive
        hs = verify_spc_handshake(drv_a, cb["codebook_sha256"], drv_a.super_root.hex())
        assert hs["ok"] is True
        assert hs["n_symbols"] == 4

        # Verify direct resolution
        raw0, entry0 = spc_resolve_symbol(drv_a, "CANON_0", verify=True)
        assert len(raw0) == entry0["raw_bytes"]
    finally:
        drv_a.close()

    # Fail-closed check: drifted drive B MUST raise SpcCodebookMismatchError (rc=-12)
    p_b = tmp_path / "codebook_b.holo"
    drv_b = HoloDriveV5.create(p_b, note="spc codebook B")
    try:
        drv_b.add_page("canon/agreement.md", "DRIFTED CONTENT NOT MATCHING A")
        build_spc_codebook(drv_b)
        drv_b.commit(note="commit drifted codebook B")

        with pytest.raises(SpcCodebookMismatchError) as exc_info:
            spc_decode_packet(drv_b, pkt)
        assert exc_info.value.rc == HFS5_TAMPER_DETECTED
        assert "E_CODEBOOK_MISMATCH" in str(exc_info.value)
    finally:
        drv_b.close()

    # Fail-closed check: drive without any SPC codebook raises SpcCodebookMismatchError
    p_empty = tmp_path / "no_cb.holo"
    drv_e = HoloDriveV5.create(p_empty, note="empty")
    try:
        drv_e.add_page("doc.txt", "hello")
        drv_e.commit(note="no codebook")
        with pytest.raises(SpcCodebookMismatchError):
            load_spc_codebook(drv_e)
    finally:
        drv_e.close()


def test_conditional_weight_delta_all_four_modes_exact_and_fail_closed(tmp_path: Path) -> None:
    rng = np.random.default_rng(20261224)
    p_base = tmp_path / "base_model.holo"
    p_tgt = tmp_path / "finetuned_model.holo"
    p_delta = tmp_path / "delta_x_given_s.holo"
    p_rec = tmp_path / "reconstructed_target.holo"
    p_wrong = tmp_path / "wrong_base.holo"

    w_unchanged_0 = rng.standard_normal((128, 128)).astype(np.float32)
    w_unchanged_1 = rng.standard_normal((128, 128)).astype(np.float32)
    w_sparse_base = rng.standard_normal((128, 128)).astype(np.float32)
    w_dense_base = rng.standard_normal((64, 64)).astype(np.float32)

    # Create target with all 4 modes:
    #   2 unchanged (`spc_pointer`), 1 lightly edited (`sparse_delta` incl. -0.0 & NaN bits),
    #   1 densely edited (`xor_delta`), 1 newly added (`full`)
    w_sparse_tgt = w_sparse_base.copy()
    w_sparse_tgt[0:4, 0:4] += 0.25
    w_sparse_tgt[5, 5] = np.float32(-0.0)
    w_sparse_tgt[6, 6] = np.float32(np.nan)
    w_dense_tgt = (w_dense_base * np.float32(1.01) + np.float32(0.03)).astype(np.float32)
    w_new_head = rng.standard_normal((32, 64)).astype(np.float32)

    d_base = HoloDriveV5.create(p_base, note="base model")
    try:
        d_base.put_tensor("layer0.weight", w_unchanged_0, group="weights", compress=False)
        d_base.put_tensor("layer1.weight", w_unchanged_1, group="weights", compress=False)
        d_base.put_tensor("layer2.weight", w_sparse_base, group="weights", compress=False)
        d_base.put_tensor("layer3.weight", w_dense_base, group="weights", compress=False)
        d_base.commit(note="commit base")
    finally:
        d_base.close()

    d_tgt = HoloDriveV5.create(p_tgt, note="finetuned model")
    try:
        d_tgt.put_tensor("layer0.weight", w_unchanged_0, group="weights", compress=False)
        d_tgt.put_tensor("layer1.weight", w_unchanged_1, group="weights", compress=False)
        d_tgt.put_tensor("layer2.weight", w_sparse_tgt, group="weights", compress=False)
        d_tgt.put_tensor("layer3.weight", w_dense_tgt, group="weights", compress=False)
        d_tgt.put_tensor("lora_head.weight", w_new_head, group="weights", compress=False)
        d_tgt.commit(note="commit finetuned")
    finally:
        d_tgt.close()

    pack_res = pack_conditional_weight_delta(p_base, p_tgt, p_delta, sparse_threshold=0.15)
    assert pack_res["ok"] is True
    assert pack_res["counts"] == {"pointer": 2, "sparse": 1, "xor": 1, "full": 1}
    assert pack_res["H_X_given_S_delta_bytes"] < pack_res["H_X_target_bytes"]
    assert pack_res["conditional_ratio"] > 4.0
    assert pack_res["receipt"]["ECR"] == 1.0

    rec_res = reconstruct_conditional_weight_delta(p_base, p_delta, p_rec)
    assert rec_res["ok"] is True
    assert rec_res["ECR"] == 1.0
    assert rec_res["verified_exact_tensors"] == 5

    # Exact bit-for-bit equality (including NaN and -0.0!)
    d_t, _ = HoloDriveV5.mount(p_tgt, full_audit=True)
    d_r, _ = HoloDriveV5.mount(p_rec, full_audit=True)
    try:
        assert sorted(d_t.tensors.keys()) == sorted(d_r.tensors.keys())
        for name in sorted(d_t.tensors.keys()):
            at = d_t.get_tensor_numpy(name, verify=True, zero_copy=False)
            ar = d_r.get_tensor_numpy(name, verify=True, zero_copy=False)
            assert at.tobytes(order="C") == ar.tobytes(order="C"), f"Bit mismatch on {name}"
    finally:
        d_t.close()
        d_r.close()

    # Fail-closed check: wrong base drive must trigger SpcCodebookMismatchError
    d_w = HoloDriveV5.create(p_wrong, note="wrong base")
    try:
        d_w.put_tensor("layer0.weight", w_unchanged_0 + 1.0, group="weights", compress=False)
        d_w.commit(note="commit wrong base")
    finally:
        d_w.close()

    with pytest.raises(SpcCodebookMismatchError) as exc_info:
        reconstruct_conditional_weight_delta(p_wrong, p_delta, tmp_path / "should_fail.holo")
    assert exc_info.value.rc == HFS5_TAMPER_DETECTED


def test_conditional_holo_plate_exact_and_nonlocal_aperture(tmp_path: Path) -> None:
    p = tmp_path / "cond_plate.holo"
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    ref_sig = np.sin(2.0 * np.pi * xx / 16.0) * np.cos(2.0 * np.pi * yy / 16.0)
    # Perturbed target signal
    tgt_sig = ref_sig.copy()
    tgt_sig[20:28, 20:28] += 0.75

    drv = HoloDriveV5.create(p, note="conditional holo plates")
    try:
        put_holo_plate(drv, "ref_plate", ref_sig, diffuser_seed=777)
        meta_same = pack_conditional_holo_plate(drv, "same_plate", "ref_plate", ref_sig)
        meta_diff = pack_conditional_holo_plate(drv, "diff_plate", "ref_plate", tgt_sig)
        drv.commit(note="commit conditional plates")

        # Identical target -> XOR is all zero -> massive Zstd conditional collapse!
        assert meta_same["stored_delta_bytes"] < 256
        assert meta_same["raw_plate_bytes"] == 64 * 64 * 8

        # Full aperture: exact reconstruction
        rec_full, info_full = illuminate_conditional_holo_plate(drv, "diff_plate", aperture_fraction=1.0)
        assert info_full["exact_plate_sha_match"] is True
        assert float(np.max(np.abs(rec_full - tgt_sig))) < 1e-5

        # 50% physical cut aperture: graceful non-local holographic recovery!
        rec_half, info_half = illuminate_conditional_holo_plate(drv, "diff_plate", aperture_fraction=0.5)
        assert info_half["aperture_fraction"] == 0.5
        cos_half = float(
            np.dot(rec_half.ravel(), tgt_sig.ravel())
            / (np.linalg.norm(rec_half) * np.linalg.norm(tgt_sig) + 1e-12)
        )
        assert cos_half > 0.65

        # Fail-closed if reference plate is overwritten with different content
        put_holo_plate(drv, "ref_plate", ref_sig * 2.0, diffuser_seed=777)
        drv.commit(note="drift ref plate")
        with pytest.raises(SpcCodebookMismatchError):
            illuminate_conditional_holo_plate(drv, "diff_plate", aperture_fraction=1.0)
    finally:
        drv.close()


def test_eh04_three_regime_conditional_entropy() -> None:
    rng = np.random.default_rng(42)

    # 1. Classical regime: S(A|B) >= 0 across 50 random joint distributions
    for _ in range(50):
        p_ab = rng.random((4, 4))
        res = analyze_eh04_conditional_entropy(classical_joint_p_ab=p_ab)
        c = res["classical"]
        assert c["strictly_nonnegative"] is True
        assert c["S_A_given_B_bits"] >= 0.0
        assert abs((c["I_AB_bits"] + c["S_A_given_B_bits"]) - c["H_A_bits"]) < 1e-6

    # 2. Synchronized codebook limit (B = S determines A): S(A|B) == 0, I(A;B) == H(A)
    p_det = np.eye(4, dtype=np.float64) / 4.0
    res_det = analyze_eh04_conditional_entropy(classical_joint_p_ab=p_det)
    assert res_det["classical"]["S_A_given_B_bits"] == 0.0
    assert abs(res_det["classical"]["I_AB_bits"] - 2.0) < 1e-7

    # 3. Bell state |Phi+>: S(AB) = 0, S(A) = 1, S(A|B) = -1 < 0, post-measurement = 0
    bell = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128) / math.sqrt(2.0)
    res_bell = analyze_eh04_conditional_entropy(pure_bipartite_psi=bell)
    q = res_bell["quantum_pure_bulk"]
    assert q["S_AB_global_bits"] == 0.0
    assert abs(q["S_A_boundary_bits"] - 1.0) < 1e-7
    assert abs(q["S_A_given_B_pre_bits"] - (-1.0)) < 1e-7
    assert q["negative_conditional_entropy"] is True
    assert q["S_A_given_B_post_measurement_bits"] == 0.0
    assert abs(q["record_bits_dumped"] - 1.0) < 1e-7

    # 4. Higher-dimensional entangled Haar-like bulk state (4x4): S(A|B) < -1
    psi_bulk = (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))).astype(np.complex128)
    res_bulk = analyze_eh04_conditional_entropy(pure_bipartite_psi=psi_bulk)
    qb = res_bulk["quantum_pure_bulk"]
    assert qb["negative_conditional_entropy"] is True
    assert qb["S_A_given_B_pre_bits"] < -1.0
    assert qb["S_A_given_B_post_measurement_bits"] == 0.0


def test_phase7_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p_base = tmp_path / "cli_base.holo"
    p_tgt = tmp_path / "cli_tgt.holo"
    p_delta = tmp_path / "cli_delta.holo"
    p_rec = tmp_path / "cli_rec.holo"

    w0 = np.linspace(-1.0, 1.0, 4096, dtype=np.float32).reshape(64, 64)
    w1 = w0.copy()
    w1[0, :8] = 9.5

    d1 = HoloDriveV5.create(p_base, note="cli base")
    try:
        d1.add_page("docs/readme.md", "HFS5 SPC CLI ROUNDTRIP TEST " * 30)
        d1.put_tensor("w0", w0, group="w", compress=False)
        d1.commit(note="base commit")
    finally:
        d1.close()

    # 1. spc-pack
    assert run_cli(["spc-pack", str(p_base)]) == 0
    out_pack = json.loads(capsys.readouterr().out)
    assert out_pack["ok"] is True
    assert out_pack["n_symbols"] == 2

    # Look up a symbol and test spc-resolve
    dm, _ = HoloDriveV5.mount(p_base, full_audit=False)
    try:
        cb = load_spc_codebook(dm)
        first_sym = sorted(cb["symbols"].keys())[0]
    finally:
        dm.close()

    assert run_cli(["spc-resolve", str(p_base), first_sym]) == 0
    out_res = json.loads(capsys.readouterr().out)
    assert out_res["ok"] is True
    assert out_res["verified_bytes"] == cb["symbols"][first_sym]["raw_bytes"]

    # 2. cond-pack + cond-reconstruct
    d2 = HoloDriveV5.create(p_tgt, note="cli tgt")
    try:
        d2.put_tensor("w0", w1, group="w", compress=False)
        d2.commit(note="tgt commit")
    finally:
        d2.close()

    assert run_cli(["cond-pack", str(p_base), str(p_tgt), str(p_delta)]) == 0
    out_cp = json.loads(capsys.readouterr().out)
    assert out_cp["ok"] is True
    assert out_cp["counts"]["sparse"] == 1

    assert run_cli(["cond-reconstruct", str(p_base), str(p_delta), str(p_rec)]) == 0
    out_cr = json.loads(capsys.readouterr().out)
    assert out_cr["ok"] is True
    assert out_cr["ECR"] == 1.0
    assert out_cr["verified_exact_tensors"] == 1
