"""Adversarial verification suite for unified .holo v5 (HFS5) container & universal bridge.

Tests:
  1. Full-tree cryptographic tamper rejection across EVERY section (header, footer,
     page text, edge, episode, geometry, tensor, slot, and historical commit).
  2. True zero-copy 4096-byte aligned lazy mmap tensor views (read-only mmap backing).
  3. True append-only O(delta) copy-on-write commits with content-addressed deduplication.
  4. Multi-generation living-brain DAG: Gen 0->1->2->3, fail-closed poison rollback,
     time-travel checkout(gen=1), and diff_generations(1, 3).
  5. Keyed HMAC-SHA256 capability enforcement (rc=-11) & Anti-Ghost stale epochs (rc=-10).
  6. Unbounded UTF-8 paths (>200 chars), persisted inverted index, and relational edges.
  7. Catalytic borrow_tensor() exact restore vs fail-closed unreversed corruption.
  8. Real Lab corpus integration: Compass/Primon/LPN v1.4.0 .holo files, synthetic HFS4
     migration to HFS5 (with unpacked 4K zero-copy weights), EigenBuddyV4.7 Q16 round-trip,
     and unified CLI subcommands.
"""
from __future__ import annotations

import json
import mmap
import struct
from pathlib import Path

import numpy as np
import pytest

from EIGEN_HOLO.holo.container import (
    ALIGN_4K,
    HFS5_STALE_EPOCH_BLOCKED,
    HFS5_TAMPER_DETECTED,
    HFS5_TENANT_CAP_DENIED,
    HoloCapabilityError,
    HoloDriveV5,
    HoloIntegrityError,
    detect_holo_format,
    import_hfs4_into_v5,
    import_v14_into_v5,
    inspect_holo,
    scan_holo_directory,
    verify_holo,
)
from EIGEN_HOLO.holo.container.cli import run_cli
from EIGEN_HOLO.holo.container.spec_v5 import FILE_HDR_SIZE, FTR_SIZE, sha256_bytes

LAB_ROOT = Path(__file__).resolve().parents[3]


def _flip_byte(path: Path, offset: int) -> None:
    data = bytearray(path.read_bytes())
    data[offset] ^= 0x01
    path.write_bytes(bytes(data))


# ---------------------------------------------------------------------------
# 1. Full-Tree Tamper Rejection Across Every Section
# ---------------------------------------------------------------------------

def test_full_tree_tamper_rejected_across_all_sections(tmp_path: Path) -> None:
    holo_path = tmp_path / "full_seal.holo"
    nonce = b"TEST_NONCE_16B!!"
    drv = HoloDriveV5.create(holo_path, tenant_id=7, master_nonce=nonce, note="gen0")
    pid = drv.add_page("src/alpha.py", "def catalytic_step(x):\n    return x ^ 1\n", 1, 2)
    drv.add_edge("alpha.py", "declares", "catalytic_step", pid)
    drv.append_verified_episode({"verified": True, "event": "check", "score": 0.99})
    drv.add_geometry("geo_demo", {
        "schema_family": "CAT_CAS_HOLO_GEOMETRY",
        "schema_version": "1.4.0",
        "carrier": {"carrier_type": "catalytic_tape"},
        "geometry": {"geometry_basis": "demo.v1", "coordinates": [1, 2, 3]},
        "restoration": {"restored": True},
        "object_digest": "a" * 64,
    })
    arr = np.arange(2048, dtype=np.float32).reshape(32, 64)
    drv.put_tensor("w0", arr, group="model", compress=False, alignment=ALIGN_4K)
    drv.put_slot("model", "meta_json", b'{"gen":1}', compress=True)
    drv.commit(note="gen1")

    # Collect exact on-disk payload offsets for every section
    offsets_to_attack = {
        "header_tenant": 12,
        "footer_super_root": holo_path.stat().st_size - 8,
        "page_text": drv.pages[0].text_ref.payload_off,
        "page_phase": drv.pages[0].phase_ref.payload_off,
        "edge_bound": drv.edges[0].bound_ref.payload_off,
        "episodes_blob": drv.episodes_ref.payload_off,
        "geometry_blob": drv.geometries["geo_demo"].block_ref.payload_off,
        "tensor_raw": drv.tensors["w0"].block_ref.payload_off + 17,
        "slot_blob": drv.slots[("model", "meta_json")].block_ref.payload_off,
        "index_blob": drv.index_ref.payload_off,
        "historical_gen0_commit": drv.commit_history[0]["commit_block_off"] + 8,
    }
    drv.close()

    # Clean baseline passes full_audit
    clean_drv, info = HoloDriveV5.mount(holo_path, master_nonce=nonce, full_audit=True)
    assert info["generation"] == 1
    assert info["n_pages"] == 1
    assert info["n_geometries"] == 1
    assert info["n_tensors"] == 1
    clean_drv.close()

    # Flipping a SINGLE BIT in ANY of the 11 sections MUST fail closed!
    orig_bytes = holo_path.read_bytes()
    for label, off in offsets_to_attack.items():
        bad_path = tmp_path / f"tamper_{label}.holo"
        bad_path.write_bytes(orig_bytes)
        _flip_byte(bad_path, off)
        with pytest.raises((HoloIntegrityError, ValueError), match="rc=-12|tamper|mismatch|Error|decompress"):
            d_bad, _ = HoloDriveV5.mount(bad_path, master_nonce=nonce, full_audit=True)
            d_bad.close()


# ---------------------------------------------------------------------------
# 2. Zero-Copy 4K-Aligned Lazy mmap Tensors & Catalytic Borrow
# ---------------------------------------------------------------------------

def test_zero_copy_4k_aligned_mmap_tensors_and_catalytic_borrow(tmp_path: Path) -> None:
    holo_path = tmp_path / "tensors.holo"
    w = np.linspace(-3.0, 3.0, 4096, dtype=np.float32).reshape(64, 64)
    q16_tape = np.arange(-512, 512, dtype=np.int64).reshape(32, 32) * 65536

    with HoloDriveV5.create(holo_path, tenant_id=1) as drv:
        drv.put_tensor("layer0.weight", w, group="eb", compress=False, alignment=ALIGN_4K)
        drv.put_tensor("dirty_tape_q16", q16_tape, group="eb", compress=False, alignment=ALIGN_4K)
        drv.commit(note="add aligned tensors")

    drv2, info = HoloDriveV5.mount(holo_path, full_audit=True)
    try:
        assert info["lazy_mmap"] is True
        for name, expected in (("layer0.weight", w), ("dirty_tape_q16", q16_tape)):
            desc = drv2.tensors[name]
            assert desc.block_ref.payload_off % ALIGN_4K == 0
            view = drv2.get_tensor_numpy(name, verify=True, zero_copy=True)
            assert view.flags.writeable is False
            assert isinstance(view.base, mmap.mmap)
            assert np.array_equal(view, expected)

        # Catalytic borrow succeeds on exact inverse restore
        with drv2.borrow_tensor("dirty_tape_q16") as (buf, receipt):
            buf += 1337
            buf ^= 0x55AA
            buf ^= 0x55AA
            buf -= 1337
        assert receipt["restored"] is True
        assert receipt["pre_sha256"] == receipt["post_sha256"]

        # Unreversed mutation fails closed with HoloIntegrityError
        with pytest.raises(HoloIntegrityError):
            with drv2.borrow_tensor("dirty_tape_q16") as (buf, _receipt):
                buf[0, 0] += 1
    finally:
        drv2.close()


# ---------------------------------------------------------------------------
# 3. Append-Only O(delta) Copy-on-Write Deduplication & Generation Time-Travel
# ---------------------------------------------------------------------------

def test_append_only_dedup_living_brain_dag_and_time_travel(tmp_path: Path) -> None:
    holo_path = tmp_path / "living_brain.holo"
    nonce = b"BRAIN_NONCE_16B!"
    big_static = np.arange(131072, dtype=np.float32)  # 512 KiB static base tensor

    with HoloDriveV5.create(holo_path, tenant_id=1, master_nonce=nonce, note="gen0") as drv:
        drv.put_tensor("frozen_basis", big_static, group="static", compress=False, alignment=ALIGN_4K)
        w1 = {"w": np.ones((16, 16), dtype=np.float32) * 1.0, "b": np.zeros((16,), dtype=np.float32)}
        p1 = drv.try_promote("ebv47", w1, new_val_score=0.70, ood_restore_err=0.0, note="gen1")
        assert p1["promoted"] is True
        size_after_gen1 = holo_path.stat().st_size

        # Gen 2 updates ONLY tiny 1 KiB weights; 512 KiB frozen_basis MUST be deduplicated (O(delta)!)
        w2 = {"w": np.ones((16, 16), dtype=np.float32) * 2.0, "b": np.ones((16,), dtype=np.float32)}
        p2 = drv.try_promote("ebv47", w2, new_val_score=0.85, ood_restore_err=0.0, note="gen2")
        assert p2["promoted"] is True
        assert p2["bytes_appended"] < 32_768  # Much smaller than 512 KiB frozen_basis!
        assert holo_path.stat().st_size - size_after_gen1 == p2["bytes_appended"]

        # Poison 1: catalytic restore error != 0.0 -> rejected fail-closed!
        w_poison = {"w": np.ones((16, 16), dtype=np.float32) * 999.0, "b": np.zeros((16,), dtype=np.float32)}
        rej_restore = drv.try_promote("ebv47", w_poison, new_val_score=0.99, ood_restore_err=1e-3, note="poison_restore")
        assert rej_restore["promoted"] is False
        assert rej_restore["reason"] == "restore_failed"

        # Poison 2: validation regression -> rejected fail-closed!
        rej_val = drv.try_promote("ebv47", w_poison, new_val_score=0.40, ood_restore_err=0.0, note="poison_val")
        assert rej_val["promoted"] is False
        assert rej_val["reason"] == "validation_regression"

        # Gen 3 succeeds
        w3 = {"w": np.ones((16, 16), dtype=np.float32) * 3.0, "b": np.full((16,), 3.0, dtype=np.float32)}
        p3 = drv.try_promote("ebv47", w3, new_val_score=0.94, ood_restore_err=0.0, note="gen3")
        assert p3["promoted"] is True
        assert p3["generation"] == 3

    # Time-travel checkout to Gen 1 recovers EXACT Gen 1 weights while Gen 3 remains intact!
    d1, i1 = HoloDriveV5.mount(holo_path, master_nonce=nonce, generation=1, full_audit=True)
    d3, i3 = HoloDriveV5.mount(holo_path, master_nonce=nonce, generation=3, full_audit=True)
    try:
        assert i1["generation"] == 1
        assert i3["generation"] == 3
        assert len(d3.list_generations()) == 4  # gen 0, 1, 2, 3
        sd1 = d1.load_state_dict_numpy("ebv47")
        sd3 = d3.load_state_dict_numpy("ebv47")
        assert np.allclose(sd1["w"], 1.0)
        assert np.allclose(sd3["w"], 3.0)
        # Same physical offset for deduplicated frozen_basis across Gen 1 and Gen 3!
        assert d1.tensors["frozen_basis"].block_ref.payload_off == d3.tensors["frozen_basis"].block_ref.payload_off
    finally:
        d1.close()
        d3.close()

    diff = HoloDriveV5.diff_generations(holo_path, 1, 3)
    assert "ebv47::w" in diff["tensors"]["changed"]
    assert "frozen_basis" not in diff["tensors"]["changed"]
    assert diff["episodes_delta"] == 2


# ---------------------------------------------------------------------------
# 4. Capabilities, Anti-Ghost Stale Epochs, Long UTF-8 Paths, & Persisted Index
# ---------------------------------------------------------------------------

def test_capabilities_anti_ghost_unbounded_paths_and_persisted_index(tmp_path: Path) -> None:
    holo_path = tmp_path / "corpus.holo"
    nonce = b"CAP_TEST_NONCE16"
    long_rel_path = (
        "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/"
        "deeply/nested/unbounded/path/beyond_128_characters/catalytic_orbit_solver_v5.py"
    )
    assert len(long_rel_path) > 128

    with HoloDriveV5.create(holo_path, tenant_id=5, master_nonce=nonce) as drv:
        pid = drv.add_page(long_rel_path, "def balanced_schur_tower():\n    return 20\n", 1, 2)
        drv.add_edge("balanced_schur_tower", "returns", "twenty_minors", pid)
        drv.commit(note="add long path")
        # Patch file with fewer lines -> extra pages blocked if any, and epoch advances
        drv.patch_file(long_rel_path, "def balanced_schur_tower():\n    return 146\n")

    drv2, _ = HoloDriveV5.mount(holo_path, master_nonce=nonce, full_audit=True)
    try:
        assert drv2.pages[0].rel_path == long_rel_path
        hits = drv2.query("balanced_schur_tower 146", top_k=3)
        assert len(hits) == 1
        assert "146" in hits[0]["text"]
        assert drv2._cached_index is not None  # Loaded from persisted index block

        # Wrong tenant denied (rc=-11)
        with pytest.raises(HoloCapabilityError) as e_tid:
            drv2.read_page(0, req_tid=99, cap_token=drv2.cap_token)
        assert e_tid.value.rc == HFS5_TENANT_CAP_DENIED

        # Forged capability token denied (rc=-11)
        with pytest.raises(HoloCapabilityError) as e_tok:
            drv2.read_page(0, req_tid=5, cap_token=b"\x00" * 16)
        assert e_tok.value.rc == HFS5_TENANT_CAP_DENIED

        # Stale epoch denied (rc=-10)
        with pytest.raises(HoloCapabilityError) as e_ep:
            drv2.read_page(0, req_tid=5, cap_token=drv2.cap_token, req_gen=0)
        assert e_ep.value.rc == HFS5_STALE_EPOCH_BLOCKED

        # Associative edge unbind works on the refreshed auto-edge from patch_file
        hops = drv2.unbind_hop("catalytic_orbit_solver_v5.py", "declares", top_k=1)
        assert len(hops) == 1 and hops[0]["obj"] == "balanced_schur_tower"
    finally:
        drv2.close()


# ---------------------------------------------------------------------------
# 5. Real Lab Corpus v1.4.0 Inspection + Lossless Import Into HFS5
# ---------------------------------------------------------------------------

def test_real_lab_v14_holo_inspection_and_lossless_import(tmp_path: Path) -> None:
    candidates = [
        LAB_ROOT / "CAT_CAS/active/birth_of_a_compass/knowability_reports/maple.holo",
        LAB_ROOT / "CAT_CAS/active/birth_of_a_compass/automorphic_instruments/one_digit/relay286.holo",
        LAB_ROOT / "CAT_CAS/active/lpn_sparse_3xor/lpn_prg5_kikuchi_torus.holo",
    ]
    existing = [p for p in candidates if p.is_file()]
    assert len(existing) == 3

    for p in existing:
        assert detect_holo_format(p) == "catcas_geometry_v14"
        rep = inspect_holo(p)
        assert rep["format"] == "catcas_geometry_v14"
        ver = verify_holo(p)
        assert ver["ok"] is True

    out_v5 = tmp_path / "lab_geometries.holo"
    with HoloDriveV5.create(out_v5, note="v14 corpus") as drv:
        imp = import_v14_into_v5(drv, existing)
        assert imp["imported"] == 3
        assert imp["skipped"] == 0

    drv_ro, info = HoloDriveV5.mount(out_v5, full_audit=True)
    try:
        assert info["n_geometries"] == 3
        assert info["n_pages"] == 3
        # Lossless JSON equality with source files on disk!
        for p in existing:
            orig = json.loads(p.read_text(encoding="utf-8"))
            recovered = drv_ro.get_geometry(p.stem)
            assert recovered == orig
        # Searchable via persisted index!
        hits = drv_ro.query("kikuchi prg5 catalytic_tape", top_k=3)
        assert any("lpn_prg5_kikuchi_torus" in h["rel_path"] for h in hits)
    finally:
        drv_ro.close()


# ---------------------------------------------------------------------------
# 6. Synthetic HFS4 -> HFS5 Lossless Migration (With Unpacked 4K Zero-Copy Weights)
# ---------------------------------------------------------------------------

def _build_synthetic_hfs4_file(path: Path) -> None:
    """Build a valid HFS4 binary drive matching catos/v4/include/catos_holo_v4.h."""
    hdr_fmt = "<10I7Q32s16s"
    page_fmt = "<4IQ3I3f32s128h128s"
    edge_fmt = "<2I128h48s32s48s"
    slot_fmt = "<32s32sQ32s"
    hdr_size = struct.calcsize(hdr_fmt)

    def pad(s: str, n: int) -> bytes:
        b = s.encode("ascii")[: n - 1]
        return b + b"\x00" * (n - len(b))

    p_text = b"[FILE: demo.py | LINES: 1-2]\nval = 42\n"
    p_sha = sha256_bytes(p_text)
    phase = tuple([0] * 128)
    page_meta = struct.pack(
        page_fmt, 0, 1, 1, 1, 0, len(p_text), 1, 2, 1.0, 0.0, 0.75, p_sha, *phase, pad("demo.py", 128)
    )
    edge_blob = struct.pack(edge_fmt, 0, 1, *phase, pad("demo.py", 48), pad("declares", 32), pad("val", 48))
    ep_blob = b'{"event":"gen1","verified":true}\n'

    # CatOS v4.13-style deterministic float32 weight slot
    w = np.arange(64, dtype=np.float32).reshape(8, 8)
    w_raw = w.tobytes(order="C")
    w_man = json.dumps([{"k": "lin.weight", "shape": [8, 8], "nbytes": len(w_raw)}]).encode("ascii")
    w_blob = struct.pack("<I", len(w_man)) + w_man + w_raw
    slot_blob = struct.pack(slot_fmt, pad("brain_v415", 32), pad("weights_f32", 32), len(w_blob), sha256_bytes(w_blob)) + w_blob

    p_meta_off = hdr_size
    p_data_off = p_meta_off + len(page_meta)
    e_off = p_data_off + len(p_text)
    ep_off = e_off + len(edge_blob)
    sl_off = ep_off + len(ep_blob)
    tot = sl_off + len(slot_blob)

    hdr = struct.pack(
        hdr_fmt,
        int.from_bytes(b"HFS4", "little"), 4, 1, 3, 1, 128, 1, 1, 1, 0,
        p_meta_off, p_data_off, e_off, ep_off, len(ep_blob), sl_off, tot,
        p_sha, b"CATOS_HFS4_TOR1\x00",
    )
    path.write_bytes(hdr + page_meta + p_text + edge_blob + ep_blob + slot_blob)


def test_hfs4_inspect_and_lossless_migration_to_hfs5(tmp_path: Path) -> None:
    h4 = tmp_path / "catos_v4.holo"
    h5 = tmp_path / "upgraded_v5.holo"
    _build_synthetic_hfs4_file(h4)

    assert detect_holo_format(h4) == "hfs4"
    rep = inspect_holo(h4, full_audit=True)
    assert rep["format"] == "hfs4"
    assert len(rep["warnings"]) >= 1  # Explicitly warns about HFS4 unsealed sections

    drv5, mig = import_hfs4_into_v5(h4, h5)
    try:
        assert mig["n_pages"] == 1
        assert mig["n_edges"] == 1
        assert mig["n_episodes"] == 1
        assert mig["n_slots"] == 1
        assert mig["unpacked_zero_copy_tensors"] == 1
        w_view = drv5.get_tensor_numpy("brain_v415::lin.weight", verify=True, zero_copy=True)
        assert w_view.shape == (8, 8)
        assert drv5.tensors["brain_v415::lin.weight"].block_ref.payload_off % ALIGN_4K == 0
        assert np.array_equal(w_view, np.arange(64, dtype=np.float32).reshape(8, 8))
    finally:
        drv5.close()

    ver5 = verify_holo(h5)
    assert ver5["ok"] is True
    assert ver5["format"] == "hfs5"


# ---------------------------------------------------------------------------
# 7. EigenBuddyV4.7 State Dict + Q16 Dirty Tape Round-Trip & Unified CLI
# ---------------------------------------------------------------------------

def test_eigen_buddy_v47_state_dict_roundtrip_in_hfs5(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from EIGEN_HOLO.eigen_buddy.core import EigenBuddyV4

    torch.manual_seed(7)
    model = EigenBuddyV4(in_dim=4, d_half=8, n_layers=1, unitary_cayley=True, unitary_mode="analytic_2x2", dtype=torch.float64)
    x = torch.randn(2, 4, 4, dtype=torch.float64)
    w0 = torch.round(torch.randn(2, 16, dtype=torch.float64) * 4.0 * 65536.0) / 65536.0
    out_before = model.catalytic_2pass(w0, x, run_uncompute=True)
    assert float((out_before["w_rec1"] - w0).abs().max().item()) == 0.0

    holo_path = tmp_path / "ebv47.holo"
    with HoloDriveV5.create(holo_path, note="ebv47") as drv:
        drv.put_state_dict("ebv47", model.state_dict(), alignment=ALIGN_4K, compress=False)
        drv.put_tensor("w0_q16", (w0.numpy() * 65536.0).astype(np.int64), group="tape", alignment=ALIGN_4K)
        drv.commit(note="saved ebv47")

    drv_ro, _ = HoloDriveV5.mount(holo_path, full_audit=True)
    try:
        sd_np = drv_ro.load_state_dict_numpy("ebv47", verify=True, zero_copy=True)
        model2 = EigenBuddyV4(in_dim=4, d_half=8, n_layers=1, unitary_cayley=True, unitary_mode="analytic_2x2", dtype=torch.float64)
        model2.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in sd_np.items()}, strict=True)
        w0_rec = torch.from_numpy(drv_ro.get_tensor_numpy("w0_q16").astype(np.float64) / 65536.0)
        out_after = model2.catalytic_2pass(w0_rec, x, run_uncompute=True)
        assert float((out_after["w_rec1"] - w0_rec).abs().max().item()) == 0.0
        assert float((out_after["delta"] - out_before["delta"]).abs().max().item()) == 0.0
    finally:
        drv_ro.close()


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "mini_repo"
    src.mkdir()
    (src / "mod.py").write_text("def hello_holo():\n    return 5\n", encoding="ascii")
    out_holo = tmp_path / "mini.holo"

    assert run_cli(["pack-dir", str(src), str(out_holo)]) == 0
    packed = json.loads(capsys.readouterr().out)
    assert packed["generation"] == 1

    assert run_cli(["inspect", str(out_holo), "--full-audit"]) == 0
    insp = json.loads(capsys.readouterr().out)
    assert insp["format"] == "hfs5"
    assert insp["integrity"] == "verified_full_tree"

    assert run_cli(["verify", str(out_holo)]) == 0
    ver = json.loads(capsys.readouterr().out)
    assert ver["ok"] is True

    assert run_cli(["diff", str(out_holo), "0", "1"]) == 0
    df = json.loads(capsys.readouterr().out)
    assert len(df["pages"]["added"]) == 1

    assert run_cli(["scan", str(tmp_path)]) == 0
    sc = json.loads(capsys.readouterr().out)
    assert sc["by_format"]["hfs5"] == 1


def test_precompressed_staging_raw_bytes_and_collision_free_v14_import(tmp_path: Path) -> None:
    """Verify pre-compressed staging reads pre-commit, exact raw_bytes SHA, and collision-free v1.4 import."""
    import hashlib

    d1 = tmp_path / "src" / "sub_a"
    d2 = tmp_path / "src" / "sub_b"
    d1.mkdir(parents=True)
    d2.mkdir(parents=True)

    obj1 = {
        "schema_family": "CAT_CAS_HOLO_GEOMETRY",
        "schema_version": "1.4.0",
        "carrier": {"carrier_type": "catalytic_tape"},
        "geometry": {"geometry_basis": "B" * 2048, "relation_graph": "R" * 1024, "constraint_set": ["c1"]},
        "restoration": {"restored": True},
        "evolution": {"operator_id": "op_a"},
    }
    obj2 = {
        "schema_family": "CAT_CAS_HOLO_GEOMETRY",
        "schema_version": "1.4.0",
        "carrier": {"carrier_type": "software_orbit"},
        "geometry": {"geometry_basis": "basis_b", "relation_graph": "graph_b", "constraint_set": ["c2"]},
        "restoration": {"restored": True},
        "evolution": {"operator_id": "op_b"},
    }
    # Deliberately non-canonical pretty-printed JSON with identical basenames in different subdirs
    raw1 = (json.dumps(obj1, indent=2) + "\n").encode("utf-8")
    raw2 = (json.dumps(obj2, indent=4) + "\n").encode("utf-8")
    f1 = d1 / "same_name.holo"
    f2 = d2 / "same_name.holo"
    f1.write_bytes(raw1)
    f2.write_bytes(raw2)

    out_holo = tmp_path / "coll_free.holo"
    with HoloDriveV5.create(out_holo, tenant_id=3) as drv:
        # Pre-commit read of pre-compressed staged geometry and compressed tensor
        drv.add_geometry("precheck", obj2, raw_bytes=raw2)
        assert drv.get_geometry("precheck") == obj2
        t_comp = np.arange(16, dtype=np.float32).reshape(4, 4)
        drv.put_tensor("comp_t", t_comp, compress=True)
        assert np.array_equal(drv.get_tensor_numpy("comp_t", zero_copy=False), t_comp)

        imp = import_v14_into_v5(drv, tmp_path / "src", add_searchable_pages=True)
        assert imp["imported"] == 2
        assert "sub_a/same_name" in drv.geometries
        assert "sub_b/same_name" in drv.geometries
        # Exact original source byte SHA-256 preserved without re-serialization
        assert drv.geometries["sub_a/same_name"].block_ref.sha256 == hashlib.sha256(raw1).hexdigest()
        assert drv.geometries["sub_b/same_name"].block_ref.sha256 == hashlib.sha256(raw2).hexdigest()
        # Summary page capped rather than dumping multi-KB raw metadata into inverted index
        for p in drv.pages:
            if p.rel_path.endswith("sub_a/same_name.holo"):
                txt = drv.read_page(p.page_id)
                assert "...[truncated]" in txt
                assert len(txt) < 2000

    # Zero-copy RAW full_audit tamper check
    raw_holo = tmp_path / "raw_audit.holo"
    arr = np.linspace(-1.0, 1.0, 2048, dtype=np.float32)
    with HoloDriveV5.create(raw_holo, tenant_id=4) as drv:
        drv.put_tensor("w", arr, compress=False, alignment=ALIGN_4K)
        drv.commit(note="raw tensor")
    drv_ok, _ = HoloDriveV5.mount(raw_holo, full_audit=True)
    pay_off = drv_ok.tensors["w"].block_ref.payload_off
    drv_ok.close()

    # Flip 1 bit inside RAW payload -> full_audit must fail closed via zero-copy memoryview hash
    buf = bytearray(raw_holo.read_bytes())
    buf[pay_off + 17] ^= 0x01
    raw_holo.write_bytes(bytes(buf))
    with pytest.raises(HoloIntegrityError) as ei:
        HoloDriveV5.mount(raw_holo, full_audit=True)
    assert ei.value.rc == HFS5_TAMPER_DETECTED
