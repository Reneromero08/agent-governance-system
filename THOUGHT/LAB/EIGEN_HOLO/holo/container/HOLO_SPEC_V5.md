# Unified `.holo` v5 (`HFS5`) Container Specification

[HOLO guide](../README.md) · [HOLO evidence](../EVIDENCE.md) · [Family overview](../../README.md) · [June 2026 design history](../HOLO_HISTORY.md)

Research-Gate: diagnostic infrastructure specification and verified container implementation (`EIGEN_HOLO/holo/container/`); zero edits to peer `catos/v4/`, `knowability_reports/`, `automorphic_instruments/`, or `FORMALGEN/`; no complexity-wall crossing claimed.

---

## 1. Why `.holo` v5 (`HFS5`) Exists

A December 24, 2026 scan across `THOUGHT/LAB/` (`python -B -m EIGEN_HOLO.holo.container.cli scan THOUGHT/LAB`) found **`892` `.holo` files (`1.216 GB`)** split across four incompatible lineages:

| Species | Format / Magic | Producers | Strengths | Gaps Closed by `HFS5` |
| --- | --- | --- | --- | --- |
| **`catcas_geometry_v14`** | JSON (`CAT_CAS_HOLO_GEOMETRY` v1.4.0) | Compass, Primon, LPN/PRG5 (`863` files) | Native geometry, carrier, `path_history`, restoration provenance | Uncompressed minified JSON (`~1.2 GB`), FNV digests (non-cryptographic), no `mmap`, no tensor slots |
| **`hfs4`** | Binary (`HFS4`, `catos_holo_v4.h`) | CatOS v4.0–v4.15, `CKR v2` | Lazy `mmap`, zero-AVX C11 `T^128` torus, capability tokens, living-brain slots | Merkle root seals page text leaves ONLY (edges, episodes, credits, slot manifest unsealed); full-file rewrite on save; eager heap copy of slots on mount; fixed `rel_path[128]` / `subj[48]`; rebuilt-on-mount inverted index |
| **`eigen_holo_*`** | NPZ / ZIP / `.pt` (`6` sub-formats) | `EIGEN_HOLO/holo/weights/` | SVD `U/SVh`, `int8_dedup`, MERA, `wormhole_v1`, `HoloBorrowSession` | Orphaned from binary drives & cognitive memory |
| **`catcas_phase_prog` / `catcas_audio_holo`** | Binary `CATCAS_PHASE_PRO` (`9`) / JSON (`20`) | Legacy Phase / Audio lanes | Historical phase-path references | No unified inspector or verifier |
| **`hfs5` (`.holo` v5)** | **Binary `HFS5\x00\x00\x00\x00`** (`EIGEN_HOLO/holo/container/`) | **Unified Lab Container** | **Full-tree `super_root_sha256`, append-only O(delta) generation DAG, zero-copy 4K-aligned `mmap` tensors, native `CAT_CAS_HOLO_GEOMETRY`, persisted inverted index, catalytic `borrow_tensor()`** | Read-only pure-Python/NumPy core (`0` PyTorch required at import; C11 accelerator optional) |

---

## 2. Binary Layout (`spec_v5.py`)

Every `.holo` v5 file is a single self-contained, append-only binary container:

```text
[0 .. 63]        File Header (64 bytes, little-endian: magic="HFS5\0\0\0\0", version=5,
                 tenant_id, flags, created_unix_ns, drive_uuid[16])
[64 .. EOF-64]   Append-only sequence of 64-byte-aligned Content-Addressed Blocks (HBLK):
                   - Block Header (64 bytes): magic="HBLK", btype, codec (RAW=0 | ZLIB=1),
                     align_log2, raw_len, stored_len, raw_sha256[32]
                   - Payload: strictly 4096-byte aligned for RAW tensors (ALIGN_4K),
                     64-byte aligned otherwise
                   - Block types: PAGE_TEXT, PHASE_VEC, GEOMETRY, TENSOR, SLOT_BLOB,
                     INDEX (persisted inverted token index), EPISODE_CHUNK, COMMIT (HCOM)
[EOF-64 .. EOF]  EOF Footer (64 bytes): magic="HFTR", version=5, generation, tenant_id,
                 commit_block_off, commit_block_raw_len, super_root_sha256[32]
```

### Cryptographic Guarantees

1. **Full-Tree Super-Root (`super_root_sha256`):** Each `HCOM` commit block binds the offset-0 `header_binding`, parent commit ID, and **seven** independent cryptographic section digests (`pages_merkle_root`, `edges_merkle_root`, `geometries_merkle_root`, `tensors_merkle_root`, `slots_merkle_root`, `episodes_block_sha256`, `index_block_sha256`). Flipping a single bit in ANY section — including file header, page metadata/credit, relational edges, verified episodes, geometries, raw tensor bytes, slots, index, footer, or historical commits — fails closed with `HoloIntegrityError (rc=-12)`.
2. **True Zero-Copy 4K-Aligned `mmap` Tensors:** `mount()` reads only the 64-byte header, 64-byte footer, and latest `HCOM` manifest (copying `0` bytes of page text or tensor weights into RAM). `get_tensor_numpy(name, zero_copy=True)` returns a read-only `np.ndarray` directly backed by kernel `mmap.mmap` at a verified `offset % 4096 == 0` boundary after SHA-256 verification over a zero-copy `memoryview`.
3. **Append-Only O(delta) Generation DAG:** `commit()` writes ONLY new content-addressed blocks not already present on disk, deduplicating unchanged tensors/pages by SHA-256. Every prior generation stays intact on disk: `mount(path, generation=k)` checks out any historical generation bit-for-bit, and `diff_generations(path, a, b)` diffs any two generations.
4. **Keyed Capabilities & Catalytic Borrow:** HMAC-SHA256 capability tokens (`rc=-11`) and Anti-Ghost epoch guards (`rc=-10`) fail closed. `with drv.borrow_tensor(name) as (buf, receipt):` enforces exact `pre_sha256 == post_sha256` catalytic restoration on exit.

---

## 3. Quick Commands & Python API

From `THOUGHT/LAB`:

```bash
# Inspect or verify ANY .holo file (v1.4.0 JSON, HFS4, HFS5, NPZ, legacy)
python -B -m EIGEN_HOLO.holo.container.cli inspect path/to/file.holo --full-audit
python -B -m EIGEN_HOLO.holo.container.cli verify path/to/file.holo

# Scan a whole directory tree and classify all .holo species
python -B -m EIGEN_HOLO.holo.container.cli scan THOUGHT/LAB

# Pack a source repo, import v1.4.0 geometries, or losslessly upgrade an HFS4 drive
python -B -m EIGEN_HOLO.holo.container.cli pack-dir src_dir out_v5.holo
python -B -m EIGEN_HOLO.holo.container.cli import-v14 knowability_reports/maple.holo out_v5.holo
python -B -m EIGEN_HOLO.holo.container.cli import-hfs4 catos_v4.holo out_v5.holo

# Diff any two generations inside an HFS5 container
python -B -m EIGEN_HOLO.holo.container.cli diff out_v5.holo 0 3
```

Verification suite: [test_holo_v5_container.py](../tests/test_holo_v5_container.py) (`8/8` passing, covering 11-section tamper rejection, 4K zero-copy `mmap`, O(delta) dedup + generation time-travel, real Lab v1.4.0 lossless import, HFS4→HFS5 migration, `EigenBuddyV4.7` `Q16` round-trip, and CLI).
