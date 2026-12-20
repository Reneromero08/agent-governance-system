# Lab archive recovery

Start at the [Seagate catalog](file:///run/media/reneshizzle/Seagate/Reneshizzle%20SG/CCC/01_AGS_ARCHIVE/INDEX.md) (or the top-level [CCC master catalog](file:///run/media/reneshizzle/Seagate/Reneshizzle%20SG/CCC/INDEX.md)).
Both mount paths below reach the same directory. The second path is a symlink alias.

```sh
archive='/run/media/reneshizzle/Seagate/Reneshizzle SG/CCC/01_AGS_ARCHIVE'
alias_path='/run/media/reneshizzle/860_1/Reneshizzle/Reneshizzle SG/CCC/01_AGS_ARCHIVE'
test "$archive" -ef "$alias_path"
```
*(Historical receipts predating 2026-12-13 may cite the former path `CCC/AI/Archive/AGS`.)*

To offload a new batch cleanly (strips `.venv`/`node_modules`/OS junk, blocks unencrypted secrets, writes `SHA256SUMS` + receipt, updates `INDEX.md`, and checks catalog parity):

```sh
python3 -B _archive/archive_offload.py --source <path> --bucket 02_LAB_RESEARCH --slug <name>
```

From `THOUGHT/LAB`, check all catalog links and immediate entries. Add
`--verify` to check both December 13 research batches and 99 archived PDFs against Git.

```sh
python3 -B _archive/check_archive.py "$archive"
python3 -B _archive/check_archive.py "$archive" --verify
```

## Find the right copy

| Date in 2026 | Location under the archive root | Recovery record |
|---|---|---|
| Dec 3 | `01_FULL_REPO_BACKUPS/2026-12-03_worktree_consolidation/` | Read `ARCHIVE_MANIFEST.md` here for HOLO weights and dormant runs. ADR-041 predates the numbered folders. Its two LLM_PACKER ZIPs also live here. |
| Dec 4 | `01_FULL_REPO_BACKUPS/agent-governance-system_full_2026-12-04.zip` | [Visual BMP checksums](2026-12-11_visual_bmp.md) use repository-relative names. |
| Dec 11 | `01_FULL_REPO_BACKUPS/2026-12-11_main_071ad61d/` | Full Git bundle and dependent increment through `0f449054`. See `cleanup-verified.txt`. |
| Dec 11 | `02_LAB_RESEARCH/2026-12-11_Gemini_SAVANT_PACK_CAT_CHAT.zip` | [83 file checksums](2026-12-11_gemini.sha256). The encrypted checkout recovery is a separate sibling directory. |
| Dec 13 | `02_LAB_RESEARCH/2026-12-13_Lab_Scratch/` | [Batch checksums](2026-12-13_lab_scratch.sha256) and the [mounted recovery guide](file:///run/media/reneshizzle/Seagate/Reneshizzle%20SG/CCC/01_AGS_ARCHIVE/02_LAB_RESEARCH/2026-12-13_Lab_Scratch/ARCHIVE_MANIFEST.md). |
| Dec 13 | `02_LAB_RESEARCH/2026-12-13_QEMU_V13/` | [V13 checksums](2026-12-13_qemu_v13.sha256) and the [recovery guide](file:///run/media/reneshizzle/Seagate/Reneshizzle%20SG/CCC/01_AGS_ARCHIVE/02_LAB_RESEARCH/2026-12-13_QEMU_V13/ARCHIVE_MANIFEST.md). |

## December 19 Gemini phase conversation

The [recovery and experiment decisions](../CAT_CAS/active/riemann_holtz_2612/PHASE_HISTORY.md)
cover the private package dated December 20, including the original session ZIP,
transcript and separate report. Check the [package receipt](2026-12-20_Gemini_Riemann_phase.sha256)
from the archive root. The read-only verifier checks all nested files.

## December 13 research evidence

### Phase QEMU V13

The separate `phase-qemu-v13.zip` preserves the exact executable required by
the [V13 qualifier](../CAT_CAS/primitives/p03_qemu_phase_devices/phase_qemu_v13_hardware_adapter_gate/tests/qualify_phase_qemu_v13_hardware_adapter_gate.py#L348).
Use the [build receipt](../CAT_CAS/primitives/p03_qemu_phase_devices/phase_qemu_v13_hardware_adapter_gate/evidence/PHASE_QEMU_V13_BUILD_RECEIPT.json)
to verify its SHA-256. The original allocation name includes V11 because the
build was reused through V13.

For recovery, read `ARCHIVE.json` and `INVENTORY.tsv` first. Of 80,963 files,
78,250 come from the included upstream tarball and 2,713 have direct ZIP
members. The inventory identifies local overrides, inert metadata and empty
directories. Review the 246 targets in `LINKS.tsv` before restoring links.

### Lab Scratch batch

| ZIP | Files | Purpose |
|---|---:|---|
| `phase-qemu-v0-v1.zip` | 80,569 | V0/V1 sources, qtests and binaries after compiler object cleanup. 419 link targets are inert records. The later build and GnuPG home are excluded. |
| `eigen-holo-gpt2.zip` | 11 | Seven checkpoint files and raw generation evidence for the [GPT-2 report](../EIGEN_HOLO/holo/compression/llm_spectral/phase/gpt2_generation_2026-12-13.json). |
| `eigen-holo-qwen.zip` | 36 | Teacher, named variants, correction and measurements for the [Qwen report](../EIGEN_HOLO/holo/analysis/qwen_05b_rank128.json). |
| `compass-s16.zip` | 1 | One verified copy of the shared Compass S-unit input. |
| `graph-benchmark.zip` | 93 | Comparison scripts, queries and outputs. Environments, keys, logs and service state are excluded. |
| `repo-graph-snapshots.zip` | 29 | Private historical SQLite indexes. Use `GRAPH_SNAPSHOTS.tsv` to select the revision. Untracked file hashes cannot recover file contents. |

Read `ARCHIVE.json` inside the chosen ZIP. Each member begins with the
allocation name and retains the payload-relative path. Extract only needed
files into managed disk-backed recovery space. Verify them against the
internal `SHA256SUMS` before placing them in the owning project's current
layout. Inspect historical links manually. Keep active dependencies, existing
databases and live graph services in place.

The [Feral Resident paper receipt](../AGENTS/feral_resident/perception/research/papers/RAW_PDFS_ARCHIVED.md)
documents the difference between the archived corpus and the Lab manifest.
