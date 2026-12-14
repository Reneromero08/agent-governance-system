# CAT_CAS Storage Manifest

Large data artifacts (>1 MB binary / >100 MB anything) live **in their owning
experiment**, are **gitignored** (see [`../.gitignore`](../.gitignore)), and are
listed here as per-experiment requirements. Paths are relative to the experiment
directory so they stay correct across the track reorganization.

| Owner exp | Path (within exp) | Size | What it is | How to obtain / regenerate | Untracked because |
|-----------|-------------------|------|------------|----------------------------|-------------------|
| 06_catalytic_neural_network | `data/user_video.mp4` | 2 MB | Deterministic "dirty" data file used as the borrowable tape | `python generate_model_and_data.py` (seeded, reproducible) | regenerable |
| 07_quantum_simulator | `data/quantum_tape_25q.bin` | 1 GB | 1 GB catalytic tape for the 25-qubit reversible state sim | `python experiment.py` writes it | regenerable, 1 GB |
| 07_quantum_simulator | `data/quantum_tape_20q.bin`, `data/quantum_tape.bin` | 32 MB / 1 MB | Smaller-scale tapes (20-qubit / baseline) | written by the corresponding sim run | regenerable |
| 16_catalytic_27b_inference | `gemini_update/qwen_0.5b/model.safetensors` | 942 MB | Qwen-0.5B weights. **External contract** - EIGEN_BUDDY and HOLO hardcode this path. **Do not move.** | Hugging Face download (`qwen_0.5b`) | 942 MB, external |
| 33_mera_compression | `_analytic_merged.holo` | 199 MB | MERA cross-layer SVD-compressed weights; consumed by HOLO + Eigen Buddy | produced by the exp-33 MERA pipeline | 199 MB, derived |
| 47_phase_bio | `47_6_morphogenesis_oracle/cell_data/23_09_CODEX_HuBMAP_alldata_Dryad_merged.csv` | 2.8 GB | HuBMAP CODEX single-cell dataset for the morphogenesis oracle | external download (Dryad); see exp 47_6 REPORT | 2.8 GB, external dataset |
| 42_computational_event_horizon | `04_cosmos/28_holographic_entropy_screen/telemetry/boundary_cloud_raw.csv` | 133 MB | Raw boundary-cloud telemetry from exp 28 | re-run exp_28 | regenerable telemetry |
| 42_computational_event_horizon | `02_ultra/14_boltzmann_brain/rust/mri_*.bin` | 39 MB x4 | Rust simulation state dumps (recursive/emergence/collision/discard) | re-run exp_14 rust build | regenerable |
| 50_phase_bm_cpu | `50_5_10_encoding_wall/_generated/*frozen*.json` | <10 KB | Frozen basin-threshold baseline for the phase 5.10 classifier | `python 50_5_10_encoding_wall/src/analyze_phase5_10.py` (seeded) | **TRACKED** (small JSON, deliberate reproducible baseline; do not gitignore) |

## External Cold Archive (Seagate)

See the [Lab archive guide](../../_archive/README.md) for the mounted index,
verification commands and recovery paths. Active experiment inputs stay at
their documented paths.

### Lab Scratch, 2026-12-13

`02_LAB_RESEARCH/2026-12-13_Lab_Scratch/` preserves the QEMU V0/V1
builds and test records, the Compass S-unit input, GPT-2 and Qwen HOLO
evidence, graph benchmarks and 29 historical indexes. The
[SHA-256 receipt](../../_archive/2026-12-13_lab_scratch.sha256) covers
six ZIPs, the recovery guide and the graph inventory. Only the older QEMU
payload was captured. The later V11 through V13 workspace stays separate.

### Gemini SAVANT_PACK and CAT_CHAT, 2026-12-11

The ZIP preserves 83 Git-ignored files from the Antigravity worktree
`cat_cas_lab_refactor` on `feat/formula-v23-formalgen` at
`7a3ceae72253c3be5cb81fba98dd0586bce0db6d`. It uses repository-relative paths.

| Contents | Files | Original bytes |
|---|---:|---:|
| `THOUGHT/LAB/CAT_CAS/SAVANT_PACK/_generated/` | 82 | 55,347,175 |
| `THOUGHT/LAB/AGENTS/cat_chat/_generated/cat_chat.db` | 1 | 155,648 |

The [file checksums](../../_archive/2026-12-11_gemini.sha256) match
`SHA256SUMS` inside the ZIP. All 83 files matched the originals byte for
byte, and the CAT_CHAT database passed SQLite's integrity check. The ZIP
contains chat data and worker logs. Keep it private.

Verify the archive on the mounted drive with

```sh
archive='/run/media/reneshizzle/860_1/Reneshizzle/Reneshizzle SG/CCC/AI/Archive/AGS/02_LAB_RESEARCH/2026-12-11_Gemini_SAVANT_PACK_CAT_CHAT.zip'
printf '%s  %s\n' '91f593c085dfdd0ed5e8a897f1459af23562935d53bde3d8f1dc00a51172d5f3' "$archive" | sha256sum --check -
```

The `Reneshizzle SG` link resolves to `/run/media/reneshizzle/Seagate/Reneshizzle SG`.
For recovery, verify the ZIP first and select only the required files.
Check for an existing database before restoring CAT_CHAT.

### Dormant worktrees, 2026-12-03

Large gitignored local artifacts from consolidated dormant worktrees (2026-12-03) are archived off the primary SSD at:

`/run/media/reneshizzle/Seagate/Reneshizzle SG/CCC/AI/Archive/AGS/01_FULL_REPO_BACKUPS/2026-12-03_worktree_consolidation/`

| Archive Path | Size | Pairs With (`lab/consolidated`) | Contents |
|--------------|------|---------------------------------|----------|
| `holo-weights_output/` | 9.8 GB | `THOUGHT/LAB/HOLO_WEIGHTS/` | Trained `.holo` models (`qwen_27b_k256.holo`, `qwen4b_k512.holo`, `qwen4b_k256.holo`, etc.) and `.pt` adapters/corrections from `codex/holo-weights-continuation` |
| `family10h_untracked_runs/` | 529 MB | `.../carrier_state_tomography/runs/` | 252 gitignored run files from `agent-governance-system-family10h` (the other 395 files in `runs/` are tracked in Git on `lab/consolidated`) |
| `catvm_uncommitted_paths_fix.patch` | ~2 KB | `CAPABILITY/PRIMITIVES/paths.py` | Uncommitted `.git` fallback patch from `agent-governance-system-catvm` (kept outside `LAB_PAYLOAD` per `lab_scope.py`) |
| `quantum_verification_binaries/` | 168 KB | `7_decoder/50_phase_bm_cpu/50_7_wall_and_dynamics_audit/experiments/` | 9 compiled Linux ELF binaries (`e101_walksat`, `openssl_*`, `rsa_*`) + `SHA256SUMS` archived from `codex/catalytic-quantum-universal-verification` (all `.c` sources remain tracked in Git) |

See [`ARCHIVE_MANIFEST.md`](file:///run/media/reneshizzle/Seagate/Reneshizzle%20SG/CCC/AI/Archive/AGS/01_FULL_REPO_BACKUPS/2026-12-03_worktree_consolidation/ARCHIVE_MANIFEST.md) inside the archive directory and [`../../CONSOLIDATION_MAP.md`](../../CONSOLIDATION_MAP.md).

## Rules

- A new >100 MB artifact: place it inside its experiment, add a `.gitignore`
  pattern if not already covered, and add a row here.
- Never commit these; never relocate the exp-16 weights (load-bearing external
  path). See [CONVENTIONS.md](CONVENTIONS.md) section 9.
