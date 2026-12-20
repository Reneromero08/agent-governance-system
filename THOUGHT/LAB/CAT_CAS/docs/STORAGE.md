# CAT_CAS Storage Manifest

## Decide what belongs in Git

Ask what another researcher needs to challenge the result. Size and extension
alone cannot tell you whether a file is disposable.

| If the file is… | Keep it here |
| --- | --- |
| Private delegation sessions, raw responses and worker logs | [AGS runs](../../../../LAW/CONTRACTS/_runs/README.md) under `delegate/`. Use `--save-report` for a local copy. Put reviewed findings and reproducibility receipts with the study. |
| A protocol, verifier, seed, ordered input list or compact result | In the owning experiment, with revision, parameters and replay command. |
| A frozen prediction or input consumed later by a scorer | Preserve the exact bytes and their pre-scoring commitment. Keep existing tracked evidence in place. Verify the digest before scoring. |
| A reproducible build, cache or intermediate | Use managed disk Scratch for temporary work. Record the generator, dependencies, inputs and expected checks before retiring any unique output. |
| A large external dataset, weight file or irreplaceable run | Use the [archive guide](../../_archive/README.md). Keep a portable receipt with package name, size, SHA-256, source revision, recovery instructions and a tested restore. Respect access and license limits. |

A `.holo` suffix can represent several different things. For example,
[Compass run 59](../active/birth_of_a_compass/self_expanding_compass/learning_to_question_agreement/run59.py)
records predictions before grading. Regenerating them after seeing outcomes
would change the evidence. A digest verifies a recovered file but cannot
reconstruct it. Check the [replay guide](../../_refactor/REPLAY_GUIDE.md)
before moving a dependency. Never substitute a fresh run for a historical one.

[December 19 research inventory](../experiments/README.md) · study records, earlier trials, agent notes and private recovery instructions.

Keep `experiments/_scratch/` visible for evidence review. The ignore rules name
the historical executables and one generated guest copy individually. Run
`python3 -B tools/test_run_storage.py` from CAT_CAS to check visibility and
compare that copy with the [tracked guest](../active/birth_of_a_compass/neon_compass_aids/knowability_bridge/qemu_wave37_primon267_vm.c).
Investigate any difference before rerunning the port, which overwrites its copy.

## Check model availability

From the Lab, run `python3 -B _refactor/check_pinned_contracts.py` for a
read-only check of anchor directories, the move ledger and the reference
index. Missing external inputs at their original paths are reported as
`OFFLINE`. A partial student directory or empty cassette fails validation.
Use `--require-local` to require both pinned inputs on this machine.
`PRESENT` checks file presence and size only. This check does not consult
model overrides or verify archive contents. Use `--refresh` only after
reviewing a reference change to regenerate the tracked index.

## Historical artifact locations

These paths are relative to the experiment names used when the records were
made. Use the [Lab map](../LAB_MAP.md) to find current owners. The table covers
selected large inputs and explicit exceptions.

| Owner exp | Path (within exp) | Size | What it is | How to obtain / regenerate | Untracked because |
|-----------|-------------------|------|------------|----------------------------|-------------------|
| 06_catalytic_neural_network | `data/user_video.mp4` | 2 MB | Deterministic "dirty" data file used as the borrowable tape | `python generate_model_and_data.py` (seeded, reproducible) | regenerable |
| 07_quantum_simulator | `data/quantum_tape_25q.bin` | 1 GB | 1 GB catalytic tape for the 25-qubit reversible state sim | `python experiment.py` writes it | regenerable, 1 GB |
| 07_quantum_simulator | `data/quantum_tape_20q.bin`, `data/quantum_tape.bin` | 32 MB / 1 MB | Smaller-scale tapes (20-qubit / baseline) | written by the corresponding sim run | regenerable |
| 16_catalytic_27b_inference | `gemini_update/qwen_0.5b/model.safetensors` | 942 MB | Qwen-0.5B weights. **External contract** - Pinned default. Eigen Buddy also accepts THOUGHT_QWEN_05B_DIR. | Hugging Face download (`qwen_0.5b`) | 942 MB, external |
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
six ZIPs, the recovery guide and the graph inventory. This batch covers the older QEMU payload.
The [separate V13 archive](../../_archive/README.md#phase-qemu-v13) has
[its own checksums](../../_archive/2026-12-13_qemu_v13.sha256). Its original
build directory was named V11. Use the V13 inventory to reconstruct the build.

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

To check this Gemini ZIP, set `AGS_ARCHIVE` to the mounted `01_AGS_ARCHIVE` directory and run

```sh
archive="${AGS_ARCHIVE:?Set the archive root}/02_LAB_RESEARCH/2026-12-11_Gemini_SAVANT_PACK_CAT_CHAT.zip"
printf '%s  %s\n' '91f593c085dfdd0ed5e8a897f1459af23562935d53bde3d8f1dc00a51172d5f3' "$archive" | sha256sum --check -
```

For recovery, verify the ZIP first and select only the required files.
Check for an existing database before restoring CAT_CHAT.

### Dormant worktrees, 2026-12-03

The December 3 archive is `01_FULL_REPO_BACKUPS/2026-12-03_worktree_consolidation/`
under the mounted archive root.

| Archive Path | Size | Pairs With (`lab/consolidated`) | Contents |
|--------------|------|---------------------------------|----------|
| `holo-weights_output/` | 9.8 GB | `THOUGHT/LAB/HOLO_WEIGHTS/` | Trained `.holo` models (`qwen_27b_k256.holo`, `qwen4b_k512.holo`, `qwen4b_k256.holo`, etc.) and `.pt` adapters/corrections from `codex/holo-weights-continuation` |
| `family10h_untracked_runs/` | 529 MB | `.../carrier_state_tomography/runs/` | 252 gitignored run files from `agent-governance-system-family10h` (the other 395 files in `runs/` are tracked in Git on `lab/consolidated`) |
| `catvm_uncommitted_paths_fix.patch` | ~2 KB | `CAPABILITY/PRIMITIVES/paths.py` | Uncommitted `.git` fallback patch from `agent-governance-system-catvm` (kept outside `LAB_PAYLOAD` per `lab_scope.py`) |
| `quantum_verification_binaries/` | 168 KB | `7_decoder/50_phase_bm_cpu/50_7_wall_and_dynamics_audit/experiments/` | 9 compiled Linux ELF binaries (`e101_walksat`, `openssl_*`, `rsa_*`) + `SHA256SUMS` archived from `codex/catalytic-quantum-universal-verification` (all `.c` sources remain tracked in Git) |

See `ARCHIVE_MANIFEST.md` inside that archive directory and the
[consolidation map](../../CONSOLIDATION_MAP.md).

## Large files

Keep new artifacts above 100 MB outside Git. Add a narrowly scoped ignore
rule and document the location, access and recovery method here. Preserve
the exp-16 weights at the location expected by their loaders.
See [CONVENTIONS.md](CONVENTIONS.md) section 9.
