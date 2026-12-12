# AGS dependency queries

Run from `THOUGHT/LAB`. The first command works directly on the checkout.

```sh
python3 -B _refactor/impact.py CAT_CAS/4_holographic/33_mera_compression/13_patch_model.py
python3 -B _refactor/repo_graph.py build "$GRAPH" --cbm "$CBM"
python3 -B _refactor/repo_graph.py check "$GRAPH"
python3 -B _refactor/benchmark_graph.py "$GRAPH"
python3 -B _refactor/repo_graph.py trace "$GRAPH" THOUGHT/LAB/_lib/formula.py --kind imports --depth 2 \
  --to THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/test_knowability.py
```

Use a fresh filename in managed disk-backed Scratch for `GRAPH`. The optional
`CBM` input is a local Codebase Memory SQLite database indexed at the Git root.
The benchmark needs that database's relationships in the graph and the history
of `8109a042`. Running without `--cbm` still builds the file and evidence links.
Nothing starts automatically. Keep both databases out of Git.

## Reading an answer

- `impact.py` checks current Lab Python imports and a subset of dynamic file loads.
  Its optional `--db "$CBM" --calls NAME` follows indexed calls, marking ambiguous
  names with `?`.
- `repo_graph.py trace` accepts repository-relative paths. The default shows up
  to five incoming paths. Use `--out` to follow outgoing links, `--kind` to
  restrict the relationship and `--to` for a specific destination. Each step
  points from consumer to dependency. Line numbers belong to the consumer.
- `explicit` means a declaration or a resolvable reference in source.
  `sha256` means local manifest content matched a dataset. `recorded` points
  to the repository's alias or archive records. External archives are not
  reverified. `inferred`, `indexed` and `ambiguous` are leads to inspect.
  An import, test link or theorem citation alone cannot establish execution,
  test success or proof validity.
- `check` compares current content hashes, tracked status and submodule pins.
  Run it before making cleanup decisions. Trace checks returned files, but a
  snapshot can miss new consumers. Rebuild after changes. Never infer that
  zero matches authorize deletion.

## Scope

The file graph covers tracked and non-ignored untracked files. Use
`build --tracked-only` during concurrent experiments to exclude new untracked
files from that snapshot and its checks. Tracked edits still count.
The graph excludes
the repository-root instruction file, records the pinned submodule without
entering it and keeps hashes for large and binary files. Text extraction is
limited to selected source, report and configuration formats up to 4 MiB.
The SQLite `gaps` table records parse failures and unresolved file loaders.
The optional code index contributes cross-file links only when both endpoint
hashes match. Its symbols and the file graph overlap. Do not add their counts.

## Benchmark and next repairs · 2026-12-11

The original live query missed seven file-based loads of `13_patch_model.py`.
The new query recovered seven, including two test scripts and a deprecated
copy. It found both `8_modular_decoder.py` loads. The two copies of the
catalytic graph loader each have four sibling importers. The benchmark checks
these sets by exact path. It does not run the experiments.

The repository index identified 43 schedule consumers from the historical
repair, the independent writer and two tests. The import scan also found the
43, along with unrelated imports from the same module. A resolver call alone
does not identify a reader. Receipt checks matched 36 logical schedules to
six retained datasets. The Compass controls include a test → atlas → shared
formula path and an evidence → mechanism → Lean declaration path.

### MERA loading chain · 2026-12-12

[Eigenmode caching](../CAT_CAS/2_substrate_expansion/12_structured_tape_acceleration/eigenmode_caching.py)
now imports the [MERA entry point](../CAT_CAS/4_holographic/33_mera_compression/9_catalytic_graph_loader.py),
which exposes the [shared implementation](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/9_catalytic_graph_loader.py).
The experiment looks for the manifest's pre-cavity LLM first, then the
cavity LLM, under `EIGEN_HOLO/holo/_models` in Lab or `THOUGHT_MODELS_DIR`.
With neither present, it builds a synthetic example in memory. The two
loader CLIs preview available cavity modules. Use `build_manifest(files,
output_path=...)` for an explicit export to a separate destination.

The [historical SHA-256 list](../CAT_CAS/active/small_wall_phase6/combined_observability_campaign/v2/evidence/exact_head_500f7dfc/snapshot/phase6_v2_500f7dfc.files.sha256)
records the experiment, MERA loader and adjacent `catalytic_manifest.json`.
All three pre-repair blobs matched those hashes at
`89c73cc9c30f9484c2442bd61ed1637c25680336`. Use `git show <commit>:<repo-relative-path>`
to inspect those versions. The historical commit named in the snapshot
was unavailable locally. The new manifest keeps the original model metadata
and changes the two path fields. The checks used small CPU fixtures and
did not revalidate the archived weights or historical research claims.

### Ranked review queue

1. **Audio references.** The
   [wave loop](../CAT_CAS/dormant_gold/d02_audio_phase_lane/waveform_refs/audio_catalytic_wave_loop_v1/catalytic_wave_loop_reference.py)
   looks under `waveform_refs` for a module now under `recursive_ising_refs`.
   Check consumers in both directories and preserve recorded research outputs.
2. **Inference.** The loader in
   [catalytic_27b.py](../EIGEN_HOLO/holo/pipeline/05_inference/catalytic_27b.py)
   expects a sibling simulator. Check compatibility with the existing file
   in the lattice experiment before making any change.
3. **CORTEX.** Python rejects a null byte at line 86 of
   `NAVIGATION/CORTEX/semantic/indexer.py`. This is outside Lab scope.
   Check whether the indexer is still used before repairing it.
4. **Consolidation.** Sixteen byte-identical same-name Python pairs remain
   in MERA and EIGEN_HOLO after sharing the loader.
   Compare the public API and module-specific path resolution first.
   Identical content does not make either entry point disposable.
