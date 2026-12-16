# m5_plane_law

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: blind m=5 plane census, chunk-pencil rank-saturation law, and m=4/m=3 back-checks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite homogeneous total-degree-5 linear layer only; no unrestricted Boolean or wall claim

Files:

- `freeze_heldout_manifest.py` -- deterministic frozen held-out manifest generator.
- `heldout_manifest.json` / `heldout_manifest.sha256` -- 64 frozen distinct
  `GL(5,2) x S6` held-out classes (SHA-256
  `e08f532469b68c8486ae50be98abdb0e8cd26a2bdb869e5d7a41134b04b1921e`).
- `candidate_laws.json` / `candidate_laws.sha256` -- candidate laws frozen
  before held-out scoring (SHA-256
  `792978cd920ba58e28d7fead22987743810e058c1ed398dbddb2dfd32375842f`).
- `validation_manifest.json` / `validation_manifest.sha256` -- separate
  non-blind 6-plane supplemental branch-validation set (SHA-256
  `6a10ef309b7f67147572b29e9792b0fe930b609a42a9d49e256b657a9597eee2`).
- `m5_plane_law_probe.py` -- deterministic pure-stdlib probe: manifest/law
  digest checks, exact C99 D5 solves, independent certificate verification,
  blind held-out and supplemental scoring, m3/m4 exact back-checks, negative
  controls, and results JSON writer.
- `m5_plane_law_results.json` -- generated results (SHA-256
  `d3b5bf85fb9ae886369a54648a492ceed13e48a4a344d86df19553c97b7e5bdb`).
- `REPORT.md` -- findings, tables, limits, and replay instructions.

Exact replay from repository root:

```sh
.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/m5_plane_law/m5_plane_law_probe.py
```

All labels are finite homogeneous total-degree-5 linear-layer results; all
walls remain OPEN.
