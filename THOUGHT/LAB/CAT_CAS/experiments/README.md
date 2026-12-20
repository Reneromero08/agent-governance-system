# Lab evidence recovered on December 19, 2026

Start with the study report. The links below separate experiment evidence,
earlier trials and agent commentary. All paths in ORIGINS.tsv are relative
to the Lab for sources and to the containing directory for destinations.

| Study | Where to look |
|---|---|
| Recursive B5 | [Report](../active/c_wall_2_multitape/catalytic_2026/geometry_causal/REPORT.md), [second cohort](../active/c_wall_2_multitape/catalytic_2026/geometry_causal/cohort1/results.json), [stop record](../../_research/gates/b5-recursive/001.stop.json) |
| M5 | [Study](../active/c_wall_2_multitape/catalytic_2026/m5_plane_law/README.md), [development runs and earlier snapshots](../active/c_wall_2_multitape/catalytic_2026/m5_plane_law/exploration/README.md), [independent check](../active/c_wall_2_multitape/catalytic_2026/geometry_causal/DS_CHECK.md) |
| I6 and I7 | [I6 transcripts](../active/c_wall_2_multitape/catalytic_2026/i6_strike_records/README.md), [I7 exploration](../active/c_wall_2_multitape/catalytic_2026/i7_dimension_strike/exploration/README.md), [certificate checker](../../_refactor/verify_deepseek_i7.py) |
| Compass | [Benchmark inputs and guest receipts](../active/birth_of_a_compass/neon_compass_aids/knowability_bridge/study_records/README.md), [Study 247 reader versions](../active/birth_of_a_compass/automorphic_instruments/one_digit/VARIANT247.md) |
| Agent commentary | [Wave 36 and Wave 37 notes](agent_reviews/README.md), [Wave 37 run inventory](agent_reviews/wave37/ORIGINS.tsv) |

The B5 report describes the files as local at the time of writing. Commit
`067189830` added all 86 supporting files. Both saved cohorts verify offline
with `python3 -B run.py --verify --cohort 0` and the same command with
`--cohort 1` in the report directory. The original stop decision stands.

## Where did the runs go?

Open [the AGS runs directory](../../../../LAW/CONTRACTS/_runs/README.md)
for local execution records. The original `delegate_wave36/` and
`wave37_delegate/` folders moved intact from `experiments/_scratch/` to
`LAW/CONTRACTS/_runs/delegate/legacy/`. The inventory paths describe the
original locations. The dispatcher also has copies of the 15 private
session receipts and 12 batch records in `_runs/delegate/` for lookup
from CAT_CAS. Use [agent reviews](agent_reviews/README.md) for the
versioned notes, transcripts and checksums.

## Recovery

Of the 401 untracked files at `d79f51c6c`, 223 became Lab records. The
remaining 178 were private run logs, old build products and one duplicate
source. A separate check of 53 ignored files preserved four more research
inputs or logs in Git and included 49 build artifacts in the private package.

On Seagate open `01_AGS_ARCHIVE/02_LAB_RESEARCH/2026-12-19_Lab_private_runs`.
The [Lab receipt](../../_archive/2026-12-19_lab_private_runs.sha256) pins
the checksum list for the ZIP and its exact-path inventory. Verify that
list from the archive root before restoring individual files. Keep session
data private. Consult the [storage guide](../docs/STORAGE.md) before
moving new experiment outputs. New evidence belongs with its study.
