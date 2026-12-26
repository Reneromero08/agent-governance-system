# Compass and NEO · tracing a revision

## Finding a run

From the Lab, `ags-graph map neo_catalytic_bridge` lists the newest indexed
waves first. Use `--group wave77` for the long-horizon control, or
`--group wave61_63` for the joint run. Add `--json` for every file in a
group. A common wave number alone does not establish an independent audit.

For CatOS use `ags-graph map catos/v4/frontier --group v446` to see the
driver, Lean source and saved result together. The v4.25 README describes
an earlier checkpoint. Use the [read-only replay guide](../_refactor/REPLAY_GUIDE.md#catos-frontier)
for 4.26–4.46. The historical writers can overwrite tracked results.

## Independently reviewed Waves 56 and 57

Start with [the CatOS guide](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/README.md)
for V28 and V29. For V30 and V31, read the pairs and the independent audit
together. Both audits include engineering findings even when the recorded
checks pass. Each plan digest matches its own pairs file. V31's summary
does not expose the V30 top-level plan digest.

| Wave | Question or measurement | AGS sources |
|---|---|---|
| 56A | Long-context prefill and eviction | [Driver](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave56a_4k_28layer_selfcat_h2o_cone.py) · [Receipt](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave56a_4k_28layer_selfcat_h2o_cone_results.json) · [Worker](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/qwen7b_4k_selfcat_h2o_and_cone.c) |
| 56B | Selective revision and probe choice | [Driver](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave56b_active_probe_compass_kv.py) · [Receipt](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave56b_active_probe_compass_kv_results.json) · [Worker](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/qwen7b_active_probe_and_kv_revision.c) |
| 56C | V30 measurement audit | [Driver](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/audit_wave56c_catos_v30_independent.py) · [Receipt](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave56c_catos_v30_independent_audit_results.json) · [Gate](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/python/catos_v30_gate_suite.py) · [Pairs](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/catos_v30_pairs.json) · [Summary](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/catos_v30_results.json) · [Plan](../_research/gates/catos-v30-99pct-os/001.plan.json) |
| 57A | Committed revision and probe choice | [Driver](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave57a_committed_resident_evoi.py) · [Receipt](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave57a_committed_resident_evoi_results.json) · [Worker](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/qwen7b_committed_resident_evoi_kv.c) |
| 57B | Batched edits across versions | [Driver](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave57b_4k_batched_autocone_multiedit.py) · [Receipt](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave57b_4k_batched_autocone_multiedit_results.json) · [Worker](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/qwen7b_4k_batched_autocone_multiedit.c) |
| 57C | V31 measurement audit | [Driver](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/audit_wave57c_catos_v31_independent.py) · [Receipt](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/wave57c_catos_v31_independent_audit_results.json) · [Gate](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/python/catos_v31_gate_suite.py) · [Pairs](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/catos_v31_pairs.json) · [Summary](../CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/catos_v31_results.json) · [Plan](../_research/gates/catos-v30-99pct-os/002.plan.json) |

## What changed between the two probe studies?

The [NEO repository](https://github.com/Reneromero08/Neo3000) holds separate
offline reviews. These paths are relative to that repository. Use the pinned
local commits if the reviews have not reached GitHub.

- **54B** · `lab/WAVE54B_AUDIT.md` at `725f854c3a0f02eb1616fe308f640e4fc123ebb2`.
  A reader could answer from the replacement span and question alone.
- **56B** · `lab/WAVE56B_AUDIT.md` at `3aa42fdc7a623d6a2e202072fb054ea31f614554`.
  The driver made separate Alpha and Beta requests from a saved prefix.
  Correct words alone could not establish persistence between reads.
- **57A** · `lab/WAVE57A_AUDIT.md` at `c8bad63494668398c12e2343cdaa5636c3ef98e9`.
  The host committed one edit before both reads. A fixed probe policy also
  answered the recorded cases correctly. Keep the memory result separate
  from the question of whether adaptive probe selection was necessary.

To check a review in a local NEO checkout, use
`git show c8bad63494668398c12e2343cdaa5636c3ef98e9:lab/WAVE57A_AUDIT.md`.
These audits reinterpret existing cases. They do not add inference trials.
