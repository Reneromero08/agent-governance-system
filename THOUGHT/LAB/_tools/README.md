# Lab tools

Use `ags-graph map _tools` for the graph, replay and maintenance guides.
Add `--json` for the full inventory, including vault tools and retired scripts.

| Task | Start here |
|---|---|
| Find a FormalGen theorem and its replay | `ags-graph audit theorems --against bulk_quorum` searches names, conditions, statements and paths. Use `--json` for exact source and receipt pins. Lookup alone establishes neither fresh kernel verification nor predictive value. |
| Plan tuning or report empirical progress | [Lab research gate](RESEARCH_GATE.md) |
| Start a measurement, proof, figure or HOLO study | [Standard experiment templates](templates/README.md) · `python -B -m _tools.lab run templates` |
| Run a reviewed check | `python -B -m _tools.lab list` · [Lab launcher](#lab-launcher) |
| Check research inputs or compatibility | [Replay checks](../_refactor/REPLAY_GUIDE.md) · `ags-graph replay` |
| Start from shared code | [Preview a starter](templates/README.md) with `python -B -m _tools.lab scaffold paired CAT_CAS/example_study`. Use `ags-graph audit adoption --against _lib/experiments` for distinct direct callers per imported module. This separates templates, tests and infrastructure from research lanes. Static imports cannot establish execution. |
| Check blind forecasts and group recovery | `ags-graph audit blind` recounts Compass 103 and Primon E19 from ten indexed inputs. Use `--json` for exact pins, per-release gains and losses, calibration overlap and tied controls by panel, or `ags-graph trace CAT_CAS/active/birth_of_a_compass/knowability_reports/section_forecasts.json --kind blind --out`. Keep the native verification for action execution, individual mode pairs and proof checks. |
| Find a research decision | `ags-graph audit decisions --against LANE --json` replays the entire indexed register before filtering by lane or Lab path. Inspect all reasons, limits and prior studies. `ags-graph trace _research/gates/catkernel-k16-rag/001.result.json --kind decision --out` follows the saved plan and evidence. Free-text stop notes create no file pins. Only the [live gate](RESEARCH_GATE.md) checks current eligibility and prior plan commitment. |
| Triage replay pin drift | `ags-graph audit history --json` checks original Git blobs and groups differences at the indexed revision by role. Missing files, drafts and discrepancies remain visible. Use `ags-graph replay --full` for live coverage. |
| Find a Knowability report or study | `ags-graph map knowability_reports --group kauri` · `ags-graph map one_digit --band 292` · [PRIMON synthesis](../CAT_CAS/active/birth_of_a_compass/knowability_reports/primon_synthesis/README.md) |
| Trace NEO and CatOS measurements | [Wave and version maps, independent audits](NEO_BRIDGE.md) · [read-only CatOS checks](../_refactor/REPLAY_GUIDE.md#catos-frontier) |
| Triage Compass .holo files | [Artifact inventory](../_refactor/REPLAY_GUIDE.md#compass-artifact-inventory) · `ags-graph audit holo` |
| Trace nested Compass references | `ags-graph audit lineage --json` groups matching fields by source and target without inferring a producer |
| Inspect cartridges without unique file matches | `ags-graph audit origins --json` lists sealed states, hashed consumers, saved trial bindings with input order, whole-control digests and the embedded recourse certificate. Control trials and intermediate ID arrays require the original replay for individual checks. |
| Review model exports | `ags-graph audit state --against EIGEN_HOLO` · [compare registered tensors](../_lib/numerics/model_state.py) |
| Check behavior after a change | `ags-graph audit behavior` compares [saved Compass responses](behavior_replay.py) across two backgrounds. Use `--json` for pins and `ags-graph trace PATH --kind behavior` for the path back to the witness. |
| Reuse existing verification routines | `ags-graph audit adapters` links reviewed function bodies to shared helpers for new drivers |
| Match a historical plot | `ags-graph audit profiles` or `python -B -m _tools.lab scaffold figure CAT_CAS/example --like PATH` shows matching helpers. [AngleFigure and InstrumentFigure](../_lib/compass_figures.py) preserve different positional text arguments. Run `python -B -m _tools.compass_figure_replay` for ANGLES and BRIDGE290, and `python -B -m _tools.figure_replay` for Hidden Euler. All three compare full PNG bytes in memory. |
| Compare Compass guest checks | `ags-graph audit profiles` matches [reviewed code](compass_profiles.py) including instruction and symbol patterns. [Guest record readers](../_lib/runtime/guest_records.py) keep the chained tape distinct from the integer LCG. Supply the operation label and all expected fields. Tool listings provide counts only. |
| Check a residual near a boundary | `ags-graph audit intervals --json` shows the Phase 32 rounding example. [certify_interval](../_lib/verification/interval.py) accepts a known absolute error bound and keeps compatibility separate from certification. |
| Check external pins before editing | `python -B -m _tools.lab seals PATH` also checks [registered consumers](external_consumers.py) offline. `ags-graph audit consumers` checks indexed card and helper hashes. `python -B -m _tools.external_consumers` explicitly verifies OP253 in the sibling Neo3000 Git objects. Keep pinned helpers intact and extend them through siblings. |
| Verify saved guest and D07 records | `ags-graph audit tapes` · `ags-graph audit preflight` · [offline checks](../_lib/README.md#offline-preflight-for-new-drivers) |
| Find repeated Python harnesses | [Reuse review](#repeated-python-harnesses) · `ags-graph audit harnesses` |
| Find short or renamed helpers | `ags-graph audit helpers --against QCAT_HOLO --json` · `ags-graph audit numerics` · [shared conventions](../_lib/README.md#compass-neo-and-eigen-numerics) |
| Check for tracked result writers | `ags-graph audit writers --against QCAT_HOLO` · [Capture and replay](../_lib/README.md#recording-and-replaying-experiments) |
| Find consumers of a file | [Graph commands](../_refactor/GRAPH_USAGE.md) · `ags-graph trace PATH` |
| Check service health | [Graph operations](../_refactor/GRAPH_OPERATIONS.md) · `ags-graph status` |
| Find an old location | [Recorded moves](../_refactor/path_aliases.json) · `ags-graph find OLD_PATH` |
| Resolve a CAT_CAS input | `python -B -m _tools.lab cat-input control/path_aliases.json` accepts an optional `--sha256` pin. New Lab modules can import [resolve_input](../_lib/runtime/cat_cas.py) without editing `sys.path`. Use `CAT_CAS._lib.paths` for the existing root helpers. Keep writer destinations independent. |

## Lab launcher

From `THOUGHT/LAB` use the Lab Python environment. These examples do not
start historical writers.

```sh
python -B -m _tools.lab list
python -B -m _tools.lab check qcat2
python -B -m _tools.lab run qcat2
python -B -m _tools.lab run witness
python -B -m _tools.lab run qcat-proofs
python -B -m _tools.lab run figure
python -B -m _tools.lab run eigen-inference
ags-graph audit imports --against _tools/lab.py
```

`check` probes the tool path, declared Python packages and required Lean
version. Only `run` checks the data. It runs a fixed module in a fresh
interpreter, ignores Python environment overrides and user site packages,
and propagates errors. Use `run catos-lean --build-dir "$TMPDIR"` only with
a disk-backed Scratch allocation. See [replay scopes](../_refactor/REPLAY_GUIDE.md)
for the difference between an inventory, a measurement and a proof check.

For a new lane, add a check-only module under `_tools`, use
[`lab_root()`](../_lib/env_paths.py) for paths and import shared helpers
from `_lib`. Register a fixed [Target](../_lib/runtime/__init__.py) in
[lab.py](lab.py) after checking the entry point and its dependencies.
The [graph audit](lab_inventory.py) links each registered name to its
module. Use `ags-graph audit imports --against LANE --json` to locate
literal machine paths and changes to Python's import search path. These
are review candidates, including historical and test code.

Keep new maintenance tools and their checks here. Existing launchers, service
files and audit programs still use their original paths. The [HOLO source
list](holo_sources.sha256) restricts compatibility runs to reviewed scripts.
See [cross-project research](../_research/README.md) for experiments and
[shared code](../_lib/README.md) for importable implementations.

## Repeated Python harnesses

For short or renamed helpers use `ags-graph audit helpers --against LANE`.
It compares functions across files after removing only the declared name
from the syntax tree. Parameters, decorators, defaults and bodies must match.
It includes calls, calculations, indexing and comparisons with no minimum
length. `ags-graph audit numerics` lists candidates by numeric convention,
including variants with different bodies. Verify input layout and outputs
before reuse. `python -B -m _tools.lab run numerics` checks the pinned subset.

The on-demand Python audits read Git objects at the indexed revision and
compare bytes against the graph. Drafts are excluded. Use `--json` for
all matches and the list of changed or unreadable files. No research driver
runs during an audit. These views add no work to the background indexer.

The on-demand writer audit links literal `Path.write_text(json.dumps(...))`
destinations to tracked Lab JSON. Use `--against` with a Lab folder to narrow
the scan or omit it for the Lab. Add `--json` for all edges and skipped inputs.
It uses the displayed graph revision and checks source hashes. Drafts, dynamic
destinations and other writing APIs are outside this inventory. Each edge is
a possible write. It does not prove the branch ran or authorize a replay.

Use `ags-graph audit harnesses --limit 6` for the largest matching groups.
Add `--json` for file hashes, lines and the full list of sites. This view
uses tracked Python function signatures already in the graph. It covers
functions spanning at least 15 lines with harness-style names, including
matches within one project. Comments and spacing can differ. Imported
objects, working directories and globals can change behavior.

| Family | Decision for new work | Constraint on existing runs |
|---|---|---|
| Compass paired verifiers | Start with [paired replay](../_refactor/paired_replay.py) | The receipts pin the original verifier. The registry lists compatible lanes. |
| D07 `run_local` | Compare command arguments, timeouts, working directory and recorded output fields before sharing a runner | Preserve the sealed controllers and their timing records. |
| D07 `copy_segmented_source` | Check the source layout and destination manifest together | Matching code does not establish that the source packets are interchangeable. |
| FORMULA `to_builtin` | For new reports, test booleans, NumPy scalars, arrays and nonfinite values before extracting a common serializer | Preserve historical JSON and its digests. |

From the Lab, run `../../.venv-linux/bin/python -B -m _refactor.paired_replay`
to audit registered pairs without launching their experiment callbacks.

Never replace a pinned verifier by matching its function name. The report
groups matching syntax for review and does not execute any experiment.
