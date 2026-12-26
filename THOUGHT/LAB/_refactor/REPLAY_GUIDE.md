# Checking research dependencies and replay inputs

[Graph guide](GRAPH.md) · See [Compass replay results](COMPASS_REPLAYS.md) for the original checks.

## CatOS frontier

From the Lab, use the [read-only launcher](../_tools/catos_replay.py).
Directly running the original 4.26–4.46 writers can replace tracked results.
Several also regenerate manifests, proofs or cartridges. Four print success
before the last checks. The launcher never calls their `main()` functions.

| Command | What it checks |
|---|---|
| `python3 -B -m _tools.catos_replay` | 21 driver, JSON and proof sets against the [reviewed hashes](../_tools/catos_frontier.sha256) from `45a5bc9e9`. No live compilation or measurements. |
| `python3 -B -m _tools.catos_replay 446 --lean` | The version's own Lean source and requested axiom reports. This excludes unrelated historical bundle entries. |
| `python3 -B -m _tools.catos_replay 426 427 428 --lean --companions` | Reproduce each original rejection and independently check its companion, including every theorem type and axiom report. |
| `python3 -B -m _tools.catos_replay --measurements` | With NumPy and Lean 4.37.1, compare all 11 deterministic blocks in 443–446, excluding timing, plus the 40 named Lean reports. Add a version to select just one. |

For all 21 Lean checks, supply `--lean --build-dir "$TMPDIR"` with an
existing disk-backed Scratch allocation outside the repository. Only 438
needs build files. Its recorded Eigen Buddy import comes from Git at
`3c2481cfb`. The launcher checks the imported bytes against the receipt
and passes them to Lean on stdin. It never replaces the live module.

### CatOS verification record · 2026-12-25

With Lean 4.37.1, the **originals passed 18/21**. The three earlier receipts
recorded success under their own checks. Strict replay of those sources
still exits unsuccessfully. The [companion checker](../_tools/catos_companions/__init__.py)
verified the same statements independently, giving **21/21 versions covered**
across 179 published axiom queries. All 65 pinned inputs matched.
The separate measurement replay matched all 11 recorded blocks for
443–446 and rechecked their 40 queries, already included in the 179.

| Version | Strict original replay | Separate companion | Original theorem types matched |
|---|---|---|---|
| [426](../_tools/catos_companions/v426.json) | Failed. The even and odd determinant proofs reported native `bv_decide` dependencies. | Passed 8 published queries and checked all 19 theorems. | 10/10 |
| [427](../_tools/catos_companions/v427.json) | Failed. The even, odd and four-member family reports depended on native proofs. | Passed 7 published queries and checked all 20 theorems, including the three auxiliary mask cases. | 11/11 |
| [428](../_tools/catos_companions/v428.json) | Failed. Nine unused simp arguments and one unused binding across eight lines. | Passed 6 published queries and checked all 64 theorems after removing the unused arguments and naming the binding `_m`. | 64/64 |
| 429–446 | All 18 passed. | None required. | Original sources only. |

To repeat the combined check from the Lab, use
`python3 -B -m _tools.catos_replay --lean --companions --build-dir "$TMPDIR"`.
Omit `--companions` to reproduce the original-only result.

Each linked record pins both Lean sources, both compiler outputs and the
original theorem types. Its line edits apply in memory. The original must
compile, reproduce the exact diagnostics and fail the strict parser.
The companion must pass that parser, including additional queries for every
unreported theorem. Lean prints the full types with `pp.all` on both sides
for direct comparison. A changed diagnostic or type fails the run.

Versions 426 and 427 share a [Lean proof](../_tools/catos_companions/det4.lean.inc)
that represents all 65,536 input matrices as bits in a natural number.
`tableDet_ok` relates each bit to the original `det4`. Lean checks the
table identities with `decide +kernel`. As negative controls, replacing
the expected all-ones mask with zero in either proof failed compilation.
Restoring one unused argument in 428 also failed strict replay.

## Shared proof checks

Use the Lab Python environment without optimization. The
[proof companion](../_tools/proof_replay.py) reads pinned files in memory.
Add `--json` for the full ordered axiom lists, including wrapped lines.

| Command from the Lab | Coverage |
|---|---|
| `python3 -B -m _tools.proof_replay qcat` | Wave 1, ten live Lean reports and three exact measurement blocks in the recorded RNG order. No historical writer. |
| `python3 -B -m _tools.proof_replay qcat2` | Wave 2, its ten live reports and three independent measurement blocks with the Wave 2 seed. |
| `python3 -B -m _tools.proof_replay eigen` | Boundary Law v5. Compile Phases 29, 30 and 31 (88, 92 and 96 reports). Check the current source against Phase 31 and require every prior name and full axiom list in order. Proof scope only. |
| `python -B -m _tools.lab run eigen-history` | During edits, compile all three pinned Git blobs with the same checks. The output identifies the three commits. This leaves the working file unchecked. Run `eigen` and `witness-lean` for live verification. |
| `python -B -m _tools.lab run cw08` | The historical CW08 ID groups six v442 queries covering the fixed trajectory, restoration, basis, vector, degree-four bound and AND corollary. Check the mechanism and source hashes and compile all 12 queries. This mapping does not certify unrelated mechanism metadata. |
| `python -B -m _tools.lab run qcat-proofs` | Waves 1–11. Check 60 earlier reports, 24 declarations in Waves 7 and 8 including four helpers, then 30 named theorems. No measurement rerun. |
| `python -B -m _tools.lab run figure` | Reconstruct the Hidden Euler panel using the shared renderer and compare PNG bytes. |
| `python -B -m _tools.lab run eigen-inference` | Seven scorers and four feature extractors on synthetic inputs, including draw counts and restored tapes. |
| `ags-graph audit proofs --against QCAT_HOLO --json` | Locate personal Lean paths, local first-line parsers and assertion counts for review. |

Waves 7–11 recorded silent kernel runs. Verify silence on the original
bytes first. All five lack the FormalGen autoImplicit header. Keep that diagnostic
in the original audit. Compare every axiom report from a query-only copy in
memory with the stricter in-memory companion. Require the ten numbered
theorems and two named helpers per wave for Waves 7 and 8. Waves 9–11
require exact ordered names. Preserve Wave 9's `LAB/` prefix and Wave 11's
part 3 receipt. `ags-graph audit results --against QCAT_HOLO` checks
proof and result pins. The reported cumulative count includes work outside
this replay. Kernel checks alone cannot validate empirical measurements.

The original QCAT writers saved only the first line for 19 wrapped
reports across Waves 1–6 (2, 7, 2, 5, 3 and 0 respectively).
The companion checks those exact lines and requires the full live reports
to pass. It rejects optimized Python before executing the reviewed callbacks.
The original writer remains historical. CatOS 443–446 use the same strict
receipt comparison, with their original measurement and counter checks.

## Compass statement controls

Run `python -B -m _tools.lab run proof-guards` for the 13 historical drivers in
[the manifest](../_tools/compass_locks.json). The companion checks 57 mutations
and 72 ordered declarations across 14 proof sets. Six declarations recur
because Transfer includes Lines. Recourse supplies proof text in a sealed
record. Original scripts remain historical and can lose assertions under
Python optimization. The companion refuses optimized execution and verifies
the pinned originals without running their writers or other measurements.
Find covered drivers with `ags-graph audit locks --against CAT_CAS --json`.
The graph reports static coverage only. Run the companion for live verification.

## Witness registry

`ags-graph audit evidence --json` follows the reviewed CatOS manifest to
six local cartridge paths and ten named theorem references in seven sources.
The graph checks source hashes and declaration locations. It works without
the local models or cartridges. A citation alone says nothing about whether
the proof passes or the cartridge still exists.

Run `python -B -m _tools.witness_replay --json` with the full Git history
and local cartridges. The [registry](../_tools/witness_replay.py) reads
four pinned manifests from Git, checks the current six mounts with full
audit, and matches witness IDs, ordered codes, roots and embedded citations.
Versions 438–441 recorded 4, 5, 6 and 6 entries. The M8 root changed
between 440 and 441. The historical root is a record only. Add `--lean`
to compile the referenced sources and check v427 through its companion.

* M4's original `closed_form_m4_stella_exact` is absent. The registry retains
  that citation and checks the eight matrices against v427 in order before
  linking the even and odd results. The original strict rejection stands.
* ALT8 has a v437 cartridge citation and two v441 catalog declarations.
  Both generations remain searchable. ALT6 also links the Eigen Buddy
  cross-check in `boundary_law_v5.lean`.

## Start here

For Compass [anonymous modes](../CAT_CAS/active/birth_of_a_compass/automorphic_instruments/anonymous_modes/),
run `python3 -B -m _tools.anonymous_modes` from the Lab to check all 38
entries. Add `--run` with python-flint 0.9.0, Pillow 13.0.0, DejaVu Sans
and the FormalGen Lean toolchain to replay all 16 stages in check mode.
The sealed driver is itself pinned in `proof.sha256`. Its original
`phase.sha256` predates the diagnostic prefix in `PHASE.md`. The reader
checks the complete manifest set and the reviewed document, removes only
that prefix in memory and verifies the original digest. Both grades are
checked against their respective source versions.

For the reviewed Compass environment, run this from the Lab.

```sh
python3 -B -m _refactor.compass_compatibility
```

This checks all 19 original manifests against Git. Four must still match
exactly. For the other 15, the [December 20 review](compass_compatibility_v1.json)
pins two SHA-256 values per case. Each hashes a complete manifest serialized
as sorted, compact JSON. The first covers the historical manifest. The second
covers the live graph snapshot with the reviewed Git revision as its source.
The checker verifies the snapshot's files against that revision as well.

The Lean 4.37.1 migration adds a second check at `f992d6467`. Every live
file in each replay manifest must match the upgrade commit. The checker
then reads the seven reviewed support paths from the earlier Git revision
where present, and checks that prior snapshot against the original review.
Those paths cover compiler selection and reporting, plus the two links
added to the new measurements README in `fe50c2353`. An altered receipt,
recorded script or proof cannot qualify for this translation.

### Compass after the December 24–25 FormalGen changes

The strict migration check above still requires the December 23 dependency
set. At `236215ea1`, four cases matched directly. Fifteen resolved to
newer FormalGen tools, including seven that also used the CLI. The original
command stops at the first mismatch in `blind_refinement`.

For the newer dependency set, run this separate [history check](../_tools/compass_history.py).

```sh
python -B -m _tools.lab run compass-history
```

1. Check every live dependency against `405bac2de`, including the new
   `abc_bridge.py` and the updated `equations.py`.
2. For the 15 affected cases, reconstruct the previous tool inputs in
   memory. Check them against `554999e7e`, which introduced parallel Lean
   verification in the certifier, pipeline and CLI.
3. Reconstruct those earlier tooling files and require the original
   `f992d6467` check, the pinned compatibility review and the original
   research manifests to pass. Recheck live file hashes before reporting.

Only the named tooling changes can cross those revisions. Changes to
measurements, proof sources, declared results and receipts remain errors.
The December 25 check verified all 19 histories, including the 14 earlier
receipt-only differences in the pinned review. It introduced no new receipt
exceptions. This does not rerun the studies or establish that different
FormalGen versions produce equivalent results.

Run `python3 -B _refactor/paired_replay.py --verify-current` to check the
pinned Compass proofs with the current compiler. Adding `--replay` with
a lane name also reproduces the original receipt bytes on the historical
compiler. Both checks leave the seals unchanged.

Recorded Python inputs must match exactly. A changed evidence record must
pass the byte comparison below. Changes in shared tooling, receipt hashes
and reachable dependencies must match the reviewed snapshot. A new
difference requires investigation. Keep the original manifests and this
review intact when evaluating another revision.

The [case verifier results](COMPASS_REPLAYS.md) document the checks run for
this review. The command above checks inputs only. The strict historical
comparison below continues to report differences from the original checkout.

```sh
ags-graph replay
ags-graph replay partial_trust --json
ags-graph replay --full --json
ags-graph replay holo
```

The first command verifies the registered manifests against Git and compares
the saved paths with the checkout. It also checks the reviewed HOLO scripts.
Use a case name for one replay, or a reviewed script path for one HOLO check.
`--json` shows paths, expected and current hashes, and the reviewed commands.
`--full` rebuilds the live dependency graph in memory to catch new dependencies
and loader gaps. These commands execute no experiments. Use the strict
`replay_audit.py audit` command below when a mismatch should fail a gate.

The short report groups changed files in the same directory when they share
the same affected cases, role and status. For example, ten shared modules
across 15 cases account for 150 pin differences. Cases can appear in several
groups. The first three groups prioritize missing inputs and recorded evidence.
Use `--limit` to adjust the display. In `--json`, `difference_groups` lists
every path and affected case. `cases[].differences` retains each case's
expected and current hashes. A difference alone says nothing about the
experiment's output.

### Compass artifact inventory

Use `ags-graph audit lineage --json` to trace used cartridges without
declared input pins. Each row groups all matching JSON pointers for one
pair of files. An empty target means no unique match. The audit checks
the outer seal, both Git blobs and their indexed hashes. Duplicate targets,
drafts, self references and unknown digests stay unresolved. A content
match cannot establish how an experiment used a file. Recheck its writer
before treating the match as a dependency.

Run `ags-graph audit holo` for a summary of tracked Compass records. Add
`--json` for every indexed path, size, SHA-256, identical-content count,
declared input, graph warning and known tracked consumer linked by hash.
The graph includes working edits. Its head identifies the checkout at
indexing time. Check `ags-graph status` before relying on a recent change.

The inventory keeps input pins, content references and manifests separate.
Named `source` entries join `sources` and `runtime` when the path and digest
match. Scalar `source`, `parent` and `origin` hashes identify content only.
A matching `SHA256SUMS` entry binds a specific local filename. It cannot
identify the producer. An HFS4 or HFS5 header requires native verification.
The graph does not mount cartridges or certify their contents.
Use `python -B -m _tools.lab run native-holo --build-dir "$TMPDIR"` for
the [pin-matched native checks](../_lib/README.md) with disk-backed Scratch.

For Compass schools 58 through 61 the [prediction index](prediction_inputs.json)
stores the input fields common to each set of eight predictions. In those
writers, `source` names the reader digest and `school` names the school digest.
Every nested occurrence keeps its field path. A digest is bound to its
reviewed path even if a copy later appears elsewhere. The background scan
checks the index and file hashes. Unrecognized oversized records stay
metadata-only. Run `python -B -m _tools.lab run prediction-inputs` for the
independent check. It reads each complete record in turn, validates its
canonical seal, compares the extracted fields and checks every input file.
This checks provenance only. It does not rerun the predictions.

- **Inspect** means the graph found a warning or could not resolve a pin.
  A label such as `parent` may be a logical name. Inspect the writer before
  interpreting it as a missing file. Large records may have metadata only.
- **No indexed pins** means replay prerequisites are unknown.
- **Needs history** means at least one pin resolves to a prior revision.
- **Pins match** covers the declared inputs the graph checked. Establish
  reproducibility separately by replaying in isolation and comparing output.

Keep originals and receipts. Even identical content can have distinct
consumers. No status authorizes archival. To inspect a single record, pass
its Lab-relative path to `ags-graph map`.

### Historical HOLO scripts

The [reviewed list](../_tools/holo_sources.sha256) covers 24 CAT_CAS scripts.
Their first ancestor with a `.git` entry can be the Lab itself, duplicating
`THOUGHT/LAB` in the import path. Three scripts catch import errors and can
silently use a different implementation or disable HOLO. The diagnostic checks
the source of each listed script even if the graph has no matching import edge.

From the Lab, run the API check before considering an experiment.

```sh
../../.venv-linux/bin/python -IB _refactor/holo_replay.py --check
```

This imports the shared HOLO module and checks the requested functions.
Inspect `ags-graph replay holo --json` for absent local inputs. The check
covers known gold pairs, the Qwen directory and the local Rust extension.
An absent path makes no claim about the archive. Other environment, model
and hardware requirements still apply.

Only for a deliberate experiment run, substitute the exact Lab-relative
path in `../../.venv-linux/bin/python -IB _refactor/holo_replay.py --run PATH`.
This **executes the experiment** with its normal side effects. It uses the
current working directory. The launcher requires reviewed source bytes,
substitutes the verified checkout root for one lookup in memory and uses the
current HOLO API. Direct invocation still uses the historical lookup. Record
compatibility runs separately from historical results.

## Before changing a research implementation

Run the [replay auditor](replay_audit.py) from `THOUGHT/LAB`. Live comparisons build a
fresh graph in memory. The separate [freeze check](#checking-a-freeze)
runs during the existing Lab commit checks. The default replay
scope includes Compass, CAT_CAS tests and their reachable Python dependencies.
Both `impact` and `inspect` accept `--scope DIR` to include another Lab
directory or `--scope .` to scan the entire Lab.

```sh
bands=CAT_CAS/active/birth_of_a_compass/automorphic_instruments
python3 -B _refactor/replay_audit.py audit --mode history
python3 -B _refactor/replay_audit.py audit --mode current
python3 -B _refactor/replay_audit.py audit partial_trust --details
python3 -B _refactor/replay_audit.py impact "$bands/spectral_140_150/adjudicate.py"
python3 -B _refactor/replay_audit.py impact CAT_CAS/_lib/compass_verification.py --json
python3 -B _refactor/replay_audit.py inspect "$bands/spectral_160_170/evaluate_band.py" \
  "$bands/spectral_160_170/results.json"
```

- **Impact** accepts one or more proposed file changes. It follows reverse
  imports, loaders, evidence, proofs and saved replay inputs. It lists
  affected test files, reviewed replay commands for registered experiments
  and simple documented `--check` commands for other affected scripts.
  When a downstream receipt is affected in an unregistered experiment,
  the report also suggests documented checks for local scripts whose
  hashes that receipt records. These suggestions do not register a replay.
  Use `--json` for full directory and file lists. Review and run the selected
  checks from each experiment directory with its documented environment.
  The auditor never executes the suggested commands. Runtime choices and
  external dependencies can escape this analysis.
- **Inspect** compares the Python files reachable from an entry point with
  the hashes reachable from the supplied original JSON records. A missing
  hash returns status 1, even when a supplemental manifest exists.

## Reading the audit

`audit` runs both checks against the [saved manifests](replay_manifests/).
Supply a case name to check one manifest. Add `--details` for each case's
paths. A clean comparison exits 0. A discrepancy in either selected check
exits 1. The auditor never changes a baseline or executes a replay.

| Mode | Question | What to do with a difference |
|---|---|---|
| `--mode history` | Do the registered case and saved SHA-256 values agree with the original Git blobs? | Inspect the pinned revision and record. Preserve the original manifest. |
| `--mode current` | Do the live bytes and reachable files still match the saved manifest? | Inspect the changed paths, additions, missing inputs or unresolved loaders. Run the relevant experiment checks before making a behavioral claim. |

### Reading evidence changes

For a changed JSON record, `receipt hashes only` lists the exact fields
that changed. The auditor checks the original Git blob against the saved
digest and the local file against the live scan. It then substitutes only
recognized certification and receipt digests and compares every remaining
byte. A difference still exits 1. The label does not validate a new seal.

For `inspect evidence`, review the full diff against the registered revision.
For `unclassified` or `unverified comparison`, check that both inputs are
available and stable. Keep original manifests intact.

### Audit on 2026-12-20

All 1,719 historical pins across 19 cases verified. Four cases matched the
live checkout. The other 15 had source or coverage differences. Fourteen
JSON records across seven cases differed only in receipt hashes. These
were commitment distance, challenge memory, timing inquiry, rule recall,
adaptive memory, online map and strategy audit. The recorded measurements
were unchanged. No experiments were rerun.

### Audit on 2026-12-13

All 1,719 saved hashes across 19 manifests matched their original Git
revisions. Four also matched the checkout at the time of the check
(`coherent_substitution`, `spectral_150_160`, `spectral_160_170` and
`partial_trust`). Across the other 15, 11 distinct FormalGen files had
changed. The scan also reached nine additional FormalGen modules and
[HOLO's receipt loader](../EIGEN_HOLO/holo/weights/lib/holo_receipt.py).
These are differences in inputs and coverage. The comparison says nothing
about whether outputs would change. It did not rerun the experiments.

The later check on the same date also found differences in
[`CAT_CAS/_lib/paths.py`](../CAT_CAS/_lib/paths.py) across six cases. Across
all 19, the 12 distinct changed paths account for 156 supplemental comparisons
and seven support comparisons. All originally recorded hashes still matched.

## Registered baselines

| Replay | Original Python hashes | Supplemental Python hashes | Git revision |
|---|---:|---:|---|
| spectral_150_160 | 27 | 6 | `60adbe7b` |
| spectral_160_170 | 32 | 6 | `f9506363` |
| strategy_audit | 55 | 13 | `557a52e5` |
| partial_trust | 52 | 0 | `4bfc93e7` |
| online_map | 61 | 17 | `13629755` |
| adaptive_memory | 67 | 19 | `94ee5372` |
| rule_recall | 68 | 19 | `050c51f4` |
| challenge_memory | 71 | 20 | `e385ff17` |
| timing_inquiry | 75 | 20 | `5a18eea5` |
| commitment_distance | 83 | 21 | `993fa12c` |
| radical_readout | 3 | 13 | `cb76c808` |
| selective_resolution | 7 | 14 | `158c08e3` |
| coherent_substitution | 10 | 1 | `098f898e` |
| intervention_calibration | 13 | 13 | `f13b9233` |
| shared_world | 15 | 13 | `39e24811` |
| new_measurements | 10 | 13 | `c48b8c6c` |
| blind_refinement | 23 | 13 | `1aff795d` |
| calibration_drift | 25 | 13 | `aef06299` |
| moving_reference | 30 | 13 | `eb422218` |

The two spectral cases share the same six supplemental files. The strategy
case follows the shared verifier through FormalGen and its receipt loader.
Each manifest also covers the linked records and specified support files.
The graph keeps these later checks as `replay_pin` edges, separate from the
original `hash_ref` links. A supplemental hash establishes which bytes were
in Git at that revision. It cannot establish which code ran historically.

For a new replay, register its entry, evidence roots, full Git revision,
support files and reviewed checks in `CASES`. List separate numerical drivers
in `drivers` when the verifier does not import them. The audit follows the
imports of each driver. Run `snapshot CASE` to print
a candidate manifest after Git verification. Save a reviewed new baseline
under `_refactor/replay_manifests/` and run `audit`. Preserve earlier baselines
when an experiment changes.

### Checking a freeze

The Lab gate runs [compass_freeze](compass_freeze.py) for staged changes.
For each new or modified Compass JSON record, it follows declared file
references recursively and compares their SHA-256 values with the actual
Git index blobs. Staging the dependency and the record together works.
A missing file, symlink, conflicting pin or digest mismatch fails the
check. Unrelated working edits stay outside the comparison.

Run from `THOUGHT/LAB` to check staged records or inspect a historical tree.

```sh
python3 -B -m _refactor.compass_freeze --staged
tape=CAT_CAS/active/birth_of_a_compass/adaptive_memory/train_tape.json
python3 -B -m _refactor.compass_freeze --revision e4e31584 "$tape"
python3 -B -m _refactor.compass_freeze --revision a31f45fb "$tape"
```

The first historical check should fail. The training tape already named
the next version of `compass_replay.py`. The following commit contains all
73 pinned inputs. Both commands read Git objects without changing checkouts.

The [shared reader](../CAT_CAS/_lib/compass_measurements.py) understands
path maps in `sources`, `hashes` and `sha256`, and explicit aliases for older
records. Add a mapping and a test for a new symbolic file field. Aggregate
digests such as forecast commitments require a replay. Records without
recognized file links are skipped. Possible unpinned Python imports with
local changes produce warnings. Dynamic imports can escape this check.

### Which FormalGen version matches a Compass record?

From the Lab run `python -B -m _refactor.compass_auditors --detail`.
It reads committed Compass JSON from one HEAD and lists the file, pin count
and matching FormalGen change commits from local history. Each candidate
matches all recognized Python pins together, including nested snapshots.
An auditor-only match leaves the surrounding package uncertain. A missing
match can also mean local Git history is incomplete. No study runs here.

For Asking for Help, Anonymous Memory and Steering Inquiry, run
`bash _refactor/replay_compass_proofs.sh` with managed AGS_LAB_SCRATCH,
Bubblewrap and Lean 4.35.0. The runner checks the three proof records against
the reviewed revision before mounting its verified module blobs read-only.
Other matches do not authorize execution or establish reproducibility.

### Archived catalytic-register proofs

Use [the B09 rebuild](rebuild_archived_lean.py) from the Lab root with the
4.37.1 release of Lean on PATH and an empty managed receipts directory.
All 30 packages use that pin. N8-B is a standalone source. The command
reads Git's source inventory and each project's Lean options, then compiles
every module in dependency order into its own project's ignored Lake build
directory. The script runs one compiler at a time. Large N10 and
N11 proofs use one worker. Only the last four small T1 files allow four
workers inside Lean. Their imports still require sequential compilation.
Allow several hours for a fresh build on a desktop.

```sh
python3 -B _refactor/rebuild_archived_lean.py "$RECEIPTS"
```

A fresh run ignores prior objects. To continue a trusted run after an
interruption, pass the same directory and add `--resume`. Reuse requires
a matching compiler, options, source hash, direct dependency hashes and
object hash. All 30 axiom audits run again. Compare the generated
[receipt](archived_lean_437.json) with Git before accepting a migration.
Only `--record` skips that final comparison. It still enforces the inventory,
audit counts and axiom allowlist.

The 273 files include entry points, proof modules and audits. The 95 missing
from the first migration pass were 13 in N10 tame discovery and 82 in N11
universal commutative. N20's `WormholeReplay.lean` needed `dsimp only` to
expose the expression for `split`. The proposition is unchanged.

Of 2,412 named checks, 2,338 have an archived 4.35.0 report across 26
packages. The other 74 have no matching historical text report. Of the
comparable checks, 1,083 kept their axiom sets, 1,248 added
`Classical.choice` and seven added it while dropping `Quot.sound`.
The receipt lists the changes by name. Only `propext`, `Classical.choice`
and `Quot.sound` are allowed. To reproduce one source of differences,
run the same input with each compiler.

```lean
theorem omegaProbe (x y : Nat) (h : x < y) : x + 1 ≤ y := by omega
theorem exactProbe (x y : Nat) (h : x < y) : x + 1 ≤ y := h
#print axioms omegaProbe
#print axioms exactProbe
```

In 4.37.1 the tactic proof adds choice. The direct proof uses no axioms
in either version. This control does not attribute every change to that
tactic. Original evidence files, generator snapshots and leanchecker
receipts describe their historical runs. The new receipt records direct
Lean compilation and the named axiom reports. It does not certify an
independent checker replay, the experimental claims or the external
abc/RH development.

### External abc and Riemann proofs

The [external replay](abc_rh_437/README.md) builds both theorem modules
and their project dependencies on Lean and Mathlib 4.37.1. It checks
the [independently stated targets](abc_rh_437/Locked.lean), rejects two
altered applications and rechecks the selected proofs with con-ron in
verified mode. See the [research report](abc_rh_437/Arithmetic_geometry_and_catalysis.md)
for what the shared proof paths establish and the limits for catalysis.

### Lab-wide path review

Run `python -B -m _refactor.path_audit --detail` from the Lab. It reads
tracked regular Python files at one commit in batches without importing
the studies. Counts are files per category and can overlap. The shadow
check and reviewed HOLO route list describe the current checkout.

- `git-marker` flags upward searches that can mistake an empty Lab
  `.git` mount for the checkout. `git-marker-holo` has an exact path and
  digest in the HOLO list. Confirm with `python -B _refactor/holo_replay.py --check`.
  In detail mode, `Recorded source SHA-256` lists flagged files whose
  exact bytes appear in a tracked checksum list or a manifest, freeze or
  binding JSON at the same revision. These files still count as warnings.
  A match calls for source review. An absent match never authorizes edits.
- `lab-depth` and `repo-depth` flag top-level assignments with a different
  root than their names suggest. Some projects deliberately use local
  roots. Trace the consumers before changing anything.
- `host-literal` includes examples and fixtures. `unparsed` indicates a
  candidate the static reader could not inspect. Dynamic paths and other
  languages are outside this scan.

For new code, use `_lib.env_paths.lab_root()` for Lab paths and
`_lib.env_paths.repo_root()` for the checkout. For replay inputs use
`local_paths.local_path(root, relative)` with an absolute, resolved root.
Use `require_file=False` only to describe a path that may be absent.
Keep pinned sources intact and put compatibility handling in the reader.

### Phase 6 Gate A source custody

Run `python -B -m _refactor.phase6_paths` from the Lab. It resolves both
original bundle manifests through the CAT_CAS directory aliases, reads each
recorded Git blob and checks length and SHA-256 before comparing local bytes.
`historical-only` means the recorded bytes survive in Git and differ from the
current source. Use this route for the pinned hardware adapter. Its historical
root lookup can stop at the Lab's empty Git mount.

This check cannot establish historical ancestry, reproduce a deployment,
or grant authority. The original commit IDs and source paths remain in the
receipts. Keep execution checks separate and fail closed on unavailable history.

## D07 offline replay

From the Lab, run `python3 -B -m pytest -q _refactor/test_d07_paths.py`.
The pair-design reader and gain audit skip the empty Lab Git marker.
The gain audit now reads the retained OrbitState evidence under
`CAT_CAS/dormant_gold/d07_pmu_carrier_tomography/orbit_coupling/runs/`.

The test checks both adjudication digests independently and compares the
self-test exactly. The original report records a Windows location. On Linux
two residuals for replicate 1's Z_d vector differed by up to four floating-point
steps. Only those two fields have that allowance. The comparison leaves
the historical JSON files untouched.

### D14 firmware archive

Run `python -B -m _refactor.firmware_archive "$AGS_ARCHIVE"` with
`AGS_ARCHIVE` pointing to the private 01_AGS_ARCHIVE directory. This reads
two members of the December 4 full ZIP and prints the five citation locations.
The BIOS matches the original inventory SHA-256. The probe log moved under
`local_logs/`. Its board model and P0 through P2 values agree with the inventory.
The log digest pins the copy found during this review. No original log digest
was available to establish byte identity. Keep both artifacts private.

### D02 audio evidence

Run `python -B -m _refactor.audio_custody` from the Lab with full Git history.
Add `--archive-root "$AGS_ARCHIVE"` to compare against the December 4 ZIP.
The checker reads five files, verifies their exact bytes against commit
`290f89a0d`, checks the seal, contract and report digests, compares recorded
engine fingerprints and reconstructs the ordered input digest for 472 cases.
It does not import the experiment or repeat the measurements.

On December 20, 2026 we recovered the original scope start `3ea54416d`,
seal [6e9112f78](https://github.com/Reneromero08/agent-governance-system/commit/6e9112f78ef5b18dfa4ed8c646b80202a68a2d4b)
and [final commit ca9c90490](https://github.com/Reneromero08/agent-governance-system/commit/ca9c90490c169692690bb29c5713f84bcba08ed4)
from GitHub. The seal contains the raw results. Its direct child introduces
the adjudicator. All 24 final paths are inside the package and match the Lab.

The private bundle is in `01_FULL_REPO_BACKUPS/2026-12-20_D02_audio_history`
under the archive root. It includes complete ancestry for the original and
consolidated versions. See the [checksum receipt](../_archive/2026-12-20_d02_audio_history.sha256).
Use the batch manifest to unpack into an empty managed Scratch object
directory without changing branches or the shared Git store. Then run

```sh
python -B -m _refactor.audio_custody --archive-root "$AGS_ARCHIVE" --history-objects "$OBJECTS"
```

The archive option verifies the ZIP and bundle checksums. Only supplying
the recovered objects checks ancestry, order, changed paths and package
bytes. The `cited_objects` field describes the regular checkout, where
those commits can remain missing. An offline record check alone makes
no independent chronology claim.

### Root search impact

`python -B -m _refactor.path_audit --detail` retains every marker warning.
The [review table](root_reviews.tsv) adds a consequence only when both
path and SHA-256 match. A changed or unknown file returns to `unreviewed`.

| Label | Consequence |
|---|---|
| unused-value | No internal read of REPO. The search can still fail in an export without any Git marker. |
| archive-default | Archived orchestrator constructs obsolete report paths. |
| offline-inventory | Gate A has a read-only source check. It does not validate hardware execution. |
| git-context | D02 Git status or revision queries depend on checkout discovery. |
| child-cwd | D02 package checks pass the selected directory to subprocesses. |
| evidence-path | D02 verifier or D11 finalizer builds Git object paths or writes a relative evidence location. |
| unreviewed | No exact impact review. The original warning remains actionable. |

For D02 use the read-only custody check above. Preserve the original
verification reports and avoid regenerating them to test path changes.
