# The AGS knowledge graph

“The knowledge graph” means the whole AGS repository. FormalGen is one
project inside it. Use the installed command from any directory.

```sh
ags-graph status
ags-graph overview
ags-graph research Q34
ags-graph discover CAT_CAS/active/birth_of_a_compass/joint_sampling --against EIGEN_HOLO
ags-graph trace _lib/env_paths.py
ags-graph calls resolve_path --limit 2
ags-graph find "subspace overlap"
ags-graph docs "replay manifest"
ags-graph vault "phase transfer"
ags-graph discover CAT_CAS/active/birth_of_a_compass --no-vault
ags-graph discover CAT_CAS/active/birth_of_a_compass --include-reviewed
ags-graph trace NAVIGATION/CORTEX/README.md --vault --kind vault_path
```

For a known project, experiment, Formula question or moved path, try
`ags-graph find cat_chat`, `ags-graph find autonomous_trust`,
`ags-graph find Q34` or `ags-graph find EIGEN_ALIGNMENT/lib/handshake.py`.
Exact matches use the [Lab index](../LAB_INDEX.md) projects, active READMEs,
[question index](../FORMULA/active/v2_3/INDEX.md) and [path map](path_aliases.json).
Other queries use the existing search engines.

`overview` ranks shared files by distinct consumers
in other areas. `trace` follows incoming dependencies or, with `--out`, inputs.
`discover` proposes research transfers and duplicate implementations. Omit
`--against` to search all eligible projects. Open research discovery joins
the selected CAT_CAS notes in memory. One relevant note can take one of
three places. A one-result request keeps the repository lead if available.
Use `--no-vault` for the repository alone or `--against vault` to focus
on notes. An unavailable vault leaves automatic searches usable with a
warning. Explicit vault requests fail closed. Trace stays opt-in with
`--vault`. Check evidence in the source before making changes. Results
default to three, capped at ten and 550 characters each. Only the small
[agent skill](ags-knowledge-graph/SKILL.md) advertises this in new sessions.
No graph dumps, injected reports, startup prompts, or global MCP tools.

The live command hides uncertain call and test matches from rankings and
traversal. Add `--include-ambiguous` to `calls` or `trace` to inspect them.
Test links require a resolved call between the same two symbols. Suffix
matches alone are uncertain. Python import matches to INI, JSON, C and Rust
source files are discarded. Separate file references remain available.
Python inheritance links are checked against the matching source hash,
class line and imported base. A library base such as `torch.nn.Module`
cannot establish a dependency on a repository class named `Module`.
This check does not execute imports or resolve arbitrary runtime bindings.

## Research map and memory

Start with one question, topic or Lab path. The default is three pointers.
The short answer combines the current FORMULA status where applicable, a
related experiment, prior findings and an optional hypothesis. For example,
Q34 remains open even when a Compass experiment lists Q34 as a target.
The [generated ledger](../FORMULA/active/v2_3/INDEX.md) owns that status.

```sh
ags-graph research
ags-graph research Q31
ags-graph research "Q34 geometry" --kind target
ags-graph research "joint sampling" --kind memory
ags-graph research "birth of a distinction" --kind memory
ags-graph research "FORMULA quantization" --kind memory
ags-graph research "turbo swarm" --kind reuse
ags-graph research "likelihood pooling" --kind reuse
ags-graph research Q34 --kind reuse
ags-graph research Q31 --kind lead --no-vault
ags-graph research Q34 --against vault --limit 1
```

The live scanner records explicit `CORE_TARGET:` declarations in the first
60 lines (up to 8 KiB) of eligible Lab sources. A tracked folder contributes
one pointer per question. Under Compass, group nested work by direct child.
The parent protocol does not count as another child. The first route can
be selected in [research memory](research_memory.json) only while that folder
still declares the target. Narrow broad queries with words from a path or
target. These associations stay separate from dependency edges.

**Memory** combines curated findings with a matching [board](../HORMIGUA_MESSAGE_BOARD.md)
headline. Every finding points to a tracked paragraph. New paragraphs above it
can shift the line number. Changed evidence prompts a recheck, and missing
sources are skipped. `--kind reuse` selects findings with a current code path.
These modes and `--kind target` work without the vault. A hypothesis is a
proposed comparison. For a numbered question, `--kind lead` looks across the
declaring Compass folders and filters out sources outside them. The default
query looks near the first route. The selected vault stays in memory only.

Search by project for known limitations or by method for a transfer.
For example, check how remapping controls affected transfer in Birth of a
Distinction. For a new ledger, compare the round-trip tests shared by Turbo
Swarm and Feral Resident. A reuse link points to code to inspect. Only
reviewed replays carry a replay label. Keep FORMULA v2_3 verdict
calculations independent as required by the [Prime Rule](../FORMULA/FORMULA_MAP.md).

**Recording a check.** Keep the original run and verdict intact. Record
the question numbers, search terms, qualified finding, Lab-relative source
and optional reusable implementation in [research_memory.json](research_memory.json).
Use `research.paragraphs(text)` to get a paragraph's normalized SHA-256 and
line number. For a reviewed transfer, link `review` to a repository-relative
endpoint in [reviewed_connections.json](reviewed_connections.json). Pin the
replay, inputs and endpoints. Avoid claiming a replay from a board post.

Discovery checks both directions. Changed inputs, replay code or endpoints
reopen the pair by default. One explicit exception covers the standalone HOLO
Walsh transform. Its reviewed function body, signature and imports are checked
independently of unrelated model paths. Ambiguous bindings invalidate the
exception. This checks method reuse only. It says nothing about the rest of
the model. Use `--include-reviewed` to revisit a completed transfer.

## Local live installation

The user service `ags-graph.service` polls for changes about every 20 seconds
while the user manager runs and the drive is mounted. It resumes after login.
The graph covers tracked files and Git-visible drafts across the checkout.
It skips ignored output, symlinks, submodule contents and the protected root
instruction file. Gitlinks are recorded separately. It fingerprints regular
files, updates changed files and dependents, and reconciles the whole graph
every six hours if needed. Newly added Python modules also trigger checks of
unchanged files with matching qualified imports. The usual resolver verifies
those candidates. Other new cross-folder references can wait for full
reconciliation. A failed scan keeps the last published
snapshot. A changed file may be temporarily unavailable for queries.

The `ags-graph-index@semantic.timer` and `@docs.timer` units check every two
minutes after completion. `@calls.timer` checks every ten minutes. Unchanged
generations skip the expensive step. Semble searches supported code and
text types. XERJ searches Markdown titles and the first 3,000 bytes per
document, embedding up to 512 characters. Restricted callers fall back to
SQLite text search. Codebase Memory contributes symbol calls and verified
file links. Its freshness key follows source hashes,
ignore rules and mounted Gitlink paths. A commit alone, a Markdown edit or a
new JSON result does not trigger a calls rebuild. The full graph, Semble and
XERJ keep their own inputs.

Only the native calls worker overlays its read-only view of the root
`.gitignore` with additional exclusions for `.md`, `.json` and `.jsonl`.
This avoids interpreting result keys as calls. Native symbol counts and
native document references can decrease. Use the AGS file graph for report
links, evidence, configuration files, mechanisms and replay hashes. The
checkout and its Git rules stay unchanged.

In Compass and FormalGen the worker fixes the list of Python and Lean
filenames at the start of a scan. Agents can add new programs during the
scan. The file graph sees them on its usual poll and the next calls pass
picks them up. Edits to existing inputs still invalidate an in-flight scan.
This uses private ignore rules, with the original checkout rules taking
precedence. No source files are copied. Pattern-sensitive names disable
this optimization for that pass.

When Codebase Memory preserves a previous publication, the worker checks for
two matching source snapshots 25 seconds apart, for up to 100 seconds. It
retries once with fresh inputs, then yields to the timer. Only a successful
publication advances the calls generation. Results still require matching
source hashes. Absence of an edge cannot prove a file is unused.

Private engine data and models live in `~/.local/share/ags-graph` on disk
outside Git. Codebase Memory and XERJ run in private network namespaces.
Semble loads local models offline. The prepared dependencies on this host
are Codebase Memory 0.13.0, Semble 0.9.0 with Blink and Shimmer, XERJ
1.0.0-rc.106 with MiniLM, Bubblewrap, system Python and uv Python 3.12.
The installer configures existing engines and performs no downloads.

Worker files are hash-pinned at service start. After reviewing changes to
the workers, run `/usr/bin/python3 -IB _refactor/install_graph.py --renew`
from the Lab to refresh the pins. After renewal, let the calls timer run or
start it with `systemctl --user start ags-graph-index@calls.service`. The first
filtered run can take as long as a full index and uses Codebase Memory's
existing publication path. Inspect health with `ags-graph status`,
`systemctl --user list-timers 'ags-graph*'` and
`journalctl --user -u 'ags-graph*' -n 20`. To pause without removing data,
stop the three timers and the file watcher with
`systemctl --user stop 'ags-graph-index@*.timer' ags-graph.service`.

## Manual snapshots

**Looking for an idea from another project?** Start with
[cross-project discovery](CONNECTIONS.md). Run
`python3 -B _refactor/repo_graph.py discover "$GRAPH" CAT_CAS/active/birth_of_a_compass/fault_depth`
for up to three leads. Set `AGS_DISCOVERY_GRAPH="$GRAPH"` on a single-file
impact command to surface one lead alongside its dependencies.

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
Manual builds are independent of the user service. Keep both databases out of Git.

## Follow a result between AGS and Obsidian

Use the Lab Python environment with PyYAML installed. The optional overlay
reads the current CAT_CAS index and eligible Markdown in Core, Architecture
and Roadmap under `~/Documents/Shizzle/AGI/AGS/CAT_CAS`. It excludes chats,
archives, raw and protected notes, linked files and files over 128 KiB.
Each query joins notes to a temporary in-memory database. The on-disk graph
and ordinary status and overview queries stay unchanged. Direct link totals
count distinct note and file pairs. Both repo and Lab paths in inline code
support suffixes such as `:20`, `:9,71-77` or `:L3-L7`. A resolved file does
not certify that an old line number or scientific claim is still current.

```sh
python3 -B _refactor/repo_graph.py vault "$GRAPH" "phase transfer"
python3 -B _refactor/repo_graph.py trace "$GRAPH" \
  THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/phase_transfer/README.md --vault --kind vault_cites
python3 -B _refactor/repo_graph.py discover "$GRAPH" vault --vault \
  --against CAT_CAS/active/birth_of_a_compass --limit 2
```

The `vault` command without a search term reports local file citations outside
the tracked snapshot. Rebuild the graph after new AGS commits before repairing
a link. Follow `wiki` for resolved Obsidian links, `vault_cites` for local file
URLs and `vault_path` for exact paths in backticks. Treat discovery matches
as hypotheses. Confirm any scientific claim in the cited experiment.

Run `python3 -B _refactor/vault_results.py` to preview page status. Add
`--write` to refresh only `Architecture/Live Repo/Lab Results.md`. It lists
up to twelve recent reports from local AGS main and checks the reviewed
Compass source revisions. Hand edits to that page stop regeneration. Review
changed evidence before updating a research card or its pinned revisions.
The installed `ags-graph-vault.path` watches local main ref changes. Its
one-shot user service checks the worker pins and refreshes only the existing,
tracked Lab Results page. It stops on a staged page, a broken checksum or a
protected or linked target. Handwritten research cards stay untouched.
The private backup watcher handles saves. This trigger never stages files or
creates commits. Use the vault's index hooks when committing the page.
Inspect with `journalctl --user -u ags-graph-vault.service -n 5`.

### Separate private backup

The Shizzle save watcher uses the full vault, including chats, archives and
attachments. Its [file selection](shizzle_source.py) skips protected material,
symlinks, Git internals, workspace state and common temporary files. Inspect
the user service `cat-cas-vault-backup.service` and its journal for the latest
verification, retries and held files. Its name predates the expanded scope.
The service requires the Lab drive at startup and pins both backup scripts by
SHA-256. Review and renew those pins after editing the scripts.

The [backup client](vault_backup.py) verifies the private repository ID and
Git blob hashes. It stores file contents as regular files. Local deletions
and renames keep the old paths on GitHub. A separate remote edit pauses
updates. Restore selected files from a verified snapshot and recheck permissions
before enabling any hooks. The local vault's Git history stays local.

## Reading an answer

- `impact.py` checks current Lab Python imports and a subset of dynamic file loads.
  The loader scan handles single assignments in top-level functions and
  literal `Path.with_name` siblings. It skips calls to locally defined
  `run_path` functions. The benchmark follows the correction tape writer and
  the V2 loader to [holo_receipt.py](../EIGEN_HOLO/holo/weights/lib/holo_receipt.py).
  The optional `impact.py` arguments `--db "$CBM" --calls NAME` follow indexed calls, marking ambiguous
  names with `?`.
- Both import queries simulate standalone scripts in source order. They follow
  simple top-level `sys.path.insert` and `append` calls, including path constants
  exported by imported helpers. A sibling caller can supply a missing search
  path when the resolved callers agree. These edges remain `inferred`.
  The simulation follows up to 64 modules per entry point. Environment settings,
  conditional changes and arbitrary Python code can alter runtime resolution.
- `repo_graph.py trace` accepts repository-relative paths. The default shows up
  to five incoming paths. Use `--out` to follow outgoing links, `--kind` to
  restrict the relationship and `--to` for a specific destination. Each step
  points from consumer to dependency. Line numbers belong to the consumer.
- `explicit` means a declaration or a resolvable reference in source.
  `sha256` means a recorded digest matched local bytes. `recorded` points
  to the repository's alias or archive records. External archives are not
  reverified. `inferred`, `indexed` and `ambiguous` are leads to inspect.
  An import, test link or theorem citation alone cannot establish execution,
  test success or proof validity.
- `check` compares current content hashes, tracked status and submodule pins.
  Run it before making cleanup decisions. Trace checks returned files, but a
  snapshot can miss new consumers. Rebuild after changes. Never infer that
  zero matches authorize deletion.

## Before changing a research implementation

Run the [replay auditor](replay_audit.py) from `THOUGHT/LAB`. It builds a
fresh graph in memory on demand. The separate [freeze check](#checking-a-freeze)
runs during the existing Lab commit checks. The default replay
scope includes Compass, CAT_CAS tests and their reachable Python dependencies.
Both `impact` and `inspect` accept `--scope DIR` to include another Lab
directory or `--scope .` to scan the entire Lab.

```sh
bands=CAT_CAS/active/birth_of_a_compass/automorphic_instruments
python3 -B _refactor/replay_audit.py audit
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
- **Audit** compares live coverage with [saved manifests](replay_manifests/)
  and checks each file against the Git blob at the result-producing revision.
  Missing files, changed bytes, changed coverage or an unresolved loader in
  the replay cause failure. The command returns 0 on success and 1 on drift.
  An optional case name selects a single manifest.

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

### Partial Trust replay · 2026-12-12

The original [scorer](../CAT_CAS/active/birth_of_a_compass/partial_trust/trust.py)
imports `surfaces.py`, which imports the previous experiment's generator.
The chain also makes bare imports such as `beliefs` depend on startup order.
The [independent command](../CAT_CAS/tools/replay_partial_trust.py) reads
the locked source list from `tape.json` and imports only the experiment's
pure scoring functions. The 52 historical Python dependencies stay pinned.
Changes to the shared implementation select a comparison with that baseline.

```sh
python3 -B -m CAT_CAS.tools.replay_partial_trust
python3 -B _refactor/replay_audit.py audit partial_trust
python3 -B -m pytest -p no:cacheprovider -q CAT_CAS/tests/test_compass_replay.py
```

At `65eb7403`, three runs of each scorer in fresh Python processes with one BLAS thread
gave the following local medians. Elapsed time includes imports, scoring
and output comparisons. Lab file counts come from loaded Python modules.

| Scorer | Loaded Lab files | Directories | Elapsed | CPU |
|---|---:|---:|---:|---:|
| Original `trust.replay(write=False)` | 52 | 18 | 11.077 s | 10.794 s |
| Isolated `replay_partial_trust.check()` | 6 | 3 | 7.867 s | 7.755 s |

The isolated replay left the module search path unchanged. Its 2,560
forecast rows (1,396,524 bytes) and report (144,271 bytes) matched the
committed files byte for byte. Timing varies with host load.

The [tests](../CAT_CAS/tests/test_compass_replay.py) also replay 20,480 paid
decisions from the earlier Prior Revision journal. They reuse recorded inputs
and truth labels, reconstruct purchases and posterior summaries, and compare
the serialized journal with the original. Regenerating physical measurements
remains a separate experiment operation.

### Online Map replay · 2026-12-12

The [isolated replay](../CAT_CAS/tools/replay_online_map.py) reads the sealed
sensor journal and uses the shared predictor. It imports no experiment
scripts. Each arm sees the current public panel and its own past observations.
The replay hashes all five forecasts before revealing the first purchased
answer. The [tests](../CAT_CAS/tests/test_replay_online_map.py) check this
order, coupled answers, rounding, window boundaries and evidence drift.

```sh
python3 -B -m CAT_CAS.tools.replay_online_map
python3 -B _refactor/replay_audit.py audit online_map
python3 -B _refactor/replay_audit.py impact CAT_CAS/_lib/compass_replay.py
```

The replay reproduced 12,800 choices over 32 streams. Both journals and
the report matched byte for byte. The [manifest](replay_manifests/online_map.json)
covers the full historical verifier, including both evidence receipts,
all 25 experiment files and the FormalGen CLI and Lean version pin.
Changes to the shared replay library select both Online Map and Partial Trust.
The new driver stays outside the historical manifest.

Local medians at `a31f45fb` from three runs per scorer in fresh Python 3.14 processes
with NumPy 2.3.5 and one BLAS thread include imports and output checks.
The original scorer checks the decisions and report. The isolated command
also checks the redacted journal and blind forecast digest. The timings
exclude measurement generation and Lean verification.

| Scorer | Loaded Lab files | Directories | Elapsed | CPU |
|---|---:|---:|---:|---:|
| Original `online.replay(write=False)` | 54 | 19 | 4.670 s | 4.417 s |
| Isolated `replay_online_map.check()` | 5 | 2 | 4.324 s | 4.088 s |

### Adaptive Memory replay · 2026-12-12

The [isolated replay](../CAT_CAS/tools/replay_adaptive_memory.py) issues
12,800 decisions using the frozen policy and the paid journal. It verifies
the public commitment and action log before opening hidden faces. It then
reconstructs the paid observations for both splits and scores 22 methods.
The action log and report matched `94ee5372` byte for byte. The negative
recovery result is intentional. The policy won 16 of 32 early comparisons
against the parent, below the required 20.

```sh
python3 -B -m CAT_CAS.tools.replay_adaptive_memory
python3 -B _refactor/replay_audit.py audit adaptive_memory
python3 -B _refactor/replay_audit.py impact CAT_CAS/_lib/compass_measurements.py
```

Local medians from three fresh runs per scorer with Python 3.14, NumPy
2.3.5 and one BLAS thread include imports and output checks. Training,
measurement generation and Lean verification ran separately.

| Scorer | Loaded Lab files | Directories | Elapsed | CPU |
|---|---:|---:|---:|---:|
| Original `forget.replay(write=False)` | 60 | 21 | 3.849 s | 3.570 s |
| Isolated `replay_adaptive_memory.check()` | 7 | 2 | 2.871 s | 2.769 s |

The [manifest](replay_manifests/adaptive_memory.json) checks 127 files,
including all 33 experiment files. Changes to the measurement reader select
all four isolated replays. Changes to [map arithmetic](../CAT_CAS/_lib/compass_map.py)
select Online Map, Adaptive Memory and Rule Recall.

### Rule Recall replay · 2026-12-12

The graph traces the [isolated scorer](../CAT_CAS/tools/replay_rule_recall.py)
to 10 Python files in two directories, including the entry point. The
[original scorer](../CAT_CAS/active/birth_of_a_compass/rule_recall/recall.py)
reaches 62 across 22 directories. The [manifest](replay_manifests/rule_recall.json)
checks 131 files against `050c51f4`, including all 28 Rule Recall files.

```sh
python3 -B -m CAT_CAS.tools.check_compass_generation rule_recall
python3 -B -m CAT_CAS.tools.replay_rule_recall
python3 -B _refactor/replay_audit.py audit rule_recall
python3 -B _refactor/replay_audit.py impact CAT_CAS/_lib/compass_recall.py
```

Four independent observers each issue seven forecasts per panel after
warmup. The replay checks the commitment over 143,360 forecasts and the
action log before opening the raw journal. It then reconstructs paid views,
filters compatible rules after each purchase and recomputes all 109 score
groups. Actions and the report match byte for byte. Strict early recall
succeeded in 58 of 64 streams. On shuffled panels, false recall occurred
on 90 of 1,922 forecasts across 42 of 64 streams.

### Active question audits

The [independent query audit](../CAT_CAS/tools/audit_compass_queries.py)
reconstructs decisions from public panels and previously purchased answers.
It checks two 16-site probability vectors per decision, the recall forecast
and the live forecast. It then checks the raw measurements and reproduces
both experiments' score reports and audit receipts byte for byte.

| Frozen experiment | Decisions | Probability vectors | Score groups | Files checked against Git |
|---|---:|---:|---:|---:|
| [Challenge Memory](replay_manifests/challenge_memory.json) | 81,920 | 163,840 | 52 | 147 |
| [Timing Inquiry](replay_manifests/timing_inquiry.json) | 163,840 | 327,680 | 48 | 162 |

Both historical audits import seven names from Rule Recall's `reconstruct.py`.
That import accounts for the same 62 reachable Python files in each audit.
The shared path has three explicit Python files. Fresh imports load five
Lab files including package initialization, across two directories. The
original audits load 74 and 77 Lab files across 23 and 24 directories.
The historical verifiers and Lean checks remain separate.

```sh
python3 -B -m CAT_CAS.tools.audit_compass_queries
python3 -B _refactor/replay_audit.py impact CAT_CAS/_lib/compass_query_audit.py
python3 -B _refactor/replay_audit.py audit challenge_memory
python3 -B _refactor/replay_audit.py audit timing_inquiry
python3 -B -m pytest -p no:cacheprovider -q CAT_CAS/tests/test_compass_query_audit.py
```

The Timing Inquiry audit checks threshold selection and the control coin
against the frozen training totals. To reproduce the fit from the earlier
streams, run `python3 -B train_timing.py` in
[Timing Inquiry](../CAT_CAS/active/birth_of_a_compass/timing_inquiry).

### Commitment Distance

The [independent replay](../CAT_CAS/tools/audit_compass_distance.py) uses the
shared query observer. Its live forecast and stored word allow each threshold
to be scored separately. The graph reaches 9 Python files in 2 directories,
compared with 80 in 25 directories for the historical `audit_distance.py`.
The [manifest](replay_manifests/commitment_distance.json) preserves the
historical verifier and transfer driver at `993fa12c`.

The replay recovered the 491,520 training choices from Timing Inquiry and
searched all 698 candidates. It then used the paid journal to reproduce
430,080 held-out choices. It checked the action digest and forecast
commitment before opening held-out measurements. All 64 stream records,
48 score groups, five paired comparisons with 20,000 resamples, and the
audit receipt matched byte for byte. The fit failed both registered tests
of learned distance. The supplied one-match lead passed its controls.

```sh
python3 -B -m CAT_CAS.tools.audit_compass_distance
python3 -B _refactor/replay_audit.py audit commitment_distance
python3 -B _refactor/replay_audit.py impact CAT_CAS/_lib/compass_query_audit.py
```

### Lean receipts and numerical checks

The [shared checker](../CAT_CAS/tools/audit_compass_proofs.py) pins each
receipt before reading the theorem names. It checks the original verifier
and Lean source hashes, then reruns the [kernel check](../CAT_CAS/_lib/compass_verification.py)
and compares the exact version, dependencies, status and both certificate
hashes. Radical Readout (6 statements), Selective Resolution (25),
Intervention Calibration (14), Shared World (12) and New Measurements (13)
matched all 70 reports. Keep the numerical checks in the impact plan,
including Radical Readout's comparison of Lean literals to the computed
tables. Selective Resolution's full census requires the
[published table in managed Scratch](../CAT_CAS/active/birth_of_a_compass/selective_resolution/README.md#reproduction).
Its SHA-256 and all 1,663,449 rows were checked.

The checker also reconstructs two proof chains from Measurement. Blind
Refinement adds 9 statements in Blind, 8 in Sweep and 4 in Pulse. Calibration
Drift adds 17 in Renewal. Moving Reference checks 18 standalone statements
and pins the boundary result. These bring the total to **126 distinct
statements** across eight experiments. Each composed stage checks its
expanded source hash and the full inherited axiom report before accepting
the new declarations.

Changing `Sweep.lean` or `Pulse.lean` selects
[Blind Refinement](replay_manifests/blind_refinement.json),
[Calibration Drift](replay_manifests/calibration_drift.json) and
[Moving Reference](replay_manifests/moving_reference.json). The last two
depend on the earlier results through recorded hashes. A named receipt
such as `pulse_verification.json` also links its sources to the exact
checker `verify_pulse.py`. Those path links survive a source edit. Only
the replay audit establishes whether the bytes still match.

The import resolver follows paths exported by modules it can locate
statically. Calibration Drift's `certify.py` loads its own `experiment.py`
via `bench.HERE`, despite another file with the same name in Blind
Refinement. Moving Reference's `lab.HERE` leads to the FormalGen package.

```sh
compass=CAT_CAS/active/birth_of_a_compass
python3 -B -m CAT_CAS.tools.audit_compass_proofs
python3 -B _refactor/replay_audit.py impact "$compass/blind_refinement/Pulse.lean"
python3 -B _refactor/replay_audit.py impact "$compass/new_measurements/Measurement.lean"
python3 -B _refactor/replay_audit.py impact "$compass/selective_resolution/results.json"
python3 -B -m pytest -p no:cacheprovider -q CAT_CAS/tests/test_compass_distance.py CAT_CAS/tests/test_compass_proofs.py
```

### Compass measurement generation · 2026-12-12

The [generator](../CAT_CAS/_lib/compass_generation.py) reads only the pinned
Coordinate Invention and Language Growth template journals. It reconstructs
the passive drift, paired emissions, reversible reads and restoration receipts.
The [mapped panel builder](../CAT_CAS/_lib/compass_panels.py) supplies the
same public faces and sign-preserving permutation for Online Map and Adaptive
Memory. Together these load seven Lab Python files in one directory, including
package initialization. The frozen experiments retain their original imports.

```sh
python3 -B _refactor/replay_audit.py impact CAT_CAS/_lib/compass_generation.py
python3 -B -m CAT_CAS.tools.check_compass_generation
python3 -B -m pytest -p no:cacheprovider -q CAT_CAS/tests/test_compass_generation.py
```

The [check](../CAT_CAS/tools/check_compass_generation.py) covers 28,416
panels and 768 receipts across eight acquisitions. It compares the complete
raw journals for Partial Trust, Online Map, both Adaptive Memory splits
and Rule Recall. It also checks the paid projections for Adaptive Memory
and Rule Recall. Prior Revision and Strategy
Audit mix learner state with measurements. For those, the check pins the
whole journal and compares the generated measurement columns in their
original order. A separate integration run passed the regenerated panels
through the frozen policies and reproduced all three combined journals byte
for byte. The Strategy Audit fit and report also matched.

### Tracing individual links

Use both queries to find scripts that import the code and records that pin its
current bytes. For example, run these commands from the Lab directory.

```sh
bands=CAT_CAS/active/birth_of_a_compass/automorphic_instruments
python3 -B _refactor/impact.py "$bands/spectral_140_150/adjudicate.py" --depth 1
python3 -B _refactor/repo_graph.py trace "$GRAPH" \
  "THOUGHT/LAB/$bands/spectral_150_160/cohort_check.py" --kind hash_ref
```

`transfer_check.py` imports the previous panel's adjudicator via a helper's
search path. The second query traces a digest in `blind.json` at `/sources/code`.
Keep pinned versions available for replay and review their records before
changing shared code. A hash match alone cannot establish who produced a file.

`hash_ref` links a complete SHA-256 string value in Lab JSON to a single file
with those bytes in the snapshot. Each record and digest pair retains its
first JSON Pointer. Multiple matching paths produce an `ambiguous file hash`
gap. Old, external and non-file digests may have no local match.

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
The new query recovered all seven, including two test scripts and a deprecated
copy. Three callers now load the patcher directly and four reach it through
the shared evaluation runner. The benchmark checks both hops, both
`8_modular_decoder.py` loads and the four sibling importers of the catalytic
graph loader by exact path. It does not run the experiments.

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

### Audio references · 2026-12-12

The [wave loop](../CAT_CAS/dormant_gold/d02_audio_phase_lane/waveform_refs/audio_catalytic_wave_loop_v1/catalytic_wave_loop_reference.py)
and its callers still expect sibling packages. Editing them would change
the source hashes recorded by later experiments. From Lab, use the
[launcher](audio_refs.py) in a separate process with the repo environment.

```sh
../../.venv-linux/bin/python -B _refactor/audio_refs.py check
../../.venv-linux/bin/python -B _refactor/audio_refs.py self-test integrated
../../.venv-linux/bin/python -B _refactor/audio_refs.py verify loop
```

`check` validates eight reference scripts and two fixture generators against
their SHA-256 records, loads the chain and checks 12 input paths. The launcher
redirects five exact package joins between `waveform_refs` and
`recursive_ising_refs` in memory. It refuses conflicting directories, changed
source bytes and build commands. Direct invocation still uses the old paths.
Use managed disk Scratch for temporary output from self-tests.

Use `--kind audio_input` to follow the launcher's recorded paths, including
held-out → integrated → Ising → wave loop → operator. For V3, `frozen_input`
requires a matching digest. All five external dependencies and one of ten
local scripts match [the freeze](../CAT_CAS/dormant_gold/d02_audio_phase_lane/recursive_ising_refs/audio_catalytic_waveform_ising_v3/V3_FREEZE.json).
The other nine appear in `gaps`. All ten scripts and the freeze are byte-identical
to their versions at `290f89a0`. The launcher does not execute V3.

**Replay limits.** Integrated self-tests passed 31/31. Held-out reproduced the
recorded 13/15 with the same two projection failures. Exact loop verification
fails on this Linux host. The stored phase-tree fixture hash matches, but
381 of 6,000 recalculated carrier samples differ from the Windows record by
at most 1.58 × 10⁻¹⁶, including with NumPy 1.26.4. Tree, Ising, integrated,
held-out and batch also fail exact replay. The operator passed 78/78 with
NumPy 1.26.4 and failed recomputation with 2.5.1. Keep the original checks
and evidence intact.

### Lattice and inference · 2026-12-12

The [CAT_CAS entry point](../CAT_CAS/4_holographic/25_lattice_holography/10_catalytic_eigen_shor.py)
delegates to [catalytic_27b.py](../EIGEN_HOLO/holo/pipeline/05_inference/catalytic_27b.py).
Each still reads its own adjacent `lwe_instance.pt`. Follow `imports` to the
[simulator](../CAT_CAS/4_holographic/25_lattice_holography/1_lwe_simulator.py)
or through [Qwen settings](../EIGEN_HOLO/holo/pipeline/qwen_05b.py) to the
[distillation engine](../EIGEN_HOLO/holo/weights/pipeline/01_distill/holographic_cybernetic_engine.py).
The graph benchmark checks ten dataset readers and eight engine consumers.

`load_lwe_instance(path)` returns a dictionary. Missing inputs produce a
fresh random sample in memory on each call. For repeatable comparisons,
use the same saved dataset. The explicit `generate_lwe_instance` exporter
continues to return a filename. The [CPU tests](../CAT_CAS/tests/test_lattice_inputs.py)
use synthetic tensors and a tiny model, without restoring archived assets.

The seven direct experiment readers, the CAT_CAS entry point and the
[distiller](../EIGEN_HOLO/holo/weights/pipeline/01_distill/distill_0_5b_holo.py)
share [local model settings](../_lib/env_paths.py). Set `THOUGHT_MODELS_DIR`
to the external Models directory before starting Python. The same root can
be supplied by `models_dir` in the Lab's local `.env.paths.json`.

* The student uses `THOUGHT_QWEN_05B_DIR` when set. Otherwise it uses
  `Qwen/Qwen2.5-0.5B` under the configured root if present, then the pinned
  `gemini_update/qwen_0.5b` location.
* The readers and MERA look for `qwen_0_5b_k128.holo` directly under that
  root, then under `.holo/qwen-0.5b/`. Without a configured root they retain
  the `eigen_buddy/cybernetic_truth` location.
* For a fresh distillation use `--output "$PAYLOAD/fresh.holo"` in managed
  disk Scratch. The writer refuses existing targets. The automatic 27B
  standalone builder no longer tries the pinned 0.5B student as a fallback.

All 15 pre-existing experiment and pipeline scripts changed here have
matching historical SHA-256 records at `af863ab8830f53c1a7fd341d5829f0bc89e3433e`
using today's repository paths. The snapshot lists the inference script
under `HOLO` and both distillation files under `EIGEN_BUDDY/cybernetic_truth`.

### MERA and EIGEN_HOLO consolidation · 2026-12-12

The working tree contained 16 byte-identical pairs and 13 more with matching
Python syntax trees. Git's line-ending normalization made three of those 13
byte-identical in history too. All 29 now share the
[pipeline implementations](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/).
The [MERA scripts](../CAT_CAS/4_holographic/33_mera_compression/) retain
their filenames and command entry points. The graph now checks all 44
MERA imports, including the two model patchers, the expert residual writer,
three DeepSeek engines and five DeepSeek processing commands.

Autotune imports MERA's `8_modular_decoder.py`, which delegates to the pipeline.
In a specified module directory it prefers cavity files and falls back to
legacy names there. The [CPU checks](../CAT_CAS/tests/test_mera_pairs.py)
cover both commands, the compressor round trip, calibration, tuning and
expert sharding. Importing the diagnostics does not launch an experiment
or write shards.

All 29 MERA files match the historical SHA-256 list above when read at
`290f89a0dc713f98b9574cbc1738a20c5880d23d`. Use `2604335e` for the two
trees immediately before consolidation. Archived weights remain external.

### Ordered layer reconstruction · 2026-12-12

The [shared reader](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/_wormhole_loader.py)
interprets numbered `.L<n>` records in layer order. A stored `.U` resets the
chain. Each rotation uses the previous reconstruction, including its residual.
Low-rank rotations use `R_A @ R_B`. An explicit `.skip` repeats the previous
matrix. Unmarked gaps stay gaps. Random access starts at the closest preceding
anchor. The patcher fills missing model storage without replacing decoded
parameters.

The graph checks 22 direct imports across compression, decoding, tuning,
calibration, inference and diagnostics. It also follows V2 through the
evaluation runner and MERA patcher to the same reader.
The [regression tests](../EIGEN_HOLO/holo/tests/test_wormhole_reconstruction.py)
compare synthetic CPU reconstructions against independent matrix products.
Calibration checks both layer inventories before merging and checks the
written artifact again. A missing, incompatible or nonfinite layer blocks
a complete score. Coverage and fidelity are separate measurements. Lossy
rotations can cover every layer and still have low cosine similarity.

A three-layer Qwen2 model built from a tiny configuration exercises the
local checkpoint path without downloading a model. The test compares logits
against a dense model with the same matrices. It also checks the generated
rotary buffers and the identity of the shared projection parameter. This
fixture does not measure production-model accuracy or memory use.

### Independent calibration and reload · 2026-12-12

[Autotune](../EIGEN_HOLO/holo/pipeline/04_calibrate/autotune.py) imports
the MERA patcher and decoder. The graph checks both imports and their
delegation to the pipeline. Only the student comes from a numbered
cassette. The teacher supplies independent per-layer U and SVh factors
from before wormhole compression. A shared local model directory supplies
the architecture, tokenizer and remaining parameters.

Use `--model-dir` for that directory, `--teacher` for the original factors,
`--student` for the compressed LLM and `--output` for a new file. The CLI
defaults to CPU. It fits shared projections, scores each update at stored
precision and keeps the best candidate including epoch zero. The output
retains the entire LLM cassette. A fresh model must reproduce the selected
hidden-state error after reload. This error is measured on calibration
examples. It does not estimate performance on unseen inputs.

New visual groups keep the `model.visual.blocks` prefix so an LLM weight
with the same short name and layer number can coexist. For older visual
files without prefixes, use the visual module slot or pass `module="visual"`
to the single-file decoder. A historical mixed file that already overwrote
a group must be rebuilt from its source.

[The cybernetic tuner](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/20_tuneable_holo_model.py)
uses a separate student. An explicit `student_model` avoids copying a large
teacher. Resonance controls residual-gate updates. The forward pass uses
the same factors as export. `safe_auto_tune` checks up to five sampled layers
against raw safetensors at each interval and the final epoch. Missing
evidence or a failed check aborts training and restores the starting deltas.
The [offline tests](../EIGEN_HOLO/holo/tests/test_autotune_roundtrip.py)
exercise the visual namespace, a tiny Qwen2 model, reload after improvement
and regression, and rollback on failed verification.

### Workspace verification · 2026-12-12

The [MERA entry point](../CAT_CAS/4_holographic/33_mera_compression/12_memory_hierarchy.py)
uses the [shared tape](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/12_memory_hierarchy.py)
and the [weight receipt hash](../EIGEN_HOLO/holo/weights/lib/holo_receipt.py).
The forward pass borrows U before multiplication and checks it on return.
A mismatch releases the slot, leaves caller data intact and fails the forward
pass. The [CPU tests](../EIGEN_HOLO/holo/tests/test_memory_hierarchy.py)
distinguish released bytes from verified bytes. A failed, unchecked or
outstanding borrow prevents the tape from reporting verified restoration.

### Four-way inference comparison · 2026-12-12

From the Lab directory, give the [runner](../EIGEN_HOLO/holo/analysis/bench_compare.py)
a local model directory, three separate LLM cassettes and a new report path.
It runs one model at a time on CPU by default.

```sh
python3 -B EIGEN_HOLO/holo/analysis/bench_compare.py \
  --model-dir "$MODEL" --compressed "$COMPRESSED" --calibrated "$TEMPORAL" \
  --autotuned "$AUTOTUNED" --max-new-tokens 12 --repeats 3 --report "$REPORT"
```

The [loader](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/13_patch_model.py)
checks each cassette against the model's projection names and layer numbers
before loading the remaining dense tensors. For a deliberately partial
cassette, repeat `--weight-type` for each included projection, such as
`mlp.down_proj.weight`. Each selected projection must cover every matching
layer. The report lists the installed layers, hashes the files used and
hashes the deployed parameters and buffers. Equal states are flagged.

Six fixed evaluation texts are checked for duplicate or prefix overlap with
the autotuner's prompts in text and token form. Lower token-weighted negative
log likelihood (NLL) is better. Greedy throughput includes prompt processing
and counts actual tokens emitted after warmup. Memory counts distinct model
tensor storage once. Process RSS, when available, includes allocator overhead.

At `00a4205f`, two offline CPU runs of the [three-layer Qwen2 fixture](../EIGEN_HOLO/holo/tests/test_inference_benchmark.py)
with seed 42 produced identical state hashes, evaluation scores and
generated tokens. Each compressed variant covered 21 of 21 projections.
These 358 next-token predictions validate the measurement code only.

| Variant | NLL | Top prediction agrees with original | Tensor bytes |
| --- | ---: | ---: | ---: |
| Original | 4.14280 | 100% | 39,968 |
| Compressed | 4.14741 | 63.97% | 13,728 |
| Temporal | 4.14948 | 63.69% | 13,728 |
| Autotuned | 4.14517 | 69.27% | 13,728 |

### Rotation rank and decoded weight error · 2026-12-12

The earlier rank-one run installed 21 projections, but its third layer had
seven zero weight matrices. The [shared encoder](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/7_modular_compress.py)
now carries the actual reconstruction forward. It evaluates stored factors
after rounding and truncation, checks skips and tries a two-bit residual
or a fresh anchor when a transition fails. An anchor stores the full U for
that layer. The report records how often the requested rank was used.

[Temporal calibration](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/15_temporal_calibration.py)
measures the whole linear map `W = U @ SVh`. A shared update that increases
any layer's squared weight error leaves the original group in place.
The loader checks the exported file again. Autotuning optimizes hidden
states separately and can change weight error in either direction.

Run the [rank comparison](../EIGEN_HOLO/holo/analysis/bench_ranks.py)
with two new output directories under a managed disk Scratch payload.

```sh
../../.venv-linux/bin/python -B EIGEN_HOLO/holo/analysis/bench_ranks.py \
  --output "$PAYLOAD/width2" --width 2 --ranks 1 2
../../.venv-linux/bin/python -B EIGEN_HOLO/holo/analysis/bench_ranks.py \
  --output "$PAYLOAD/width8" --width 8 --ranks 1 2 4 8
```

Width is the number of columns in U. Within each width the dense checkpoint
and evaluation tokens are fixed. Each row uses seed 42, six held-out texts,
three greedy repetitions and up to 12 new tokens per text. Relative error is
the Frobenius norm of the difference divided by the teacher norm, accumulated
over 21 projections. Zero collapsed projections were observed in all six runs.
These are synthetic CPU checks. Timing varies by run.

| Width | Requested rank | Full anchors | Compressed error | With MTP correction | Compressed NLL | With MTP correction | Compressed tokens/s | Compressed tensor bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 7 | 57.735% | 0.017% | 4.15156 | 4.14281 | 858 | 13,728 |
| 2 | 2 | 7 | 0% | 0% | 4.14280 | 4.14280 | 809 | 13,728 |
| 8 | 1 | 21 | 0% | 0% | 4.15504 | 4.15504 | 949 | 27,168 |
| 8 | 2 | 21 | 0% | 0% | 4.15504 | 4.15504 | 967 | 27,168 |
| 8 | 4 | 7 | 58.905% | 44.975% | 4.18083 | 4.17134 | 944 | 27,168 |
| 8 | 8 | 7 | 0% | 0% | 4.15504 | 4.15504 | 909 | 27,168 |

The width-eight runs at ranks one and two stored every layer as an anchor.
Their zero error gives no evidence of successful low-rank transport.
Rotation rank changes the encoding on disk. The runtime reconstructs U at
its full width. Dense tensors used 39,968 bytes. MTP updates added 3,264
bytes to each compressed model. In the width-two rank-one case, temporal
calibration retained the student and autotuning reached 4.14067 NLL with
59.604% weight error. The original model scored 4.14280 NLL.

For an existing local model, pass `--teacher` to the comparison for the
per-layer error report. Generate a new tape with [mtp_correction.py](../EIGEN_HOLO/holo/pipeline/03_wormhole/mtp_correction.py)
using `--teacher`, `--mtp` and `--output`. Supply it as `--mtp-corrections` to
the comparison or `--corrections` to [mtp_infer.py](../EIGEN_HOLO/holo/pipeline/03_wormhole/mtp_infer.py).
The tape carries the student file's SHA-256 and applies a rank-one update to
the full weight. Regenerate older unbound MTP tapes at a new path. Ordinary
correction tapes still update U.

The three [expert residual entry points](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/_residual_correct.py)
share a separate local writer. Use `--model-dir`, `--shards-dir`, a new
`--output` path and optionally `--rank` (default 4). This writer compares
the numeric safetensors entries with the scaled expert factors. It rejects
missing factors and shape mismatches. Its output uses the expert Ur/Vhr format.

### Trained Qwen2.5-0.5B · 2026-12-12

**Rank 128 failed the text check.** At `904849df`, all 168 transformer
projections loaded and remained nonzero. The compressed model produced
repeated fragments or spaces. The synthetic checks above establish loader
behavior only. This result applies to the tested 0.5B model and sample.

The [record](../EIGEN_HOLO/holo/analysis/qwen_05b_rank128.json) contains the
model revision, hashes, exact texts, calibration exclusions and all 21
readouts. Tokenize each passage separately without special tokens. Score
each token after the first using the original prefix. Use the six original
texts for the primary check (64 targets) and 20 extra passages for the
extended check (494 targets). NLL is token-weighted. Lower is better.

| CPU variant | Primary NLL | Extended NLL | Extended correct |
| --- | ---: | ---: | ---: |
| Dense | 3.9610 | 2.9949 | 192/494 |
| Historical per-layer factors | 12.4847 | 12.4977 | 2/494 |
| Fresh per-layer factors | 12.4856 | 12.4998 | 2/494 |
| Shared encoder | 19.0777 | 19.5032 | 0/494 |
| Shared + autotune | 16.9205 | 17.2395 | 0/494 |
| Shared + MTP | 15.3756 | 15.6401 | 0/494 |

These rows retain the original tied embeddings. Fresh BF16 factors from
per-matrix SVD already had 78.17% relative error against dense weights.
The modular encoder used the `model.language_model.layers` prefix, 111
anchors, 57 rotations and seven shared SVh matrices. Temporal calibration
retained the same file hash. Five epochs of autotuning at 0.00001 and
rank-one MTP were separate treatments. Replacing only the query projections
with fresh factors scored 179/494. Key and value outputs are already 128
wide, so those two single-projection controls retain full possible rank.

### DeepSeek V4 Flash engines · 2026-12-12

The MERA commands for [Infinity](../CAT_CAS/4_holographic/33_mera_compression/_infinity_engine.py),
[Catalytic](../CAT_CAS/4_holographic/33_mera_compression/_tape_engine.py)
and [Unified](../CAT_CAS/4_holographic/33_mera_compression/_unified.py)
export the corresponding EIGEN_HOLO classes and `main` functions. At
`12f388ef` the three pairs matched by Python syntax tree after resolving
their different Lab root depths. They duplicated 717 class lines.

All three use the [same reader](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/_deepseek_weights.py)
for flat factors, shared int8 factors, embeddings and norms. The reader
loads tensors on CPU with `weights_only=True`. Choose the local directory
with `--model-dir` or `THOUGHT_MODELS_DIR`. The default is
`EIGEN_HOLO/holo/_models`. Use `--device cpu` to skip CUDA discovery.
Each tape engine accumulates its own phase. The legacy `GLOBAL_PHASE`
reports the latest forward pass.

The [CPU fixture](../EIGEN_HOLO/holo/tests/test_deepseek_engines.py)
uses one synthetic layer, 64 heads, a four-wide residual and two tokens.
At `122c2910`, both weight formats through all six script paths reproduced
the original forward tensors, statistics keys and generated token IDs in
12 comparisons. This established refactor parity before the math change
below. The fixture does not validate a trained DeepSeek checkpoint.

#### Tape attention normalization

The [tape engine](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/_tape_engine.py)
stores queries and keys as [batch, token, head, feature]. Passing `-1` as
the second argument to `F.normalize` selected norm order −1 across tokens.
A zero in one token could drive the divisor for another down to 10⁻¹².
Both attention paths now use `p=2, dim=-1` for each head and token.
The complex path keeps the real and imaginary channels separate. It
previously computed rotary angles without applying them. Removing that
unused calculation leaves its positional behavior unchanged.

On both flat and shared int8 weights, the peak absolute forward output
fell from 388,554,948,608 to 1.500523 for inputs bounded by 3. Both tape
commands changed from seven ones to `[0, 1, 0, 1, 0, 1, 0]`. Standard
attention matched Unified. The complex path matched an independent
complex128 calculation with distinct channels and a zero token.

#### HolographicBrain attention normalization

[HolographicBrain](../EIGEN_HOLO/holo/pipeline/05_inference/holographic_engine.py)
keeps its query and key/value projections factorized. The
[CPU tests](../EIGEN_HOLO/holo/tests/test_deepseek_engines.py) check
`wq_a`, `wq_b` and `wkv` against dense projections and check the stored
half-precision output projection separately. All four matched on flat
and shared int8 weights before the attention fix.

The rotary and non-rotary query and key vectors now use `p=2, dim=-1`.
On the two-token fixture the maximum absolute attention difference from
Unified fell from 1.10392 to zero for both formats. The regression test
also covers five tokens with a zero vector in the middle. The comparison
ends at attention because the engines use different residual gates.

#### DeepSeek preprocessing

At `3f593ec2` these five pairs matched by Python syntax tree after adjusting
the Lab root depth. The MERA commands now call the EIGEN_HOLO implementations.
Importing either path leaves model files and devices alone.

Set `--model-dir` or `THOUGHT_MODELS_DIR` to the local store. For indexed
safetensors, `--source-dir` overrides its `deepseek-ai/DeepSeek-V4-Flash`
subdirectory. Writers refuse existing files. To repeat a run, choose a
fresh `--output` and, for the two-output command, a fresh `--slim-output`.

| Command | Inputs and behavior | Default output in the store |
| --- | --- | --- |
| [`_extract_aux.py`](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/_extract_aux.py) | Indexed embeddings, head and norms converted to float32 | `ds_aux_weights.holo` |
| [`_pre_extract_ffn.py`](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/_pre_extract_ffn.py) | Shared expert factors in `experts_shards`. Uses the manifest layer count, otherwise 43, or explicit `--layers` | `ds_shared_ffn.holo` |
| [`_ds_wormhole.py`](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/_ds_wormhole.py) | Memory maps `deepseek_v4_flash_experts_k128.holo` or `--input`, extracts expert zero and encodes rotations with flattened residuals | `ds_experts_slim.holo` and `ds_experts_wormhole.holo` |
| [`_ds_integrated.py`](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/_ds_integrated.py) | Indexed int8 matrices, SVD and QR, one rotation per transition. Retains its separate `.anchor` and `.r` format | `ds_experts_wormhole_cavity.holo` |
| [`_catalytic_offload.py`](../EIGEN_HOLO/holo/weights/pipeline/02_wormhole/_catalytic_offload.py) | k128 attention and expert shards. Transfers up to five layers by default and probes the layer-zero query | Console measurements only |

Use `--device cpu` on the integrated and offload commands to skip CUDA
discovery. The [offline tests](../EIGEN_HOLO/holo/tests/test_deepseek_preprocessing.py)
cover both command layouts. They check the standard `experts.0.w1` key
that the old grouping loop skipped, scale integer factors before saving,
and exercise unequal transition counts and the full-rank threshold case.
For compatible synthetic inputs, all 214 tensors in five outputs and the
seeded offload probe matched the earlier scripts exactly on CPU. The
comparison redirected the old source paths and CUDA calls to local CPU
fixtures. No trained checkpoint was used.

### Review queue

1. **Older Qwen experiments.** A separate search found 30 direct references
   to the pinned student outside this reader group. Of these, 22 scripts
   have no main guard. Check import-time training, FFI setup and file writes
   before routing those experiments to a live model store. Two paths are
   misrooted in `eigen_buddy_tokenizer.py` and `training/auto_feedback.py`.

2. **CORTEX.** Python rejects a null byte at line 86 of
   `NAVIGATION/CORTEX/semantic/indexer.py`. This is outside Lab scope.
   Check whether the indexer is still used before repairing it.
