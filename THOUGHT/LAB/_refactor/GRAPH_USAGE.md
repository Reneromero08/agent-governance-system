# Querying the AGS graph

[Graph guide](GRAPH.md) · Use the installed command from any directory. Examples with `$GRAPH` use a [manual snapshot](GRAPH_OPERATIONS.md#manual-snapshots).

```sh
ags-graph status
ags-graph overview
ags-graph brief
ags-graph brief cuts
ags-graph brief phase --vault
ags-graph brief geometry
ags-graph brief pmu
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
ags-graph trace ORACLE/ORACLE_MASTER_REPORT.md --out --kind citation
ags-graph trace EIGEN_HOLO/eigen_buddy/docs/PROTOCOL_SPEC.md --out --kind protocol_comparison
ags-graph trace _lib/qgt_lib/python/results/q34_cross_lingual.json --kind numeric_match
ags-graph trace FORMULA/baselines/v1/questions/high_q41_1500/q41_geometric_langlands.md --out --kind citation
```

Use `brief` to choose a reviewed question. Each answer gives a result,
its limits, code to reuse, the next check and a test name. The
[registry](reviewed_connections.json) pins both endpoints and the control
inputs. A changed pin withholds the answer until review. From the Lab root,
run the four local CPU checks with
`../../.venv-linux/bin/python -B -m unittest _refactor.test_research_bridges`.
The optional `--vault` adds one related note title as a lead. An ordinary
folder such as `brief one_digit` shows labeled guide excerpts and indexed
dependencies where available. A folder brief also shows a SHA-checked
`PROJECT_CARD.json` status scoped to that owning project, its verified
`front_door`, and short caveats. Unreviewed `Result`/`Finding`/`Verdict`
headers appear as `Claim`; suggested reuse stays separate from an indexed
`Dependency`, and an explicit superseded status suppresses only that
document's claims, reuse, replay and next steps. A Markdown path inspects only
that document and flags unavailable stale, draft or missing evidence. Folder
fallbacks also list up to two nearby reviewed keys whose pair or receipt paths
sit under that folder (`Reviewed | ags-graph brief KEY`); changed pins show
only a `Recheck KEY` pointer. Treat these as navigation hints.

At a [board checkpoint](handoffs/README.md#checkpoint-reads), a primary
lane or subscription covering a reviewed source can receive a short
`GRAPH` hint when another Lab project cites a reviewed endpoint by SHA-256.
The board checks the live files against the index and remembers the citing
file version per reader and question. A citation proves a link only.
The existing refresh and checkpoint handle delivery. No tests run on a read.

The [reviewed XERJ list](xerj_links.tsv) records 75 shortened citations,
two numerical matches and one protocol comparison from the historical Lab
index. Each `xerj_review` edge retains a historical ID. Notes preserve
additional IDs and the roles of repeated mentions.

Each reviewed pair contributes one edge. A single Markdown citation follows
the exact short path as lines move. The 11 repeated citations pin the source
SHA-256 and list every reviewed location in `source_line`. For example,
`248,275` identifies a Q41 directory entry and its example command.
The topology matrix pins `46@/routes/0/source,247@/routes/8/source` to
distinguish two different routes. Trace shows both locations in either
direction. In SQLite, join `xerj_locations.edge_id` to `edges.detail` for
the repeated citations. The three research comparisons pin both files.
If the evidence changes, refresh drops the link and records an
`unverified XERJ link` gap. Review the source before updating a pin.
These links support navigation. A numerical match alone cannot establish a
transfer or change a verdict.

For a known project, experiment, Formula question or moved path, try
`ags-graph find cat_chat`, `ags-graph find autonomous_trust`,
`ags-graph find Q34` or `ags-graph find EIGEN_ALIGNMENT/lib/handshake.py`.
Exact matches use the [Lab index](../LAB_INDEX.md) projects, active READMEs,
[question index](../FORMULA/active/v2_3/INDEX.md), [Lab moves](path_aliases.json)
and [CAT_CAS moves](../CAT_CAS/control/path_aliases.json). Other queries use
the existing search engines.

`find`, `docs`, `trace` and `discover` understand old paths, including
`CAT_CAS/7_decoder/49_the_decoder`. The most specific move wins. A live file
at an old name takes priority over the archive. Use the explicit archive
path to inspect an older version. Search accepts mixed case. Use the exact
spelling in Python with [resolve_path](../_lib/env_paths.py).

For CAT_CAS inputs the graph follows the same moves and [shared schedules](../CAT_CAS/_lib/family10h_schedule_aliases.json)
as the [CAT_CAS reader](../CAT_CAS/_lib/paths.py). Keep experiment outputs
local. Never use a shared input as an output destination.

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
matches and unique names alone are uncertain. The graph rejects Python
imports into INI, JSON, C and Rust files, and Rust imports into Python
files or stubs. Explicit file references remain available.
For ambiguous Python calls, the graph checks the exact indexed source
before dropping name collisions with `open`, `next`, `print` and `hash`.
It keeps possible local bindings, imports, methods and resolved calls.
Python inheritance links are checked against the matching source hash,
class line and imported base. A library base such as `torch.nn.Module`
cannot establish a dependency on a repository class named `Module`.
This check does not execute imports or resolve arbitrary runtime bindings.

## Review ambiguous links

Run `ags-graph audit` for three counts. Use `ags-graph audit --json` only
when investigating individual paths. It includes the indexed candidates
once per SHA-256, every source pointer, ambiguous call and computed loader
site. Counts describe this checkout's current index. Check `ags-graph status`
for refresh delays. Audit results are read-only and never authorize removal.

- **Receipts.** A reviewed packet schema must bind the digest to one safe
  relative path, size and current tracked file. Trace checks both endpoints.
  A missing input, empty stream or identical file elsewhere cannot establish
  provenance.
- **D07 headers · 2026-12-14.** All 15 generated header differences
  [reconstruct byte for byte](test_d07_headers.py) from the segmented package
  and [reviewed runners](reviewed_d07.tsv). The other official package has
  the same input header but a different source bundle. The copied manifest
  matches the segmented one after CRLF to LF conversion. Its `hash_ref`
  points to the input header. From a generated header, trace outward with
  `--kind derived_from` for the input or `--kind generated_by` for the screen
  runner. The JSON audit lists the entire runner chain. Fourteen source
  package receipts also match the patched bytes. Query Odd has reconstruction
  evidence only. Preserve all 15 copies, including identical outputs from
  distinct screens. To recheck without running the experiments, use
  `python3 -B -m unittest _refactor.test_d07_headers` from the Lab root.
- **Calls.** Normal queries hide ambiguous matches. With
  `--include-ambiguous`, calls and traces also suppress cross-file Lean
  names from current standalone proofs with no imports or only simple
  `Std` or `Init` imports. The audit retains these candidates. Indexed
  calls stay intact. A remaining name match alone establishes no dependency.
- **Loaders.** [Reviewed sites](reviewed_loaders.json) bind caller hashes and
  lines to specific targets. A `loads/reviewed` edge indicates a possible
  load. No test or experiment is executed. Recheck callers after edits,
  including any explicit target pins and directory selections. The three
  Q28 scripts skip an empty Lab Git mount. Their loader entries pin
  [Eigen Buddy's native entry point](../EIGEN_HOLO/eigen_buddy/native_eigen.py).
  This verifies the import path only. Replaying Q27 still requires its
  original paper corpus and the Celardo parsers require their input PDFs.

```sh
ags-graph trace FORMALGEN/tests/test_formalgen_boundaries.py --out --kind loads
ags-graph trace _refactor/test_research_bridges.py --out --kind loads --vault
```

These reviews apply to interactive trace queries, including vault traces.
The worker database, status counts and other graph consumers retain the
raw index. The [2026-12-14 board inventory](board_citations_20261214.tsv)
records card bodies and citation identities as of `e26f358a4`. The external
CATVM revision and the superseded Compass draft could not be verified
locally. A pinned citation alone does not verify a research claim.

## Experiment navigation

Start with a Lab folder or a unique folder name. Drill down by path, file
or numbered band. These read-only queries follow the current graph snapshot.

```sh
ags-graph map
ags-graph map _research --limit 9
ags-graph map _tools
ags-graph map self_expanding_compass --topics
ags-graph map automorphic_instruments --topics --json
ags-graph replay
ags-graph map FORMULA/active/v2_3/q07_multiscale
ags-graph map one_digit
ags-graph map one_digit --band 222
ags-graph map one_digit --band 227
ags-graph map one_digit --band shared
ags-graph map knowability_reports --group kauri
ags-graph map primon_synthesis
ags-graph map neo_catalytic_bridge --group wave77
ags-graph map catos/v4/frontier --group v446
ags-graph trace EIGEN_HOLO/eigen_buddy/proofs/cybernetic_loop.py --kind reuse
```

Use `map FOLDER --json` for the full inventory. In Knowability, `--group`
selects a tracked lowercase report stem with its same-name companions.
The longest complete stem wins. NEO uses wave numbers, including the joint
`wave61_63` run. CatOS uses version tags. Nested folders keep their own
routes. Files without an unambiguous match stay in `shared`. These groups
help find files. Only separately checked references count as graph links.
For the [CatOS replay checks](REPLAY_GUIDE.md#catos-frontier) use the
read-only launcher before opening historical writers.

The [research](../_research/README.md) and [tool](../_tools/README.md) views
also include reviewed files under `_refactor`. Paths in these two inventories
are Lab-relative (`base` is `.`). Use `map _refactor --json` for its physical
inventory, including unassigned drafts. The Lab-wide map counts each file once.
See the [replay guide](REPLAY_GUIDE.md) for the on-demand dependency check.

A band number groups filenames in the same folder as a BAND, REPLAY
or TRANSFER document. In `one_digit`, later numbers also qualify when
two tracked reports each cite a same-numbered tracked local script in
`REPRO`. Plans alone cannot create these groups. Shared files include
unnumbered names and names with conflicting bands. A group alone establishes
no dependency. The detail view reads the question, status and reproduction
command from the named guide. A registration may cite an earlier check.
Commands are displayed only. Check the replay guide before running them.

For band 222 the replay guide links two Lean proofs without a band number.
The later 224 registration cites the 222 report. These links show up
independently of the filename groups. A citation conveys no verdict.
The map checks guide hashes and skips stale linked endpoints.

Use `--json` only for inventory work. It returns all groups in scope and
their indexed files, roles, tracking flags and SHA-256 values. A band or
single file view also includes link direction, line, kind and evidence basis.
The default text view shows three groups and samples at most three links
per role. Untracked paths appear as drafts.

## Compass records and transfers

```sh
family=CAT_CAS/active/birth_of_a_compass/self_expanding_compass
ags-graph map "$family/joint_capacity/first_attempt.holo"
ags-graph trace "$family/carrying_the_cut/families.holo" --out --kind holo_input
ags-graph trace "$family/carrying_the_cut/wiring.py" --out --kind historical_transfer_input
ags-graph research CAT_CAS --kind transfer --against FORMULA
```

Under Compass, the graph checks the outer object digest of CAT_CAS geometry
1.4.0 JSON records up to 16 MiB. It follows `geometry.coordinates.sources`
and `runtime` when both the relative path and SHA-256 match. For 21 pinned
Compass originals (52–68) the reviewed role map also resolves numbered lists
and nested inputs. A `holo_generated` link points to the generator. Its digest
checks the source bytes reconstructed from literal patches without importing
the producer or running a compiler. Other
state hashes do not establish file dependencies. Map the file to see input
drift and verified historical revisions. The [first attempt](../CAT_CAS/active/birth_of_a_compass/self_expanding_compass/joint_capacity/REPORT.md)
retains the writer from `46d96ca1`. Its historical reference stays separate
from live dependencies. This checks provenance only.

The [reviewed transfers](research_transfers.json) connect a report to the
study it used (`research_transfer`), its checks (`transfer_evidence`) and
the inputs named by those checks (`transfer_input`). Each binding names
a receipt field, coordinate or literal Python constant and a pinned file.
Changing a pin invalidates the transfer until reviewed. Experiments never
run during indexing. Use `research --kind transfer` for tested results.
`discover --kind transfer` still suggests hypotheses.

Compass used Q57 before the FormalGen migration. The three edge kinds above
carry a `historical_` prefix for this transfer. The verdict and driver must
match their original Git bytes at `7512e6a19` and their reviewed replacements
at `2a610d8c3`. The other 15 inputs and all nine bindings remain pinned.
Missing history or live drift requires review. The 5,080 matches describe
the historical translation only.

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
60 lines (up to 8 KiB) of eligible Lab sources. Use `map FOLDER --topics`
to group repeated declarations by investigation and topic. A nested guide
can start a separate investigation. Identical declarations in its helper
files share one pointer. Use `--json` for all tracked topics and their
guide locations, then `map FOLDER --band NUMBER` for a numbered run.
The parent protocol does not count as another child. The first route can
be selected in [research memory](research_memory.json) only while that folder
still declares the target. Narrow broad queries with words from a path or
target. These associations stay separate from dependency edges.

**Memory** combines curated findings with a matching [board](../HORMIGUA_MESSAGE_BOARD.md)
headline. Research and memory results can include one current, tracked
handoff within the result limit. Open it with the printed `--one` command.
Run `python3 -B _refactor/board.py --lane <folder>` at checkpoints for
local cards too. Every finding points to a tracked paragraph. New paragraphs above it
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

## Reading an answer

- For a Python subprocess, follow `invokes` from the caller to the script.
  The graph follows `sys.executable` through one local command wrapper.
  For example, CAT_CAS's [smoke test](../CAT_CAS/tests/test_phase2_seam_smoke.py)
  loads the [FORMULA gate](../FORMULA/active/v2_3/_meta/v23_gate.py).
  Its shared `check_catalog` runs the index check and the fixture suite.
  CAT_CAS requires both. The full gate retains its own fixture option.
- [Reviewed call pairs](reviewed_calls.tsv) record why an ambiguous name
  matched across projects. Exclusions require the exact symbol, both paths,
  both hashes and the reviewed table digest. Confirmed calls stay visible.
  Entries marked `review` include runtime callbacks and dynamic execution.
- `impact.py` checks current Lab Python imports and a subset of dynamic file loads.
  The loader scan handles single assignments in top-level functions,
  aliased `pathlib.Path`, literal `Path.with_name` siblings and one direct
  call into a local loader. For a wrapper, follow the edge to its call site.
  Literal loops and pytest parameter lists can supply script names.
  Mixed known and computed inputs retain a gap on the loader line.
  It skips calls to locally defined
  `run_path` functions. The benchmark follows the correction tape writer and
  the V2 loader to [holo_receipt.py](../EIGEN_HOLO/holo/weights/lib/holo_receipt.py).
  For this exact reviewed loader, the default Lab search can infer
  [the shared receipt module](../_lib/receipt.py). A changed loader hash,
  a different `LAB_ROOT`, a nearer copy or a missing or redirected path
  leaves the reference unresolved. The graph never imports the module.
  The optional `impact.py` arguments `--db "$CBM" --calls NAME` follow indexed calls, marking ambiguous
  names with `?`.
- Both import queries simulate standalone scripts in source order. They follow
  simple top-level `sys.path.insert` and `append` calls, including path constants
  exported by imported helpers. A sibling caller can supply a missing search
  path when the resolved callers agree. These edges remain `inferred`.
  Loader paths can use `from helper import ROOT as BASE` when the helper
  defines an unambiguous path inside the checkout before use. The scanner
  follows simple derived paths without running the helper.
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

`hash_ref` connects a full SHA-256 value in Lab JSON to matching bytes in
the snapshot. A unique match can follow a moved file. When several files
match, the graph requires an exact path relative to the record in `sources`,
`files`, `source_hashes` or `artifact_sha256`. The first three also support
a nested `sha256` field. Each verified destination gets one edge with its
first matching JSON Pointer. The live index keeps all pointers for refresh.
Unresolved fields sharing a digest produce one `ambiguous file hash` gap,
even alongside verified paths. A match alone cannot identify a producer.

For Family10h spatial source manifests and Small Wall Gate A final bindings,
trace shows both the named file and its corroborating authority field on one
edge when the two hashes agree. The Small Wall V1 target and V2 Git-object
evidence inventories require the exact packet-relative path, byte count and
SHA-256 for every entry, including empty logs. A different copy cannot
replace a missing inventory entry. Inspect `receipt_fields` for the source
pointers and `edges` for the verified links.

For repeated hashes, Family10h source packages map `source/` into the
named screen's `generated_source/`. Small Wall phase6b6 inventories and
negative-test streams use their recorded packet and case directories.
A null `primary_ptr` marks these path hints. The file must match both size
and SHA-256. A missing or changed copy leaves the ambiguity visible.

Local paired PMU deployments identify a separate science package. Follow
the package named in the custody record only when both run IDs agree with
their respective locations. For Small Wall reconciliation reports, match
the Git blob size and digest at the recorded path. The old CRLF inventory
describes different bytes. Empty streams often share a digest across many
runs and need independent path evidence.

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
hashes match. The graph filters native-to-Python import collisions such as
the header suffix `h` matching a Python function. Explicit file references
remain separate. Symbols and the file graph overlap. Do not add their counts.

### Following links in historical reports

Run `ags-graph trace FORMULA/baselines/v1/reports/CLAUDE_SYNTHESIS_REPORT.md --out --kind links --limit 10`.
A `links/reviewed` edge locates a moved document or source. It makes no claim
about the result or whether the destination has changed since publication.
The [reviewed list](historical_links.tsv) records the source, original line,
literal link and current destination. Repeated citations keep separate rows.
Trace shows one shortest route per destination. The overlay skips stale sources,
missing destinations and restored links. It never edits the original document.

The destination prefix `@repo/` starts at the AGS checkout. Unprefixed
destinations start in the Lab. For example, the CCL reference in the
synthesis report points to the AGS license, separate from QGT's license.
Archived canon and superseded decisions remain historical references.

The follow-up review of 117 candidates recovered 38 citations. Of the
others, 15 were code or equations in fenced blocks and one was inline
index notation. The remaining 63 lack a confirmed tracked destination.
They include 43 references in the vendored QGT documentation, five local
firmware or probe references and 15 historical references to older project
documents or code. Keep these out of the graph until the actual destination
is known. Absence from the checkout says nothing about an external archive.

### Git-only citations

The 15 AGS references from the follow-up review now have 10 historical
destinations in [git_citations.tsv](git_citations.tsv). Each row records
the source, line, old link, commit, repository path and object ID.
A `links/historical` endpoint named `git/<commit>/<path>` identifies a
preserved version. The citation alone cannot establish which edit its
author saw. From the repository root use `git show <commit>:<path>` for a
file or `git ls-tree <commit>:<path>` for a directory. The overlay requires
the matching object locally and keeps every source line. A shortest-path
trace shows one route per destination.

### Vendored QGT references

Run `python -B -m _refactor.qgt_links` offline. Beyond the 22 existing local
routes, 43 citations in 17 identical Markdown files point to 25 paths absent
from the [upstream tree](https://github.com/tsotchke/quantum_geometric_tensor/tree/770994aa8ddd858e6bb16eebb25250a7b9f67c96).
The review used the complete recursive Git tree and compared Git blob IDs.
An edited source needs review. A restored destination is reported as present.
Neither case silently inherits a graph link.

### Historical Git references

Use `ags-graph trace <receipt.json> --out --kind commit` on demand.
`commit/local` resolves in this checkout. `commit/d02` records reachability
in the verified [D02 archive](REPLAY_GUIDE.md#d02-audio-evidence). A commit match
establishes object identity only. It cannot validate an experiment.

Of 107 previously unresolved IDs, 96 are now in the private Seagate bundle
`01_FULL_REPO_BACKUPS/2026-12-20_Lab_history/lab.bundle`. The 360
`commit/history` links point to those AGS commits. For recovery, compare
the [receipt](../_archive/2026-12-20_lab_history.sha256) with the batch
`SHA256SUMS` and follow its `ARCHIVE_MANIFEST.md` in empty disk Scratch.
The [inventory](history_inventory.tsv) is the archived tip list plus two
upstream IDs and source-specific self-test classifications.

`commit/lean4` and `commit/dtc` identify upstream commits by GitHub metadata.
Three temporary D07 test commits and two placeholder IDs are marked
`fixture` only for the reviewed source hashes. They and four unresolved IDs
produce no links. History and upstream links require indexed copies of the
receipt, inventory and matching JSON source. No archive mount is needed to
trace them.

`python -B -m _refactor.commit_registry` summarizes the reviewed CAT_CAS
JSON snapshot. The [registry](commit_registry.tsv) records relative path,
SHA-256 and one ID:line:status per distinct ID in each file. To review
updates, pass `--build-from "$OBJECTS"` with the verified D02 objects
and compare stdout to the registry. A missing ID may refer to another repo.

### D07 generated sources

`hash_ref/content_copy` points to one readable copy with the recorded name,
size and SHA-256. It preserves the JSON pointer. The historical generated
path stays in the audit. The copy alone cannot establish which directory
the experiment used. Tracked original paths take precedence.

### Reading refresh status

`ags-graph status` compares each engine with its own inputs. An active
one-shot service appears as running. Pending means newer inputs exist.
Publication age measures time since the last successful update, independent
of the watcher's heartbeat. A past memory delay does not measure current
pressure. Codebase Memory's retained-index count records attempts that
discarded a replacement and kept the last usable index. Check the native
worker log for the cause before adjusting the timers.
