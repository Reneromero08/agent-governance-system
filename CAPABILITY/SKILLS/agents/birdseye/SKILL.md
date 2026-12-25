---
name: birdseye
description: Use for /birdseye, $birdseye, or requests to package project knowledge for Savant, query it across sessions, or check Birdseye cache reuse. Answer project questions by default. Use optional GodMode refactor mode for evidence-backed restructuring plans.
disable-model-invocation: true
---

# /birdseye

**Version:** 1.3.0

**Status:** Active

**required_canon_version:** >=3.0.0

**Choose the map before choosing a session.** Show coverage before sending a new overview. Once approved and primed, the neutral Savant session is the pack. Fork it for independent questions and resume a named fork for follow-ups. Keep the large context in OpenCode.

Any coordinator can use this skill, including Antigravity, Gemini CLI, OpenCode and Codex. Run the bundled Python scripts from the assigned project directory. OpenCode supplies the Savant connection. Local packaging and receipt review work without a model call.

```bash
B="$(git rev-parse --show-toplevel)/CAPABILITY/SKILLS/agents/birdseye"
```

Keep the only implementation here. Main and Lab discover it through relative links in their respective `.agents/skills/` directories.

| Request | Action |
| --- | --- |
| `/birdseye` | Reopen a matching pack or prepare one. Return its orientation and coverage. |
| `/birdseye pack PATHS` | Build and inspect locally. Stop before sending. |
| `/birdseye What connects MERA and the frontier?` | Start a research fork. Follow-ups stay there. |
| `/birdseye fork alternatives …` | Start fresh from the neutral base. Keep other forks' conclusions out of the prompt. |
| `/birdseye resume alternatives …` | Continue that fork's history and saved mode. Override only with an explicit mode change. |
| `/birdseye usage` | Report cache reuse from local records. Never send a prompt for this. |
| `/birdseye refactor …` | Use a separate fork and [the GodMode playbook](references/refactor.md). Return a blueprint first. Implement only authorized changes. |

## Find the pack first

Run `python3 -B "$B/scripts/ask.py" --packs` from the assigned root. Use `P=ags` at the AGS root or `P=lab` at `THOUGHT/LAB`. Check the returned revision, `current`, and `base`. A null base means a local preview. An empty list means no overview has been selected. Build one locally if needed.

Use `--scoped` for topic sessions. Explicit paths and saved base IDs also work. A sample, benchmark or topic fork can never stand in for the project. The 36-file cache benchmark and its forks (including `neo-qtape`) are retired. Use only `--list` or `--usage` on those receipts. Never reconnect to them directly in OpenCode.

```bash
python3 -B "$B/scripts/ask.py" --pack "$P" --list
python3 -B "$B/scripts/ask.py" --pack "$P" --changes
```

Use the returned full manifest `id` as `ID` after reviewing the pack. The base `ses_…` identifies the reusable session. A saved pack skips priming.

**State the commit cutoff.** The immutable map, manifest, every Savant prompt and new session receipts identify the source revision. Run `--changes` on an overview before reuse. It verifies the recorded Git tree, then lists added, removed and modified paths against committed HEAD within that scope. A Lab-only commit leaves AGS current. The snapshot commit may be newer than the last commit that touched that scope. Working edits and drafts are outside both maps.

When a snapshot is behind, say which commit it knows through. Check changed paths and answer narrow gaps locally. Keep the old session and its forks pinned. Use `--snapshot` for explicitly historical questions on an existing base. When Savant itself needs broader new evidence, review the refreshed map and its cost before authorizing a new base. Never silently send a diff or treat later work as known.

Default priming checks current scope. If the user wants the reviewed cutoff even after HEAD moves, preview with `--prime --at-commit FULL_SHA` using the full `snapshot_commit` from `--changes`. This verifies the original tree and reports the gap. Only use that exact historical base after approval, with the separate reviewed pack ID. The option cannot prime a working-file pack. Use `--snapshot` for historical follow-ups.

## Build a project overview locally

Choose **one** command from its own root. Check `ags-graph status` first. Both read the committed tree and the local AGS graph, skip drafts, and create a fresh Git-ignored run under `LAW/CONTRACTS/_runs/birdseye/`. The local `--select` pointer remembers the candidate across clients. It never sends data or replaces an existing session. Keep the prior directory for comparison. Use `--compare-strategies` for a local comparison on exactly the same inputs and budget.

```bash
# AGS root, excluding THOUGHT/LAB and separate Lab reports
python3 -B "$B/scripts/pack.py" build --profile ags --select

# Lab root only
python3 -B "$B/scripts/pack_lab.py" build --select
```

Show the revision, estimated tokens, exclusions, and counts for numbered excerpts, symbol or heading locators, and paths alone. Link `COVERAGE.md` and the per-path `COVERAGE.tsv`. Check that the question's actual engines, tests and reports are present. Only `PACK_PART*.md` would go to Savant. Pause for review before priming. Keep coverage local until approved.

The [Lab packer](scripts/pack_lab.py) and [AGS packer](scripts/pack.py) use the [same ranking](scripts/graph_rank.py). Check the endpoint hash matches and project coverage. Stale files remain eligible for local source navigation but lose unmatched connections. The map labels inferred relationships and separate native module checks. A link is a lead. Verify it in source.

Retain directory and role representatives, connected source context, report outlines, typed links and definition names. Identical content can share an excerpt. [Implementation selection](scripts/evidence.py) checks Codebase Memory against both committed source hashes and indexed graph calls. If all eligible source and tests fit, include all permitted lines. Otherwise favor area coverage and cross-area calls, then distinct calling files per source character. The ledger and `DEFINITIONS.tsv` show exactly which files and complete multi-line definitions made it. Count filtered lines, ambiguous names and omissions explicitly. An area is a directory group, not necessarily a separate project.

For recurring questions, add `--focus PATH` for each exact committed implementation or test that needs all permitted lines. Report this choice separately from graph selection. Inspect the manifest's `focus` list on refresh. Use `--reuse-focus` to preserve the reviewed selection, alongside any new paths. Missing or ineligible priorities and an insufficient budget stop the build. Never silently substitute a smaller sample.

Use a separate base for each map. Each has a maximum of 3M estimated tokens, leaving approximately 1M or more of a 4M window for the prompt, answers and independent questions. Keep the smaller AGS map at its natural size. Never pad to the limit. Estimates are approximate. Check the provider's actual counters after authorized priming.

## Check findability before transmission

Run the local search from the selected root. It reads only the rendered parts for search. For a comparison set `OLD` to the preceding overview directory for the same scope. The audit uses Git as an answer key. It reports first and top-five ranks, missing anchors, independent symbol probes, import pairs and excerpt checks. Use `--save` once to create a local `RETRIEVAL.md`. If targets changed, revalidate their source before comparing.

```bash
python3 -B "$B/scripts/retrieval.py" --pack "$P" --query "your question"
python3 -B "$B/scripts/audit_map.py" --pack "$P" --compare "$OLD"
```

Show actual misses alongside gains. Compare complete called definitions on identical Git blobs, including losses and results outside priority files. An exact identifier may be shared by several languages or projects. Local search tests navigation only. Savant reasoning, latency and cache behavior require separate authorized tests.

**Resolve missing detail locally first.** Use the exact scope-relative path and inclusive line range from the snapshot. This works on eligible files even if only a locator is present. It reads the committed blob, applies the filters, and never contacts the provider. Use the result locally, without reattaching a pack. If a fresh model question needs missing context, review only the relevant evidence before sending anything.

```bash
python3 -B "$B/scripts/retrieval.py" --pack "$P" --source "$FILE" --lines "$START:$END"
```

## Build a focused supplement

Select owners, callers, tests, conflicting reports, negative results and relevant history inside the assigned Git boundary. In AGS, use a narrow graph trace to find missing neighbors. Distinguish a cross-project sample from whole-repo coverage. If scope is unclear, propose a boundary before sending.

Set `P` to the returned `pack` directory. Keep tests and caches in separate disk Scratch. Shared runs work without Codex. For example, from the Lab use the following for a question about inference.

```bash
python3 -B "$B/scripts/pack.py" build EIGEN_HOLO/holo/pipeline/05_inference --full EIGEN_HOLO/eigen_buddy/core/catalytic_inference.py --tokens 140000
python3 -B "$B/scripts/pack.py" check --out "$P"
python3 -B "$B/scripts/ask.py" --pack "$P" --prime
```

Explicit paths select tracked working files including edits. Repeat `--full FILE` for required full text or an authorized draft. Used alone, it selects only those files. Inspect `manifest.json` for omissions, excerpts and duplicates. With no paths or required files at either project root, the packer builds its overview. Topic packs default to 1M. Estimates use o200k_base × 1.05 or a conservative byte bound. Parts stay within 8 MiB.

## Prime once and ask

[The runner](scripts/ask.py) previews locally without `--send`. Review the payload and set `ID` to its full manifest `id`. Secret filtering is heuristic. Never send secrets, held-out labels or private drafts belonging to others. Confirm authorization covers the material, question and Savant route. If unclear, show scope, omissions, size and destination and wait. Reuse existing authorization within scope.

```bash
python3 -B "$B/scripts/ask.py" --pack "$P" --prime --send "$ID"
python3 -B "$B/scripts/ask.py" --pack "$P" --fork research --send "$ID" "Where does the evidence disagree?"
python3 -B "$B/scripts/ask.py" --pack "$P" --fork design --mode refactor --send "$ID" "Which dependency should we untangle first?"
python3 -B "$B/scripts/ask.py" --pack "$P" --resume research --send "$ID" "Which test would settle it?"
```

- Prime with all parts together on `subq/subq-savant-1.4` with tools denied. Keep the model, directory and initial prefix stable. Never append questions to the base or reattach parts to forks.
- Run one operation at a time per pack. A large prefill can take 15–25 minutes or longer. Wait through a busy lock or yielded call. For an interruption or mismatch, preserve and inspect the turn logs, receipt and early `session-id.txt`. Never silently re-prime or switch models.
- **Save the base and fork IDs for KV-cache reuse.** The runner writes `session.json` and `forks/NAME/session.json`. All coordinators need the same OpenCode store and original run directory to resume. Keep legacy packs in place. For a pack deliberately built with `--out` in Codex Scratch, retain its managed payload with `codex-scratch keep`.

## Check reuse and answers

Run `python3 -B "$B/scripts/ask.py" --pack "$P" --usage` after completion for local cache counts. The [verification notes](references/verification.md) cover both a small warm-cache benchmark and full-size forks with zero reported reuse. A saved session preserves the conversation. A fork can still incur the full input cost. Check the preview size before sending, combine related questions and verify narrow follow-ups locally when possible.

Treat `answer.md` as a proposal. Check consequential claims against the actual code and independent evidence. Recompute numerical examples, check whether tests ran or skipped, and separate useful connections from faulty examples. Cite paths and symbols, contradictions and missing coverage. Give the answer first, then a compact handoff with the base ID, active fork name and ID, and pack location.
