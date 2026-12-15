---
name: birdseye
description: Use for /birdseye, $birdseye, or a request to package project knowledge for Savant and query it across sessions. Answer project questions by default. Use the optional GodMode refactor mode for evidence-backed restructuring plans.
---

# /birdseye

**The neutral Savant session is the pack.** Give the user a knowledgeable project guide. Keep the big context in OpenCode and return a short, source-checked answer. One base can support many independent discussions.

- `/birdseye` opens the current pack or builds a scoped one and returns its orientation. If scope is unclear, propose a useful boundary before transmitting anything.
- `/birdseye pack PATHS` builds and inspects locally. Stop before sending.
- `/birdseye What did the old MERA experiments teach us about this failure?` opens a research fork. Follow-ups continue that fork.
- `/birdseye fork alternatives …` starts fresh from the same base. `/birdseye resume alternatives …` picks up its history. Accept a saved base ID or pack directory in any request.
- `/birdseye refactor …` uses a separate fork and [the GodMode playbook](references/refactor.md). Return the blueprint first. Only execute changes within the user's authorization.

## Prepare the smallest useful package

1. Set `B` to this skill's absolute directory. Look for the base ID or pack path in the handoff first. If missing, run `python3 -B "$B/scripts/ask.py" --packs` from the same project root to find saved bases by scope and revision. Choose a matching pack, set `P` to its base ID or path and inspect `--list` below. Reuse it if current and appropriate. Never guess from the most recent OpenCode session.
2. Choose the question's owners, callers, tests, conflicting reports, old attempts and relevant archived work. Include representative negative results. In AGS, use a narrow graph trace to find a missing neighbor. For a broad map start from the assigned root. Stay within the assigned workspace and Git boundary.
3. For a new pack, use [the packer](scripts/pack.py) from the project root. Allocate disk Scratch with `codex-scratch allocate birdseye --kind temp --reason "Savant project pack and session receipts"`. Set `S` to its returned payload. Keep runtime temp and caches on managed disk. From the Lab, a small example looks like this.

```bash
export TMPDIR="$S" TMP="$S" TEMP="$S"
P="$S/pack"
python3 -B "$B/scripts/pack.py" build --out "$P" CAT_CAS/SAVANT_PACK _refactor/board_verify.py --tokens 140000
python3 -B "$B/scripts/pack.py" check --out "$P"
python3 -B "$B/scripts/ask.py" --pack "$P" --prime
```

Paths select tracked working files, including current edits. With no paths, scan the chosen Git root or current directory. Repeat `--full FILE` for essential full text or an explicitly requested local draft. Used alone, it selects only those files. Inspect `manifest.json` for exclusions, full text, excerpts, duplicates and coverage. Large files, binaries, hidden paths, private-looking files and generated trees are filtered. Secret screening is heuristic. Review the actual payload for sensitive or unrelated material. Never send secrets, held-out labels or other agents' private drafts.

Aim for high information density. The default ceiling is 1M tokens. Increase up to 3.6M for a broad synthesis when useful. Estimates use o200k_base × 1.05 or a conservative byte fallback. Each part stays under 8.5 MiB. Read only the manifest summary and selected evidence into the lead's context.

## Prime once, fork for questions

Use [the runner](scripts/ask.py). Without `--send` it previews locally. Before first transmission confirm the user's request covers the selected material, question and Savant route. If authority or contents are unclear, show scope, omissions, size and destination and wait. Do not ask again for the same authorized scope. Set `ID` to the reviewed manifest's full `id`. For a saved pack, get it from `--list` and skip `--prime`.

```bash
python3 -B "$B/scripts/ask.py" --pack "$P" --prime --send "$ID"
python3 -B "$B/scripts/ask.py" --pack "$P" --list
python3 -B "$B/scripts/ask.py" --pack "$P" --fork research --send "$ID" "Where does the evidence disagree?"
python3 -B "$B/scripts/ask.py" --pack "$P" --resume research --send "$ID" "Which test would settle it?"
python3 -B "$B/scripts/ask.py" --pack "$P" --fork design --mode refactor --send "$ID" "Which dependency should we untangle first?"
```

- Prime only once. The runner attaches all parts together to `subq/subq-savant-1.4` with tools denied. A large prefill may take 15–25 minutes or longer. Wait through completion. Never launch a duplicate because a tool call yielded.
- **Save the base and fork session IDs for KV-cache reuse.** The runner records them in `session.json` and `forks/NAME/session.json`. Each turn saves its ID, question, answer, event log, usage and receipt. Use the base `ses_…` as `--pack` on later calls, even in a new chat. `--list` returns the pack ID, path and named fork IDs. Retain the payload with `codex-scratch keep "$S" --reason "Reusable Birdseye pack and OpenCode session records"` while needed. Preserve the session store too.
- Keep the model, working directory and initial prefix stable. Use `--fork` from the neutral base for independent lines. Use `--resume` on a named fork for continuity. It inherits the saved mode unless you explicitly select `--mode ask` or `--mode refactor`. Never append a question directly to the base or reattach chunks to a fork. A fork inherits the prefix. OpenCode may resend history and the provider may evict it. Report `usage.cache_read` and `cache_write` only as observed. Missing values mean unknown. A saved ID alone cannot guarantee a cache hit.
- On drift, keep the original and rebuild in a new folder for current work. Use `--snapshot` only for explicitly historical Q&A. On interrupted or mismatched sessions inspect the affected turn's logs, receipt and early `session-id.txt`. Preserve incomplete runs for review. Do not silently substitute a model or re-prime.
- Read the returned `answer.md` as a proposal. Triangulate consequential claims against the actual source and an independent signal such as an executable test, graph edge, historical receipt or competing explanation. Cite paths and symbols, name contradictions, and distinguish evidence from hypotheses. If coverage is missing, say which file would settle it. Give the user the answer first and a compact handoff with base ID, active fork name/ID and pack location.
