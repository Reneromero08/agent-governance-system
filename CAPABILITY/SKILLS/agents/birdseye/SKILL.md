---
name: birdseye
description: Use for /birdseye, $birdseye, or requests to package project knowledge for Savant, query it across sessions, or check Birdseye cache reuse. Answer project questions by default. Use optional GodMode refactor mode for evidence-backed restructuring plans.
---

# /birdseye

**Version:** 1.0.0

**Status:** Active

**required_canon_version:** >=3.0.0

**The neutral Savant session is the pack.** Prime once, fork from that base for independent questions, and resume a named fork for follow-ups. Keep the large context in OpenCode. Give the user a short, source-checked answer.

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

Accept a base session ID or pack path as `P` in any request. Check the handoff first. Otherwise run `python3 -B "$B/scripts/ask.py" --packs` from the same project root. Match scope and revision. Never assume the newest session fits.

```bash
python3 -B "$B/scripts/ask.py" --pack "$P" --list
```

Use the returned full manifest `id` as `ID` after reviewing the pack. The base `ses_…` identifies the reusable session. A saved pack skips priming. On source drift keep the original, then build a fresh pack for current work. Reserve `--snapshot` for explicitly historical Q&A.

## Build only when needed

Select owners, callers, tests, conflicting reports, negative results and relevant history inside the assigned Git boundary. In AGS, use a narrow graph trace to find missing neighbors. Distinguish a cross-project sample from whole-repo coverage. If scope is unclear, propose a boundary before sending.

[The packer](scripts/pack.py) creates a fresh Git-ignored run under `LAW/CONTRACTS/_runs/birdseye/`. Set `P` to the returned `pack` path. Keep temporary tests and caches in separate disk Scratch according to your launcher. No Codex tool is required for shared runs. This small example starts from the Lab.

```bash
python3 -B "$B/scripts/pack.py" build CAT_CAS/SAVANT_PACK _refactor/board_verify.py --tokens 140000
python3 -B "$B/scripts/pack.py" check --out "$P"
python3 -B "$B/scripts/ask.py" --pack "$P" --prime
```

Paths select tracked working files including edits. With no selections, scan the chosen root. Repeat `--full FILE` for essential full text or an explicitly requested local draft. Used alone, it selects only those files. Inspect `manifest.json` for omissions, excerpts and duplicates. The default ceiling is 1M estimated tokens, adjustable up to 3.6M. Estimates use o200k_base × 1.05 or a byte fallback. Parts stay under 8.5 MiB.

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

Run `python3 -B "$B/scripts/ask.py" --pack "$P" --usage` after completion for local cache counts. The [Lab benchmark and verification notes](references/verification.md) explain the measured **96.19%** cached share across two independent forks. Saved IDs preserve continuity. Cache residency, speed and price can vary.

Treat `answer.md` as a proposal. Check consequential claims against the actual code and independent evidence. Recompute numerical examples, check whether tests ran or skipped, and separate useful connections from faulty examples. Cite paths and symbols, contradictions and missing coverage. Give the answer first, then a compact handoff with the base ID, active fork name and ID, and pack location.
