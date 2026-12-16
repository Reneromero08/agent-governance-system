---
id: "ADR-047"
title: "Feature/Lab branch commit autonomy, laborer role separation, and push/main gates"
status: "Accepted"
date: "2026-12-08"
confidence: "High"
impact: "High"
tags: ["governance", "commit", "worktree", "agents", "lab"]
supersedes: ["ADR-008"]
---

<!-- CONTENT_HASH: 75333dcae8a4918157057ca2fd2c9e57d876782ac3da1940a3d1465206bb8002 -->

# ADR-047: Feature/Lab branch commit autonomy, laborer role separation, and push/main gates

## Context

`ADR-008` and the original Commit Ceremony in `CONTRACT.md` Rule 8 / `AGENTS.md` §10 required explicit per-commit user approval ("one commit approval = one commit") for every local `git commit`. That ceremony was introduced before isolated Git worktrees (`ADR-037`), Lab boundary isolation (`ADR-040`), and mechanical pre-commit hooks (`.githooks/pre-commit`, `lab_scope.py`, `lab_gate.py`, `critic.py`) existed, when multiple agents shared a single dirty worktree and frequently swept unrelated edits into commits.

With isolated worktrees and fail-closed mechanical hooks now in place, requiring manual per-commit approval on local feature and Lab branches creates pure friction — especially when a single task spans `LAB_PAYLOAD` and `MAIN` commits (forcing redundant back-to-back commit prompts) — while offering minimal real safety over reversible local commits.

## Decision

ADR-049 clarifies scope. This grants no permission to create extra worktrees.

1. **Autonomous local commits on feature and Lab branches (lead/verifying agents):**
   - Once checks pass, a lead or verifying agent working on a non-`main` feature/worktree branch (or pure `THOUGHT/LAB/` payload work per `ADR-040` / `LAB_CONTRACT.md`) MAY commit verified checkpoints directly without asking per-commit permission.
2. **Role separation for small/local laborer models:**
   - The right defense for small or local models (e.g., 7B-30B local LLMs, Flash/mini parallel workers) is NOT a nagging commit ceremony for every model — it is **role separation**: small/local laborers edit files in an assigned workspace or sandbox and **do not touch git** (`git add`, `git commit`, `git push`, `git reset`). The lead agent (or human) inspects the diff, runs checks, and performs git operations.
3. **Mechanical & high-impact guardrails that remain strictly enforced:**
   - **Explicit path staging only:** Never use `git add .` or `git add -A`. Stage explicit file paths only.
   - **Normal hooks mandatory:** Never pass `--no-verify` unless all 4 `STEWARDSHIP.md` conditions are met (including explicit user approval).
   - **Explicit user approval STILL REQUIRED for high-impact / irreversible actions:**
     - Direct commits on `main` outside pure Lab payload (ADR-040 and ADR-049)
     - Mutations to `LAW/CANON/` or edits/archives of existing `LAW/CONTEXT/` records (`ADR-016`)
     - `git push`, branch merges into `main`, release publications, force-pushes, or branch deletions
   - **Batch approval when ceremony applies:** When an approval prompt *is* required (e.g., a governance update or paired `LAB_PAYLOAD` + `MAIN` split), a single `"commit"` approves all listed local commits within the authorized scope, including when the owner explicitly requests the batch up front. Ask again for expanded scope (`git push` still requires explicit naming).

## Rationale

- Reversible local commits on isolated feature/Lab branches are low-risk; mechanical hooks (`.githooks/pre-commit`, `lab_scope.py`, `critic.py`, `lab_gate.py`) enforce hygiene, secret scanning, and boundary separation regardless of model capability.
- Role separation keeps weaker/local laborer models out of git entirely without throttling frontier lead agents with repetitive prompts.
- Concentrating human approval strictly on irreversible or authority-bearing operations (`push`, merges to `main`, `LAW/CANON/` changes, releases) preserves real safety while restoring velocity.

## Rollback Plan

Revert this ADR's edits to `CONTRACT.md` Rule 8 and `AGENTS.md` §10, mark `ADR-047` as `Superseded`, and restore `ADR-008` as active. No code hooks or schemas break on rollback.

## Enforcement

- `LAW/CANON/CONSTITUTION/CONTRACT.md` Rule 8 (Canon `v3.2.0`)
- `AGENTS.md` §10
- Mechanical enforcement via `.githooks/pre-commit`, `.githooks/pre-push`, `CAPABILITY/TOOLS/utilities/lab_scope.py`, and `CAPABILITY/TOOLS/governance/critic.py`
