# Entrypoints

Where to make changes for each task type across the 6-bucket AGS layout (`INV-001`):

## 1. LAW (Rules, Decisions & Contracts)
- **Constitutional / governance rules:** `LAW/CANON/{CONSTITUTION,GOVERNANCE,POLICY,META,CATALYTIC,SEMANTIC}/` + sync `LAW/CANON/canon.json` and `CAPABILITY/MCP/schemas/tools.json`.
- **Changelog (required for canon/behavior/skill changes):** Root `CHANGELOG.md` (topmost entry).
- **Architecture Decision Records (ADRs):** `LAW/CONTEXT/decisions/` (use `CAPABILITY/SKILLS/governance/adr-create/` or `ADR-000-template.md`).
- **Style preferences:** `LAW/CONTEXT/preferences/` (validated against `CAPABILITY/MCP/schemas/governance/style.schema.json`).
- **Contract fixtures & schemas:** `LAW/CONTRACTS/fixtures/` (executed by `LAW/CONTRACTS/runner.py`) and `LAW/SCHEMAS/`.

## 2. CAPABILITY (Code, Skills, MCP & Tests)
- **MCP server & schemas:** `CAPABILITY/MCP/{server.py,schemas/{tools,resources}.json,schemas/governance/*.schema.json}` — launched via `LAW/CONTRACTS/ags_mcp_entrypoint.py` and verified by `CAPABILITY/MCP/verify_governance.py`.
- **Governance gates & tooling:** `CAPABILITY/TOOLS/governance/{critic.py,schema_validator.py,admission.py}`, `CAPABILITY/TOOLS/ags.py`, `CAPABILITY/TOOLS/utilities/{ci_local_gate.py,push_test_plan.py,lab_scope.py,emergency.py,review_context.py}`.
- **Catalytic runtime & primitives:** `CAPABILITY/TOOLS/catalytic/*`, `CAPABILITY/PIPELINES/*`, `CAPABILITY/PRIMITIVES/*` (`PIPELINES/` DAG → `LAW/SCHEMAS/` validation → `PRIMITIVES/` → receipts → `restore_runner.py`).
- **Skills (`ADR-017`):** `CAPABILITY/SKILLS/<category>/<skill>/` (`SKILL.md`, `run.py`, `validate.py`, `fixtures/`).
- **Tests:** `CAPABILITY/TESTBENCH/` (`01_core/`, `core/`, `catalytic/`, `integration/`, `adversarial/`, `mcp-capability-tests/`).

## 3. NAVIGATION (Maps, Prompts, Cortex & Proofs)
- **Architecture maps:** `NAVIGATION/maps/{SYSTEM_MAP.md,ENTRYPOINTS.md}`.
- **Prompt canon:** `NAVIGATION/PROMPTS/` (verified against `PROMPTS_CANON_SHA256SUMS.json` by `critic.py`).
- **Document search.** Use [`cortex_query`](../../CAPABILITY/MCP/README.md#tools) to find live policy and map sections. [Cortex](../CORTEX/README.md) explains optional cassette experiments.
- **Research connections.** Check [the graph](../../THOUGHT/LAB/_refactor/GRAPH.md), follow each edge to the owning project and verify the cited file. If the graph is unavailable, use the [Lab index](../../THOUGHT/LAB/LAB_INDEX.md) and [connection notes](../../THOUGHT/LAB/_refactor/CONNECTIONS.md).
- **Release verification.** Follow the [release guide](../PROOFS/CRYPTO_SAFE/VERIFICATION_GUIDE.md) for the named version. Recheck the candidate after any new commit.

## 4. MEMORY (Historical Archives)
- **Historical changelogs & preserved docs:** `MEMORY/ARCHIVE/`.

## 5. THOUGHT (Experimental Sandbox — `ADR-040`)
- **Active Lab experiments:** `THOUGHT/LAB/` (isolated via `THOUGHT/LAB/.agent-root` & `THOUGHT/LAB/LAB_CONTRACT.md`; exempt from main governance ceremony).
- **Experiment owners.** [CAT_CAS](../../THOUGHT/LAB/CAT_CAS/LAB_MAP.md) covers catalytic computing, [FORMULA](../../THOUGHT/LAB/FORMULA/FORMULA_MAP.md) tracks hypotheses, [FormalGen](../../THOUGHT/LAB/FORMALGEN/README.md) checks formal claims and [ORACLE](../../THOUGHT/LAB/ORACLE/) contains the visualizer.
- **Shared research.** [Platonic Idealism](../../THOUGHT/LAB/PLATONIC_IDEALISM/README.md) connects the alignment studies. [EIGEN_HOLO](../../THOUGHT/LAB/EIGEN_HOLO/) owns Eigen Buddy and HOLO. [AGENTS](../../THOUGHT/LAB/AGENTS/) includes [Swarm](../../THOUGHT/LAB/AGENTS/turbo_swarm/README.md).
- **Before starting or handing off work.** Read the [relevant board lane](../../THOUGHT/LAB/_refactor/handoffs/README.md#checkpoint-reads) and check for overlapping edits. Keep main, Lab payload and Lab boundary changes in separate commits.

## 6. INBOX (Human-Facing Review Gate)
- **Signed implementation & audit reports:** `INBOX/MM-DD-YYYY-HH-MM_DESCRIPTIVE_TITLE.md` (indexed in `INBOX/INBOX.md`, validated by `canonical-doc-enforcer` & `check_inbox_policy.py` per `DOCUMENT_POLICY.md`).
