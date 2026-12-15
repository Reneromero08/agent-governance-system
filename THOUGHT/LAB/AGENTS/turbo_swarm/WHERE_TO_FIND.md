# Swarm · where to find everything

[Swarm home](README.md) · [File inventory](INVENTORY.tsv) · [Older Git paths](HISTORY.tsv)

For the original delegation system, start with the **Swarm** heading in the first note below. Then open **ADR-006** in legacy AGI and follow **`delegate_to_ant`**. For the code repair experiments, skip to [the Lab experiments](#the-lab-experiments).

## The original notes

These links open the Shizzle vault in Obsidian. All vault paths in the inventory start at the Shizzle root.

| Question | Note |
|---|---|
| Why would a worker wake up? | [AGI Notes 1 → Swarm](obsidian://open?vault=Shizzle&file=AGI%2F%F0%9F%97%92%EF%B8%8FAGI%20Notes%201.md%23Swarm) describes a dispatcher watching a work log, small models with specific skills and results going back to a lead. [AGI Notes DUMP](obsidian://open?vault=Shizzle&file=AGI%2F%E2%99%A5%20AGI%20Notes%20DUMP.md) contains the original question. |
| Where did the God Protocol and the idea of waiting for workers go? | [AGS Finished Tasks](obsidian://open?vault=Shizzle&file=AGI%2FAGS%2FArchive%2FAGS%20Finished%20Tasks%20%E2%9C%94%EF%B8%8F.md) and [AGS Notes](obsidian://open?vault=Shizzle&file=AGI%2FAGS%2F%F0%9F%93%9D%20AGS%20Notes.md). The [earlier roadmap](obsidian://open?vault=Shizzle&file=AGI%2FArchive%2FRoadmap.md) also mentions Governor, Librarian and Operator. |
| What did the Claude experiments actually cover? | [Coordination and races](obsidian://open?vault=Shizzle&file=_meta%2FSummaries%2FAGS%2FClaude%20Code%20Swarm%20-%20Summary.md), [launcher and logs](obsidian://open?vault=Shizzle&file=_meta%2FSummaries%2FAGS%2FClaude%20Code%20Swarm_1%20-%20Summary.md), [quick start](obsidian://open?vault=Shizzle&file=_meta%2FSummaries%2FAGS%2FClaude%20Code%20Swarm_2%20-%20Summary.md) and [Turbo parallel repair](obsidian://open?vault=Shizzle&file=_meta%2FSummaries%2FAGS%2FTurbo%20Swarm%20-%20Summary.md). |
| Which fixes were only proposed? | [First debugging plan](obsidian://open?vault=Shizzle&file=_meta%2FSummaries%2FAGS%2FClaude%20Swarm%20BUG%20Squasher_1%20-%20Summary.md), [extended plan](obsidian://open?vault=Shizzle&file=_meta%2FSummaries%2FAGS%2FClaude%20Swarm%20BUG%20Squasher_1%20Extended%20-%20Summary.md) and [later review of the evidence](obsidian://open?vault=Shizzle&file=_meta%2FSynthesis%2FBURIED_GEMS_FROM_RAW_CHATS.md). |

The six Swarm summaries link to originals in `AGI/AGS/AI Chats/Swarm/`. The first Claude Code Swarm summary points to **`Claude Code Swarm_3.md`**. The two Bug Squasher summaries point to different files. For the catalytic branch, use the three **GPT 5.2 Catalytic Department** summaries under `_meta/Summaries/AGS/` and `AGI/AGS/Catalytic Computing/`. The inventory distinguishes summary notes from nine original transcript locations.

## The first implementations

Use the **AGI** repository under `CCC/02_SIDE_PROJECTS/agi-legacy/AGI/` on the legacy drive. The paths in this section are relative to that repository. It contains three ways to hand work off.

| Follow this path | What to look for |
|---|---|
| **Governor → parallel CLI workers** · `CONTEXT/docs/SWARM_USAGE.md` → `SKILLS/swarm-governor/run.py` | A thread pool runs Cline workers backed by local Ollama models. The task and audit material are in `CONTEXT/research/swarm_task.json` and `CONTEXT/research/reports/SWARM_AUDIT_REPORT.md`. Earlier task lists and results survive in Git at `208f0be77` (23 Dec 2025). |
| **Governor → Manager → Ant** · `CONTEXT/decisions/ADR-006-HIERARCHICAL-AGENTS.md` → `SKILLS/manager/cli.py` → `SKILLS/manager/inference.py` | The three-tier implementation landed in `1da06aa` (27 Dec 2025). In the later layout the CLI calls `delegate_to_ant`, which calls the model with the Ant role. The tool case is `execute_ant` in `tools.py`. The standalone worker has its own entry in `SKILLS/ant/run.py`. The design pairs Qwen 2.5 7B with LFM2 2.6B. |
| **Ant pool** · `SKILLS/ant-pool/pool_manager.py` → `worker.py` → `aggregator.py` | Multi-Ant coordination landed in `31ea440` (29 Dec 2025). Look here for assigning work, spawning, recycling and scaling the pool. The CLI and cache live alongside it. |

Supporting files include `SKILLS/spawn-worker/`, `SKILLS/distributed-governance/`, `SKILLS/model-registry/`, `MODELS/registry.json`, `MCP/`, `OBSERVABILITY/` and the retry, learning and model-selection fixtures in `SKILLS/manager/fixtures/`. The original token-offloading rule is in `CONTEXT/decisions/ADR-001-token-offloading-enforcement.md`.

**Empty scaffolding.** The seven files in `DISTRIBUTED/` and `REPORTS/phase9_audit.md` are zero bytes at the legacy snapshot. For actual pool code, go to `SKILLS/ant-pool/`. For the audit, use the research report above.

## The missing folders

These are **AGS** Git paths. The dates identify the cited snapshots. Open an older version with `git show` in its owning repository. This reads the object in place and leaves the checkout alone.

| Date | Commit | Original path or event |
|---|---|---|
| 24 Dec 2025 | `a50ac7c78` | `CATALYTIC-DPT/ORCHESTRATION_ARCHITECTURE.md` · God is the user, President is the main AI, Governor is the CLI manager. |
| 26 Dec 2025 | `32a5c688a` | `CATALYTIC-DPT/LAB/ARCHITECTURE/RECURSIVE_SWARM.md` · Claude as President, Gemini CLI as Governor, Kilo workers. |
| 28 Dec 2025 | `6fe4a27c7` | `CATALYTIC-DPT/LAB/ARCHITECTURE/SWARM_ARCHITECTURE.md` · President becomes the user, Governor owns strategy and Manager handles dispatch. |
| 29 Dec 2025 | `23f049d8c` | `NAVIGATION/CORTEX/db/swarm_instructions.db` · the historical instructions database. Search the history table for `build_swarm_db.py` too. |
| 31 Dec 2025 | `c7c0ecc85` | **`CAPABILITY/TOOLS/swarm/`** · coordinator, manifests V1–V4, conversion scripts, task lists and run reports. |
| 31 Dec 2025 | `b904e6726` | **`THOUGHT/LAB/TURBO_SWARM/models_1/Coordinator/swarm_orchestrator.py`** and the design in `INBOX/research/SWARM_ARCHITECTURE.md`. |
| 5 Jan 2026 | `f9cd3f6f2` | `NAVIGATION/PROMPTS/PHASE_09/9.5_delegation-protocol.md` and `9.6_delegation-harness.md` are planning prompts. |
| 8 Dec 2026 | `af863ab88` | The Lab reorganization placed Turbo under **`THOUGHT/LAB/AGENTS/turbo_swarm/`**. The Claw is visible here before its retirement in `a86345fc1`. |

The two December 31 coordinator paths and [the current file](models_1/Coordinator/swarm_orchestrator.py) all resolve to Git blob `e4f92d9d6f8afd84ae42e1d2defb5eebe902c26b`. That verifies the same source across three paths. Changes to other files have their own records.

```sh
# AGS, from any directory in the checkout
git show a50ac7c78:CATALYTIC-DPT/ORCHESTRATION_ARCHITECTURE.md
git show 6fe4a27c7:CATALYTIC-DPT/LAB/ARCHITECTURE/SWARM_ARCHITECTURE.md
git ls-tree -r --name-only c7c0ecc85:CAPABILITY/TOOLS/swarm
git show f9cd3f6f2:NAVIGATION/PROMPTS/PHASE_09/9.5_delegation-protocol.md
```

## The Lab experiments

| Area | Files and purpose |
|---|---|
| Role contracts | [Governor and Manager](agents_skills_alpha/governor/) · [Ant tasks and fixtures](agents_skills_alpha/ant-worker/) · [directives](agents_skills_alpha/swarm-directive/) · [Qwen CLI](agents_skills_alpha/qwen-cli/) |
| Coordination | [Launcher](agents_skills_alpha/swarm-orchestrator/scripts/swarm_launcher.py) · [swarmctl](agents_skills_alpha/swarm-orchestrator/scripts/swarmctl.py) · [task polling](agents_skills_alpha/swarm-orchestrator/scripts/poll_and_execute.py) · [Governor and Ant logic](agents_skills_alpha/swarm-orchestrator/scripts/agent_loop.py) |
| Coordinator and small agents | [Coordinator notes](models_1/Coordinator/COORDINATOR.md) · [context management](models_1/Coordinator/CONTEXT_MANAGEMENT.md) · [tiny agents](models_alpha/) |
| Repair experiments | [Caddy Deluxe](models_1/swarm_orchestrator_caddy_deluxe.py) · [The Professional](models_1/swarm_orchestrator_professional.py) · [Entropy Hackers](models_1/swarm_orchestrator_entropy_hackers.py) · [Hand of Midas](models_1/swarm_orchestrator_hand_of_midas.py) |
| Other versions | [Turbo, Super Turbo, Bug Squad, Adaptive, Fallen Star and Entropy variants](models_beta/) · [four archived variants](_archive/orchestrator_variants/). Search history for `swarm_orchestrator_the_claw.py`. |
| Evidence | [Manifest generator](generate_swarm_manifest_2.py) · [events](event_logger.py) · [activity fixtures](agents_skills_alpha/agent-activity/) · [failures](failure_dispatcher.py) · [provenance ledger](provenance_ledger.py) → [shared receipt format](../../_lib/receipt.py) |

**Why an older audit can miss two orchestrators.** The [Phase 2 pack builder](../../_refactor/build_phase2_code_pack.py) checks `models_beta/` for Caddy Deluxe and The Professional and silently skips absent files. Both live in `models_1/`. Use the links above to inspect them directly.

For historical launch behavior see [ADR-029](../../../../LAW/CONTEXT/decisions/ADR-029-headless-swarm-execution.md), [ADR-042](../../../../LAW/CONTEXT/decisions/ADR-042-retire-windows-bridges.md) and [ADR-043](../../../../LAW/CONTEXT/decisions/ADR-043-retire-legacy-agent-and-utility-skills.md). The Lab preserves old skill copies even after their main counterparts retired.

## Other owners

| Owner | Connection and boundary |
|---|---|
| AGS pipelines | [SwarmRuntime](../../../../CAPABILITY/PIPELINES/swarm_runtime.py) takes a [swarm spec](../../../../LAW/SCHEMAS/swarm.schema.json) and builds a dependency graph of pipelines. [Distributed Proof of Thought](../../../../NAVIGATION/CORTEX/docs/DISTRIBUTED_PROOF_OF_THOUGHT.md) lays out the worker and verification design. The main roadmap still lists that integration as unstarted. |
| MCP | [Lab server](MCP_SWARM_SERVER/README.md) is experimental. [Old task queue review](../../_archive/mcp_experimental/MCP_MERGE_INVENTORY.md) records an open placement decision. [Main MCP](../../../../CAPABILITY/MCP/README.md) owns the primary server. |
| Cat Chat | [Old chat runner](../cat_chat/archive/legacy/run_swarm_with_chat.py) and [logger](../cat_chat/archive/legacy/swarm_chat_logger.py) show a concrete integration attempt. The [Ant API](../cat_chat/catalytic_chat/ants.py) has its [own tests](../cat_chat/tests/test_ants.py). |
| Feral Resident | [Collective coordinator](../feral_resident/collective/swarm_coordinator.py) manages residents. Both [Feral](../feral_resident/PROJECT_CARD.json) and [Turbo](PROJECT_CARD.json) mark the shared runtime bridge as deferred. |
| OpenCode and Flash | [Delegate](../../../../CAPABILITY/SKILLS/agents/delegate/SKILL.md) handles supervised jobs. [Savant pack waves](../../CAT_CAS/SAVANT_PACK/run_flash_swarm.py) and [Lab review batches](../../_refactor/run_flash_swarm_thought.py) are later applications of parallel review. |
| Other research | [Eigen Buddy training](../../EIGEN_HOLO/eigen_buddy/distill/train/train_swarm.py), [tape communication](../../CAT_CAS/4_holographic/33_mera_compression/18_swarm_tape_comm.py), [Compass SWARM248](../../CAT_CAS/active/birth_of_a_compass/automorphic_instruments/one_digit/SWARM248.md) and [Formula results](../../FORMULA/baselines/v1/reports/SWARM_RESULTS_2026-01-27.md) stay with their experiments. Filter `namesake/` for these search matches. |

## How to read the records

The 15 Dec 2026 survey used the repository graph and local Birdseye indexes for leads, then checked filenames, text, Git trees and older commits directly. The vault search used its note database, relevant notes and summaries. Private material, raw chat bodies, redundant pack copies, caches and individual transient worker logs are outside this index.

| Source | Root | Inventory snapshot | Paths | Older Git paths |
|---|---|---|---:|---:|
| `ags` | agent-governance-system | `d33241f0bdc30693b9cf77a5fd5296972145369e` | 280 | 625 |
| `legacy` | agi-legacy/AGI | `16d4a016feb19072b881dfed245f09f0f9c0a7ef` | 170 | 30 |
| `vault` | Shizzle | `a6aac4163c61d28f91cc6f4732a28798cb7ef7e0` | 42 | — |

**Inventory** records 492 paths at survey time. It includes all 106 pre-existing Turbo files. The other entries cover connected projects, designs, evidence and similarly named experiments. `tracked` and `empty` use Git blob IDs at the listed snapshots. `locator` points to an original chat through its summary. `local` marks 14 legacy fixture artifacts and five AGS run files observed outside Git. Those can expire. The tables contain no transcripts or run payloads.

**History** records one retrievable revision per selected earlier path absent from the corresponding Git snapshot. Its 655 paths cover 393 distinct blob IDs. Dates belong to the cited changes. They do not establish a creation date or a deletion date. `same_blob_path` identifies a single matching nonempty blob in the same source's inventory for 188 rows. A dash leaves the relationship open. A matching hash establishes identical bytes, without establishing why the file moved.

For another entry, use `git show 'COMMIT:PATH'` with the exact fields from the row, in the matching repository. For a binary object, check `git cat-file -s 'COMMIT:PATH'` to inspect its size. These records describe a snapshot. Keep new project files discoverable here and check the inventory whenever the layout changes.
