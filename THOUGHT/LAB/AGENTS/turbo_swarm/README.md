# Swarm

**How can one lead give small models useful work, see what happened and decide what to accept?** That question connects the first work-log idea, the Governor and Ant experiments, Turbo Swarm and today's delegation tools.

This is the Swarm home in the Lab. It was once called `TURBO_SWARM`. The original Manager and Ant code lives in **legacy AGI**. The diagrams that explain the changing names survive in **AGS Git history**.

## Find it by what you remember

| I remember… | Start here |
|---|---|
| A big brain, a work log, tiny models checking in | [The original Swarm note in Shizzle](obsidian://open?vault=Shizzle&file=AGI%2F%F0%9F%97%92%EF%B8%8FAGI%20Notes%201.md%23Swarm) · [vault map](WHERE_TO_FIND.md#the-original-notes) |
| God, President, Governor, Manager, Supervisor, Ants | [The two hierarchies below](#why-the-names-changed) · [original role prompt](agents_skills_alpha/governor/references/GOVERNOR.md) |
| A Qwen Manager handing tasks to LFM2 or a pool of Ants | [Legacy AGI implementations and tests](WHERE_TO_FIND.md#the-first-implementations) |
| A folder literally named `swarm` | [The coordinator that survived the moves](models_1/Coordinator/swarm_orchestrator.py) · [old paths, manifests and reports](WHERE_TO_FIND.md#the-missing-folders) |
| Caddy Deluxe, The Professional, Bug Squad, The Claw, Turbo | [Orchestrator families](WHERE_TO_FIND.md#the-lab-experiments) |
| Worker logs, failures, dashboard, proof of work | [Reports](agent_reporter.py) · [dispatcher](failure_dispatcher.py) · [dashboard](tui_dashboard.py) · [receipt test](tests/test_provenance_receipt.py) |
| Delegating to a lead agent today | [Delegate skill](../../../../CAPABILITY/SKILLS/agents/delegate/SKILL.md) · [managed supervision](../../../../CAPABILITY/SKILLS/agents/delegate/references/managed.md) |
| CAT Chat, Feral Resident, Flash, pipeline swarms, research experiments | [How the other projects relate](WHERE_TO_FIND.md#other-owners) |

## Why the names changed

The same word could mean different people within four days. Read the titles by **who has the decision**, then check the date.

| Responsibility | AGS · 24 Dec 2025 | AGS · 28 Dec 2025 |
|---|---|---|
| Sets intent and has the last word | God (user) | President / God (user) |
| Chooses a strategy | President (main chat) | Governor (lead model) |
| Breaks down the job and dispatches it | Governor (CLI manager) | Manager (CLI coordinator) |
| Performs a bounded task | Ant workers | Ant workers |

The [December sources](WHERE_TO_FIND.md#the-missing-folders) explain why a file named `GOVERNOR.md` calls itself **Manager (Legacy Governor)**. The [role configuration](../../../../CAPABILITY/CONFIG/swarm_config.json) lists the later first three roles. [Ant Worker](agents_skills_alpha/ant-worker/SKILL.md) has its own task contract.

**Supervisor** is a useful search term for the person or agent reviewing the work. The [managed delegate implementation](../../../../CAPABILITY/SKILLS/agents/delegate/scripts/managed.py) uses that word. Neither early hierarchy defines a separate Supervisor tier.

## What survives today

The [original note](WHERE_TO_FIND.md#the-original-notes) proposed that a work log could wake workers, give them a task and bring the result back to the lead. Follow that idea through [polling](agents_skills_alpha/swarm-orchestrator/scripts/poll_tasks.py), [the worker loop](agents_skills_alpha/swarm-orchestrator/scripts/agent_loop.py), [events](event_logger.py) and [provenance](provenance_ledger.py). These are separate pieces of the design.

The [2025 workflow report](AGENT_WORKFLOW_STATUS.md) describes an older installation. The coordinator still looks for a manifest and Qwen runner under its own directory. Both are absent there. The [Phase 9 roadmap](PHASE_9_SWARM_ROADMAP.md) marks 9.2 and 9.3 partial and 9.1, 9.5 and 9.6 unstarted. For the integration plan see [AGS Roadmap V4](../../../../AGS_ROADMAP_V4.md). Treat old launcher instructions as historical evidence.

## File records

- [Where to find everything](WHERE_TO_FIND.md) gives the routes, dates and Git commands.
- [Inventory](INVENTORY.tsv) covers the 106 pre-existing files here and related paths in AGS, legacy AGI and Shizzle. Each row identifies its owner and purpose.
- [History](HISTORY.tsv) gives a verified commit and blob for each older path. Many are earlier names for the same content.

Search the tables on demand. Start with `swarm-governor`, `ant-pool`, `delegation-protocol`, `swarm_instructions.db` or `the_claw`. The tables contain locations and identifiers only.
