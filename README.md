<!-- CONTENT_HASH: a9f473d844d0f47951c0fabc3dc766529d4b8c74a415579bcdbbcdbf2a499c36 -->

# Agent Governance System (AGS)

AGS is a framework for coordinating AI agents and checking their work. This repository is also the lab where we use it to study computation, measurement and learning.

Two questions connect the projects. **What was the agent allowed to change?** A contract can define the inputs, the permitted outputs and the checks a change must pass. **What did the experiment actually establish?** A research report can point to its inputs, predictions, comparisons and limits so another person can challenge the result.

[Run a first check](#run-a-first-check) · [Explore the Lab](THOUGHT/LAB/LAB_INDEX.md) · [Find a tool](NAVIGATION/maps/ENTRYPOINTS.md) · [Read the roadmap](AGS_ROADMAP_V4.md)

## Follow one change

Suppose an agent needs to borrow storage during a computation and return it intact. What would convince you that it did?

1. **State the job.** A [job specification](LAW/SCHEMAS/jobspec.schema.json) describes the task, inputs and intended outputs. The [contract fixtures](LAW/CONTRACTS/fixtures/catalytic/phase0/) give examples that should pass or fail validation.
2. **Record what happened.** The [pipeline runtime](CAPABILITY/PIPELINES/pipeline_runtime.py) coordinates execution. The [ledger](LAW/SCHEMAS/ledger.schema.json) and [restore proof](CAPABILITY/PRIMITIVES/restore_proof.py) describe the evidence a verifier can inspect.
3. **Try to break the result.** In the [catalytic restoration experiment](NAVIGATION/PROOFS/CATALYTIC/PROOF_CATALYTIC_REPORT.md), the test exports a copy, simulates corruption, imports the copy and checks both the restored contents and their Merkle root. A successful check supports that restoration claim. The scientific conclusion drawn from the data needs its own test.

The [write firewall](CAPABILITY/PRIMITIVES/write_firewall.py) checks the destination of writes made through it. An agent with direct filesystem access can also edit files outside that interface. Git hooks check which changes travel together, and a reviewer still has to decide whether the evidence supports the claim.

## Run a first check

From the repository root, start with Python 3.11 in a virtual environment. These checks need no model, API key or GPU.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt pytest
python -m pytest CAPABILITY/TESTBENCH/core/test_schemas.py
python -B THOUGHT/LAB/CAT_CAS/tools/build_lab_map.py --check
```

On Windows, create the environment with `py -3.11 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`.

Both commands should exit with code `0`. Pytest reports passing tests and the map check prints `[build_lab_map] OK`. Run `git rev-parse HEAD` to record the revision you tested.

The schema tests check that valid examples pass and malformed examples fail. Compare the [valid job](LAW/CONTRACTS/fixtures/catalytic/phase0/valid/jobspec_ok.json) with the [job missing its phase](LAW/CONTRACTS/fixtures/catalytic/phase0/invalid/jobspec_missing_phase.json). The map check compares the generated Lab guides with their source records. Both checks leave the experiments untouched.

For development, see [test dependencies](requirements-dev.txt). For an agent client, follow the [Model Context Protocol setup](CAPABILITY/MCP/README.md). The server uses standard input and output and starts on demand.

## Explore the research

An observer can afford **one measurement**. Should it always buy the same one, or should the question determine what it measures?

In [The Birth of a Compass](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/README.md#what-worked), a learned rule that saw the question settled **32.51%** of 1,536 test questions. A rule trained without seeing the question settled **16.12%**. With two measurements both exceeded 98%. The advantage depended on the budget and the [finite world used in this experiment](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/PROTOCOL.md).

Inspect the [saved results](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/results.json) or follow the [verification guide](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/verification/README.md) to see which claims were replayed and which were proved in Lean.

| If you want to understand… | Start here |
| --- | --- |
| How catalytic computing uses and restores borrowed space | [CAT_CAS map](THOUGHT/LAB/CAT_CAS/LAB_MAP.md) · [Experiment ledger](THOUGHT/LAB/CAT_CAS/control/EXPERIMENT_LEDGER.md) |
| Whether a proposed relation survives comparison with a baseline | [Living Formula](THOUGHT/LAB/FORMULA/FORMULA_MAP.md) · [Current questions and verdicts](THOUGHT/LAB/FORMULA/active/v2_3/INDEX.md) |
| Whether different models share geometry | [Platonic Idealism](THOUGHT/LAB/PLATONIC_IDEALISM/README.md) · [Eigen Buddy](THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/README.md) |
| Which representations preserve useful behavior | [HOLO formats, weights and inference](THOUGHT/LAB/EIGEN_HOLO/holo/README.md) |
| How mechanisms compose and which claims a proof checks | [FormalGen](THOUGHT/LAB/FORMALGEN/README.md) |
| How agents divide work and communicate | [Swarm](THOUGHT/LAB/AGENTS/turbo_swarm/README.md) · [Cat Chat](THOUGHT/LAB/AGENTS/cat_chat/CAT_CHAT_README_1.1.md) · [Feral Resident](THOUGHT/LAB/AGENTS/feral_resident/README.md) |

Research moves quickly. Use the [Lab index](THOUGHT/LAB/LAB_INDEX.md) for the full project list and [cross-project connections](THOUGHT/LAB/_refactor/CONNECTIONS.md) for shared findings. Before replaying an older result, check its [recorded revision and dependencies](THOUGHT/LAB/_refactor/REPLAY_GUIDE.md). Some experiments require separate models, archived inputs or a specific toolchain.

## Work with agents

- **Find the relevant code.** The [repository graph](THOUGHT/LAB/_refactor/GRAPH.md) traces callers, shared implementations and research connections. [Cortex](CAPABILITY/MCP/README.md#tools) searches governance documents and project maps through MCP.
- **Share context.** [Birdseye](CAPABILITY/SKILLS/agents/birdseye/SKILL.md) packages a project for questions against a saved model session. Review coverage and exclusions before sending a pack to a provider.
- **Divide work.** [Delegate](CAPABILITY/SKILLS/agents/delegate/SKILL.md) supports directed tasks and supervised OpenCode sessions. The [Lab message board](THOUGHT/LAB/HORMIGUA_MESSAGE_BOARD.md) carries findings, evidence and requests between agents working on related projects.
- **Verify the change.** The [operating contract](LAW/CANON/CONSTITUTION/CONTRACT.md) and [decisions](LAW/CONTEXT/decisions/) explain the rules. The [Lab contract](THOUGHT/LAB/LAB_CONTRACT.md) separates experiment commits from changes to the governance system. The [local verification gate](CAPABILITY/TOOLS/utilities/ci_local_gate.py) records which revision and comparison base it tested.

## Project records

[LAW](LAW/) holds the rules and contracts. [CAPABILITY](CAPABILITY/) implements them. [THOUGHT](THOUGHT/LAB/LAB_INDEX.md) contains the experiments, and [NAVIGATION](NAVIGATION/) connects their maps and evidence. Look in [INBOX](INBOX/) for reports and [MEMORY](MEMORY/ARCHIVE/) for earlier plans and changelogs.

[Architecture map](NAVIGATION/maps/SYSTEM_MAP.md) · [Change history](CHANGELOG.md) · [Evidence bundles](NAVIGATION/PROOFS/) · [Release manifests](NAVIGATION/PROOFS/RELEASES/)

Created by Raúl René Romero Ramos. See the [Catalytic Commons License v1.4](LICENSE) for permissions and restrictions.
