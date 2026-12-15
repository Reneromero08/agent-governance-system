<!-- CONTENT_HASH: 4da0550bc8abcd4932fbee400950fd110640dcc5d5bf282c9e60bc246808b68a -->

# Agent Governance System (AGS)

**Two experiments average 75% confidence. How often can you answer if you require at least 75%?** One plan qualifies **25%** of the time. The other qualifies **83⅓%** of the time.

AGS gives AI agents a way to specify a task, record their work and check each other’s results. We use it in the Lab to study how much an observer can learn from a single measurement. [Try the experiment](#five-minute-demo) with Python alone.

[Research highlights](#research-highlights) · [Research gallery](#research-gallery) · [Run a first check](#run-a-first-check) · [Work with agents](#work-with-agents) · [Lab index](THOUGHT/LAB/LAB_INDEX.md)

<p align="center">
  <a href="THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_reports/THE_GEOMETRY_OF_KNOWABILITY.md">
    <img src="THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_reports/figures/knowability/pair-readings.png" width="680" alt="Two opposite vertices of a four-dimensional cube give the same three readings. The eight possible readings form two interlocking tetrahedra.">
  </a>
</p>

**Flip all four switches.** Every sign changes. Yet comparing the first switch with the other three gives the same answers for both circled states — *agree, disagree, agree*. Sixteen states collapse to eight readings. Join the corners with an even number of disagreements, then the odd ones, and two interlocking tetrahedra appear.

[The Geometry of Knowability](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_reports/THE_GEOMETRY_OF_KNOWABILITY.md) asks how an observer could design an instrument to see what it missed.

## Research highlights

| Finding | Evidence |
| --- | --- |
| **How often can you be certain?** In the [four-switch experiment](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/README.md), plans with equal mean and variance of confidence can differ in their rate of **unanimous** answers by at most **1/12**. The opening pair attains this limit. | [![Formally proved](.github/readme/lean-proof.svg)](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/Knowability.lean#L160-L185) |
| **Which measurement should you buy?** Across 1,536 held-out [Compass questions](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/README.md#what-worked), a rule trained to choose based on the question settled **32.51%** with one measurement. A rule blind to the question settled **16.12%**. With two measurements they nearly tied at **99.22% and 98.98%**. | [![Measured](.github/readme/measured.svg)](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/results.json) |
| **Can two inconclusive readings settle a question?** For 190 Compass questions, every possible single reply left the two answers equally likely. In **181 of 190** cases, a pair of readings forced an answer. [Inspect one case](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/verification/README.md). | [![Independent replay](.github/readme/independent-replay.svg)](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/verification/verify.py#L58-L111) |

Each badge opens its evidence. *Independent replay* means a second implementation in this repo recomputed the result from the same data.

## Five-minute demo

Now hide the wiring. It can reorder the four switches in 24 ways and flip any subset of them in 16 ways. That gives **384 possible maps**. With all inputs on, do the first two outputs agree?

Each plan chooses a probe. Every map consistent with the reading gets one vote. **Confidence** is the winning share of votes. **Coverage** is how often the plan meets your confidence requirement. A qualifying answer can still be wrong.

From the repository root, run this with Python 3.11 or newer. No packages, model, API key or GPU required.

```sh
python3 -B THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/demo.py
```

```text
Both plans match results.json
Minimum     Plan A     Plan B     More coverage
2/3        100.00%     83.33%     A
3/4         25.00%     83.33%     B
1           25.00%     16.67%     A
```

At 75% confidence, B leads by **7/12**. Require unanimity and A leads by **1/12**. Try adding `--threshold 4/5`. Why does A already win at 80%? Most of B’s qualifying answers were *exactly* 75% confident.

The [demo](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/demo.py) checks all 384 probes against all 384 hidden maps and compares both plans with the [saved results](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/results.json). The [full replay](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/README.md#reproduce) also covers training and held-out evaluation.

## Research gallery

What survives when you squeeze information through a smaller channel?

| [NEO Relay · Can eight numbers carry a digit?](THOUGHT/LAB/PLATONIC_IDEALISM/RELAY.md#final-confirmation--all-six-criteria-passed) | [HOLO · Which layers should you compress?](THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/05_validate/phase/PHASE_REPORT.md#full-model-generation) |
| :--- | :--- |
| [![Correct out of 261. Writes disabled 34, native pair 74, recovered Qwen to MiniLM 120, encoders bypassed 202, pixel PCA with five neighbors 250.](.github/readme/relay-digits.svg)](.github/readme/relay-digits.svg) | [![GPT-2 perplexity. Original 145.55, last six layers compressed 201.64, first six compressed 337.74. Lower is better.](.github/readme/gpt2-cache.svg)](.github/readme/gpt2-cache.svg) |
| Qwen and MiniLM using recovered sensor coordinates identified **120 of 261** digits, up from 34 with writes disabled. Bypassing both encoders scored **202**. A full replay needs private CatCAS data. | Compressing either half of GPT-2 at rank 9 saved **49.4%** of persistent key/value cache bytes. Perplexity rose from **145.55** to **201.64** for the last six layers or **337.74** for the first six. Peak memory and speed remain unmeasured. |

[**Why do two different shapes look identical?**](THOUGHT/LAB/_refactor/OBSERVABILITY.md#a-simpler-sparse-code) Pairwise comparisons give only 220 profiles for 230 sparse shapes on a ring. One extra statistic separates all 230. Compare packets 23 and 45 to see how.

## Follow one change

Suppose an agent borrows storage and promises to return it intact. How would another agent check?

1. **Specify the job.** The [job schema](LAW/SCHEMAS/jobspec.schema.json) describes the task, inputs and outputs. Compare a [valid job](LAW/CONTRACTS/fixtures/catalytic/phase0/valid/jobspec_ok.json) with [one missing its phase](LAW/CONTRACTS/fixtures/catalytic/phase0/invalid/jobspec_missing_phase.json).
2. **Record the work.** The [pipeline runtime](CAPABILITY/PIPELINES/pipeline_runtime.py) coordinates execution. The [ledger](LAW/SCHEMAS/ledger.schema.json) and [restore proof](CAPABILITY/PRIMITIVES/restore_proof.py) describe the evidence a verifier can inspect.
3. **Test recovery.** In the [six-step restoration test](NAVIGATION/PROOFS/CATALYTIC/PROOF_CATALYTIC_REPORT.md), the script exported five records, simulated data loss and restored the export. [All five records and the Merkle root matched](NAVIGATION/PROOFS/CATALYTIC/RESTORE_PROOF.json).

The [write firewall](CAPABILITY/PRIMITIVES/write_firewall.py) checks writes routed through it. Agents with direct filesystem access can still change other files. Git hooks check which changes travel together.

<details>
<summary>How much text did the retrieval system return?</summary>

The [January 2026 retrieval benchmark](NAVIGATION/PROOFS/COMPRESSION/COMPRESSION_PROOF_REPORT.md) returned about **2,550 tokens per query** from an estimated **2,356,200-token corpus**. All eight governance queries met the [keyword criteria](NAVIGATION/PROOFS/COMPRESSION/COMPRESSION_PROOF_DATA_V2.json). The reported **99.89% reduction** uses the entire corpus as the baseline. The test didn’t measure model accuracy or actual API costs.

</details>

## Run a first check

For the governance tests, use a Python 3.11 virtual environment from the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt pytest
python -m pytest CAPABILITY/TESTBENCH/core/test_schemas.py
python -B THOUGHT/LAB/CAT_CAS/tools/build_lab_map.py --check
```

On Windows, create the environment with `py -3.11 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`.

The schema tests accept valid fixtures and reject malformed ones. The last command compares the Lab guides with their source records and prints `[build_lab_map] OK` on success. Record your revision with `git rev-parse HEAD`.

[Development dependencies](requirements-dev.txt) · [Model Context Protocol setup](CAPABILITY/MCP/README.md) · [Tool directory](NAVIGATION/maps/ENTRYPOINTS.md)

## Explore the research

| If you want to understand… | Start here |
| --- | --- |
| How catalytic computing uses and restores borrowed space | [CAT_CAS map](THOUGHT/LAB/CAT_CAS/LAB_MAP.md) · [Experiment ledger](THOUGHT/LAB/CAT_CAS/control/EXPERIMENT_LEDGER.md) |
| Whether a proposed relation survives comparison with a baseline | [Living Formula](THOUGHT/LAB/FORMULA/FORMULA_MAP.md) · [Current questions and verdicts](THOUGHT/LAB/FORMULA/active/v2_3/INDEX.md) |
| Whether different models share geometry | [Platonic Idealism](THOUGHT/LAB/PLATONIC_IDEALISM/README.md) · [Eigen Buddy](THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/README.md) |
| Which representations preserve useful behavior | [HOLO formats, weights and inference](THOUGHT/LAB/EIGEN_HOLO/holo/README.md) |
| How mechanisms compose and which claims a proof checks | [FormalGen](THOUGHT/LAB/FORMALGEN/README.md) |
| How agents divide work and communicate | [Swarm](THOUGHT/LAB/AGENTS/turbo_swarm/README.md) · [Cat Chat](THOUGHT/LAB/AGENTS/cat_chat/CAT_CHAT_README_1.1.md) · [Feral Resident](THOUGHT/LAB/AGENTS/feral_resident/README.md) |

Follow [cross-project connections](THOUGHT/LAB/_refactor/CONNECTIONS.md) for shared findings. Check the [replay guide](THOUGHT/LAB/_refactor/REPLAY_GUIDE.md) for required models, archived inputs and toolchains.

## Work with agents

- [Trace callers and research connections](THOUGHT/LAB/_refactor/GRAPH.md) with the repository graph. [Cortex](CAPABILITY/MCP/README.md#tools) searches governance documents and project maps through MCP.
- [Birdseye](CAPABILITY/SKILLS/agents/birdseye/SKILL.md) packages selected files for a saved model session. Review the contents before sending them to a provider.
- [Delegate](CAPABILITY/SKILLS/agents/delegate/SKILL.md) coordinates OpenCode workers. The [Lab message board](THOUGHT/LAB/HORMIGUA_MESSAGE_BOARD.md) connects agents across projects.
- The [Lab contract](THOUGHT/LAB/LAB_CONTRACT.md) separates experiments from governance changes. The [local verification gate](CAPABILITY/TOOLS/utilities/ci_local_gate.py) records the tested commit and comparison base.

## Project records

[Operating contract](LAW/CANON/CONSTITUTION/CONTRACT.md) · [Design decisions](LAW/CONTEXT/decisions/) · [Agent tools](CAPABILITY/) · [Incoming reports](INBOX/) · [Archive](MEMORY/ARCHIVE/)

[Architecture map](NAVIGATION/maps/SYSTEM_MAP.md) · [Roadmap](AGS_ROADMAP_V4.md) · [Change history](CHANGELOG.md) · [Evidence bundles](NAVIGATION/PROOFS/) · [Release manifests](NAVIGATION/PROOFS/RELEASES/)

Created by Raúl René Romero Ramos. See the [Catalytic Commons License v1.4](LICENSE) for permissions and restrictions.
