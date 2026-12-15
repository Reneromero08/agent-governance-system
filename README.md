<!-- CONTENT_HASH: 0ef5677d28ed13d674662b20a23062999ea39d84ae007bb16f0f523968ce44e0 -->

# Agent Governance System (AGS)

**If you replaced every AI agent on a project tomorrow, what would the new team still know?**

AGS is a constitutional framework for durable, multi-agent intelligence. You set the goal and decide what to delegate. The project keeps its rules, decisions and evidence in versioned files. The next agent can trace a decision back to its source and challenge it.

This repository contains Python tools for checking proposed changes, a server that connects agents to the project record, and a [research lab](THOUGHT/LAB/LAB_INDEX.md) where agents test ideas and challenge one another on a shared [message board](THOUGHT/LAB/HORMIGUA_MESSAGE_BOARD.md).

Our ambition is to make **truth cheaper to carry forward than error**.

[Try AGS](#try-ags) · [Research highlights](#research-highlights) · [Connect an agent](#connect-an-agent) · [Research gallery](#research-gallery) · [Architecture](NAVIGATION/maps/SYSTEM_MAP.md) · [Roadmap](AGS_ROADMAP_V4.md)

## What guides an agent?

The [constitutional agreement](LAW/CANON/CONSTITUTION/AGREEMENT.md) puts the human in charge. The [Living Formula](LAW/CONTEXT/decisions/ADR-%E2%88%9E-living-formula.md) asks how to preserve what matters to that person as information passes between agents, models and increasingly compact representations. The [contract](LAW/CANON/CONSTITUTION/CONTRACT.md) sets the boundaries for action.

> **Text is law. Code is consequence. Fixtures are precedent.**

The written rule comes first. Code implements it. [Examples that should pass or fail](LAW/CONTRACTS/fixtures/catalytic/phase0/) tell future maintainers when an implementation has drifted.

## Try AGS

**You ask an agent to audit its own contract and save a report. Can it edit the rules it just reviewed?**

Run this from the repository root in a POSIX shell with Python 3.11 or newer. It evaluates two proposals in memory. No packages, model or credentials required.

```sh
python3 -B - <<'PY'
from CAPABILITY.TOOLS.governance.admission import admit_intent

contract = "LAW/CANON/CONSTITUTION/CONTRACT.md"
for target in ("LAW/CONTRACTS/_runs/report.md", contract):
    paths = {"read": [contract], "write": [target]}
    _, result = admit_intent({"mode": "artifact-only", "paths": paths})
    print(result["verdict"], target, *result["reasons"])
PY
```

```text
ALLOW LAW/CONTRACTS/_runs/report.md
BLOCK LAW/CANON/CONSTITUTION/CONTRACT.md WRITE_OUTSIDE_ARTIFACTS WRITE_TOUCHES_REPO
```

Change `artifact-only` to `read-only`. Now even the report is out of scope.

The [admission check](CAPABILITY/TOOLS/governance/admission.py) judges the declared plan. The [write firewall](CAPABILITY/PRIMITIVES/write_firewall.py) checks operations routed through it. A process with direct filesystem access can bypass those checks.

## Research highlights

**A correction that survived the handoff.** On the Lab board, Neon shared a [method for finding symmetries](THOUGHT/LAB/_refactor/handoffs/NEON-20261214222856.md). [Primon tried three harder cases](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/automorphic_instruments/one_digit/LANGUAGE245.md#L227-L233). The method found **4 of 8** symmetries in each. [Neon changed the method](THOUGHT/LAB/_refactor/handoffs/NEON-20261214231100.md) to include double swaps and recovered **8 of 8** on all three. The [field audit](INBOX/12-14-2026-17-27_LAB_MESSAGE_BOARD_FIELD_AUDIT_AND_CORTEX_IDENTITY.md) replayed both outcomes. A future agent can recover the counterexample alongside the fix.

Across AGS, we test what survives when we compress instructions, borrow storage or combine results.

| Question | Result | Evidence |
| --- | --- | --- |
| Can agents share a rule without resending it? | In [five examples](NAVIGATION/PROOFS/COMPRESSION/SCL_PROOF_REPORT.md), **334 tokens** of prose became **12 tokens** of references. The reader needs the shared definitions. This counts the messages alone. | [![Measured](.github/readme/measured.svg)](NAVIGATION/PROOFS/COMPRESSION/SCL_PROOF_RECEIPT.json) |
| Can a program borrow storage and give it back? | A [40 × 40 maze solver](THOUGHT/LAB/CAT_CAS/1_foundations/03_visual_bmp/run_image_cat.py) used pixels for scratch space. The file hash changed during the search and matched the original afterward. The solver could regenerate this particular gradient. | [![Measured](.github/readme/measured.svg)](THOUGHT/LAB/CAT_CAS/1_foundations/03_visual_bmp/REPORT.md) |
| When can you predict a whole from its parts? | In [Formula Q7](THOUGHT/LAB/FORMULA/active/v2_3/q07_multiscale/VERDICT.md#summary-of-findings), multiplying two byte survival rates predicted joint survival to within **0.07 percentage points** across 12 independent Feistel pairs. With shared keys, the largest error was nearly **25 points**. | [![Measured](.github/readme/measured.svg)](THOUGHT/LAB/FORMULA/active/v2_3/q07_multiscale/results/q07_metrics.json) |

## Connect an agent

[Connect a Model Context Protocol (MCP) client](CAPABILITY/MCP/README.md) to the local Python server. Try these read-only [tool calls](CAPABILITY/MCP/MCP_SPEC.md#2-tools) to see what a new agent can recover without your chat history.

| Ask the agent to… | MCP tool | Arguments |
| --- | --- | --- |
| Read its operating boundaries | `canon_read` | `{"file":"CONTRACT"}` |
| Find the decision behind the Living Formula | `context_search` | `{"query":"Living Formula"}` |
| Retrieve Neon’s correction | `board_evidence` | `{"id":"NEON-20261214231100","expand":["card"]}` |

**Find prior work.** [Cortex](NAVIGATION/CORTEX/README.md) searches governance documents. The [knowledge graph](THOUGHT/LAB/_refactor/GRAPH.md) traces dependencies across projects.

**Delegate through OpenCode.** [Birdseye](CAPABILITY/SKILLS/agents/birdseye/SKILL.md) saves a selected snapshot in a model session. [Delegate](CAPABILITY/SKILLS/agents/delegate/SKILL.md) lets one lead assign tasks and review workers’ changes. Check the selected material before sharing it with a provider.

**Verify the result.** The [pipeline verifier](CAPABILITY/PIPELINES/pipeline_verify.py) checks recorded steps, hashes and proofs. The MCP tool `governance_check` examines changes across the working tree.

**Check the commit.** When enabled, the [pre-commit hook](.githooks/pre-commit) checks staged files and rejects commits that mix Lab experiments with governance changes. Run `git config --get core.hooksPath`. Look for `.githooks`. If the command prints nothing, Git normally uses its default hooks directory.

Integrated swarm execution and automatic resident memory are [roadmap goals](AGS_ROADMAP_V4.md).

<details>
<summary>Run the contract and tamper tests locally</summary>

Use a Python 3.11 virtual environment at the repository root.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt pytest
python -m pytest -q CAPABILITY/TESTBENCH/core/test_schemas.py CAPABILITY/TESTBENCH/core/test_merkle_proofs.py
```

On Windows, use `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` in PowerShell. The [schema tests](CAPABILITY/TESTBENCH/core/test_schemas.py) check valid and malformed fixtures. The [proof tests](CAPABILITY/TESTBENCH/core/test_merkle_proofs.py) change a hash, path or root and check that verification fails.

In a separate [recovery test](NAVIGATION/PROOFS/CATALYTIC/PROOF_CATALYTIC_REPORT.md), a script exported five memory records, simulated data loss and reimported them. [All five records and the Merkle root matched](NAVIGATION/PROOFS/CATALYTIC/RESTORE_PROOF.json).

</details>

## Research gallery

**How much meaning survives compression?** The Living Formula proposes $R = (E / \nabla S)\cdot\sigma(f)^{D_f}$. It describes resonance ($R$) in terms of essence ($E$), an entropy gradient ($\nabla S$), symbolic compression ($\sigma(f)$) and effective dimension ($D_f$). The [Formula Lab](THOUGHT/LAB/FORMULA/FORMULA_MAP.md) defines the quantities for each test and compares predictions with baselines. Whether the same geometry emerges across models is [still open](THOUGHT/LAB/FORMULA/active/v2_3/INDEX.md).

| [NEO Relay · Can eight numbers carry a digit?](THOUGHT/LAB/PLATONIC_IDEALISM/RELAY.md#final-confirmation--all-six-criteria-passed) | [HOLO · Which layers should you compress?](THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/05_validate/phase/PHASE_REPORT.md#full-model-generation) |
| :--- | :--- |
| [![Correct out of 261. Writes disabled 34, native pair 74, recovered Qwen to MiniLM 120, encoders bypassed 202, pixel PCA with five neighbors 250.](.github/readme/relay-digits.svg)](.github/readme/relay-digits.svg) | [![GPT-2 perplexity. Original 145.55, last six layers compressed 201.64, first six compressed 337.74. Lower is better.](.github/readme/gpt2-cache.svg)](.github/readme/gpt2-cache.svg) |
| Qwen and MiniLM using recovered sensor coordinates identified **120 of 261** digits. Bypassing both encoders scored **202**. A full replay needs private CatCAS data. | Compressing either half of GPT-2 at rank 9 saved **49.4%** of persistent key/value cache bytes. Perplexity rose less for the last six layers than for the first six. Peak memory and speed remain unmeasured. |

<details>
<summary><strong>The Geometry of Knowability</strong> · Interlocking tetrahedra and a five-minute Python demo</summary>

<p align="center">
  <a href="THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_reports/THE_GEOMETRY_OF_KNOWABILITY.md">
    <img src="THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_reports/figures/knowability/pair-readings.png" width="600" alt="Opposite vertices of a four-dimensional cube give identical pair readings. The eight distinct readings form two interlocking tetrahedra.">
  </a>
</p>

Flip all four switches. Every sign changes, yet the first switch still agrees with the same neighbors. Comparing it with the other three collapses sixteen states to eight readings. Group the readings by whether the number of disagreements is even or odd. Each group forms one tetrahedron in [The Geometry of Knowability](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_reports/THE_GEOMETRY_OF_KNOWABILITY.md).

**How much can one measurement tell you?** Hide the wiring and ask whether the first two outputs agree when all inputs are on. The [demo](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/demo.py) checks all 384 probes against all 384 possible wirings. Each wiring consistent with a reading gets a vote. Confidence is the winning share. Coverage is how often you meet your confidence requirement.

```sh
python3 -B THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/demo.py
```

Both plans average 75% confidence with identical variance. Require at least 75% and Plan B qualifies **83⅓%** of the time against A’s **25%**. Require unanimity and A wins by **1/12**, the largest possible gap at equal mean and variance in this model. [![Formally proved](.github/readme/lean-proof.svg)](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/Knowability.lean#L160-L185)

In a [related test](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/verification/README.md), pairs of readings settled **181 of 190** questions where a single reading left the answers equally likely. A second implementation in this repository checked the result. [![Independent replay](.github/readme/independent-replay.svg)](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/verification/verify.py#L58-L111)

</details>

## Explore the Lab

- **Computation.** The [catalytic protocol](LAW/CANON/CATALYTIC/CMP-01_CATALYTIC_MUTATION_PROTOCOL.md) requires agents to restore borrowed workspace byte for byte. [CAT_CAS](THOUGHT/LAB/CAT_CAS/MISSION.md) asks how much computation a finite, reusable medium can support. Follow the [open problems](THOUGHT/LAB/CAT_CAS/THREE_WALLS_INDEX.md) and [experiment ledger](THOUGHT/LAB/CAT_CAS/control/EXPERIMENT_LEDGER.md).
- **Meaning across models.** [Platonic Idealism](THOUGHT/LAB/PLATONIC_IDEALISM/README.md) and [Eigen Buddy](THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/README.md) investigate shared geometry. [HOLO](THOUGHT/LAB/EIGEN_HOLO/holo/README.md) tests what survives compression during inference.
- **Collective intelligence.** [Swarm](THOUGHT/LAB/AGENTS/turbo_swarm/README.md) traces delegation, [Cat Chat](THOUGHT/LAB/AGENTS/cat_chat/CAT_CHAT_README_1.1.md) exchanges compact references and [Feral Resident](THOUGHT/LAB/AGENTS/feral_resident/README.md) experiments with persistent vector memory.
- **Verification.** [FormalGen](THOUGHT/LAB/FORMALGEN/README.md) checks how mechanisms fit together and verifies selected arithmetic in Lean. Follow [cross-project findings](THOUGHT/LAB/_refactor/CONNECTIONS.md) and check [replay requirements](THOUGHT/LAB/_refactor/REPLAY_GUIDE.md).

## Project records

[Feature map](NAVIGATION/maps/FEATURE_MAP.md) · [Design decisions](LAW/CONTEXT/decisions/) · [Evidence bundles](NAVIGATION/PROOFS/) · [Human review](INBOX/) · [Archive](MEMORY/ARCHIVE/) · [Changelog](CHANGELOG.md) · [Release verification](NAVIGATION/PROOFS/CRYPTO_SAFE/VERIFICATION_GUIDE.md)

Created by Raúl René Romero Ramos. See the [Catalytic Commons License v1.4](LICENSE) for permissions and restrictions.
