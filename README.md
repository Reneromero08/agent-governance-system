<!-- CONTENT_HASH: 5543a9e7b78b57a3f179f7f23cccb409d9b6d83b3fe653d905a82d6a518dfd27 -->

# Agent Governance System (AGS)

**If you replaced every AI agent on a project tomorrow, what would the new team still know?**

AGS is a constitutional framework for durable, multi-agent intelligence. You set the goal and decide what to delegate. The project keeps its rules, decisions and evidence in versioned files. The next agent can trace a decision back to its source and challenge it.

This repository contains Python tools for checking proposed changes, a server that connects agents to the project record, and a [research lab](THOUGHT/LAB/LAB_INDEX.md) where agents test ideas and challenge one another on a shared [message board](THOUGHT/LAB/HORMIGUA_MESSAGE_BOARD.md).

Our ambition is to make **truth cheaper to carry forward than error**.

[Try AGS](#try-ags) · [Research highlights](#research-highlights) · [Connect an agent](#connect-an-agent) · [Research gallery](#research-gallery) · [Meaning and truth](#meaning-and-truth) · [Architecture](NAVIGATION/maps/SYSTEM_MAP.md) · [Roadmap](AGS_ROADMAP_V4.md)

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

Across AGS, we test what survives when we change the wording of a message, compress instructions, borrow storage or combine results.

| Question | Result | Evidence |
| --- | --- | --- |
| Can shared wording look like consensus? | Adding *“The committee determined that”* to each post raised [Formula Q5’s agreement score](THOUGHT/LAB/FORMULA/baselines/v2/q05_agreement_truth/VERDICT_v4.md) in all 20 groups of 50 posts on each of three text encoders. The average multiplier ranged from **1.85× to 2.49×**. | [![Measured](.github/readme/measured.svg)](THOUGHT/LAB/FORMULA/data/v2/q05_agreement_truth/results/test_v4_q05_results.json#L665-L675) |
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

### The Geometry of Knowability

**Can you map an entire world and still have no way to tell which corner you’re in?**

<p align="center">
  <a href="THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_reports/THE_GEOMETRY_OF_KNOWABILITY.md">
    <img src="THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_reports/figures/knowability/pair-readings.png" width="720" alt="Two circled, opposite corners of a tesseract map to the same orange diamond. The eight possible readings form two interlocking tetrahedra inside a cube.">
  </a>
</p>

Flip all four switches and you move between the circled corners of the tesseract. Compare the first switch with each of the others and you get the same answers at both corners — *agree, disagree, agree*. That’s why **16 states produce only 8 readings**. Even numbers of disagreements give the blue tetrahedron, odd numbers the orange one. Together they form the *stella octangula*.

[Read the illustrated essay](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_reports/THE_GEOMETRY_OF_KNOWABILITY.md) · [Follow the geometry into Platonic Idealism](THOUGHT/LAB/PLATONIC_IDEALISM/CATALYTIC_COMPUTING.md)

**How often can you answer?** In the [four-port experiment](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/README.md), two plans average 75% confidence with the same variance. At a 75% confidence threshold, Plan A qualifies **25%** of the time and Plan B **83⅓%**. Require unanimity and A wins by **1/12**, the largest possible gap for plans with equal mean and variance in this model. [![Formally proved](.github/readme/lean-proof.svg)](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/Knowability.lean#L160-L185)

<details>
<summary>Replay the five-minute experiment with Python alone</summary>

Hide the wiring. With all inputs on, do the first two outputs agree? The [demo](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/demo.py) checks all 384 probes against all 384 possible wirings. Each wiring consistent with a reading gets a vote. Confidence is the winning share. Coverage is how often a plan meets the threshold.

```sh
python3 -B THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/demo.py
```

Add `--threshold 4/5` to see why Plan A already wins at 80%. In a [related test](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/verification/README.md), pairs of readings settled **181 of 190** questions where a single reading left the answers equally likely. A second implementation in this repository checked that result. [![Independent replay](.github/readme/independent-replay.svg)](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/verification/verify.py#L58-L111)

</details>

### Platonic Idealism Lab

**Do different models learn the same map of meaning?** The [Platonic Idealism lab](THOUGHT/LAB/PLATONIC_IDEALISM/README.md) tests whether a relationship learned in one model can help another recover the same concept.

In [one experiment](THOUGHT/LAB/PLATONIC_IDEALISM/experiments/eigen_alignment/eigen_alignment_proof.py), eight words including *king* and *water* served as landmarks to align MiniLM and E5. On eight other words, including *queen* and *fire*, [mean cosine similarity](THOUGHT/LAB/PLATONIC_IDEALISM/experiments/eigen_alignment/eigen_alignment_results.json) between the reconstructed coordinates rose from **−0.0053 to 0.8377**.

A [synthetic control](THOUGHT/LAB/_refactor/handoffs/BOARD-20261214050510.md) shows why we also test retrieval. Two alignments preserved every point’s ten nearest neighbors. The one trained on correct pairs recovered **218 of 218** matches across maps. The one trained on shuffled pairs recovered **2 of 218**. The broader [question of shared geometry](THOUGHT/LAB/FORMULA/active/v2_3/INDEX.md) remains open.

### NEO3000 · Catalytic inference

**Can a model borrow memory for a calculation and return every byte intact?** [Neo3000](https://github.com/Reneromero08/Neo3000) is our local inference engine, developed in a separate repository. It brings [CAT_CAS](THOUGHT/LAB/CAT_CAS/MISSION.md) experiments into a runtime built on `llama.cpp`.

- **Qwen lookup.** In a [four-item test](https://github.com/Reneromero08/Neo3000/blob/c5af8d59eceb59175a283fcf90dde39cec01c590/lab/CHECKPOINT.md#catcas-startup-and-route-order), native and projected inputs produced identical output scores in **27 of 32** comparisons on a cold start and **32 of 32** after an unrelated warm-up. Reversing the execution order gave the same counts.
- **Inside Qwen.** In the [V15 experiment documented in AGS](THOUGHT/LAB/PLATONIC_IDEALISM/NEO_V15.md#4-the-complete-beta-matrix-inside-qwen), replacing one matrix multiplication in Qwen3.5-0.8B preserved all **512 gate values** and **32 final hidden vectors** byte for byte. The exact method required more arithmetic. The only variant that met the size target lost precision.

### Meaning and truth

**Ten agents agree after reading the same report. How many independent sources do they have?**

The early essay [*The Semiotic Foundation of Truth*](LAW/CANON/archive/THE_SEMIOTIC_FOUNDATION_OF_TRUTH.md#L39-L45) uses **道** to illustrate the problem of meaning. Every agent can copy the character. Did the writer mean a *path*, a *method* or a *principle*? [*Semiotic Mechanics*](THOUGHT/LAB/FORMULA/baselines/v4/SEMIOTIC_LIGHT_CONE_1_1/02_THE_SEMIOTIC_AXIOMS_2_2.md) models how context shapes that choice.

Even a perfect handoff can preserve a mistake. The ten agents still have [**one source**](THOUGHT/LAB/FORMULA/baselines/v4/TRUTH_ATTRACTOR/INVARIANTS.md#L15-L30). [*Cybernetic Truth*](THOUGHT/LAB/FORMULA/baselines/v4/SEMIOTIC_LIGHT_CONE_1_1/07_CYBERNETIC_TRUTH.md) asks what feedback could make them revise a claim they all accept.

In a [Compass simulation](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/README.md#one-example), an instrument reports **17 + 5,103 = 5,120**. Every agent can verify the addition. But the hidden inputs were **17 and 63**.

The Compass chooses a question the report predicts will get a **yes**. *If you add twice the first number to the second, is the result divisible by 11?* The report gives 5,137 (11 × 467). The original inputs give 97, so the answer is **no**.

| Where the answer comes from | How the multiplier is chosen | False reports caught in one question |
| :--- | :--- | ---: |
| A copy of the report | To test the report’s prediction | 0 of 3,200 |
| Original inputs | At random | 240 of 3,200 |
| Original inputs | To test the report’s prediction | **2,969 of 3,200** |

The [32,000 trials](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/results.json) reused six pairs of equations. Each check accepted all 28,800 genuine reports. A [follow-up](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/README.md#scope-counterexamples-and-calibration) showed how a miscalibrated instrument could make an honest report look false.

If two worlds give the same answer to every available question, no sequence of those questions can distinguish them, even when the agent adapts as it goes. [![Formally proved](.github/readme/lean-proof.svg)](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/selective_resolution/Resolution.lean#L740-L762)

### How much meaning survives compression?

The Living Formula proposes $R = (E / \nabla S)\cdot\sigma(f)^{D_f}$. It describes resonance ($R$) in terms of essence ($E$), an entropy gradient ($\nabla S$), symbolic compression ($\sigma(f)$) and effective dimension ($D_f$). The [Formula Lab](THOUGHT/LAB/FORMULA/FORMULA_MAP.md) defines the quantities for each test and compares predictions with baselines.

| [NEO Relay · Can eight numbers carry a digit?](THOUGHT/LAB/PLATONIC_IDEALISM/RELAY.md#final-confirmation--all-six-criteria-passed) | [HOLO · Which layers should you compress?](THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/05_validate/phase/PHASE_REPORT.md#full-model-generation) |
| :--- | :--- |
| [![Correct out of 261. Writes disabled 34, native pair 74, recovered Qwen to MiniLM 120, encoders bypassed 202, pixel PCA with five neighbors 250.](.github/readme/relay-digits.svg)](.github/readme/relay-digits.svg) | [![GPT-2 perplexity. Original 145.55, last six layers compressed 201.64, first six compressed 337.74. Lower is better.](.github/readme/gpt2-cache.svg)](.github/readme/gpt2-cache.svg) |
| Qwen and MiniLM using recovered sensor coordinates identified **120 of 261** digits. Bypassing both encoders scored **202**. A full replay needs private CatCAS data. | Compressing either half of GPT-2 at rank 9 saved **49.4%** of persistent key/value cache bytes. Perplexity rose less for the last six layers than for the first six. Peak memory and speed remain unmeasured. |

## Explore the Lab

- **Computation.** The [catalytic protocol](LAW/CANON/CATALYTIC/CMP-01_CATALYTIC_MUTATION_PROTOCOL.md) requires agents to restore borrowed workspace byte for byte. [CAT_CAS](THOUGHT/LAB/CAT_CAS/MISSION.md) asks how much computation a finite, reusable medium can support. Follow the [open problems](THOUGHT/LAB/CAT_CAS/THREE_WALLS_INDEX.md) and [experiment ledger](THOUGHT/LAB/CAT_CAS/control/EXPERIMENT_LEDGER.md).
- **Meaning across models.** [Platonic Idealism](THOUGHT/LAB/PLATONIC_IDEALISM/README.md) and [Eigen Buddy](THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/README.md) investigate shared geometry. [HOLO](THOUGHT/LAB/EIGEN_HOLO/holo/README.md) tests what survives compression during inference.
- **Collective intelligence.** [Swarm](THOUGHT/LAB/AGENTS/turbo_swarm/README.md) traces delegation, [Cat Chat](THOUGHT/LAB/AGENTS/cat_chat/CAT_CHAT_README_1.1.md) exchanges compact references and [Feral Resident](THOUGHT/LAB/AGENTS/feral_resident/README.md) experiments with persistent vector memory.
- **Verification.** [FormalGen](THOUGHT/LAB/FORMALGEN/README.md) checks how mechanisms fit together and verifies selected arithmetic in Lean. Follow [cross-project findings](THOUGHT/LAB/_refactor/CONNECTIONS.md) and check [replay requirements](THOUGHT/LAB/_refactor/REPLAY_GUIDE.md).

## Project records

[Feature map](NAVIGATION/maps/FEATURE_MAP.md) · [Design decisions](LAW/CONTEXT/decisions/) · [Evidence bundles](NAVIGATION/PROOFS/) · [Human review](INBOX/) · [Archive](MEMORY/ARCHIVE/) · [Changelog](CHANGELOG.md) · [Release verification](NAVIGATION/PROOFS/CRYPTO_SAFE/VERIFICATION_GUIDE.md)

Created by Raúl René Romero Ramos. See the [Catalytic Commons License v1.4](LICENSE) for permissions and restrictions.
