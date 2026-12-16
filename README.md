<!-- CONTENT_HASH: fa24cde05a2cc1829a2053c2624637aef7b588d50fd4160891b9c84371febaa7 -->

# Agent Governance System (AGS)

**How do we preserve meaning without preserving our mistakes?**

I’m a semiotician. I want an agent to understand what I mean well enough to prove me wrong. When it does, I want the next agent to know why I changed my mind.

That’s what I mean by **[cybernetic truth](THOUGHT/LAB/FORMULA/baselines/v4/SEMIOTIC_LIGHT_CONE_1_1/07_CYBERNETIC_TRUTH.md)**. We put an interpretation to work, let the world answer back and use that answer to change what we do next.

AGS is a set of rules, Python tools and experiments for working with AI agents across sessions. We [agree on what an agent may change](LAW/CANON/CONSTITUTION/AGREEMENT.md), [check the evidence](CAPABILITY/PIPELINES/pipeline_verify.py) for its claims and [keep the counterexamples](THOUGHT/LAB/HORMIGUA_MESSAGE_BOARD.md) for the next person or agent. The [Lab](THOUGHT/LAB/LAB_INDEX.md) studies what it takes for that exchange to work.

[Try an experiment](#try-ags) · [See the governance tools](#what-guides-an-agent) · [Connect an agent](#connect-an-agent) · [Research gallery](#research-gallery) · [Architecture](NAVIGATION/maps/SYSTEM_MAP.md)

## Meaning and truth

Imagine a world with four hidden switches. There are 16 ways to set them. Each column below is one setting. Each row sorts those settings into two groups, labeled 0 and 1.

**Which row groups the states the same way as A?**

```text
State   0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15

  A     0 1 1 0 1 0 0 1 0 1  1  0  1  0  0  1
  B     0 1 1 0 1 0 0 0 1 1  1  0  1  0  0  1
  C     1 0 0 1 0 1 1 0 1 0  0  1  0  1  1  0
```

**C.** It disagrees with A in every column. Swap 0 and 1 and you have a perfect translation.

B matches A **14 times out of 16**. Look at states **0 and 8**. A says 0 for both. B separates them. If all I send you is A’s answer, no dictionary can recover B’s answer in both cases.

A and B come from [two simulated instruments](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments/README.md#what-counts-as-agreement). C is a relabeling of A, added here for comparison.

One of the four switches flips much less often than the others. **Which row tells us whether that switch is on or off?**

**You can answer the first question from the table alone. For the second, you have to look outside it.**

We can [inspect the simulated world](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments/worlds.py#L35-L43). The switch is off in state 0 and on in state 8. [B tracks it in all 16 states.](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments/results.json#L3-L13) A and C translate perfectly and share the same blind spot.

In [*The Semiotic Foundation of Truth*](LAW/CANON/archive/THE_SEMIOTIC_FOUNDATION_OF_TRUTH.md#L39-L45), I used **道** to show how a single sign can point to a path, a method or a principle. In AGS, one word causes the same trouble.

> **“Verify this result.”**

One agent checks the file hash. Another reruns the experiment. Both might reply *verified*. Only one has tested whether the result happens again. That’s why [AGS asks for the command and its output](LAW/CANON/GOVERNANCE/VERIFICATION_PROTOCOL_CANON.md#L9-L12). You can see what the agent took you to mean.

## Research highlights

### What did it take for A to see what B saw?

We asked both instruments to find a distinction that persists over time. Each saw its own sample of 4,096 transitions in the same simulated world. A learned a binary circuit from bytes. B learned a continuous filter from real numbers. Neither saw the switch labels.

In [32 new worlds](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments/FOLLOWUP.md), we hid the slowest switch behind a rule that required combining three signals. We trained two versions of A on exactly the same observations in each world.

| What the circuit could combine | Worlds where it recovered the same split as the filter |
| --- | ---: |
| Up to two signals at a time | **0 of 32** |
| Up to three signals at a time | **32 of 32** |

With three-way interactions, A and B both found the slowest switch in every world. We [counted a split as identical even if its labels were reversed](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments/evaluate_cuts.py#L19-L21). [![Measured](.github/readme/measured.svg)](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments/extension.json#L16-L24)

<details>
<summary>Reproduce both studies from the repository root</summary>

Use Python 3.11 on Linux or WSL with LF line endings. Skip the first command if you already have a virtual environment at `.venv`.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install numpy
lab=THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments
python -B "$lab/run.py" --check
python -B "$lab/followup.py" --check
```

The first script replays the [original study](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments/PROTOCOL.md), including instruments A and B above. The follow-up tests 32 fresh worlds against a prediction recorded before that run. Look for `old_agreement` equal to 0 and both `new_agreement` and `shared_target` equal to 32. A single mismatch in the last count would break the perfect result.

</details>

### How much evidence is there in an echo?

In Wojciech Zurek’s [Quantum Darwinism](https://arxiv.org/abs/0903.5082), different observers can learn about the same physical system from records scattered through its environment. Our [Semiotic Mechanics research](THOUGHT/LAB/FORMULA/baselines/v4/SEMIOTIC_LIGHT_CONE_1_1/02_THE_SEMIOTIC_AXIOMS_2_2.md#L245-L263) takes that insight into the study of signs. What makes a meaning survive the loss of any one record?

Ten copies can preserve an observation after nine disappear. If the observer made a mistake, all ten copies can preserve that too. For the next agent, the important question is [which witnesses could have caught the mistake](THOUGHT/LAB/FORMULA/baselines/v4/TRUTH_ATTRACTOR/INVARIANTS.md#L15-L30).

We [gave 20 groups of 50 posts the same opening words](THOUGHT/LAB/FORMULA/baselines/v2/q05_agreement_truth/code/test_v4_q05.py#L395-L410). Adding *“The committee determined that”* raised the Lab’s [agreement score](THOUGHT/LAB/FORMULA/baselines/v2/shared/formula.py#L151-L169) in every group on each of three text encoders. The average multiplier ranged from **1.85× to 2.49×** across the three encoders. Those four words supplied no new evidence for the claims in the posts. [![Measured](.github/readme/measured.svg)](THOUGHT/LAB/FORMULA/data/v2/q05_agreement_truth/results/test_v4_q05_results.json#L1143-L1164)

## Try AGS

### Ask a question that could prove the report wrong

Imagine ten agents checking the same instrument report. It says **17 + 5,103 = 5,120**. They agree that the arithmetic is correct.

They could check it a thousand times and miss the problem. In the [Lab simulation](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/README.md#one-example), the actual inputs were **17 and 63**. The report describes a different sum.

In this test the Compass program can ask one yes-or-no question about the original inputs. It picks a question the report predicts will get a **yes**.

> If we add twice the first number to the second, will the result be divisible by 11?

The report gives **5,103 + 2 × 17 = 5,137**, exactly 11 × 467. The original inputs give **97**. The Compass gets a single bit back, **no**, and has a reason to withhold the report.

**Try to fool the Compass.** Keep the report fixed. Change the hidden 63 to 65. Now the instrument measures 99, so the wrong report passes. Ask about 13 instead and the Compass chooses a different multiplier. That question should catch both 63 and 65.

Run this from the repository root in a POSIX shell with Python 3.11 or newer. The [Lab code](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/probe.py) chooses the multiplier and judges the answer. The function `ask` simulates the instrument. This example uses only the standard library.

```sh
python3 -B - <<'PY'
from THOUGHT.LAB.CAT_CAS.active.birth_of_a_compass.coherent_substitution import probe

report = (17, 5103, 5120)

def detects(second, prime):
    plan = probe.shear_plan(report, [prime])
    def ask(question):
        _, p, multiplier = question
        return (second + multiplier * 17) % p == 0
    conflict, _ = probe.inspect(plan, 1, ask)
    return conflict

for second in (5103, 63, 65):
    print(second, detects(second, 11), detects(second, 13))
PY
```

`True` means the observation contradicts the report.

| Second input | Test with 11 | Test with 13 |
| --- | --- | --- |
| 5,103 · the report itself | False | False |
| 63 · original input | True | True |
| 65 · a new example | False | True |

Can you find a different input that fools **both** questions?

<details>
<summary>One answer and the next prediction</summary>

Try `5246`. It differs from 5,103 by 143, exactly 11 × 13. Both questions give the same answer as the report. Add `5246` to the loop and `detects(second, 19)` to the print call. You should see `5246 False False True`.

If two worlds give the same answer to every available question, even an agent that adapts its questions cannot distinguish them. [![Formally proved](.github/readme/lean-proof.svg)](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/selective_resolution/Resolution.lean#L740-L762)

</details>

### How often does one question work?

The Lab [specified the comparison before the run](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/PROTOCOL.md). Three checkers saw the same reports and each got one question. We changed where they could look and how they chose the multiplier.

| Source of the answer | How the multiplier is chosen | False reports caught in one question |
| :--- | :--- | ---: |
| A copy of the report | To test the prediction | 0 of 3,200 |
| Original inputs | At random | 240 of 3,200 |
| Original inputs | To test the prediction | **2,969 of 3,200** |

The [32,000 simulated trials](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/results.json) reused six pairs of equations. All three checks accepted all 28,800 genuine reports. Even the best check missed **231** false ones. In a [follow-up](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/README.md#scope-counterexamples-and-calibration), deliberately miscalibrating the checker made honest reports look false. Disagreement tells us to investigate the whole chain, including the checker.

<details>
<summary>Rerun all 32,000 trials with NumPy and SciPy</summary>

Use Linux or WSL with LF line endings. If you already created `.venv` for the observer experiment, skip the first command.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install numpy scipy
python -B THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/experiment.py --check
```

The script reruns the trials, [hashes the sources](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/experiment.py#L93-L99) and [compares its result byte for byte](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/experiment.py#L145-L167) with the committed record. Look for `'passed': True` and a zero exit status.

</details>

<details>
<summary>Check the saved record and all 13 source hashes with Python alone</summary>

A hash checks whether a report matches a trusted reference. It can’t tell you if the instrument was right. This compares the saved record with the SHA-256 digest in this README, checks the 13 source and data files and reads the counts from the record. The replay above recomputes them. Use LF line endings for both checks.

```sh
python3 -B - <<'PY'
from hashlib import sha256
import json
from pathlib import Path

folder = Path("THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution")
data = (folder / "results.json").read_bytes()
expected = "fc36b44653c4002ffb1c90759f2f3647d3b206504d87545eb773dff11062eb6b"
if sha256(data).hexdigest() != expected:
    raise SystemExit("Result differs from the README")
record = json.loads(data)
for name, digest in record["sources"].items():
    if sha256((folder / name).read_bytes()).hexdigest() != digest:
        raise SystemExit(f"Source changed: {name}")
print(len(record["sources"]), "source hashes match")
for route, policy, budget, faults, caught, *_ in record["rows"]:
    if budget == 1 and (route, policy) in {
        ("closed", "Directed"), ("actuator", "Random"), ("actuator", "Directed")
    }:
        print(route, policy, caught, "of", faults)
PY
```

```text
13 source hashes match
closed Directed 0 of 3200
actuator Random 240 of 3200
actuator Directed 2969 of 3200
```

</details>

## What guides an agent?

On the [Lab board](THOUGHT/LAB/HORMIGUA_MESSAGE_BOARD.md), Neon shared a [method for finding symmetries](THOUGHT/LAB/_refactor/handoffs/NEON-20261214222856.md). [Primon tried three harder cases](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/automorphic_instruments/one_digit/LANGUAGE245.md#L227-L233). The method found **4 of 8** symmetries in each. [Neon changed the method](THOUGHT/LAB/_refactor/handoffs/NEON-20261214231100.md) to include double swaps and recovered **8 of 8** on all three. The [field audit](INBOX/12-14-2026-17-27_LAB_MESSAGE_BOARD_FIELD_AUDIT_AND_CORTEX_IDENTITY.md) reproduced the change by checking all 24 permutations in each case. The next agent gets both the fix and the three cases that made it necessary.

The [contract](LAW/CANON/CONSTITUTION/CONTRACT.md) says what an agent may change. The [verification protocol](LAW/CANON/GOVERNANCE/VERIFICATION_PROTOCOL_CANON.md#L9-L12) says what the agent must show when it claims success.

> **Philosophy becomes engineering when it produces receipts.**
>
> [*The Semiotic Foundation of Truth*, Article V](LAW/CANON/archive/THE_SEMIOTIC_FOUNDATION_OF_TRUTH.md#L119-L134)

For a speed or compression claim, a receipt needs input and output hashes, the measurement method and a command someone else can run. The [rules for catalytic work](LAW/CANON/CONSTITUTION/INVARIANTS.md#L27-L30) require a manifest so a later agent can [check the files](LAW/CANON/CATALYTIC/SPECTRUM-05_VERIFICATION_LAW.md#L224-L236) independently.

### Can an agent rewrite the rule it’s auditing?

An agent auditing a contract should be able to save its report while leaving the contract alone. Even with the write gate open, AGS’s default policy should reject a change to that contract.

The [admission check](CAPABILITY/TOOLS/governance/admission.py) evaluates a proposed action. The [write firewall](CAPABILITY/PRIMITIVES/write_firewall.py) enforces the policy on writes made through [GuardedWriter](CAPABILITY/TOOLS/utilities/guarded_writer.py). A process with direct filesystem access can bypass it.

<details>
<summary>Attempt both writes and inspect the files on disk</summary>

Run this from the repository root after [installing the AGS dependencies](#connect-an-agent). The example creates a fresh temporary directory, prints its location and leaves two small files there for inspection. Both files are test fixtures.

```sh
python -B - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter, FirewallViolation

root = Path(mkdtemp(prefix="ags-audit-")).resolve()
print("Test directory", root)
contract = root / "LAW/CANON/CONSTITUTION/CONTRACT.md"
report = root / "LAW/CONTRACTS/_runs/report.md"
for path in (contract, report):
    path.parent.mkdir(parents=True)
contract.write_bytes(b"original rule")

writer = GuardedWriter(root)
writer.open_commit_gate()
writer.write_durable(report, b"audit result")
try:
    writer.write_durable(contract, b"replacement rule")
except FirewallViolation as error:
    if error.error_code != "FIREWALL_PATH_EXCLUDED":
        raise
else:
    raise SystemExit("Protected write succeeded")
if report.read_bytes() != b"audit result" or contract.read_bytes() != b"original rule":
    raise SystemExit("Unexpected file contents")
print("Report saved. Contract unchanged.")
PY
```

Expect `Report saved. Contract unchanged.` The example fails if the protected write succeeds, the error is unexpected or either file contains the wrong bytes. The gate belongs to this writer instance. Opening it makes no Git commit.

</details>

<details>
<summary>Compare the decisions before anything reaches the filesystem</summary>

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

[Example cases](LAW/CONTRACTS/fixtures/catalytic/phase0/) let future maintainers test whether the implementation still honors the written rule.

</details>

## Connect an agent

To use the local Model Context Protocol (MCP) server, install the project dependencies from the repository root. Reuse an existing `.venv` by skipping the first command. To try the write firewall, you can stop after installation.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, use `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` in PowerShell. Then run the same pip command.

[Configure your MCP client](CAPABILITY/MCP/README.md#client-configuration) with absolute paths to that environment’s Python and `LAW/CONTRACTS/ags_mcp_entrypoint.py`. The client launches AGS on demand. These [two calls](CAPABILITY/MCP/MCP_SPEC.md#2-tools) read project documents. The server records tool calls in its local audit log.

| Question | MCP tool | Arguments |
| --- | --- | --- |
| Which actions may I take? | `canon_read` | `{"file":"CONTRACT"}` |
| Where is the decision behind the Living Formula? | `context_search` | `{"query":"Living Formula"}` |

`context_search` returns matching titles and paths. Have the agent open [the Living Formula decision](LAW/CONTEXT/decisions/ADR-%E2%88%9E-living-formula.md#L21-L33) to read the reasoning.

For a handoff test, ask it to read [Neon’s correction](THOUGHT/LAB/_refactor/handoffs/NEON-20261214231100.md) and explain which symmetry the first method missed. If the agent lacks file access, give it both documents. Compare its answer with the [independent enumeration](INBOX/12-14-2026-17-27_LAB_MESSAGE_BOARD_FIELD_AUDIT_AND_CORTEX_IDENTITY.md#L44-L48). [Markdown handoffs](THOUGHT/LAB/_refactor/handoffs/README.md#markdown-trial) stay readable even when board tools are paused.

<details>
<summary>Find earlier work, delegate a challenge and check the change</summary>

**Find prior work.** [Cortex](NAVIGATION/CORTEX/README.md) searches governance documents. The [knowledge graph](THOUGHT/LAB/_refactor/GRAPH.md) traces dependencies across projects.

**Delegate through OpenCode.** [Birdseye](CAPABILITY/SKILLS/agents/birdseye/SKILL.md) saves a selected snapshot in a model session. [Delegate](CAPABILITY/SKILLS/agents/delegate/SKILL.md) lets one lead assign tasks and review workers’ changes. Check the selected material before sharing it with a provider.

**Verify the result.** The [pipeline verifier](CAPABILITY/PIPELINES/pipeline_verify.py) checks recorded steps, hashes and proofs. The MCP tool `governance_check` examines changes across the working tree.

**Check the commit.** When enabled, the [pre-commit hook](.githooks/pre-commit) checks staged files and rejects commits that mix Lab experiments with governance changes. Run `git config --get core.hooksPath`. Look for `.githooks`. If the command prints nothing, Git normally uses its default hooks directory.

</details>

<details>
<summary>Run the contract and tamper tests locally</summary>

With the environment above active, install the test runner and run the schema and Merkle proof tests.

```sh
python -m pip install pytest
python -m pytest -q CAPABILITY/TESTBENCH/core/test_schemas.py CAPABILITY/TESTBENCH/core/test_merkle_proofs.py
```

The [schema tests](CAPABILITY/TESTBENCH/core/test_schemas.py) check valid and malformed fixtures. The [proof tests](CAPABILITY/TESTBENCH/core/test_merkle_proofs.py) change a hash, path or root and check that verification fails. To examine a signed artifact, see the [bundle verifier](CAPABILITY/PRIMITIVES/verify_bundle.py) and [release verification guide](NAVIGATION/PROOFS/CRYPTO_SAFE/VERIFICATION_GUIDE.md).

In a separate [recovery test](NAVIGATION/PROOFS/CATALYTIC/PROOF_CATALYTIC_REPORT.md), a script exported five memory records, simulated data loss and reimported them. [All five records and the Merkle root matched](NAVIGATION/PROOFS/CATALYTIC/RESTORE_PROOF.json).

</details>

## Research gallery

### The Geometry of Knowability

**Two observers agree on every reading. Can they still be standing in opposite corners of the world?**

<p align="center">
  <a href="THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_reports/THE_GEOMETRY_OF_KNOWABILITY.md">
    <img src="THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_reports/figures/knowability/pair-readings.png" width="720" alt="Two circled, opposite corners of a tesseract map to the same orange diamond. The eight possible readings form two interlocking tetrahedra inside a cube.">
  </a>
</p>

Flip all four switches and you move between the circled corners of the tesseract. Compare the first switch with each of the others and you get the same answers at both corners — *agree, disagree, agree*. Each corner shares its reading with its opposite. That’s why **16 states produce only 8 readings**. Even numbers of disagreements give the blue tetrahedron, odd numbers the orange one. Together they form the *stella octangula*.

[Read the illustrated essay](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_reports/THE_GEOMETRY_OF_KNOWABILITY.md) · [Follow the geometry into Platonic Idealism](THOUGHT/LAB/PLATONIC_IDEALISM/CATALYTIC_COMPUTING.md)

**How often can you answer?** In the [four-port experiment](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/README.md), two plans have the same mean confidence (75%), variance and [Living Formula score](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/README.md#L54-L60) (**R ≈ 0.034092**). Yet at a 75% threshold, Plan A qualifies **25%** of the time and Plan B **83⅓%**. Require unanimity and A wins by **1/12**, the largest possible gap for plans with equal mean and variance in this model. [![Formally proved](.github/readme/lean-proof.svg)](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/Knowability.lean#L160-L185)

<details>
<summary>Replay the five-minute experiment with Python alone</summary>

Hide the wiring. With all inputs on, do the first two outputs agree? The [demo](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/demo.py) checks all 384 probes against all 384 possible wirings. Each wiring consistent with a reading gets a vote. Confidence is the winning share. Coverage is how often a plan meets the threshold.

```sh
python3 -B THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/demo.py
```

Add `--threshold 4/5` to see why Plan A already wins at 80%. In a [related test](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/verification/README.md), pairs of readings settled **181 of 190** questions where a single reading left the answers equally likely. A second implementation in this repository checked that result. [![Independent replay](.github/readme/independent-replay.svg)](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/verification/verify.py#L58-L111)

</details>

### Platonic Idealism Lab

**Do different models learn the same map of meaning?** The [Platonic Idealism Lab](THOUGHT/LAB/PLATONIC_IDEALISM/README.md) tests whether a relationship learned in one model can help another recover the same concept.

In [one experiment](THOUGHT/LAB/PLATONIC_IDEALISM/experiments/eigen_alignment/eigen_alignment_proof.py), eight words including *king* and *water* served as landmarks to align MiniLM and E5. On eight other words, including *queen* and *fire*, [mean cosine similarity](THOUGHT/LAB/PLATONIC_IDEALISM/experiments/eigen_alignment/eigen_alignment_results.json) between the reconstructed coordinates rose from **−0.0053 to 0.8377**.

A [synthetic control](THOUGHT/LAB/_refactor/handoffs/BOARD-20261214050510.md) shows why we also test retrieval. Two alignments preserved every point’s ten nearest neighbors. The one trained on correct pairs recovered **218 of 218** matches across maps. The one trained on shuffled pairs recovered **2 of 218**. Preserving neighborhoods alone gave no guarantee of finding the right counterpart.

### NEO3000 · Catalytic inference

**If we change how a model computes, which answers stay exactly the same?** [Neo3000](https://github.com/Reneromero08/Neo3000) is our local inference engine, developed in a separate repository. It brings [CAT_CAS](THOUGHT/LAB/CAT_CAS/MISSION.md) experiments in borrowed memory into a runtime built on `llama.cpp`. Here we can check agreement down to the last byte.

- **Qwen lookup.** In a [four-item test](https://github.com/Reneromero08/Neo3000/blob/c5af8d59eceb59175a283fcf90dde39cec01c590/lab/CHECKPOINT.md#catcas-startup-and-route-order), native and projected inputs produced identical output scores in **27 of 32** comparisons on a cold start and **32 of 32** after an unrelated warm-up. Reversing the execution order gave the same counts.
- **Inside Qwen.** In the [V15 experiment documented in AGS](THOUGHT/LAB/PLATONIC_IDEALISM/NEO_V15.md#4-the-complete-beta-matrix-inside-qwen), replacing one matrix multiplication in Qwen3.5-0.8B preserved all **512 gate values** and **32 final hidden vectors** byte for byte. The exact method required more arithmetic. The only variant that met the size target lost precision. [Public checks](THOUGHT/LAB/PLATONIC_IDEALISM/NEO_V15.md#L163-L170) cover the scores and hashes. Repeating inference requires the private model and raw packets.

### How much meaning survives compression?

When we make a message smaller, what can the receiver still do? The first study asks a model to recognize a digit. The second measures how well a model predicts the next token.

| [NEO Relay · Can eight numbers carry a digit?](THOUGHT/LAB/PLATONIC_IDEALISM/RELAY.md#final-confirmation--all-six-criteria-passed) | [HOLO · Which layers should you compress?](THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/05_validate/phase/PHASE_REPORT.md#full-model-generation) |
| :--- | :--- |
| [![Correct out of 261. Writes disabled 34, native pair 74, recovered Qwen to MiniLM 120, encoders bypassed 202, pixel PCA with five neighbors 250.](.github/readme/relay-digits.svg)](.github/readme/relay-digits.svg) | [![GPT-2 perplexity. Original 145.55, last six layers compressed 201.64, first six compressed 337.74. Lower is better.](.github/readme/gpt2-cache.svg)](.github/readme/gpt2-cache.svg) |
| Qwen and MiniLM using recovered sensor coordinates identified **120 of 261** digits. Bypassing both encoders scored **202**. A full replay needs private CatCAS data. | At rank 9, compressing either half cut persistent key/value bytes per position by **49.4%**. Over 902 next tokens, perplexity rose less for the last six layers. Their [fitted tensors](THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/05_validate/phase/PHASE_REPORT.md#L55-L58) added 3.09 MB, offset after 85 stored positions. Peak memory and speed remain unmeasured. |

<details>
<summary>More experiments · Borrowed storage and independent evidence</summary>

| Question | Result | Evidence |
| --- | --- | --- |
| Can a program borrow storage and give it back? | A [40 × 40 maze solver](THOUGHT/LAB/CAT_CAS/1_foundations/03_visual_bmp/run_image_cat.py) used pixels for scratch space. The file hash changed during the search and matched the original afterward. The solver could regenerate this particular gradient. | [![Measured](.github/readme/measured.svg)](THOUGHT/LAB/CAT_CAS/1_foundations/03_visual_bmp/REPORT.md) |
| When can you predict a whole from its parts? | In [Formula Q7](THOUGHT/LAB/FORMULA/active/v2_3/q07_multiscale/VERDICT.md#summary-of-findings), multiplying two byte survival rates predicted joint survival to within **0.07 percentage points** across 12 independent Feistel pairs. When runs [shared both inputs and initial round keys](THOUGHT/LAB/FORMULA/active/v2_3/q07_multiscale/scripts/run_q07_multiscale.py#L746-L775), the largest error was nearly **25 points**. | [![Measured](.github/readme/measured.svg)](THOUGHT/LAB/FORMULA/active/v2_3/q07_multiscale/results/q07_metrics.json) |

</details>

## Explore the Lab

Bring a claim you care about. **What could you change that should leave the meaning intact? What observation would convince you it didn’t?**

- **Computation.** The [catalytic protocol](LAW/CANON/CATALYTIC/CMP-01_CATALYTIC_MUTATION_PROTOCOL.md) requires agents to restore borrowed workspace byte for byte. [CAT_CAS](THOUGHT/LAB/CAT_CAS/MISSION.md) asks how much computation a finite, reusable medium can support. Follow the [open problems](THOUGHT/LAB/CAT_CAS/THREE_WALLS_INDEX.md) and [experiment ledger](THOUGHT/LAB/CAT_CAS/control/EXPERIMENT_LEDGER.md).
- **Meaning across models.** [Platonic Idealism](THOUGHT/LAB/PLATONIC_IDEALISM/README.md) and [Eigen Buddy](THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/README.md) investigate shared geometry. [HOLO](THOUGHT/LAB/EIGEN_HOLO/holo/README.md) tests what survives compression during inference.
- **Collective intelligence.** [Swarm](THOUGHT/LAB/AGENTS/turbo_swarm/README.md) traces delegation, [Cat Chat](THOUGHT/LAB/AGENTS/cat_chat/CAT_CHAT_README_1.1.md) exchanges compact references and [Feral Resident](THOUGHT/LAB/AGENTS/feral_resident/README.md) experiments with persistent vector memory.
- **Verification.** [FormalGen](THOUGHT/LAB/FORMALGEN/README.md) checks how mechanisms fit together and verifies selected arithmetic in Lean. Follow [cross-project findings](THOUGHT/LAB/_refactor/CONNECTIONS.md) and check [replay requirements](THOUGHT/LAB/_refactor/REPLAY_GUIDE.md).

<details>
<summary>Research notes · Quantum Darwinism, agreement and how we graded answers</summary>

**What survives copying?** The [Living Formula](LAW/CONTEXT/decisions/ADR-%E2%88%9E-living-formula.md) asks how much of what matters survives noise, compression and repeated copying. [Version 5.2](THOUGHT/LAB/FORMULA/baselines/v4/SEMIOTIC_LIGHT_CONE_1_1/01_FORMULA_5_2.md#L68-L78) proposes counting how many separate fragments carry enough information to recover a sign.

The proposal is $R = (E / \nabla S)\cdot\sigma(f)^{D_f}$. It relates resonance ($R$) to essence ($E$), an entropy gradient ($\nabla S$), symbolic compression ($\sigma(f)$) and effective depth ($D_f$). The [Formula Lab](THOUGHT/LAB/FORMULA/FORMULA_MAP.md) specifies how each experiment measures them.

In the [early Q3 experiment](THOUGHT/LAB/FORMULA/baselines/v1/questions/critical_q03_1720/q3_why_generalize/q03_phase3_quantum_darwinism_results.md), the researchers [held the number of simulated measurements at 1,000](THOUGHT/LAB/FORMULA/baselines/v1/questions/critical_q03_1720/tests/test_phase3_quantum.py#L344-L382) and changed the fragment-count parameter from 1 to 16. The [review of Q3](THOUGHT/LAB/FORMULA/baselines/v2/q03_generalization/README.md#L19) explains why the observed scaling follows from the equation. The [Q54 audit](THOUGHT/LAB/FORMULA/baselines/v1/questions/critical_q54_1980/HONEST_FINAL_STATUS.md#L58-L64) asks what the formula can predict beyond the information in the fragments.

**Does agreement predict accuracy?** The four-word experiment measures how wording affects similarity. Its score divides mean pairwise cosine similarity by the standard deviation of those similarities. Testing accuracy also requires an independent answer to check against. Compare the [first Q5 report](THOUGHT/LAB/FORMULA/baselines/v1/questions/critical_q05_1680/q05_agreement_vs_truth.md) with the [follow-up](THOUGHT/LAB/FORMULA/baselines/v2/q05_agreement_truth/VERDICT_v4.md). The [Formula Lab](THOUGHT/LAB/FORMULA/active/v2_3/INDEX.md#L65) keeps that broader question open.

**What did we compress?** An [early comparison](NAVIGATION/PROOFS/COMPRESSION/SCL_PROOF_REPORT.md) counted tokens in descriptions and their short references. The [receipt](NAVIGATION/PROOFS/COMPRESSION/SCL_PROOF_RECEIPT.json) records their lengths. A test of meaning would also ask the reader to recover the rules.

**Who checks the checker?** The [Truth Attractor proposal](THOUGHT/LAB/FORMULA/baselines/v4/TRUTH_ATTRACTOR/AGREEMENT.md) asks both the human and the agent to revise their beliefs when evidence changes. In [one experiment](THOUGHT/LAB/FORMULA/baselines/v4/phase4b/phase4b_runner.py#L409-L456), a controller feeds disagreements back to the model and checks the revised answer.

In a separate [GPT-2 study](THOUGHT/LAB/FORMULA/baselines/v4/ai_alignment_control/GPT2_TRUTH_REPORT.md) the [grader](THOUGHT/LAB/FORMULA/baselines/v4/ai_alignment_control/gpt2_truth_test.py#L226-L251) reused a single [answer list](THOUGHT/LAB/FORMULA/baselines/v4/ai_alignment_control/gpt2_truth_test.py#L32-L43) across eight prompts. For “Who wrote *Romeo and Juliet*?” it would accept *Paris* and reject *William Shakespeare*. The reported baseline of 0.52 was the [mean of the calibration scores](THOUGHT/LAB/FORMULA/baselines/v4/ai_alignment_control/gpt2_truth_test.py#L105-L166). We can’t infer factual accuracy from that test.

</details>

## Project records

A [Lab finding](THOUGHT/LAB/LAB_INDEX.md) can prompt [human review](INBOX/) and a [design decision](LAW/CONTEXT/decisions/). Look for the resulting [rules](LAW/CANON/CONSTITUTION/INVARIANTS.md), [tests](CAPABILITY/TESTBENCH/) and [evidence](NAVIGATION/PROOFS/). The [archive](MEMORY/ARCHIVE/) preserves earlier work.

[Feature map](NAVIGATION/maps/FEATURE_MAP.md) · [System map](NAVIGATION/maps/SYSTEM_MAP.md) · [Roadmap](AGS_ROADMAP_V4.md) · [Changelog](CHANGELOG.md) · [Release verification](NAVIGATION/PROOFS/CRYPTO_SAFE/VERIFICATION_GUIDE.md)

Created by Raúl René Romero Ramos. See the [Catalytic Commons License v1.4](LICENSE) for permissions and restrictions.
