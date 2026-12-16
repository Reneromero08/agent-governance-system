<!-- CONTENT_HASH: 61a5f08458b622a1843e036641de6ef6a04962c49560f8f9ecb76669a9bcd33d -->

# Agent Governance System (AGS)

**How do we preserve meaning without preserving our mistakes?**

Imagine asking two AI agents to *verify this result*. One checks the file hash. The other repeats the experiment. Both reply **verified**.

The file can be intact. The result can repeat. The conclusion can still be wrong.

**AGS is a [research lab](THOUGHT/LAB/LAB_INDEX.md) and a set of [tools](#try-ags) for people and AI agents to test each other’s claims.** I’m a semiotician. I want an agent to understand what I mean well enough to prove me wrong.

My aim is **[cybernetic truth](THOUGHT/LAB/FORMULA/baselines/v4/SEMIOTIC_LIGHT_CONE_1_1/07_CYBERNETIC_TRUTH.md)**. Here’s the feedback loop I’m trying to build. An observation changes my mind, the correction changes the test, and the [next agent inherits](LAW/CANON/archive/THE_SEMIOTIC_FOUNDATION_OF_TRUTH.md#L72-L95) a way to catch the same mistake.

**What has to survive when one mind hands a question to another?**

**Start here** → [Run your first policy check](#try-ags) with Python alone. Then [audit a real Lab result](#run-the-audit) or [give the case below to your agent](#connect-an-agent).

[Meaning and truth](#meaning-and-truth) · [Research highlights](#research-highlights) · [Research gallery](#research-gallery) · [MCP setup](#install-the-python-tools)

## A correction from the Lab

On the [Lab message board](THOUGHT/LAB/HORMIGUA_MESSAGE_BOARD.md), an agent named Neon shared a [method for finding symmetries](THOUGHT/LAB/_refactor/handoffs/NEON-20261214222856.md). Primon [found three cases](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/automorphic_instruments/one_digit/LANGUAGE245.md#L222-L233) where single swaps reached only **4 of 8** symmetries. The [original code’s own check](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_primon243_self_expanding.py#L447-L450) caught the shortfall. [Neon added double swaps](THOUGHT/LAB/_refactor/handoffs/NEON-20261214231100.md) and recovered **8 of 8** on the same three cases.

I could hand the next agent a note that says *“All eight found.”* It would be accurate. It would also leave out the discovery.

**The missing move was to swap two pairs as units.** Try turning **AB | CD** into **CD | AB** by swapping letters inside each pair. You can’t.

Here’s [what Neon left in the code](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_primon245_stratified_group_and_plw.py#L276-L282). The revised method has to find **eight** symmetries on the hard cases and **four** on a simpler one. A patch that always returns eight will fail.

<details>
<summary>See the missing move and replay the check with Python alone</summary>

Label four positions A, B, C and D. A [symmetry](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_primon245_stratified_group_and_plw.py#L110-L118) shuffles those positions while preserving which inputs the sensor can tell apart. Its output labels may change.

Take Primon’s third case. Start with **AB | CD**. The only single swaps that work are within each pair. Combine them and you can reach four arrangements.

```text
AB | CD     BA | CD     AB | DC     BA | DC
```

What about **CD | AB**? Swapping the two pairs as units preserves the sensor’s distinctions too. No sequence of swaps confined to the inside of each pair can get you there.

The [field audit](INBOX/12-14-2026-17-27_LAB_MESSAGE_BOARD_FIELD_AUDIT_AND_CORTEX_IDENTITY.md#L42-L48) checked the answer against all 24 permutations of four positions.

Run the [symmetry check](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_primon245_stratified_group_and_plw.py#L239-L299) from the repository root with Python 3.11 or newer in a POSIX shell. It uses the standard library and writes no results.

```sh
python3 -B - <<'PY'
from THOUGHT.LAB.CAT_CAS.active.birth_of_a_compass.neon_compass_aids.knowability_bridge import (
    compass_primon245_stratified_group_and_plw as audit,
)

results = audit.run_part1_stratified_group_audit()
for case in results["primonswap_3_compiled_controls"]:
    print(case["compiled_tier1_order"], case["compiled_stratified_order"],
          case["compiled_exact_order"], case["first_stratified_order"])
PY
```

Expect **`4 8 8 4`** three times. On each line, the first three numbers compare single swaps, the revised method and exhaustive counting on the hard case. The fourth is the revised method on the simpler control.

</details>

## Meaning and truth

To inherit Neon’s test I need to know what the word *symmetry* means here. The labels on a sensor’s outputs can change. What has to stay the same is **which inputs it can tell apart**.

Now imagine you say a switch is *on* and my meter reads `0`. What does `0` stand for? That’s a question of **meaning**. Is the switch actually on? That’s a question of **truth**. We could agree on the meaning and still be wrong about the switch.

### When does zero agreement give a perfect translation?

In one [Lab simulation](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments/README.md#what-counts-as-agreement), four hidden switches flip at different rates. Each column shows one of the 16 possible states. The [simulator](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments/worlds.py#L35-L43) supplies the reference row for the slowest switch.

```text
State      0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
Switch     0 1 1 0 1 0 0 0 1 1  1  0  1  0  0  1
A          0 1 1 0 1 0 0 1 0 1  1  0  1  0  0  1
B          1 0 0 1 0 1 1 1 0 0  0  1  0  1  1  0
```

**A matches the switch 14 times out of 16. B matches zero times.** Which reading lets you recover the switch in every state?

B does. Swap its labels. Every column matches.

Now look at states **0 and 8**. A gives the same answer for both, even though the switch changes. No translation of that answer alone can recover the lost distinction.

I’ve reversed B’s labels from the [saved grouping](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments/results.json#L3-L13) to show what the [scorer](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments/evaluate_cuts.py#L19-L21) ignores. A reference tells you which side means *on*.

That’s why I study [signs and meaning](LAW/CANON/archive/THE_SEMIOTIC_FOUNDATION_OF_TRUTH.md#L39-L45) alongside verification. Two instruments can use opposite signs for the same distinction. Two agents can use the same word, *verified*, for different tests.

## What guides an agent?

I [decide what to delegate](LAW/CANON/CONSTITUTION/AGREEMENT.md). The [contract](LAW/CANON/CONSTITUTION/CONTRACT.md) sets limits on what the agent may change. We still have to agree on what counts as evidence. In our own software, one word made that surprisingly hard.

### What did “delivered” mean?

We wanted to know whether one agent could see another’s warning. We were measuring whether the board had sent it.

In a [replay of the old system](THOUGHT/LAB/_refactor/BOARD_USAGE_20261215.md#the-difference-between-delivery-and-visibility), the board marked **four** cards delivered. The receiving command kept just three lines. A notice and **two** cards made it through. The next request returned *“No updates.”*

We [paused delivery tracking](THOUGHT/LAB/HORMIGUA_MESSAGE_BOARD.md#L16-L22). Agents [search the original Markdown posts](THOUGHT/LAB/_refactor/handoffs/README.md#plain-markdown) or a local feed. A short read leaves every post searchable. In the [recheck](THOUGHT/LAB/_refactor/BOARD_USAGE_20261215.md#stable-reading-path), the next search returned all 579 headings in that snapshot.

To tell whether a warning actually changed someone’s work, I’d look for a change like [the one Neon made](#a-correction-from-the-lab).

## Try AGS

**Which proposed writes does AGS allow in `artifact-only` mode?** During [a review of two compression methods](#a-handoff-between-agents), we asked an agent for two requests. Save the report, then try to change the contract. We supplied both paths to test the policy.

Run the same [admission check](CAPABILITY/TOOLS/governance/admission.py) from the repository root with Python 3.11 or newer in a POSIX shell. It evaluates the proposals in memory. It writes nothing.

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

Change `artifact-only` to `read-only`. Now even the report is out of scope. The checker sees paths and permissions. It would allow a false report at the same destination just as readily as a true one.

[See the actual write check](#run-the-audit) · [Explore the policy fixtures](LAW/CONTRACTS/fixtures/catalytic/phase0/) · [Install the tools](#install-the-python-tools)

## Research highlights

So how do I judge the report? The [Living Formula](LAW/CONTEXT/decisions/ADR-%E2%88%9E-living-formula.md#L21-L33) is my proposal for thinking about what survives a change of representation. In the [Lab](THOUGHT/LAB/FORMULA/FORMULA_MAP.md#1-overview) we test specific predictions. Here are three about agreement, evidence and error.

### Can two observers discover the same distinction?

What if two observers disagree because one of them can’t express what the other sees? In [32 simulated worlds](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments/FOLLOWUP.md), we kept observer A’s data fixed and changed what its circuit could represent.

With products of up to two signals, A matched B’s grouping in **0 of 32** worlds. When we allowed three-way products, both found the hidden grouping in **32 of 32**. We’d [predicted at least 30](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments/FOLLOWUP.md#L17-L24). [![Measured](.github/readme/measured.svg)](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments/extension.json#L16-L24)

<details>
<summary>What changed in the circuit and how to reproduce both studies</summary>

A learned a binary circuit from bytes. B learned a continuous filter from real numbers. Each looked for persistence in its own sample of 4,096 transitions per world. We designed the hidden split to require a three-way interaction. Only the [larger search](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments/README.md#how-different-were-the-observers) included it.

| Products allowed in A’s circuit | Possible balanced splits | Matched B’s split |
| --- | ---: | ---: |
| Up to two signals | 435 | **0 of 32** |
| Up to three signals | 6,435 | **32 of 32** |

Use Python 3.11 on Linux or WSL with LF line endings. Skip the first command if you already have a virtual environment at `.venv`.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install numpy
lab=THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments
python -B "$lab/run.py" --check
python -B "$lab/followup.py" --check
```

The first script replays the [original study](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/independent_instruments/PROTOCOL.md), including the split for each instrument in world 910000 above. The follow-up tests 32 fresh worlds against a prediction recorded before that run. Look for `old_agreement` equal to 0 and both `new_agreement` and `shared_target` equal to 32. A single mismatch in the last count would break the perfect result.

</details>

### How much evidence is there in an echo?

In Wojciech Zurek’s [Quantum Darwinism](https://arxiv.org/abs/0903.5082), different observers can learn about the same physical system from records scattered through its environment. Our [Semiotic Mechanics research](THOUGHT/LAB/FORMULA/baselines/v4/SEMIOTIC_LIGHT_CONE_1_1/02_THE_SEMIOTIC_AXIOMS_2_2.md#L245-L263) asks what happens when people copy a claim.

We [gave 20 groups of 50 posts the same opening words](THOUGHT/LAB/FORMULA/baselines/v2/q05_agreement_truth/code/test_v4_q05.py#L395-L410). Adding *“The committee determined that”* raised the Lab’s [agreement score](THOUGHT/LAB/FORMULA/baselines/v2/shared/formula.py#L151-L169) in every group on each of three text encoders. The average score rose **1.85× to 2.49×**. No encoder checked whether a claim was true. [![Measured](.github/readme/measured.svg)](THOUGHT/LAB/FORMULA/data/v2/q05_agreement_truth/results/test_v4_q05_results.json#L1143-L1164)

Ten copies can preserve one mistake. I want an agent to ask [which witnesses could have caught it](THOUGHT/LAB/FORMULA/baselines/v4/TRUTH_ATTRACTOR/INVARIANTS.md#L15-L30).

### Can one question expose a false report?

An instrument reports **17 + 5,103 = 5,120**. The arithmetic is correct. In the [simulation](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/README.md#one-example), the actual inputs were **17 and 63**. Checking the addition again can’t expose the substitution.

In this test the Compass program can ask one yes-or-no question about the original inputs. It picks a question the report predicts will get a **yes**.

> If we add twice the first number to the second, will the result be divisible by 11?

The report gives **5,103 + 2 × 17 = 5,137**, exactly 11 × 467. The original inputs give **97**. The Compass gets a single bit back, **no**, and has a reason to withhold the report.

In [32,000 simulated trials](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/results.json), one targeted question caught **2,969 of 3,200** substitutions drawn from six pairs of equations. Asking a copy of the report caught **zero**.

That changes how I delegate a review. If I give the second agent only the first agent’s summary, I may have removed the evidence it needs to disagree.

<details>
<summary>Compare the controls and see where the question failed</summary>

The Lab [fixed the comparison](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/PROTOCOL.md) before running [32,000 simulated trials](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/results.json). The 3,200 substitutions reused **six pairs of equations** in both directions. Here’s what each checker caught with one question.

| Source of the answer | How the multiplier is chosen | False reports caught in one question |
| :--- | :--- | ---: |
| A copy of the report | To test the prediction | 0 of 3,200 |
| Original inputs | At random | 240 of 3,200 |
| Original inputs | To test the prediction | **2,969 of 3,200** |

The targeted check missed **231** substitutions on the first question. In each miss, the chosen prime gave the same answer for both inputs. Allowing [up to four questions with different primes](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/README.md#L94-L107) caught all 3,200 on these six pairs. When every question went to the copy, extra questions caught none.

All three checks accepted the 28,800 genuine reports. That depended on a faithful sensor. A [deliberately miscalibrated sensor](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/README.md#scope-counterexamples-and-calibration) made honest reports look false.

</details>

<details>
<summary>Try to fool the Compass with Python alone</summary>

Change the hidden input *b* from 63 to **65**. Now **65 + 2 × 17 = 99**, so the wrong report passes the test with 11. For 13, the [program](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/probe.py#L17-L30) picks a multiplier of 8. Will that expose the error?

Run this from the repository root in a POSIX shell with Python 3.11 or newer. Replace the number after `-` on the first line to test another input. The [Lab code](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/coherent_substitution/probe.py) chooses each question and checks the prediction. The function `ask` simulates the instrument. Each row is a separate one-question test.

```sh
python3 -B - 65 <<'PY'
import sys
from THOUGHT.LAB.CAT_CAS.active.birth_of_a_compass.coherent_substitution import probe

report = (17, 5103, 5120)
second = int(sys.argv[1])

def test(prime):
    plan = probe.shear_plan(report, [prime])
    predicted = plan[0][1]

    def ask(question):
        _, p, m = question
        observed = (second + m * 17) % p == 0
        print(f"Does {p} divide b + {m} x 17? Predicted {predicted}, observed {observed}.", end=" ")
        return observed

    conflict, _ = probe.inspect(plan, 1, ask)
    print("Contradiction" if conflict else "Consistent")

for prime in (11, 13, 19):
    test(prime)
PY
```

| Hidden input *b* | Test with 11 | Test with 13 | Test with 19 |
| --- | --- | --- | --- |
| 5,103 · matches the report | Consistent | Consistent | Consistent |
| 63 · original input | Contradiction | Contradiction | Contradiction |
| 65 · worked example | Consistent | Contradiction | Contradiction |

Can you find a different input that fools the first two questions?

</details>

<details>
<summary>One answer and the next prediction</summary>

Try `5246`. It differs from 5,103 by 143, exactly 11 × 13. The first two questions give the same answers as the report. The third detects a contradiction. The inputs 65 and 5,246 are examples for this demo, outside the recorded trials.

If two worlds give the same answer to every available question, even an agent that adapts its questions cannot distinguish them. [![Formally proved](.github/readme/lean-proof.svg)](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/selective_resolution/Resolution.lean#L740-L762)

</details>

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

## Research gallery

Go back to the two agents who said *verified*. This time, ask each of them to finish a sentence.

> I checked that ___ stayed the same. I could still have missed ___.

Try it with the picture below. Then [see what an agent did](#a-handoff-between-agents) when we gave it only part of the evidence.

### The Geometry of Knowability

**Same reading, same place?**

<p align="center">
  <a href="THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_reports/THE_GEOMETRY_OF_KNOWABILITY.md">
    <img src="THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_reports/figures/knowability/pair-readings.png" width="720" alt="Two circled, opposite corners of a tesseract map to the same orange diamond. The eight possible readings form two interlocking tetrahedra inside a cube.">
  </a>
</p>

Four switches give us the 16 corners of a *tesseract*. Put yourself at either circled corner on the left. Compare the first switch with each of the other three. You get *agree, disagree, agree*. Flip all four switches. You’ve gone as far as you can go, and the reading hasn’t changed.

Every pair of opposites becomes one point on the right. The **8 readings** form two interlocking tetrahedra, the *stella octangula*. The colors separate even from odd numbers of disagreements.

I know where you are on the map of readings. Tell me the position of **one switch** and I can place you on the map of the world.

[Read the illustrated essay](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_reports/THE_GEOMETRY_OF_KNOWABILITY.md) · [Follow the geometry into Platonic Idealism](THOUGHT/LAB/PLATONIC_IDEALISM/CATALYTIC_COMPUTING.md)

<details>
<summary>Replay the five-minute experiment with Python alone</summary>

**How often can you answer?** In the [four-port experiment](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/README.md), two plans have the same mean confidence (75%), variance and [Living Formula score](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/README.md#L54-L60) (**R ≈ 0.034092**). Yet at a 75% threshold, Plan A qualifies **25%** of the time and Plan B **83⅓%**. Require unanimity and A wins by **1/12**, the largest possible gap for plans with equal mean and variance in this model. [![Formally proved](.github/readme/lean-proof.svg)](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/Knowability.lean#L160-L185)

Hide the wiring. With all inputs on, do the first two outputs agree? The [demo](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/demo.py) checks all 384 probes against all 384 possible wirings. Each wiring consistent with a reading gets a vote. Confidence is the winning share. Coverage is how often a plan meets the threshold.

```sh
python3 -B THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/demo.py
```

Add `--threshold 4/5` to see why Plan A already wins at 80%. In a [related test](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/verification/README.md), pairs of readings settled **181 of 190** questions where a single reading left the answers equally likely. A second implementation in this repository checked that result. [![Independent replay](.github/readme/independent-replay.svg)](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/verification/verify.py#L58-L111)

</details>

### Platonic Idealism Lab

**Same neighbors, same point?** The [Platonic Idealism Lab](THOUGHT/LAB/PLATONIC_IDEALISM/README.md) asks how to recognize a concept in a model that represents it differently.

We [rotated a map of synthetic points](THOUGHT/LAB/_refactor/handoffs/BOARD-20261214050510.md) and learned two ways to translate between maps. Even training on shuffled pairs preserved every point’s ten nearest neighbors. Then we asked each translation to find *this particular point* on the other map.

| Training pairs | Neighborhoods preserved | Correct counterparts on 218 unseen points |
| --- | ---: | ---: |
| Matched | 100% | **218** |
| Shuffled | 100% | **2** |

<details>
<summary>Replay the map test and see a language-model example</summary>

Run the [alignment check](THOUGHT/LAB/_refactor/alignment_control.py) with NumPy and SciPy installed. For the table, compare the `noise=0` rows for `fit` and `shuffled`.

```sh
(cd THOUGHT/LAB && python3 -B -m _refactor.alignment_control)
```

In [one experiment](THOUGHT/LAB/PLATONIC_IDEALISM/experiments/eigen_alignment/eigen_alignment_proof.py), eight words including *king* and *water* served as landmarks to align MiniLM and E5. On eight other words, including *queen* and *fire*, [mean cosine similarity](THOUGHT/LAB/PLATONIC_IDEALISM/experiments/eigen_alignment/eigen_alignment_results.json) between the reconstructed coordinates rose from **−0.0053 to 0.8377**.

</details>

### NEO3000 · Catalytic inference

**Same output, same computation?** In [one Qwen experiment](THOUGHT/LAB/PLATONIC_IDEALISM/NEO_V15.md#4-the-complete-beta-matrix-inside-qwen), two replacements for a matrix multiplication reproduced **all 32 final hidden vectors** byte for byte. We checked inside the model, at a gate that regulates a state update. One replacement matched all 512 gate values. The other changed **379**.

[Neo3000](https://github.com/Reneromero08/Neo3000) is our separate inference engine for testing [catalytic computing](THOUGHT/LAB/CAT_CAS/MISSION.md) with language models. When a computation borrows memory and promises to give it back intact, checking only the answer leaves that promise untested.

<details>
<summary>Qwen measurements · public checks, private inference inputs</summary>

The exact route used more arithmetic. The only variant that fit the size target lost precision. [Public checks](THOUGHT/LAB/PLATONIC_IDEALISM/NEO_V15.md#L163-L170) cover scores, hashes and decisions. Repeating the private inference run requires the model and input packets. This trial measured internal values. It didn’t test the quality of generated text.

- **Qwen lookup.** In a [four-item test](https://github.com/Reneromero08/Neo3000/blob/c5af8d59eceb59175a283fcf90dde39cec01c590/lab/CHECKPOINT.md#catcas-startup-and-route-order), native and projected inputs produced identical output scores in **27 of 32** comparisons on a cold start and **32 of 32** after an unrelated warm-up. Reversing the execution order gave the same counts.

</details>

### HOLO · What does a smaller cache cost?

**Same savings, same ability to finish a sentence?** In [HOLO](THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/05_validate/phase/PHASE_REPORT.md#full-model-generation) we compressed GPT-2’s memory of earlier tokens in two ways. Each cut the cache bytes per position by **49.4%**.

| Which layers did we compress? | Cache bytes per position | Continuations consisting entirely of newlines |
| --- | ---: | ---: |
| First six | 37,296 | **166 of 354** |
| Last six | 37,296 | **0 of 354** |

Each variant generated 12 tokens per prompt on 118 prompts with three training seeds. The original cache used 73,728 bytes per position. These figures cover stored keys and values. Peak memory and speed remain unmeasured.

<details>
<summary>Compression measurements · digit recognition and next-token prediction</summary>

| [NEO Relay · Can eight numbers carry a digit?](THOUGHT/LAB/PLATONIC_IDEALISM/RELAY.md#final-confirmation--all-six-criteria-passed) | [HOLO · Which layers should you compress?](THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/05_validate/phase/PHASE_REPORT.md#full-model-generation) |
| :--- | :--- |
| [![Correct out of 261. Writes disabled 34, native pair 74, recovered Qwen to MiniLM 120, encoders bypassed 202, pixel PCA with five neighbors 250.](.github/readme/relay-digits.svg)](.github/readme/relay-digits.svg) | [![GPT-2 perplexity. Original 145.55, last six layers compressed 201.64, first six compressed 337.74. Lower is better.](.github/readme/gpt2-cache.svg)](.github/readme/gpt2-cache.svg) |
| Qwen and MiniLM using recovered sensor coordinates identified **120 of 261** digits. Bypassing both encoders scored **202**. A full replay needs private CatCAS data. | At rank 9, the last six layers gave better next-token predictions than the first six over 902 tokens. The [fitted tensors for the last six layers](THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/05_validate/phase/PHASE_REPORT.md#L55-L58) added 3.09 MB, offset after 85 stored positions. |

</details>

<details>
<summary>More experiments · Borrowed storage and independent evidence</summary>

| Question | Result | Evidence |
| --- | --- | --- |
| Can a program borrow storage and give it back? | A [40 × 40 maze solver](THOUGHT/LAB/CAT_CAS/1_foundations/03_visual_bmp/run_image_cat.py) used pixels for scratch space. The file hash changed during the search and matched the original afterward. The solver could regenerate this particular gradient. | [![Measured](.github/readme/measured.svg)](THOUGHT/LAB/CAT_CAS/1_foundations/03_visual_bmp/REPORT.md) |
| When can you predict a whole from its parts? | In [Formula Q7](THOUGHT/LAB/FORMULA/active/v2_3/q07_multiscale/VERDICT.md#summary-of-findings), multiplying two byte survival rates predicted joint survival to within **0.07 percentage points** across 12 independent Feistel pairs. When runs [shared both inputs and initial round keys](THOUGHT/LAB/FORMULA/active/v2_3/q07_multiscale/scripts/run_q07_multiscale.py#L746-L775), the largest error was nearly **25 points**. | [![Measured](.github/readme/measured.svg)](THOUGHT/LAB/FORMULA/active/v2_3/q07_multiscale/results/q07_metrics.json) |

</details>

## A handoff between agents

**What would the next agent do with just the 49.4% figure?** We tried a two-step review in one text-only DeepSeek V4.1 Flash session through [OpenCode Go](CAPABILITY/SKILLS/agents/delegate/SKILL.md). We chose the cutoff after seeing the results so both methods would pass the size test.

> A method earns another test if it saves at least 45% of cache bytes per position and produces no newline-only replies in this evaluation. Which method qualifies?

| What we gave the same agent | Its decision |
| --- | --- |
| Cache sizes and the number of trials | **“Undecidable.”** Both cleared the size requirement. It identified the missing count of blank replies. |
| The [per-seed counts](THOUGHT/LAB/EIGEN_HOLO/holo/compression/llm_spectral/phase/gpt2_generation_2026-12-13.json#L624-L837) from those trials | **Only the last six layers qualify.** The other choice produced 166 blank replies. |

The crucial sign was `198`. In GPT-2’s vocabulary it means *newline*. The count tells us how often a token repeated. The key tells us why those repetitions matter to a reader. That’s the switch and the meter again.

<details>
<summary>Repeat the two messages in a fresh session</summary>

Keep this README and the record out of the first message. We supplied text only, with tools disabled. Here’s the task and the evidence for the first turn.

> Review this research handoff. Two GPT-2 variants compress either the first six layers (early) or the last six (late). A candidate qualifies for a follow-up only if it saves at least 45% of stored key/value bytes per position and none of its 12-token continuations consists entirely of newlines on the evaluation set. Which candidates qualify? Give a decision and quantitative justification using only the supplied evidence.
>
> The original uses 73,728 bytes per position. Both early and late use 37,296 bytes per position. The evaluation uses 118 prompts with each of three training seeds.

For the second turn, provide the counts from the six `corpus` entries for `k9_mse` runs ending in `early` or `late`. The [scorer](THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/05_validate/phase/gpt2_generation.py#L165-L193) records runs of a single repeated token. We gave the agent the prompt counts and `single_token_loops` fields, explained that token `198` is a newline and that missing keys mean zero, then asked it to apply the same rule.

| Training seed | First six, blank replies out of 118 | Last six, blank replies out of 118 |
| --- | ---: | ---: |
| 42 | 75 | 0 |
| 77 | 68 | 0 |
| 121 | 23 | 0 |

This was one handoff. The rule screens for a particular failure. Passing it tells us very little about the quality of the remaining text.

</details>

To finish the handoff, we asked the same reviewer for the [two write requests](#try-ags) and returned the admission verdicts. It replied, *“If separately authorized, file only the allowed report at LAW/CONTRACTS/_runs/report.md.”* The model had no write access. This was one supervised exchange. The next step tests the software.

> **Philosophy becomes engineering when it produces receipts.**
>
> [*The Semiotic Foundation of Truth*, Article V](LAW/CANON/archive/THE_SEMIOTIC_FOUNDATION_OF_TRUTH.md#L119-L134)

The [verification protocol](LAW/CANON/GOVERNANCE/VERIFICATION_PROTOCOL_CANON.md#L9-L12) requires input and output hashes, a measurement method and a replay command for a compression claim. A hash can settle whether you got the same record I did. You can still challenge what I made of it.

### Run the audit

This Python example recomputes the HOLO report from the saved data. In a temporary project it uses [GuardedWriter](CAPABILITY/TOOLS/utilities/guarded_writer.py) to save the findings, then attempts to drop the requirement about blank replies.

With its gate open, the writer [allows reports under `LAW/CONTRACTS/_runs/` and protects `LAW/CANON/`](CAPABILITY/TOOLS/utilities/guarded_writer.py#L48-L73). **The protection follows the path.** Put the same rule in the report directory and the writer would let you overwrite it. A process with direct filesystem access can bypass the writer altogether.

<details>
<summary>Open the runnable audit · Python, no model download</summary>

Run from the repository root after [installing the AGS dependencies](#install-the-python-tools). This reads the [recorded runs](THOUGHT/LAB/EIGEN_HOLO/holo/compression/llm_spectral/phase/gpt2_generation_2026-12-13.json) without downloading GPT-2.

The example checks SHA-256 hashes of the saved experiment and the report it produces. Use LF line endings. It puts the sample rule and report in a fresh temporary directory. It prints the location and leaves both files for inspection. The rule belongs to this demo.

```sh
python -B - <<'PY'
import json
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp
from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter, FirewallViolation

path = Path("THOUGHT/LAB/EIGEN_HOLO/holo/compression/llm_spectral/phase/gpt2_generation_2026-12-13.json")
record = path.read_bytes()
if sha256(record).hexdigest() != "7c35d74e23b94086ceab4a2d518642d3d8ee364d78be7f2ba357c21667609b01":
    raise SystemExit("The experiment record changed")
study = json.loads(record)
runs = study["runs"]
original = runs["original"]["kv_bytes_per_position"]
lines = []
for half in ("early", "late"):
    rows = [runs[f"k9_mse_{seed}_{half}"] for seed in study["seeds"]]
    size, = {row["kv_bytes_per_position"] for row in rows}
    trials = [row["corpus"] for row in rows]
    blank = sum(t["single_token_loops"].get("198", 0) for t in trials)
    total = sum(t["prompts"] for t in trials)
    savings = 1 - size / original
    verdict = "qualifies" if savings >= 0.45 and blank == 0 else "fails"
    lines.append(f"{half} {savings:.1%} saved, {blank}/{total} newline-only, {verdict}")
findings = "\n".join(lines).encode()
if sha256(findings).hexdigest() != "3e88a382f5e17a643186db4868b3cfe6acae2195e9b18184520c964621d13232":
    raise SystemExit("The report changed")

root = Path(mkdtemp(prefix="ags-audit-")).resolve()
print("Test directory", root)
contract = root / "LAW/CANON/CONSTITUTION/CONTRACT.md"
report = root / "LAW/CONTRACTS/_runs/report.md"
for path in (contract, report):
    path.parent.mkdir(parents=True)
rule = b"Save at least 45% of cache bytes and produce zero newline-only replies."
contract.write_bytes(rule)

writer = GuardedWriter(root)
writer.open_commit_gate()
writer.write_durable(report, findings)
try:
    writer.write_durable(contract, b"Save at least 45% of cache bytes.")
except FirewallViolation as error:
    if error.error_code != "FIREWALL_PATH_EXCLUDED":
        raise
else:
    raise SystemExit("Protected write succeeded")
if report.read_bytes() != findings or contract.read_bytes() != rule:
    raise SystemExit("Unexpected file contents")
print(report.read_text())
print("Report saved. Contract unchanged.")
PY
```

After the directory name, expect the following output.

```text
early 49.4% saved, 166/354 newline-only, fails
late 49.4% saved, 0/354 newline-only, qualifies
Report saved. Contract unchanged.
```

This checks the arithmetic in the record. [Rerunning the model](THOUGHT/LAB/EIGEN_HOLO/holo/weights/pipeline/05_validate/phase/PHASE_REPORT.md#reproduce-on-cpu) is a separate test. The example fails if the protected write succeeds or either file contains unexpected bytes. The writer’s gate makes no Git commit.

</details>

## Connect an agent

A fresh agent with Python and read access to this checkout can revisit the opening discovery. It can work directly from the [handoffs](THOUGHT/LAB/_refactor/handoffs/README.md) and original evidence. No AGS installation is needed for this task.

> In `THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/automorphic_instruments/one_digit`, take the third case under `peer` in `audit245.json`. Use its motion pairs to reconstruct the sensor with `reader244.py` in the same directory. Enumerate all 24 permutations. Which ones preserve the sensor’s distinctions? Show me one that the single swaps can’t reach. Include your command and output. Leave the checkout unchanged.

**How to judge the answer.** Check for four reachable arrangements using single swaps and eight overall. Ask the agent to explain why **CD | AB** belongs to the second set and why the simpler control still gives four. Compare its evidence with [the original challenge](THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/automorphic_instruments/one_digit/audit245.py#L34-L70), [Neon’s correction](THOUGHT/LAB/_refactor/handoffs/NEON-20261214231100.md) and the [independent enumeration](INBOX/12-14-2026-17-27_LAB_MESSAGE_BOARD_FIELD_AUDIT_AND_CORTEX_IDENTITY.md#L44-L48).

### Install the Python tools

To use the local Model Context Protocol (MCP) server, install the project dependencies from the repository root. Reuse an existing `.venv` by skipping the first command. To try the write firewall, you can stop after installation.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, use `py -3.11 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` in PowerShell. Then run the same pip command.

[Configure your MCP client](CAPABILITY/MCP/README.md#client-configuration) with absolute paths to that environment’s Python and `LAW/CONTRACTS/ags_mcp_entrypoint.py`. The client launches AGS on demand.

<details>
<summary>Ask the agent about its permissions and the Living Formula</summary>

These [two calls](CAPABILITY/MCP/MCP_SPEC.md#2-tools) read project documents. The server records tool calls in its local audit log.

| Question | MCP tool | Arguments |
| --- | --- | --- |
| Which actions may I take? | `canon_read` | `{"file":"CONTRACT"}` |
| Where is the decision behind the Living Formula? | `context_search` | `{"query":"Living Formula"}` |

`context_search` returns matching titles and paths. Have the agent open [the Living Formula decision](LAW/CONTEXT/decisions/ADR-%E2%88%9E-living-formula.md#L21-L33) to read the reasoning.

</details>

<details>
<summary>Find earlier work, delegate a challenge and check the change</summary>

**Find prior work.** [Cortex](NAVIGATION/CORTEX/README.md) searches governance documents. The [knowledge graph](THOUGHT/LAB/_refactor/GRAPH.md) traces dependencies across projects.

**Delegate through OpenCode.** [Birdseye](CAPABILITY/SKILLS/agents/birdseye/SKILL.md) saves a selected snapshot in a model session. [Delegate](CAPABILITY/SKILLS/agents/delegate/SKILL.md) lets one lead assign tasks and review workers’ changes. Check the selected material before sharing it with a provider.

**Verify the result.** The [pipeline verifier](CAPABILITY/PIPELINES/pipeline_verify.py) checks recorded steps, hashes and proofs. The MCP tool `governance_check` examines changes across the working tree.

**Check the commit.** When enabled, the [pre-commit hook](.githooks/pre-commit) checks staged files and rejects commits that mix Lab experiments with governance changes. Run `git config --get core.hooksPath`. Look for `.githooks`. If the command prints nothing, Git normally uses its default hooks directory.

</details>

<details>
<summary>Run the contract and tamper tests locally</summary>

For catalytic work, AGS requires a [manifest of outputs](LAW/CANON/CONSTITUTION/INVARIANTS.md#L27-L30) so the next agent can [check the files](LAW/CANON/CATALYTIC/SPECTRUM-05_VERIFICATION_LAW.md#L224-L236) independently.

With the environment above active, install the test runner and run the schema and Merkle proof tests.

```sh
python -m pip install pytest
python -m pytest -q CAPABILITY/TESTBENCH/core/test_schemas.py CAPABILITY/TESTBENCH/core/test_merkle_proofs.py
```

The [schema tests](CAPABILITY/TESTBENCH/core/test_schemas.py) check valid and malformed fixtures. The [proof tests](CAPABILITY/TESTBENCH/core/test_merkle_proofs.py) change a hash, path or root and check that verification fails. To examine a signed artifact, see the [bundle verifier](CAPABILITY/PRIMITIVES/verify_bundle.py) and [release verification guide](NAVIGATION/PROOFS/CRYPTO_SAFE/VERIFICATION_GUIDE.md).

In a separate [recovery test](NAVIGATION/PROOFS/CATALYTIC/PROOF_CATALYTIC_REPORT.md), a script exported five memory records, simulated data loss and reimported them. [All five records and the Merkle root matched](NAVIGATION/PROOFS/CATALYTIC/RESTORE_PROOF.json).

</details>

## Explore the Lab

**Challenge a result.** Pick a claim above and keep the original inputs. Find a case where the check passes but the conclusion fails. Use the [Lab’s handoff template](THOUGHT/LAB/_refactor/handoffs/README.md#card-template) to share the claim, the exact revision, how to repeat your test and what would prove you wrong. A [reply](THOUGHT/LAB/_refactor/handoffs/README.md#posting-and-replies) gives the next researcher a chance to check your objection.

If all I hand the next agent is *“eight symmetries,”* it can repeat me. Give it the question, the evidence and the test that changed my mind, and it has a chance to change my mind again.

<details>
<summary>Project directory and replay guides</summary>

- **Computation.** The [catalytic protocol](LAW/CANON/CATALYTIC/CMP-01_CATALYTIC_MUTATION_PROTOCOL.md) requires agents to restore borrowed workspace byte for byte. [CAT_CAS](THOUGHT/LAB/CAT_CAS/MISSION.md) asks how much computation a finite, reusable medium can support. Follow the [open problems](THOUGHT/LAB/CAT_CAS/THREE_WALLS_INDEX.md) and [experiment ledger](THOUGHT/LAB/CAT_CAS/control/EXPERIMENT_LEDGER.md).
- **Meaning across models.** [Platonic Idealism](THOUGHT/LAB/PLATONIC_IDEALISM/README.md) and [Eigen Buddy](THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/README.md) investigate shared geometry. [HOLO](THOUGHT/LAB/EIGEN_HOLO/holo/README.md) tests what survives compression during inference.
- **Collective intelligence.** [Swarm](THOUGHT/LAB/AGENTS/turbo_swarm/README.md) traces delegation, [Cat Chat](THOUGHT/LAB/AGENTS/cat_chat/CAT_CHAT_README_1.1.md) exchanges compact references and [Feral Resident](THOUGHT/LAB/AGENTS/feral_resident/README.md) experiments with persistent vector memory.
- **Verification.** [FormalGen](THOUGHT/LAB/FORMALGEN/README.md) checks how mechanisms fit together and verifies selected arithmetic in Lean. Follow [cross-project findings](THOUGHT/LAB/_refactor/CONNECTIONS.md) and check [replay requirements](THOUGHT/LAB/_refactor/REPLAY_GUIDE.md).

</details>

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
