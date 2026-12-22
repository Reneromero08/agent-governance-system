# When equal measurements generate different experiments

FRAME: readout
OFF-FRAME: recovery of finite mixtures from independent groups of linked replies
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_unison.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize instruments from invisible population differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software reference, no hardware claim

Research-Gate: diagnostic population access and failed causal and competitive test for compass-counterfactual/053

[Protocol](UNISON_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/053.plan.json) · [Result](../../../../_research/gates/compass-counterfactual/053.result.json) · [Seal](unison.holo) · [Ledger](unison_ledger.json) · [Prices](unison_pairs.json)

**STOP_LOCAL_TUNING.** Keeping different ways to obtain the same reading made full population recovery possible in both runs. No particular promoted intermediate reading was indispensable to any terminal probe under exhaustive rewiring. The learner won one error comparison and lost the other. This is evidence for retaining implementations and for depth of access. The autonomous invention criterion failed.

## The experiment

The Lab's [eleven-site study](../../../../_refactor/OBSERVABILITY.md) distinguishes identifying a single shape from estimating its share of a population. Here the hidden object is an arbitrary distribution over shapes. Two fresh alphabets cover every allowed clock up to rotation, reflection and global sign. Each reading is a sign with conditional mean the ternary value at its site. Repeat reads use independent noise on a shared image. One product sign leaves each event. Its expected value is linear in the population. Every measurement uses new events. Knowing the mean determines the binary law.

We supplied the anonymous calibration tensor, the ability to join two circuits within an event, a fixed procedure to rank extensions and a final exchange procedure. The Compass chose the actual measurements, retained raw variants with equal observed means, and used their products as the next candidate experiments. It received no clock layout, offset list, target mixtures or target measurement sequence. At each step the part of a candidate response outside the current row span defines a signed difference between populations the current measurements cannot tell apart. Its positive and negative parts normalize to two such populations. The compiler rewarded separating these differences relative to reconstruction noise.

Calibration contains all conditional biases on all standards. Consequently cold compilation can directly reconstruct the full dictionary. The physical measurement constraint is on deployment. This is a software controller with a supplied search rule. There was no learned change of rules, neural weight update or discovery of a new actuator.

## Three levels of access

Ranks include the known total probability. Full rank means unique recovery from exact expectations. Finite samples remain noisy.

| Family | Shapes | Complete ranks at 1, 2, 4, 8 reads | Live after each join | One implementation per selected response |
|---|---:|---|---|---|
| Nine sites, 3 positive and 3 negative | 55 | 1 → 4 → 19 → 55 | 4 → 19 → 55 | 4 → 10 → 19 |
| Ten sites, 6 positive and 2 negative | 74 | 1 → 5 → 35 → 74 | 5 → 35 → 74 | 5 → 15 → 39 |

The live bank attained the full available rank at each step. The [verifier](verify_unison.py) checked integer null spaces using the Lab's [mixture kernel](../../../../_lib/observability.py). Each live extension before exchange broke a tie surviving every smaller-depth experiment. Reversing the event order reproduced all five designs on both panels. Independent site translation reproduced every generated response. Fresh independent orientations per leaf give zero mean for every nonempty product because each single-site mean vanishes.

The one-implementation failure has a counting explanation. After the first join it has q = 3 or 4 pair wires. The last two joins form products of at most four such conditional means. Each ternary value satisfies y³ = y. Reduced monomials have exponents in {0,1,2} summing to at most four. Counting them including the constant bounds rank by 23 or 50 respectively, short of 55 and 74. This applies to **any** choice of those q wires subsequently used under this product rule. The alternatives in the full bank share public readings but exceed that internal wire budget.

## Can one invention be removed?

After the final exchange, 46 and 58 deployed channels lay outside the entire four-read span. The verifier tried 42,195 and 40,450 indexed root partitions respectively across every equal response with at most eight reads. It included three-by-three products whose intermediate averages vanish. For each selected second-stage direction and each terminal test there is a reconstruction avoiding that particular direction. **Zero exclusive links on both panels.** Different reconstructions may avoid different directions.

### Post hoc collective exclusion

Retain every old reading. Forbid wiring **any** four-read response outside the complete two-read span into a new circuit. Allow all other constructions, even ones the learner never used. Every six-read mean survives via two odd triples. For eight reads check all four-by-four partitions and all equal means.

| Family | Exact terminal means lost | Remaining population rank |
|---|---:|---:|
| Nine sites | 34 / 46 | 46 / 55 |
| Ten sites | 54 / 58 | 74 / 74 |

Here is a concrete pair of populations for nine sites. Use zero-based shape indices sorted as in the protocol. The following are counts out of 19.

* A has {3:2, 4:3, 9:2, 11:4, 14:1, 20:1, 24:2, 32:1, 39:2, 41:1}.
* B has {2:3, 6:4, 8:2, 12:1, 15:2, 21:1, 26:1, 33:2, 37:2, 38:1}.

All surviving measurements agree on A and B. One deployed product on anonymous ports `[0,0,1,1,2,2,7,8]` has mean **24/684 versus 8/684**. On ten sites removing even more exact channels left alternative ways to recover every population. This is a census of the frozen response dictionary. It changes no gate criterion. A necessary class of instruments can have interchangeable members.

## When is merging safe?

Post hoc result. Let u and v be the two raw conditional means on each shared frame. If substituting v for u preserves the output with a fresh copy of u as context and also with a fresh copy of v, subtract the two identities.

    E[(u − v)u] − E[(u − v)v] = E[(u − v)²] = 0.

Therefore u and v agree on every supported frame. Conversely pointwise equality suffices for any future product context. This equivalence assumes fresh independent reads conditional on the same frame and availability of both copy contexts. It can fail as a necessity if one can only observe unrelated frames or cannot afford the copies.

[Lean](Unison.lean) verified the finite integer sum identity, nonnegativity, pointwise necessity and substitution for any context function of the pair. The conditional independence reduction and application to the sensor bank are separate. [FormalGen replay](unison_proof.py) rejects a changed statement. Across both intermediate stages every equal-average pair had a distinguishing copy context, 108 + 1,233 on nine sites and 145 + 3,275 on ten. These 4,761 checks are dependent. A different context response need not add population rank.

## Competitive verdict

Integrated sum of squared errors of the unbiased linear reconstruction. Each entry is before → after the same exchange rule. Lower wins. The large absolute errors reflect small sample budgets and unstable inversion. Even a biased constant population estimate could have much lower error at this budget. The comparison requires unbiased recovery on **every** population.

| Design | Nine sites | Ten sites |
|---|---:|---:|
| Live | 704.72 → 457.72 | 845.29 → 338.77 |
| Stage QR | 1,674.16 → 533.35 | 1,313.36 → 325.49 |
| Global incremental variance | 745.41 → 496.54 | 382.83 → 288.67 |
| Global QR | 1,010.70 → 528.88 | 512.28 → 307.86 |
| Single implementation | Incomplete | Incomplete |

Relative to the strongest complete alternative, live error fell 7.82% on nine sites and rose 17.36% on ten. The gate required a 5% reduction on each. Independent events per statistic, 24 replies each, 1,296 and 1,752 total replies per complete design. The ledger uses exact rational risk averaged over all ordered pairs of shapes with replacement. Inverse verification checks the full integer identity. Paired prices round upward to eight decimals after normalizing the strongest rival to 10,000.

Public calibration uses 55 × 36 × 9 and 74 × 40 × 10 biases. Live evaluated 9,102 and 20,365 distinct raw multisets against global enumeration of 16,413 and 30,085. It retained 27 then 207 candidate wires on nine sites and 35 then 450 on ten. The final menus contain 288 and 577 distinct available responses. The registry cost field depth counts design passes, one for global enumeration and three for live. The physical product depth is at most three in both. Reconstructing all globals is a serious competitor. Observed live design CPU was 0.072 and 0.219 seconds. All programs and sealing took 1.299 CPU seconds, independent grading and reversed compilation 5.714 CPU seconds, wall 7.031 seconds, process peak 600,580 KiB. Separate replay and proofs excluded. No speed claim.

## Replay

Run beside this report. Check mode recreates both registered outcomes byte for byte. The final command checks the post hoc deductions.

```sh
../../../../../../.venv-linux/bin/python -B -W error audit_unison.py check
../../../../../../.venv-linux/bin/python -B -W error unison_proof.py
```
