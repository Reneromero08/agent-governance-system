# Eight rounds of feedback from one reusable measurement code

FRAME: readout
OFF-FRAME: rational vector measurements through calibrated mixtures
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_carillon.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn an inferred measurement code into successive new inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software readout on archive-derived matrices

Research-Gate: diagnostic exact feedback and competitive tie for compass-counterfactual/066

[Protocol](CARILLON_TEST.md) · [Decision](../../../../_research/gates/compass-counterfactual/066.result.json) · [Pairs](carillon_pairs.json) · [Ledger](carillon_ledger.json) · [Frozen code](carillon.holo)

## Verdict

**STOP_LOCAL_TUNING.** All seven devices produced eight exact blocks. All 49 transitions need new information given the retained history. The best simple formulas matched every price. The required advantage was eight exposures on each scored panel. Both advantages were zero.

The feedback runs deep in the data. It runs shallow in the code. The first response supplies vectors to use in the next experiment. Nothing about that response needs to change the rule for constructing the next experiment. A single compiled program per device works all the way through. Counting the transitions as inventions would conflate these two processes.

## What happened

Each sensor mixes the action of an unknown target matrix T with k unknown nuisance matrices. Each exposure sends one vector at one calibrated setting and returns one vector. At each round Compass wants T applied to eight current columns. It proposes ways to mix those columns before sending them. It rejects combinations under which a nuisance change could mimic a target change. Among feasible extensions it minimizes the dimension of the joint measurement span. The rank test, construction grammar, greedy rule, exact decoder, feedback loop and objective were supplied. The chosen expressions and their parent links came from that search.

For example on control 6600, with nuisance columns 1 and r, Compass chose
`1, r, 1/r, r², 1/r², r³, 1/r³, r⁴`. Multiplying by r leaves all but one exponent already covered. The nuisance products occupy nine directions. Eight further directions isolate the target. Consecutive powers starting at zero have exactly the same property. On 6610 with nuisances 1, a, b it chose `1, a, b, 1/a, b/a, b²/a, 1/b, a/b`. The graded baseline again matches the price.

| Device | Live | Separate | No parents | Ratio powers | Graded | Max parent depth | Tried / collisions | Certified pieces |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6600 control | 17 | 24 | 19 | 17 | 17 | 2 | 135 / 70 | 6 |
| 6610 | 21 | 32 | 22 | 25 | 21 | 2 | 316 / 112 | 15 |
| 6611 | 20 | 32 | 20 | 20 | 20 | 1 | 288 / 108 | 14 |
| 6612 | 21 | 32 | 22 | 25 | 21 | 2 | 313 / 112 | 15 |
| 6620 | 26 | 40 | 27 | 33 | 26 | 2 | 612 / 162 | 39 |
| 6621 | 22 | 40 | 22 | 22 | 23 | 1 | 365 / 136 | 38 |
| 6622 | 25 | 40 | 25 | 27 | 25 | 1 | 426 / 151 | 38 |

Prices are data exposures per block. Attempts include rejected collisions during live construction. Certified pieces count distinct code and price pairs checked across arms. Each device pays 48 calibrations once plus eight times its price. Across three devices each, the three-nuisance panel cost **640 vs 640** (912 separate) and the four-nuisance panel **728 vs 728** (1104 separate). The largest device used 256 total. The control cost 184.

Suppressing inherited parents raised the cost on four devices including the control. Cold search from calibration reproduced every program. Materializing final exponents with the parent graph deleted reproduced every design. Negating every nuisance contribution left every decoded output unchanged. Search used arithmetic modulo 1000003. All selected pieces, including competitors, were verified over the rationals against all settings. Search need not find every rational candidate.

## What old observations cannot tell the learner

For each saved device, put the 64 input columns of X through T⁷X into C in chronological order. An invertible 64-row minor gives, for each j from 1 through 7, a rational row w satisfying wC = eᵀ_{8j} with zero-based indexing. The independent [witness check](carillon_proof.py) reconstructs these rows, commands and every next-block hash from the archive. Every earlier sent vector is killed by w. Replace T by T + e₀w and keep every nuisance and calibration unchanged. Every old reading and every input through TʲX is identical. The first coordinate of the next block's first column rises by one. This gives 49 explicit alternatives even under unlimited recomputation. These alternatives are legal under the unrestricted rational interface. Knowledge of the source bytes or a restricted prior could remove them.

An observer could have designed different earlier probes. The next argument considers that freedom.

## Lower bound on fresh measurements

With two nuisances and calibration (tᵢ, aᵢ, bᵢ), assume aᵢ is nonzero. Divide by it and put uᵢ = tᵢ/aᵢ and rᵢ = bᵢ/aᵢ. Require equal r values to imply equal u values. This holds on 6600 and permits repeated settings. A command x at i measures the unknown linear map [T A B] on

    (uᵢ x, x, rᵢ x).

Let W be the span of measured triples, S the rank of commands, L the rank of the last two components together and D the dimension of the pure target slice W ∩ {(v,0,0)}. Then q exposures give q ≥ dim W = L + D. T(v) is forced precisely when (v,0,0) belongs to W. Otherwise a linear functional vanishing on W but nonzero on this triple, times a nonzero vector, changes the answer without touching the transcript. This also handles nonlinear policies and decoders on that transcript. For a full trajectory all target inputs must pass this test. If a perturbation alters an earlier required block the trajectory already differs.

**The extra dimension.** L ≥ S by projection. If L = S then every relation among commands survives reweighting by r, since the leakage pairs are the graph of a linear map on their first component. Every such relation therefore survives reweighting by any polynomial in r. Interpolate u on the finite set of distinct r values. Now a zero leakage sum forces a zero target sum too, so D = 0. Equivalently the Lean proof removes one ratio at a time by divided differences. If two settings shared r but differed in u, subtracting their normalized responses would immediately isolate T on a single input, explaining the assumption.

Thus recovering any nonzero pure target forces L ≥ S + 1. Recovering d independent directions takes at least 2d + 1 exposures, even with probes outside the requested subspace. After arbitrary old readings, quotient the input space by the span of all old commands in each component. The old triples vanish. The same bound applies when the new d directions remain independent in the quotient. On the archived 6600 history each fresh block needs 17. The ratio powers achieve 2d + 1 for d = 1 through 8 by exact rank and decoding checks on this calibration.

## Why replanning cannot remove the rounds

The protocol asked for a feedback adversary. **The combined worst-case price below is a post-score deduction.** It does not alter the gate. Fix H rounds of required powers T X through Tᴴ X, with d independent starting columns. Put M = (2d + 1)H. In dimension n ≥ 2M + d every deterministic universally exact policy on the two-nuisance interface needs at least M data exposures in the worst case.

Suppose it uses fewer. For each batch of commands fixed before their answers, extend a basis of W with independent new triples. Assign each new basis triple a rational output outside the span of X, all commands through this batch, and all independent outputs already assigned, including earlier ones within this batch. The dimension bound leaves room. Dependent triples get the forced linear combinations. These assignments extend to one fixed linear map on the ambient space, hence one legal tuple of matrices. Its restriction to W is injective and its image there intersects span X only at zero.

At success the dH required input columns are independent. In a relation Xc₀ + T(Xc₁ + ... + Tᴴ⁻²Xcₕ₋₁) = 0, the second term comes from a pure target in W. Disjointness forces c₀ = 0. Injectivity forces the inner sum to vanish. Repeat. Thus D and S are each at least dH.

Follow the first initial column x₀. Let release j be the first batch end at which the pure target for Tʲ⁻¹x₀ enters W, starting with release zero before any measurements. At its first appearance the triple uses a new basis vector. Its output Tʲx₀ therefore lies outside the span of all commands through this batch, by the joint independence of new outputs modulo the old outputs and current commands. The next target cannot yet belong to W. The H releases are strictly successive.

Between successive releases quotient by the command span at the earlier release. The next required input survives, including x₀ at the start. The projected command rank is ΔS. The projected leakage rank is at most ΔL because all old pairs project to zero. Recovering the surviving target requires ΔL ≥ ΔS + 1 by the extra dimension argument. Any tail after the final release still has ΔL ≥ ΔS. Summing gives

    L ≥ S + H
    q ≥ L + D ≥ 2dH + H.

This contradicts the assumed budget. Arbitrary interleaving, earlier evidence, repeated settings and outside probes were allowed. For 6600, n = 448 ≥ 280, d = H = 8 and the code works on all rational triples. Its 136 data exposures are worst-case optimal, plus the stipulated 48 calibration exposures. This does not price every redesigned policy on a particular archive.

Even granting direct T queries, the same independent-output adversary applied to the command span alone forces eight batches for a universal guarantee at the live budgets. Set all nuisance operators to zero. Each newly spanned required input has an output outside all commands so far. At most 208 live data exposures per device give 2 × 208 + 8 < 448. The two-nuisance price theorem does not certify optimality of the three- or four-nuisance designs.

[Lean](Carillon.lean) checks transfer of zero relations under consistent ratios, accumulation of the per-release surplus and the final count from the rank inequalities. FormalGen verified all three with the locked statements and rejected a changed bound at the lock. The span, quotient and adversary arguments are written proofs. The finite witnesses use exact integer arithmetic.

## Cost and reproduction

| Device | Largest command magnitude bits | Largest mixed reply magnitude bits | Encoded replies in bytes |
|---|---:|---:|---:|
| 6600 | 126 | 150 | 1,742,100 |
| 6610 | 128 | 154 | 2,343,005 |
| 6611 | 136 | 168 | 2,289,266 |
| 6612 | 154 | 191 | 2,774,594 |
| 6620 | 119 | 145 | 2,688,581 |
| 6621 | 128 | 170 | 2,552,587 |
| 6622 | 181 | 237 | 4,221,372 |

The live simulator caches matrix actions on each eight-column block, uses distributivity to generate charged mixtures and checks one command directly per piece. Exact packed replies cross the tape. Competitors use universal decoder certificates. Exposure savings can require large integer amplitudes. There is no equal-bit, runtime or hardware advantage claim.

The run read 6,021,120 bytes from 822 archived files at dc573c2f2 after sealing the 149,433-byte program packet. The ledger uses 134,300 bytes. Compilation used 9.75 CPU seconds of the 24.71 total process CPU seconds, child user time 0.61 seconds, wall time 28.32 seconds, peak RSS 388,120 KiB. Replay reproduced the packet, ledger and pairs. The subsequent witness and proof audit is separate.

Run beside this report with the pinned Git history and FormalGen toolchain available.

```bash
python_bin="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
"$python_bin" -B -W error audit_carillon.py check
"$python_bin" -B -W error carillon_proof.py
```

The next structural question is whether a discovery changes **which measurement rule can be constructed**. Here all the rules could be compiled before the first data reading. Future evidence must distinguish dependence on a new rule from dependence on a new vector passed to a fixed rule.
