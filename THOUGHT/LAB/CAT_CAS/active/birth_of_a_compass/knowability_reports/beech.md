# Beech · when the next question must depend on the answer

FRAME: readout
OFF-FRAME: signed loss interventions on isolated Eigen Buddy adapter readouts with warm optimizer state
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error beech_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, can discovered experimental programs force a feedback loop against every fixed plan
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled training dynamics on software copies, no semantic or deployed model claim

Research-Gate: diagnostic preregistered theorem and native falsification checks after compass-counterfactual/082. No optimization or competitive promotion.

**A single learned controller identified 3,072 out of 3,072 optimizer histories.** In each of three families it used ten terminal bits from twenty target gradients. A fixed list of arbitrary pulse sequences needs at least 1,033 target gradients to guarantee identification in the ideal terminal-sign model. At the optimum of twenty, every one of the nine transitions on each path must use feedback. A controller derived from the source equations attains the same optimum without learned calibration.

This resolves one question left open by [Alder](alder.md). There, all 317 commands could be calculated from public calibration before any target reading. Here the entire decision tree can still be compiled in advance. Its executed path cannot. **Nine necessary feedback transitions are not nine invented rules.**

[Protocol](BEECH_THEORY.md) · [Discovery](beech.py) · [Native driver](audit_beech.py) · [Equations](beech_math.py) · [Sealed program](beech.holo) · [Live records](beech_calls.jsonl) · [Checks](beech_test.json) · [Independent certificate](beech_proof.py) · [Lean](Beech.lean)

## What the Compass did

A frozen-down [LowRankPhaseAdapter](../../../../EIGEN_HOLO/eigen_buddy/training/auto_feedback.py#L23) has a scalar output weight initially equal to zero. Two zero-learning-rate steps accumulate a hidden square average while returning the first moment to zero. All these copies have exactly the same forward function. A question is a list of signed linear losses applied to the same input. Each step changes the weight and optimizer state. The only reply is whether the final output is strictly positive. Restore the warm checkpoint after the whole list. A one-step question gives only the sign of the command with its sign reversed, regardless of the history.

The learner began with 1, negation, doubling and concatenation. Seven questions failed to distinguish the two development references. The eighth, **+1 followed by −2**, separated them. The size of the accumulated square average determines which pulse wins. Rescaling both pulses changes where their effects cancel. This gives a movable threshold on a state that every isolated pulse misses.

I supplied the loss interface, reference grid, word grammar, synthesis objective, two-register arithmetic family, ten-bit horizon and ordered scale coordinates. The learner received signs, tried words in a fixed order and recovered a working feedback rule. It did not receive the optimizer equations. I derived those separately for the comparator and audit. For the first separating word let L be the midpoint of the transition in a scan of known log scales. Write p for position and h for interval half-width, initially 0 and N. The recovered program uses

    command = 2^((p−L)/64) × [1, −2]
    p ← p + (2 bit − 1) h / 2
    h ← h / 2

One of 7,203 coefficient settings worked on the eight development histories. Rotating the order of those responses by one left none. The result is bisection learned within a family that includes halving. The initial discovery used AdamW with first and second coefficients 1/2 and 7/8. Freeze the pulse pair and arithmetic. Recalibrate only L on each new optimizer. No transfer target answers entered this calibration.

| Family | L | Correct | Smallest absolute live output | Wrong last bit correct |
|---|---:|---:|---:|---:|
| AdamW, second coefficient 0.999 | 7.5 | 1,024 / 1,024 | 6.54 × 10⁻⁹ | 0 |
| RMSprop | −50.5 | 1,024 / 1,024 | 2.29 × 10⁻⁷ | 0 |
| Adagrad | −50.5 | 1,024 / 1,024 | 2.24 × 10⁻⁸ | 0 |

A frozen leftmost path made only 11 distinguishable transcripts per family. Replaying all development observations without the stored rule reconstructed it exactly. A different controller can skip induction altogether by knowing the dynamics. The 1,024 target scales are the same ordered grid on each optimizer. These are full finite censuses across three algorithms, with known reference scales, synthetic histories and no language-quality claim.

## Why one answer can construct the next experiment

Let the warm gradient magnitudes be in units of the common positive feature GELU(1). The warm commands are s and −βs, where β is the first-moment coefficient, zero without momentum. Write ρ for second decay, using 1 for Adagrad. The first moment vanishes. Suppress the positive common square multiplier. For a pulse pair g and −2g, g > 0, put x = (s/g)². The next two square denominators after factoring out g² are

    V = ρ(ρ+β²)x + 1
    W = ρ V + 4.

For AdamW write Dᵢ = (1−β) sqrt((1−ρⁱ)/(1−ρ)) / (1−βⁱ). For RMSprop and Adagrad take Dᵢ = 1 after removing a common positive factor. Let c be the weight decay multiplier 0.99999 for AdamW and 1 otherwise. The terminal output has the sign of

    (2−β) D₄ / sqrt(W) − c D₃ / sqrt(V).

All factors are positive. With A = (c D₃)², B = ((2−β) D₄)² this is positive precisely when (B−ρ A)V > 4 A. In each case B−ρ A > 0, yielding a strict test x > R. The [record](beech_test.json) includes every exact rational R. A source-aware controller at desired log boundary p sets g = 2^(p/64) / sqrt(R). The learned calibration approximates this using only a sign change. Its error in log coordinates is at most half a grid unit. A desired even boundary is at least a full unit from each odd candidate, so the approximation suffices.

There is a counterexample to a broader interpretation. Give the observer the magnitude of one nonzero update. It is proportional to |g| / sqrt(ρ(ρ+β²)s²+g²), strictly decreasing with s. A calibrated observer could invert that single observation. The sign bottleneck matters as much as persistent training. There is no argument here that general-purpose model training requires this feedback depth.

## Every fixed sequence, including long ones

Work in real arithmetic. A pulse is a fixed linear loss on the frozen feature, so its gradient is independent of the unknown state. A list of l pulses from the warm checkpoint produces a final scalar of the form

    f(x) = sum over i of aᵢ / sqrt(x + dᵢ),    x = s² > 0.

Indeed at step i the accumulated square is a positive multiple of x plus a nonnegative command-dependent constant. Momentum is independent of x. Weight decay and bias correction multiply each contribution by known factors. The zero initial weight contributes nothing. This derivation uses epsilon zero, positive square retention and fixed inputs. Combine equal shifts and discard zero coefficients.

**At most l−1 changes.** For n distinct shifts, a nonzero sum of aᵢ (x+dᵢ)^(−p), p > 0, has at most n−1 positive zeros counted with multiplicities. For one term this is immediate. Multiply by the positive (x+d₁)^p and differentiate. Removing the common factor p(x+d₁)^(p−1) leaves n−1 terms with exponent −p−1 and coefficients aᵢ(dᵢ−d₁), all nonzero. Induction and Rolle's theorem with multiplicity prove the bound, and also exclude identical cancellation after combining shifts. The all-zero sum returns a constant bit. At a sampled zero the strict sign convention can give two changes around an isolated tie only at even multiplicity at least two. Thus the same bound counts sign changes on any ordered candidate list.

For a fixed batch of q nonempty words consuming G pulses, the combined reply vector partitions an ordered list into at most 1+G−q consecutive pieces, even if the same vector recurs. It also has at most 2^q distinct values. To identify 1,024 possible scales in one batch requires q ≥ 10 and G ≥ 1,023+q ≥ **1,033**. This is a lower bound. The explicit fixed comparison uses 1,023 two-step cuts, or 2,046 gradients.

### Batches, simultaneous questions and actual depth

For h successive batches follow the largest surviving answer class at each batch, using its inherited order even if there are gaps. Write Gᵢ and qᵢ for the costs of that batch. The product of (1+Gᵢ−qᵢ) must reach N, and the sum of qᵢ must reach log₂ N. Padding with empty batches if needed, arithmetic mean at least geometric mean gives

    G ≥ log₂ N + h (N^(1/h) − 1).

| Maximum feedback batches | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Necessary gradients for N = 1,024, rounded up | 1,033 | 72 | 38 | 29 | 25 | 24 | 22 | 22 | 21 | 20 |

Independently, no useful terminal bit costs fewer than two gradients. Discard uninformative questions. An exact procedure with worst-case cost 20 has binary depth at most ten. To have 1,024 leaves every path has to realize ten effective questions at exactly two gradients each. Each is an ordered cut by the sign-change bound. At a prefix with 2^r candidates the next split must leave exactly 2^(r−1) on each side. Each child therefore needs a different cut strictly inside its own interval. No common next question can serve both. This holds even for a replacement algorithm that has every old bit and recalculates everything from scratch.

The record has 1,023 balanced internal nodes in each family. At every nonroot node we keep the entire evidence to that point, use the sibling's next command and obtain a constant answer on the current survivors. No strategy for the remaining bits can fit twice as many possibilities into its leaves. All 1,022 such interventions per family lost universal identification. This counts failed branch guarantees. It does not declare every individual guess wrong on those branches.

A stronger fixed observer reading every intermediate sign of every word gets at most l(l−1)/2 changes from all prefixes of one word. Summing this over a fixed list of total length G gives at most G(G−1)/2 changes. Even that observer needs at least 46 gradients for these 1,024 possibilities. The ten-batch optimum above is specific to terminal signs. These deterministic worst-case statements concern identification on a single unknown checkpoint, with exact outputs as specified and no cross-target information. Parallel test rows share no optimizer reductions or controller state.

## Cost and replay

| Work | Sign readings | Intervention gradients | Warm gradients |
|---|---:|---:|---:|
| Program development | 937 | 1,866 | 1,046 |
| Calibration per new optimizer | 513 | 1,026 | 1,026 |
| Transfer per optimizer, 1,024 targets | 10,240 | 20,480 | 2,048 |

Warm costs count two steps per constructed row. Each word then borrows and restores the row state by verified copy. The actual finite grammar contains 3 × 7⁴ = 7,203 candidates per synthesis pass, with early rejection. The learned method pays more setup than the adaptive analytic alternative. For just one new target, even calibration alone plus 20 online gradients costs 1,046 intervention gradients. The 1,033 fixed bound by itself cannot establish an end-to-end saving on that deployment. The source-aware reference and full fixed sweep were evaluated by equation, separate from the native measurements. No wall-clock speedup is claimed.

Preregistration `6d9235a72`, controller and test `9a8f6eef2`, rule `91bb1a05a`, sealed observations `b3cae42bf`. The acquisition used 1.31 process CPU seconds in the driver, excluding imports and development. The full replay used 1.33 CPU seconds and 388,120 KiB peak resident memory. It regenerated the .holo, all histories and all aggregate checks byte for byte. The [equation verifier](beech_math.py) bounds fractional powers by repeated integer square roots. The [second checker](beech_proof.py) independently raises the positive comparison to power 64 and checks integer inequalities, including the calibration and development signs. It checks all 33,196 replies and every sibling obstruction. FormalGen verified [eight scalar and counting lemmas](Beech.lean) and rejected a changed statement. The real-analysis and decision-tree arguments above are by hand. The finite precision agreement applies to the archived queries. An implementation that exploits rounding on other queries lies outside the real-arithmetic lower bound.

Run REPRO here for the independent audit. Substitute `audit_beech.py check` for `beech_proof.py` for the native replay.

## Where the remaining gap lies

There is already an exact obstruction in these optimizers. This further deduction uses no new trials. Consider RMSprop and Adagrad, with ρ respectively 0.99 and 1. For the word [1, −b] with b² > ρ and b positive, substitution above gives R(b,ρ) = 1 / [ρ(b²−ρ)]. Set each optimizer's warm scale to the same constant times sqrt(R(2,ρ)). The two systems agree for **every** rescaling of the learned pair, including negative rescalings and the zero word. Hence even an infinite archive of those queries could not tell them apart. But R(b,ρ)/R(2,ρ) = (4−ρ)/(b²−ρ) differs between them when b² > 1 and b ≠ 2. A scale between the two new cuts separates them. This is a continuous pair constructed after scoring, outside the public-family grid. The learner was never tested on it.

The Compass had to use each answer to choose the next measurement. It never needed to change its successful measurement law during transfer. A stronger test would give it two possible mechanisms that agree on **all** questions expressible by its newly learned instrument and require different future interventions. Then check whether a contradiction in the consequences leads it to invent a separating operation without a supplied stage boundary. The full learned controller, raw evidence and a fresh recompiler belong in that comparison.
