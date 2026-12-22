# Juniper · recovering a memory law when every readout can change

FRAME: readout
OFF-FRAME: finite sign consequences of the learned accumulator under monotone readout ambiguity
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error juniper.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use learned coordinates to synthesize contradictions in competing history laws
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact mathematical source and archived software signs only

Research-Gate: diagnostic theory after compass-counterfactual/082. The [protocol](JUNIPER_THEORY.md) was frozen locally at SHA-256 `6435732b995fa96f5eab5f1082d95de94619f863a531412ca2ce0516d04c43a9`. No optimization, native acquisition or competitive promotion.

**Six different history laws agree with all 2,019 earlier source signs.** From the same signs the constructor generated 625 distinct new pair commands. The answers implied by the archived mathematical source suffice to bound all four observable memory coefficients to within 1/128 of the earlier estimates, even when each slot has an arbitrary monotone readout. This is a conditional certificate. It says what a specified set of answers would establish. All 625 questions recompile before reading a new answer. The test adds no autonomous stage.

[Constructor](juniper.py) · [Recompilation and arithmetic verification](juniper_proof.py) · [Lean](Juniper.lean) · [FormalGen](juniper_kernel.py) · [Earlier signs](hickory.holo) · [Calibration obstruction](ironwood.md)

## The model and the experiment

Use gradients g in [Hickory](hickory.md) units. A terminal bit tests whether the following sum is negative, with the descent sign accounted for.

    Σᵢ Uᵢ(gᵢ / √(1 + Σⱼ<ᵢ rⱼ gⱼ²)).

Every Uᵢ is continuous, strictly increasing and odd. It can differ between slots but stays fixed across commands. The reference has r = D and Uᵢ(x) = √Cᵢ x / √(1+Dᵢ x²), with all C,D positive. A change in rᵢ affects later operands. Its isolated readout need not change. The last r is invisible. The constructor never sees the source coefficients. It has the old signs, earlier fitted law and the hypothesis class. The arithmetic verifier alone uses the source. All claims of indistinguishability concern the earlier **sign interface**. A separate evaluator retains real weights, which could supply information the learner lacks.

Consider two old trials sharing first pulse √x. At slot i use −√p and at j use −√q in different trials, 0 < i < j. Write P=p/(1+r₀x) and Q=q/(1+r₀x). If the first trial returned zero and the second one, we know

    Uᵢ(√P) ≤ U₀(√x) < Uⱼ(√Q).

Now issue √u at i and −√v at j with no earlier pulse. Ensure u ≤ P throughout a candidate interval for r₀. If the new reply is zero, the response to the j operand is no greater than that at i. Strict increase forces v/(1+rᵢu) < Q. Thus

    rᵢ > (v(1+r₀x)/q − 1) / u.

Reverse the old bits, require u ≥ P and use a new one bit for the opposite bound. Both bounds are affine in r₀. The position-dependent nonlinearities have disappeared. All magnitudes are specified by squared rationals. A physical implementation must account for pulse rounding and sign error.

This is related to [Study 276](../automorphic_instruments/one_digit/STUDY276.md). There, routing a common signal allowed relative gain calibration. Here the shared operand gives an ordering even when a gain ratio would be meaningless. Using the same slot with changed calibration between trials would invalidate the inference.

## Evidence, cost and attribution

The old archive contains 2,016 anchored tests and three dense ones. Keep every U at its nominal value and move just one of r₁, r₂ or r₃ by ±1/32. All anchored trials are unchanged. Enclosing the contributions of the three dense trials between consecutive multiples of 2⁻¹²⁰ verifies both signs of each change. Other stations are untouched. These alternatives defeat deletion of the new evidence even with unlimited recompilation. One additional test per downstream pair cannot suffice in this model. Only a test starting at i can distinguish the two changes to rᵢ using two pulses. For any fixed pair command the bit is monotone in that coefficient, so at least one shifted alternative survives a single command starting there. In particular slot 3 has just one later partner.

The program found 153 bracket combinations, selected commands for 207 intervals and bisected 103 of them. It rejected 100 leaves and retained four. There were zero invalid signs or unresolved leaves. The smallest absolute difference of squared responses divided by their sum was above 1.69 × 10⁻⁸. The first checker reports these simultaneous outer intervals, displayed with outward rounding.

| Slot | Lower | Upper |
|---|---:|---:|
| 0 | 0.865234 | 0.878907 |
| 1 | 0.909588 | 0.915236 |
| 2 | 0.948431 | 0.960376 |
| 3 | 0.994535 | 1.002130 |

The ledger SHA-256 is `6428786a1d5ead72e685900783a3f97c4f8bf18f08a34f9c57b7dee3d1f8acca`. The second checker replays [Beech](beech.holo) and Hickory using the old inputs and bits, reconstructs this digest, evaluates the raw RMSprop recurrence independently, checks contiguous leaf coverage and eliminates the linear inequalities by intersecting their projections. It confirms four nonempty cells. Of 625 commands, 624 appear on leaves. We charge all 625. Acquiring them would require 625 resets, 1,250 nonzero gradients and 3,125 step slots, plus warm state management. The construction and first check took 1.04 CPU seconds here. No native throughput has been measured.

The earlier program selected the nominal coordinates and prefix rule. I supplied order elimination, endpoint alignment, the provisional inverse, interval splitting and the scoring rule. The constructor chose amplitudes, orientations, slot pairs and subdivision depth. A source-aware solver trusting the undistorted equation needs **zero** new bits to give the old estimates. It has assumed away the alternative models. Under the enlarged class a fixed schedule obtained by compiling the entire same ledger matches the certificate. The nominal branch never needed a fresh consequence to generate a later question. The result demonstrates a change of access, with no advantage over that fixed alternative.

## Why some histories are observable at all

Here is a hand argument for every horizon n ≥ 3 with positive nominal coefficients and access to all finite pair commands. No finite resolution is assumed in this section. Use both orientations to identify ties. Let Bᵢⱼ(x) be the positive raw magnitude balancing pulse x from slot i with a pulse at later slot j. For small positive x every balance exists. If another history r and readouts U reproduce all signs, then

    Bᵢⱼ(x) / √(1+rᵢx²) = Uⱼ⁻¹(Uᵢ(x)).

For three slots i < j < k put z² = Cᵢx²/(1+Dᵢx²), w = (1+Dᵢx²)/(1+rᵢx²), and u,v equal to the normalized balances from i to j,k in that order. The nominal law gives

    u² = w z²/(Cⱼ−Dⱼ z²),    v² = w z²/(Cₖ−Dₖ z²).

The common operand forces Bⱼₖ(u)² = v²(1+rⱼu²). Substitute the nominal formula for that raw balance. Subtracting one from both sides after normalization gives

    (rⱼ−Dⱼ)u² / (1+Dⱼu²)
      = (w−1)(DₖCⱼ−CₖDⱼ)z² / [Cₖ(Cⱼ+(w−1)Dⱼz²)−DₖCⱼwz²].

Divide by x² and take x to zero. The right side vanishes. The left tends to (rⱼ−Dⱼ)Cᵢ/Cⱼ. Thus every interior rⱼ equals Dⱼ. Now any two later slots with unequal capacities √(C/D) force w = 1 and rᵢ = Dᵢ. Applied at i = 0, this identifies **all nonterminal coefficients** if the downstream capacities vary.

**Equal downstream capacities are a real exception.** Suppose every later Dⱼ/Cⱼ equals b. Pick 0 < r₀ < D₀. Keep all later histories and readouts fixed. At the first slot define the positive response by

    U₀(x)² = w z² / [1+(w−1)b z²]

while b z² < 1. Both w and z² increase and the expression is strictly increasing in z² and nondecreasing in w in this range. If z reaches the common capacity, extend continuously and strictly increasingly above it. Extend oddly to negative arguments. Each nominal first-slot balance is preserved by construction, including the impossibility of balancing at or beyond capacity. Every downstream pair stays unchanged. Thus even the infinite pair archive leaves r₀ ambiguous.

**Three pulses suffice when n ≥ 4.** In the downstream subsystem alone the interior histories are already fixed. The final coefficient does not enter. In nominal contribution coordinates the downstream readouts must agree near zero by pair cancellation. A three-term null forces additivity there, hence a common positive slope by continuity. Divide it out. With first contribution z sufficiently small, put h = b z² and keep w as above. A pair cancellation forces the first response to equal z√w/√(1+(w−1)h). Now make nominal contributions z, z, −2z at slots 0, 1, 2. The second response equals the first. The third has magnitude

    2z√w / √(1+(w−1)(h+4h(1−h))).

Indeed the ratio of alternative to nominal accumulated history after slot zero is 1/w. Each downstream nominal contribution t moves that ratio a fraction b t² toward 1. Zero total requires (w−1)h(1−h) = 0. Since 0 < h < 1, w = 1. This shows exactly why the extra pulse can matter. It does not identify physical gains separately from the unknown readouts.

## Checks

Run REPRO here for the ledger generator and first arithmetic check. Substitute `juniper_proof.py` to recompile from earlier signs and check by projection. Substitute `juniper_kernel.py` for four Lean checks of the residual numerator, rigidity implications and affine identity. General limits and the functional construction are hand arguments. No hardware dependency.
