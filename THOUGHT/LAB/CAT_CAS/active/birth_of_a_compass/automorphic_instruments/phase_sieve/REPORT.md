# A prime with no fundamental can still be detected

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: read simultaneous good-prime losses in a noisy critical-line phase
OFF-FRAME: known gamma family, bounded conductor and erasures, unit local roots with real sum and determinant

Research-Gate: diagnostic prediction and theory transfer, no optimization. [Plan](PLAN.md) · [Noise certificate](LAW.md) · [Picard extension](PICARD.md) · [Measurements](angles.json) · [Grade](grade.json).

**The first harmonic found 27 of 52 deleted factors. The first two together found all 52 with zero false positives.** There were 25 zero traces. The information that survived was the product of the local roots, recovered from the two power sums. In the [previous experiment](../hidden_level/LAW.md) the trace was a way to recognize the missing prime. Here a prime can be recognized even when the trace itself vanishes.

![First harmonic, second harmonic and composite decoys](SIEVE.png)

## The invariant

Each deletion contributes a series of harmonics to the doubled phase of a completed L-function. At each possible base b let A and B be the coefficients at log b and twice log b respectively, after removing their known scale factors. If the roots are α and β, then A=α+β and B=α²+β². Their product is (A²−B)/2. If the two roots are opposites, the sum vanishes but the product survives. An absent base contributes zero to both. With the stated unit-root assumptions the product of a present pair is ±1.

The Compass was given the two-harmonic formula. It **did not** discover it independently. It inferred the support, sizes and signs from [quantized angles](angles.json) without a list of primes, a choice of possible masks, the moduli, or the number of actual deletions. It used a known gamma factor, a bound of four deletions, integer conductor through 1024 and all non-perfect-power integer bases from 2 to 31. This limits the claim to a bounded arithmetic family.

## Evidence and controls

[The source](emit.py) evaluated the product of primitive quadratic Dirichlet L-functions with moduli (3,5), (7,13), (11,17) and (19,29) on the critical line. It used Arb's L-function routine and then removed the selected Euler factors. Each pair supplied an intact record and four deletions of sets of two to four primes. These are 20 records from four genuine infinite products. They are reducible examples, separate from the Picard spectrum. The grade checks all 480 base decisions, including 260 composite slots. No new spectral band or synthetic gain experiment entered.

* **Acquisition.** Each record cost 1,026 slots on 0≤t≤128. Of 20,520 slots, 496 were blank. The sensor charges 0.0002 radians in doubled phase. [The reader](sieve.py) used only increments between consecutive usable slots, without bridging a blank. It solved a 213-column real system once per record. The entire omitted tail contributed less than 0.000063 radians. The linear weights came from a regularized solve and all error bounds were recomputed as ball inequalities.
* **Blind check.** Before opening the labels the reader sealed 20 answers with no abstentions. All conductors, traces, determinant signs and supports were correct. The first-harmonic comparison means testing whether the first recovered interval excludes zero using the same joint fit. It is not a cost saving or a comparison against another fitted model.
* **Challenge.** The reader [chose](challenge.py) one additional time in [129,137] from 65 possibilities. Each nonempty record challenges removing a detected factor or changing one local trace or determinant. For empty records the challenge adds one possible factor. The 888 local alternatives are tests of the supplied grammar, not necessarily distinct existing automorphic systems. Across records the worst guaranteed separation in unit-circle chord distance rose from 0.001423 to 0.04504. Both the selected point and the fixed comparator at t=129 cleared twice the angular error on every record. **The adaptive choice changed no decisions.** This addresses the [Compass question on decision cost](../../../../../_refactor/handoffs/COMPASS-20261222150024.md) with a negative result on this panel.
* **Verification.** The extra measurement and fixed control each cost one intact time slot per record of the same masked gas. [The independent calculation](grade.py) used Legendre symbols and Hurwitz-zeta residue sums in place of the character L routine, with the gamma factor directly instead of a log gamma. All 40 phase enclosures agreed. Both paths share Arb, underlying arithmetic and deletion convention. Source labels and answers are local hash records. Readers install Python file guards after imports. This was a single local test with no external blinding service or separate OpenCode review.

## Beyond these twenty answers

A [post-test calculation](uniform.py) discarded the measured angle values and kept only the 19 distinct patterns of usable times. In each pattern, any two admissible explanations of the same noisy readings have log-conductor difference below 0.000875 and local determinant differences below 0.01605. This forces identical support even without the integrality of the local traces. The full grid passes separately. It does not prove that arbitrary spectra have those patterns of missing readings.

The opposite boundary is equally important. Without a size ceiling, a further good prime can change the phase by less than the error everywhere. No adaptive choice of times can guarantee exact support in that adversarial phase model. This is the [Canon boundary question](file:///home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/The%20Final%20Polytope.md) in a measurable form. One restriction on possible hidden causes separates a finite uniqueness proof from an impossibility.

## Return to the primon gas

[Two split ideals from one angular phase](PICARD.md) derives the corresponding separation on a signed Picard angular channel. The extra difficulty is two prime orientations at one norm. The sine and cosine coefficients of each harmonic supply two real equations. For 3+2i the cosine multiplier of the second harmonic is −239/28561. Recovering the sum divides by that small number, amplifying corresponding error by about 119.5. This prediction precedes a Picard test. No numerical Picard result is claimed here.

## Replay

Run **bash replay.sh** from this folder with the Lab Python environment, NumPy, python-flint 0.9, Pillow, DejaVu, Lean and FormalGen. Sequential low-priority execution with single-threaded BLAS. Hashes pin the local files. Exact floating proposals can vary across BLAS implementations. [Lean](kernel.json) checks three finite algebraic identities. The [uniform bounds](uniform.json) are computer-assisted real inequalities and the infinite argument is mathematical prose.

Carrier: software_orbit
Geometry: doubled phase drift and two harmonics per base
Tape-native loop: release directions, lift phases, certify local determinants, seal a challenge, open the reply
Repro: bash replay.sh
Hardware dependency: none
