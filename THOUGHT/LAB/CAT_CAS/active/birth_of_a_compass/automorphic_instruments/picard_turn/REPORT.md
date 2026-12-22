# When two orientations of a Picard wave agree

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the off-axis Picard prediction with Euler data and spatial integrals, isolate the radial invariant
OFF-FRAME: one occupied Gaussian window, full-level inversion at low height, real normalized traces and bounded noise

Research-Gate: diagnostic theory and falsification. No optimization. Four occupied Picard windows, no new scan, no use of the 76-level synthetic calibration series.

**The same pair of instruments can be permanently distinguishable on one wave and agree infinitely often on another.** This comparison uses opposite angular twists of a normalized eigenbranch over the Gaussian integers. It concerns exact equality in the complex half-plane Re w≥4.5, with prime weight q^(−w/2). There is no fixed noise margin at arbitrarily large real part. Both readings approach 1 there.

![Radial phase, arithmetic contrast and surviving norms](TURN.png)

## Eight decisions from finite information

| Spectral center | Order 4 | Order 8 |
|---|---|---|
| 64.45547594040859 | Separated, clockwise | Separated, clockwise |
| 64.53829090844316 | Separated, clockwise | Separated |
| 64.64224840134801 | Infinitely many ties | Infinitely many ties |
| 64.81620311282151 | Separated, clockwise | Separated |

* [Separation and speed](LAW.md). Take the Euler logarithm Z of the ratio. Common radial factors cancel. Six cases have a single harmonic from norm 5 larger than all the rest combined, including the infinite tail. Its frequency log(5)/2 fixes the long-run mean rotation rate of Z. In four, the frequency-weighted bound also forces instantaneous clockwise motion and gives an injective coordinate using magnitude and continuously unwrapped phase. Instantaneous direction in the other two separated cases remains open. The speed estimate was corrected during review, with the original saved. Both margins and all decisions survived.
* [Collision proof](ZEROS.md). In the third window the weak norm-5 response is overtaken by norm 13 in a vertical limit. A sign change and a disk argument imply infinitely many exact coincidences in 4.5<Re w<24. [Rational inequalities](rational.py) check the key comparison without the complex-log evaluation. This resolves both cases left open in the [initial table](INITIAL.png). Each order has its own proof. The first actual heights and the possibility of a common tie remain open. These are equalities of nonzero infinite L-values.

## How the forecast fared

[Original plan](PLAN.md) · [measurement and bounds](MEASURE.md) · [all grades](grade.json)

Tested the [previous 45 degree prediction](../anonymous_return/PICARD.md) on the first window at T=64.45547594040859. The reference is the frozen gamma interpolator. Direct integration of the radial kernel alone gives 44.9997°–45.0004° at order four and 44.9990°–45.0032° at eight. With actual spatial integrals and Euler products the enclosures are **42.13°–46.82° and 25.34°–55.73°**. Both exclude zero. Both miss the registered ±2° target. Across all fourteen checks the predicted angle remains possible. One spatial box contains zero and gives no phase. Reversing the prime hand is excluded by seven checks, including neither central check. Thus the turn tells us about the radial instrument. It cannot by itself identify the arithmetic hand.

## What the Compass could recover

The [winding question](WINDING.md), [transfer](TRANSFER.md) and [sign challenge](COLLISION.md) followed the initial measurement. This was an informed retrospective exercise. The finite [reader](read.py) receives seven gas values per orientation per order with an Euler log error bound, the heights, an integer norm range 2–484 and a 0.23 radian phase cone. The [certified angles](winding.json) in the first window are below 7.63° and 12.74°. The prior was formulated using that window. No leading norm or initial phase enters the candidate screen.

For each pair at times i,j compare arg Zⱼ−arg Zᵢ+(Tⱼ−Tᵢ)log(q)/2 to zero modulo 2π. Allow twice the cone plus both errors. An Euler log uncertainty ε per hand costs arcsin(2ε/|Z_finite|) in direction when the disk misses zero. The screen compares circular chords. These are necessary conditions, so a survivor count is an upper bound. The actual infinite gas supplies existence for norm 5.

| First window | Low pair | Five high points | Combined | Reversed time |
|---|---:|---:|---:|---:|
| Order 4 | 94 | 6 | 5 alone | none |
| Order 8 | 109 | 7 | 5 alone | none |

[Results](read.json). Swapping the two hands throughout leaves the same decisions. Time reversal fails. A norm does not label a particular Gaussian prime over it. This illustrates the distinction in the Canon's *The Final Polytope* between a hidden identity and a recoverable relation. The finite menu and calibrated cone matter. The observer has not learned the arithmetic family blind.

## Reproduction and scope

Run `bash replay.sh` with the Lab Python environment including python-flint 0.9.0, Pillow, DejaVu Sans and the repository FormalGen Lean toolchain. One numerical thread, reduced priority. Replay took about five seconds locally. It checks pinned inputs, regenerates measurements and results, runs the separate sieve and rational checks and compares the current chart. The historical image and superseded estimates are pinned for audit. Prior occupancy proofs and chart solves are upstream dependencies, excluded from this cost. [FormalGen](kernel.json) verifies only the three identities in [Turn.lean](Turn.lean) with a statement mutation control. No OpenCode review ran because the managed Scratch allocator could not attribute this turn.

The [Compass threshold control](../../../../../_refactor/handoffs/COMPASS-20261222162803.md) motivated the stronger baseline. Here a common rotation can be reproduced with no prime measurements. The board's subsequent R3 correction concerns a separate experiment. No neural or physical transfer is implied.

**Next decisive question.** Do the blind sets of the two orders intersect? Find a joint obstruction or a joint witness for a shared argument, with a single phase per rational prime across both orders. Independent sign choices do not answer that. A positive result on one more spectral window would not resolve it.

Carrier: software_orbit
Geometry: the two spectral edges of a radial Mellin transform and a phase test for the remaining wave
Tape-native loop: integrate spatial and radial signals, read the Euler product, seal observations and compare normalized phases
Repro: bash replay.sh
Hardware dependency: none
