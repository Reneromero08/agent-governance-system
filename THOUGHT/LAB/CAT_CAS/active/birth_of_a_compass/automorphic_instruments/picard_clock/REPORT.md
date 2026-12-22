# Recovering an angular step across Picard spectra

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrate an angular channel on an independent spectrum without counting its components
OFF-FRAME: full Gaussian arithmetic, normalized positive mixtures and shared harmonic access

Research-Gate: diagnostic transfer with a retrospective continuation test. No optimization or promotion.

**The fourth component of A remains necessary even with no finite list of angular orders.** Three unlabeled gas profiles of a different spectrum supplied enough phase information. Naming the step proved harder. With bounded errors, even the entire right half-plane Re s ≥ 7 permits arbitrarily distant angular orders. A separately integrated real value at s=−5 and the known completion law cut that infinite ambiguity down to one absolute order, **16**.

![The two equal areas and the absolute order screen](CLOCK.png)

[Argument and counterexample](LAW.md) · [Opening plan](PLAN.md) · [Predictions](forecast.json) · [Grade](grade.json) · [Independent rational checks](audit.json)

## What changed

The [previous gas study](../picard_raw/REPORT.md) could force a fourth component somewhere across A and B by restricting their common angular order to six choices. It could identify A given the true order. Here we calibrated that common step on a different certified energy, without a count prior. The projection error on A is above 0.03 for the full measured interval of phases. This is mean squared error of the best quadratic prediction of the complex norm-5 response from the norm-2 response across components. It forces at least four active joint Hecke components. B retains its lower bound of three. All nine lower bounds are sound against construction. A uses three energies. One energy contributes two reflection partners.

The fourth **calibration energy** is separate from all those targets. We have now certified occupancy and isolation in the odd chamber for four of Study 301's sixteen selected windows. These are existing centers with new certificates, without a new band scan.

## Evidence in order of acquisition

1. [Window selection](WINDOW.md) fixed index 3 at r=64.81620311282151. The [inclusion and diameter calculation](occupied.json) puts an odd eigenparameter within 2.8693018668 × 10⁻¹¹. The [first inclusion proof](../picard_occupancy/OCCUPANCY.md) applies to the new rational trial and the damaged wall check fails as intended. Recomputing the original 301 integer bound on the ±10⁻¹⁰ window reproduces its saved row, with supremum cap 398 after normalizing W(2+i)=1. The common template radius 0.047905379861627 and norm floor 0.058270913157154 exclude an orthogonal pair since twice the radius divided by √8 is less than √2 times the floor. This is an odd-sector uniqueness statement. The [even reconstruction](fourth.py) uses the [cosine dual](../picard_pair/PAIR.md) with 1200 in place of 900 because 440(√5+1/√5)<1200. The [Hecke construction](../picard_transport/TRANSPORT.md) supplies the reflected pair.
2. The [sender](emit.py) used the same hardware setting in the mathematical model as the old targets, with a hidden start and fixed mixture on the fourth energy. The [draw](key.json) had imbalance −1/2 and orders 52, 68, 84. The shuffle happened to be the identity. The [reader](reader.py) received just the three anonymous gas profiles with a shared error allowance. Reordering all six ways gave the correct middle 6/6, versus 2/6 for each fixed slot. This is a permutation check on one draw. Removing the imaginary coordinate disabled the area test.
3. The [area certificate](phase.json) encloses the common oriented determinant in [0.59794535,0.59923320]. Every wrong middle has determinant discrepancy above 1.1024 by the rational check. The shift trace lies in [0.84311109,0.84477932] and its squared half-trace in [0.17770873,0.17841303]. Direction remains ambiguous. Exactly one continuation matched the withheld order 100. Neither matched the skipped order 116.
4. The [transfer](transfer.py) applied this continuous interval to nine previous raw target profiles. A has incompatibility margin above 0.01753252 under the small-residual hypothesis. The nine predicted complex norm-5 boxes at triple order overlapped **9/9** held-out responses. Double order passed **0/9**. The simpler matched test, observing triple order separately on each target, estimates the phase more tightly on all nine. It requires those extra target observations. No claim of universal savings or adaptive invention follows.
5. Only after grading did we plan [the extra measurement](LEFT.md). The [spatial integral](left.json) bounded the real part at the step itself at −5 between 2,039,481,708,544 and 2,039,486,203,904. The [order reader](ceiling.py) used this interval and the frozen phase, without seeing r or a search limit. A rational bound at 84 exceeds 2.76254 × 10¹² and increases thereafter. Of the 21 nonnegative multiples of four below 84, only 16 survives. Order 5,364 fits the phase interval alone. This example concerns the trace, while the general recurrence argument in the proof concerns the whole right-side data.
6. A [second path](cross.json) evaluated the Euler side at 7 with real part in [0.97120714,0.97121022]. Applying the six quadratic factors gave an overlapping interval. Dropping any one broke agreement in all six cases. The spectral inputs are shared. This verifies consistency with the supplied completion on one source. It neither discovers the completion nor uniquely characterizes it.

## Access and replay

One profile has 9,601 complex samples at s=7+ij/2 for −4800≤j≤4800. The sender encloses 172 norms through 484, charges the infinite remainder and rounds into disks. The [previous extractor](../picard_raw/LAW.md) accounts for leakage and independent errors. We used 23 new profiles including controls, nine old ones, and one additional real enclosure requiring spatial access. These are computed enclosures of infinite functions. There was no external instrument. The human-designed protocol supplied the Gaussian field, norm addresses, angular progression, shared setting, positivity, normalization, local and completion laws. The researcher knew the original order and counts. Only the reader was blind to them.

[Run sequence](run.sh) pins inputs, the opening, inferred phase and predictions before grading. The sender can read the true setting. The phase reader only opens the anonymous measurements, and the transfer step adds the old gas. These are code-level read guards and reproducibility hashes, not isolation from a malicious user. The old count test is retrospective. The withheld angular responses were computed after prediction. The extra left observation never enters those predictions.

Run bash replay.sh here with the Lab environment, python-flint 0.9, Pillow, DejaVu Sans and Lean 4.35. It rechecks inclusion, the 301 window, the even partner, the fixed draw, held-out hashes, spatial and Euler paths, FormalGen, rational checks and chart. Upstream spectral proofs for the first three energies replay separately. The rational audit starts from exported boxes and reuses the projection inequality. FormalGen covers three algebraic identities only. OpenCode review could not start because managed Scratch could not attribute this turn.

## What this says about global compatibility

The two observations answer different questions. A recurrent phase is enough to transport a relation to another spectrum even while infinitely many instrument settings remain possible. The completed function supplies growth that rules out distant settings. This gives a concrete instance of the Canon's question in *The Final Polytope* about different observers recovering a common invariant. The graph linked the previous common-order obstruction. The Compass board's distinction between feedback and measurement invention matters here. The design, including the choice of −5, was fixed by the researcher.

The next substantial test should hide the completion itself. Determine which parts of a proposed gamma law can be recovered from independently normalized spatial data and which alternatives agree on every available observation. Reserve a different spectrum and an unused argument for falsification. A different measurement of the same assumed identity is insufficient evidence for discovery on an unfamiliar arithmetic system.

Carrier: software_orbit
Geometry: angular harmonics and the residual outside a local moment span
Tape-native loop: certify disjoint calibrator, infer phase, transfer to sealed gas boxes, verify predictions and limits
Repro: bash replay.sh
Hardware dependency: none
