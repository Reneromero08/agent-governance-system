# Study 302. Can an angular gas reader discover compatibility?

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify302.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover cross-prime constraints from angular channels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 65.85 <= r < 67.35
OFF-FRAME: numerical transfer from filtered gas measurements

Research-Gate: diagnostic prospective test on a new band. No optimization, speed claim, second band, tuning, or promotion. No changes to the three stopped one_digit policies. A failed control or missing location remains a failure.

## Inputs and hypothesis

Fit the normalized symmetric (even) angular series of the Picard model as a finite gas observable. In the paired setting it is the equal average of the two coherent branch series, not the Euler product of their average weights. Physical hypothesis from [286](../one_digit/STUDY286.md) and [301](../picard_tail301/STUDY301.md) before scoring: a common two-branch choice gives a rank-one connected second moment and zero third central moment. Independent local choices factorize. The learner receives neither rule, branch labels, coefficients, spatial equations, spectral locations, target samples nor success feedback. It is given the four norm addresses 5,13,17,29, the sensor dictionary and a small integer polynomial grammar. The designer knows the hypothesis. Only numerical transfer is tested.

Use the same two free singular location searches as [300](../picard_global300/PLAN300.md) translated to 65.85 ≤ r < 67.35 (no anchored baseline). A generates measurements, B is run from scratch after the forecast. Require both direct residuals <10⁻⁶, ≥6 unique matches within 10⁻⁷ and no misses in the union. No assertion of completeness. Fit even cosine waves as in 300 with primary (28,53) at A and independent (30,58) at B, residuals <10⁻⁶. In calibration only, use 16 public Study 301 centers and the primary instrument. The instrument needs spatial fits to simulate gas data. Neither fit uses a Hecke recurrence. B also measures odd Fourier signs with its own sine basis. These constructions share the automorphic model.

Angular frequency n gives shell coefficient F(N) = sum over unit classes of norm N of c(z) exp(−in arg z), with F(1)=1. Sum conjugates before sampling. Use 192 complex samples of Σ F(N) N^(−s/2), s=2.25+it, fixed RNG 302 uniform t in [−9000,9000]. Public frequency set is the 70 square-free sums of two squares ≤400 with at most two prime factors. Calibration adds 493 and 1105, at n=4. Fresh packets use n=4 and unseen n=12. Hold out every multiple of 493, 1105 and 2465 from fresh measurement synthesis. Test that no such columns enter. Independent evaluations use direct shell groupings at B, including folded quadrature from [295](../picard_powers295/cosine295.py) for frequencies outside the native fit. Compare the two grids on all three targets, using densities 1.75 and 2.0. This is a measurement mask, not removal from the underlying automorphic solve. No synthetic gains or random replacement waves.

## Discovery and scoring

Shuffle fresh packets by a fixed permutation independent of measurement values. Restrict the learner's Lab file access to its code, guard and packet. Decode the known exponential dictionary by least squares. Require unscaled phase condition number <100 and max sample residual <10⁻⁹. Search universal identities between products over partitions of three or four distinct prime norms. For three, enumerate coefficients −2…2 on the proper partitions to predict the triple. For four, enumerate coefficients −1,0,1 on partitions with blocks of size at most two. Canonicalize by first nonzero positive. Require max absolute calibration residual <10⁻⁵. Use all passing quartic identities containing the missing pair, simultaneous scalar least squares, then apply the unique cubic law. No refitting on fresh packets. Report ambiguity or failure. Blind targets are 17×29, 5×13×17 and 5×17×29. The last changes the calibration address and requires the inferred pair.

Seal forecasts before independent acquisition. At both angular frequencies require absolute errors <10⁻⁴ against both target grids and their spread <10⁻⁴. Score each level once and require ≥90% of the union fully correct with valid controls. Also compare with the direct two-branch formula (same input), a product of singleton measurements, and cyclic misbinding within each channel. Require both negative controls to miss ≥half the levels. Scramble the 13×29 column cyclically within calibration and require loss of the original identifiable quartic closure for the missing pair (at least one useful relation must break). Report separately how many of six cross signs inferred via the angular phase convention agree with odd signs at B, no dropped weak coordinates. Compare common exchange and the n=0 loss of orientation algebraically. Signs alone cannot establish compatibility with the full infinite problem.

One single-threaded low priority pass and reproduction. Count searches, both readers, measurement generation, discovery and checks. Keep controls, misses and costs. No proof of existence, independent physical gas acquisition, globally unique law or black hole observation.

Carrier: software_orbit
Geometry: filtered angular Dirichlet sums and integer polynomial relations
Tape-native loop: reconstruct the sealed packets and compare every held-out shell
Repro: bash ../compass_cpu.sh -O -W error verify302.py --check
Hardware dependency: none
