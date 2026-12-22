# What a finite observer can infer about the completion

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the completion shift from independent gas and unfolded spatial measurements
OFF-FRAME: full Gaussian inputs, fixed pure harmonic, certified cusp windows

Research-Gate: diagnostic theory and withheld measurement checks. No tuning or deployment claim.

**Two spectra with different energies share a measurable slope.** The reader recovered the angular shift 16 without a list of candidates, enclosed both spectral parameters and predicted three unseen complex responses. An additional measurement challenged an ambiguity that survives every shift by two. The known spatial equation supplies the argument extending the fitted law to infinitely many points.

![Common slope across two lines and the false orientation](SHIFT.png)

[Mathematical argument and error bounds](LAW.md) · [Measurement plan](PLAN.md) · [Predictions](forecast.json) · [Score](grade.json) · [Rational audit](audit.json)

## The distinction

The [previous result](../picard_clock/REPORT.md) needed a supplied gamma quotient to identify an angular order. This time both senders withheld it. Divide the spatial Mellin measurement J by the complex Euler gas L to get H. Compare H(s+2) with H(s). In this normalization the measured shift ratio Q obeys

    Q(s) = C ((s+h)²+r²),       Im Q(x+it)/t = 2C(x+h)     for t ≠ 0.

Changing the energy changes only the constant term. The imaginary part tells two independent readers whether their instruments have the same scale and angular setting, even before they agree on energy. The transfer reader predicted the imaginary response of the fifth window before receiving its first quotient. The real part then determined the new energy parameter.

The supplied two-unit shift carries a precise blind spot. A multiplier with period two cancels from every such comparison. Both additional one-step predictions rejected the specified rival. **No finite number of additional exact points eliminates all analytic rivals.** A growth condition on the spatial transform does eliminate them up to a constant if the recurrence holds throughout a half-plane. The [proof](LAW.md) separates this analytic input from the empirical checks. Another route in exact theory would be two full shift laws whose steps have irrational ratio. Their common continuous periodic multiplier is constant by density of the period group. A few isolated measurements at irrational offsets would still be insufficient.

## What was inferred and what was given

| Quantity | Result |
|---|---|
| Minimum degree on the three training quotients | Two. Nonzero curvature rules out constant and affine laws. The reader tests a real quadratic family. |
| Center magnitude h before integrality | [15.99960696, 16.00039310]. Only 16 is integral. |
| Common scale C after integrality | [0.02533027432, 0.02533031750], containing 1/(4π²). The conversion to π is theoretical. |
| Fourth parameter | [64.81616592, 64.81624020] from three complex quotients. |
| Fifth parameter | [64.89801967, 64.89810157] from the shared law and one complex quotient. |
| Reflection on ±1/16, transferred to ±1/8 | Conjugation alone among the four signed identity and conjugation choices. |
| Three held-out shifts | Matched at 18+5i, 15+7i and 20−11i. |
| Controls | Using only J, conjugating Q or substituting the other energy failed 3/3 each. Reversing only the gas orientation failed 2/3 in the original grade. |
| One-step gamma predictions | 2/2 compatible. The exponential cosine rival failed both. |
| Absolute comparison after grading | Direct shell sums and Euler products agreed 16/16. The predicted spatial normalization agreed 16/16. Doubling it failed 16/16. |

The simple baseline given C and the quadratic form recovers h and r from one nonreal quotient per spectrum. It succeeded on both. There is no claim of saving observations or learning a measurement policy. The [draw](setting.json) happened to pick 16 again, with orientations + and −. This tests transfer in energy and orientation, without testing a new positive harmonic. The fourth spectrum was used before. The fifth is newly certified. The same two arguments could not establish a general reflection symmetry without an analytic argument.

**Supplied.** The Gaussian field, Hecke operators and spatial kernel, normalization, a pure parameter per line, fixed integer harmonic, the coordinate center, paired gas and wave settings, shift two, polynomial test class and four possible reflection maps. The designer knew the physical law. The reader uses the gamma family only for the extra one-step extrapolation after it has fitted the recurrence. The degree test gives a minimum, without any empirical upper bound on the true degree. No unknown automorphic system was identified.

**Derived.** The nonzero curvature, scale and center enclosures, disjoint spectral estimates and reflection choice follow from the measured boxes within the stated classes. The spatial differential equation gives a separate derivation of the shift law. Vertical growth gives uniqueness up to scale, and horizontal inversion supplies the exchanged functional equation. Changing the arithmetic while keeping the radial kernel could preserve the polynomial. An independent arithmetic challenge remains necessary.

## The control we nearly missed

At 20−11i the [original forecast](forecast.json) passed a reversed gas observation. The prediction and its score are preserved. Two retrospective checks separate the causes.

* With the original interval arithmetic, the scale from the held-out fourth line is at least 0.02533027834810. The reversed fifth reading allows at most 0.02533027444763. These cannot be the same scale. The correctly oriented intervals intersect. See [absolute.json](absolute.json).
* The [rational calculation](audit.py) bounds the complex quotient by checking all 256 corners after proving coordinatewise monotonicity on the input rectangles. Even the training scale alone then excludes the reversal. The remaining apparent ambiguity came from the way the reader propagated uncertainty. No new measurement was taken. The prospective orientation result stays 2/3.

This connects to the Canon's *The Final Polytope* and the AGS graph entry for the [preceding test](../../../../../_refactor/handoffs/PRIMONSWARM-20261222124135.md). It also complements the [Compass board discussion](../../../../../_refactor/handoffs/COMPASS-20261222125129.md) of an invariant hidden by a measurement policy. One blind spot is exact for the allowed shift, another disappears when the same measurements are evaluated more carefully.

## Spectral provenance, cost and replay

[Window plan](WINDOW.md) · [Inclusion](occupied.json) · [Odd modes](odd.json) · [Cosine modes](even.json)

The fifth Study 301 window has an odd eigenparameter within 3.7208804341 × 10⁻¹¹ of 64.89806071514572. The original ±10⁻¹⁰ conditional bound matches on replay. Its supremum cap is 352. The normalized template radius 0.042538579575603 is below twice the norm floor 0.058243120156276. This gives isolation in the odd chamber by the [same orthogonality argument](../picard_occupancy/OCCUPANCY.md). The damaged wall test still detects damage. The [even reconstruction](cosine.py) uses the same growth charge 1200 as window four. Five of sixteen windows now have these certificates. These are new spectral certificates on existing centers, without a new band scan.

Two spectra each used 481 height nodes with 43 retained norms. Four reflection samples included 172 norms. The 16 paired arguments used 93 local Euler factors each plus eight evaluations for the reverse orientation controls. The integrals use the same underlying spectral inputs as the gas, with different computational paths. These are computed interval measurements. The test has no external experimental data. The grids were built in advance. Test integrals and products were generated only after sealing predictions. The reader's file guard allows the opening for the fit, then the fit and transfer packets to make predictions. Guards and checksums document ordinary code paths, without adversarial isolation.

The first grader stopped because it compared a list with a tuple for the same argument. I corrected only this type mismatch after recording the held-out packet hash. Replay reconstructs the original grader digest and checks the corrected file. The observations, plan and predictions stayed fixed. The independent corner audit and absolute comparison were added after grading.

Run bash replay.sh from this folder in the Lab environment with python-flint 0.9 and Lean 4.35. The reduced-priority single-thread run took about 74 seconds here. The earlier fourth-line certificate is a pinned input. Its proof replays separately. Run python -B chart.py --check with Pillow and DejaVu Sans to verify the figure. [FormalGen](kernel.json) verified [four algebraic identities](Shift.lean) and rejected a statement mutation. The full analytic and interval arguments are outside Lean. OpenCode could not allocate managed Scratch for this turn, so the checks ran locally.

## Next falsifier

Hold the radial kernel fixed and change the arithmetic. Give the observer two systems satisfying the same completion shift. Ask it to identify which local Euler factors and global reflection can belong together. Require a prediction at an unseen prime or a committed alternative that survives every offered check. This would isolate the missing arithmetic information without another round of precision tuning.

Carrier: software_orbit
Geometry: Mellin ratios, degree and the ambiguity of periodic factors
Tape-native loop: certify line, infer shift, predict complex measurements, audit alternatives
Repro: bash replay.sh
Hardware dependency: none
