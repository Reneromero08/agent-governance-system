# Study 296. Can the odd wave recover an entirely absent prime?

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh verify296.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover an omitted Gaussian prime from global automorphy
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 56.20 <= r < 58.20
OFF-FRAME: cross-parity numerical diagnostic under supplied Hecke symmetry

Research-Gate: diagnostic single prospective falsification of a fixed operator identity. No empirical optimization, tuning, speed or priority claim.

## Frozen before search

Use the fresh interval 56.20 ≤ r < 58.20. No imported centers, coefficients, wave samples, old spectrum joins, gains or labels. Omit p=30+11i (prime norm 1021), its conjugate, units and all multiples. The radius bound is a deliberate design choice. Every nonzero forbidden address has squared radius ≥1021. All locator, refinement and validation trial bases have radius 25, 26 or 29. Assert the bound before building any matrix. Do not extend an odd fit, query p or its multiples in Fourier space or import an even fit in the forecasting process. The prime's public address is allowed. Search and fit from the band by automorphy alone. This tests extrapolation beyond the basis, not punching a hole inside its support.

Repeat the [295](../picard_powers295/PLAN295.md) locator with .005 spacing, one guard step, radius 25, grid 50, angle 1.32 and step .026. Brent-refine every strict local minimum and retain every in-band candidate with squared residual <1e−10. Apply odd (26,60,256) and (29,66,288) refinements. Require all residuals, Bessel checks and center drift <1e−8. Record all failures. No success if fewer than six stable candidates, any selected candidate fails or duplicate, no resampling. Commit predictions and centers separately from answers.

## Invariant and interventions

For a=2+i use W(a)=1 and choose d_a positive in the paired model x_q=m_q±d_q. Use d_a²=W(a³)+2−3(W(a²)/2)². Evaluate normalized spatial T_p W and T_a W by the cosets of [Hartnoll and Yang, Appendix B](https://arxiv.org/pdf/2507.08788#page=33), reducing every image to the fundamental domain, at six fixed generic points and their reflections, heights 1.04 and 1.19 respectively for the two resolutions. Regress the odd part of T_p W on W and the even part on the even part of T_a W, through the origin. Slopes should be m_p and d_p/d_a. Seal m_p±d_p and predicted C(p), C(pa), C(p conjugate(a)). Check a-positive orientation and report the dual residuals. Require max absolute site error divided by the max absolute corresponding regressor <1e−5. No estimates trained on answers.

Without reduction by inversion the translation sum annihilates every available low mode by finite character orthogonality. The high image vanishes under the radial cutoff. Check this null and use a zero baseline. As a broken-action control omit residue zero from the p sum only. Also cyclically shift predictions by one candidate. Neither sham may pass the entire panel. Compare with the strongest simple alternative after locking the forecasts, direct odd Fourier projection of p, pa and p conjugate(a) on the same fitted wave with global folding. This comparator also uses global automorphy. Equal success precludes an advantage claim. No imported r, though a newly computed precise r can itself identify a wave.

## Grade once

Only primary spectral centers cross. Use independent even grids (27,51), (30,57) and 295 height triples and folded cosine projection at turning height, densities 1.75 and 2. Recover d_a²=C(a²)+1−C(a)². Recover m_p=C(p), d_p=(C(pa)−C(p conjugate(a)))/(2d_a). Check mixed mean against C(p)C(a). Require positive anchor, finite values, even residuals, kernel error, mixed consistency and resolution spread <1e−6. Require both oriented branch weights and all three projected targets within absolute 1e−5 on every cross-resolution pairing at every level. Count levels, never independent conjugate trials. Report the induced local factor pair at s=1/2+i as a derived quantity only.

One band, one pass plus replay, one low-priority CPU thread. Count search, both solves, projections, controls and verification, including failures. No tuning, certification of existence or completeness, blinded human trial, random matrix claim or recovery of a whole infinite product. Reject on control or budget failure.

Carrier: software_orbit
Geometry: spatial Hecke action on a reflection doublet
Tape-native loop: check the sealed prediction digest across separate grading
Repro: bash ../compass_cpu.sh verify296.py --check
Hardware dependency: none
