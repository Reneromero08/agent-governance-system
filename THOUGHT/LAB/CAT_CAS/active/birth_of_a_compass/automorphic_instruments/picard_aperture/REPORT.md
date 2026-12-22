# What a fourth moment proves about a Picard wave

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: distinguish radial signatures from arithmetic by reusing spatial wave samples
OFF-FRAME: supplied Picard windows, cosine sector, calibrated spatial grids and coherent channel gains

Research-Gate: diagnostic mathematical result with an acquisition control. No optimization, new occupancy or speedup claim.

**Four moments certify presence under a positive mixture model.** Three readings identify a unique pure candidate, even when that candidate is entirely absent. Among seven occupied windows a fourth reading rules out every positive mixture made exclusively of other windows in a common harmonic. A prime coefficient rejects all the two-wave imitations tested here, yet three components can match it exactly.

![The prime discrepancy changes sign while the radial deficit stays one-sided](APERTURE.png)

[Plan](PLAN.md) · [Observation bounds](BOUNDS.md) · [Variance proof and counterexample](LAW.md) · [Scores](audit.json) · [Rational checks](proof.json) · [FormalGen](kernel.json)

## What the Compass saw

The [previous prediction](../theta_overlap/Picard.md) concerned ideal Mellin moments. Here the observer compresses 1,449 spatial readings per window, 10,143 total, into two projections on a three by three grid at 161 heights. Five supplied harmonic masks reuse those pixels. The [reader](reader.py) receives a scale-free number from three moments, together with pure intervals derived from the seven windows. It has no sample ID, gain, grid, true spectral parameter, or mixture flag. It locks one pure label before receiving the fourth-moment quotient and the separate diagonal projection measured against the first moment. Both challenges were fixed in advance and come from the same raw grid. The script checks its input restrictions. All candidate intervals, including the reference coefficient ranges, are supplied. This tests discrimination given a dictionary.

| Replay cases | Passed first three | Passed fourth additionally | Passed prime check additionally |
|---|---:|---:|---:|
| Pure windows × harmonics | 35/35 | 35/35 | 35/35 |
| Bracketing pairs × harmonics | 175/175 | 0/175 | 0/175 |

The first replies agree at 24 decimal places by construction. Continuity gives exact analog matches. The smallest certified norm-two rejection margin exceeds 0.0343. In [the audit table](audit.json) each row is lower ID, imitated ID, upper ID, h, first quotient, fourth shortfall below acceptance, diagonal rejection distance, lower-component share and guaranteed diagonal margin. The last field uses 10⁻¹², the preceding four numeric measures use 10⁻²⁴.

## Why it matters

The [AGS graph connection to theta returns](../theta_return/REPORT.md) concerns what different observers can lose. Here the two challenges cost one extra reported number each. One checks a Gaussian prime and can suffer cancellation between components. The other measures how far a positive distribution bends away from a pure spectral curve. The sign is fixed by a variance identity over this band. It survives any number of positive components when the claimed window is missing. This extension and the exact counterexample using IDs 0,4,6 to mimic 3 were derived after the pair replay. Even deleting all nonunit arithmetic preserves every pure first-stage label. A successful radial classification supplies no independent evidence for the prime gas.

## Costs and limits

The [Compass detector discussion](../../../../../_refactor/handoffs/COMPASS-20261222135224.md) prompted accounting for raw absolute errors. The frozen high-moment grid works at the conservative 10⁻⁹⁶ setting. One adversarial pixel at 10⁻¹⁶ can swamp the result. We did not establish a minimum precision. A single additional scalar return here saves no acquisition work.

These are numerical replays of spectral-series prefixes at previously occupied centers. The separate analytic bounds cover the infinite waves under the specified uncertainty model. The occupancy evidence is [linked here](../theta_overlap/REPORT.md). There is no new spectral census. The proof requires positive weights, a common harmonic, and coherent calibration. It cannot exclude faint additions, arbitrary signed waves or sources outside this family. Only the three polynomial identities were checked in Lean. Run `bash replay.sh` with the Lab Python environment including python-flint 0.9.0, Pillow and FormalGen's Lean toolchain.

**Next falsifier.** Challenge the implication from radial agreement to arithmetic identity. Withhold an entire Euler factor and compare admissible alternatives that share the radial response. Require an independent arithmetic prediction at a complex argument or an explicit indistinguishability result. More precision on this radial curve cannot supply that evidence.

Carrier: software_orbit
Geometry: Mellin curvature under dilation and the projection to a Gaussian residue class
Tape-native loop: compress raw samples, predict a pure window, challenge through a discarded channel
Repro: bash replay.sh
Hardware dependency: none
