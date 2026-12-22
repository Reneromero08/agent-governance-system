# When one wave needs another to reflect

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the obstruction to reflection from odd theta observations and transfer to complex gas
OFF-FRAME: signed unit residues, reciprocal heights, discrete exponent family, later odd character probes

Research-Gate: diagnostic frozen theorem test and cross-representation diagnostic. No optimization or general deployment claim.

**The Compass counted the missing directions from spatial samples, then used the same linear rule on a different kind of measurement, completed Dirichlet series at complex arguments.** On all 16 systems it selected the correct exponent and number of extra readings before receiving the moduli or character names. The answer depended on which arithmetic relationships survived projection.

![Equal width and unequal cost of reflection](RETURN.png)

[Plan](PLAN.md) · [Proof and sampling bounds](LAW.md) · [Energy and counterexample](ENERGY.md) · [Summary](audit.json) · [All scores](scores.json)

## Where the scalar picture fails

The AGS graph traced the previous [Picard test](../picard_registration/REPORT.md) to its [known-circle predecessor](../picard_twist/REPORT.md). Those waves were engineered by arithmetic twists so that every true map reflected. This time the physical system is the odd theta vector of each odd modulus from 5 to 35. Reflection mixes its coordinates. We only see coordinates coprime to the modulus. The remaining ones are absent at both ends. A wave can return to itself, return through a different wave, or lose information outside this observer.

The reader got reciprocal height pairs and a fixed anonymous order of signed channels. It searched seven powers of height and fitted a general linear map. The law at exponent 3/2 had the smallest residual rank on every packet. The reader chose enough coordinates of the return to resolve just that remaining space. Selection used neither the sine matrix nor the count formula. The unique minimum over the candidate powers is certified by [112 interval minors](minors.json) plus the analytical rank bound.

At modulus 25, ten visible channels required two extra readings. At 33, ten required six. The distinction is exact for linear recovery on the full span. A character is imprimitive if it comes from a smaller modulus with extra coprimality restrictions. **Each imprimitive odd character adds one missing direction.** Every primitive character adds none. If we already had the modulus and the theorem, divisor counting would suffice to compute this cost. The new diagnostic is whether the anonymous spatial data reveal the same obstruction.

## Two independent questions

**Can an observer transfer the rule without arithmetic labels?** Yes on this panel. The [geometric reader](geometry.py) fixed its rule before receiving fresh heights or gas values. At each complex argument it saw the whole visible vector at 1−s and only the selected coordinates at s. The [gas reader](dual.py) received no modulus or characters. Requested coordinates are excluded from all scores.

| Withheld readings | Learned rule with replies | Fitted map without replies | Self-return | Cyclic output shift |
|---|---:|---:|---:|---:|
| Spatial at three new heights | 309/309 | 219/309 | 0/309 | 0/309 |
| Complex gas at two points | 206/206 | 146/206 | 0/206 | 0/206 |
| Complex gas on composites only | 60/60 | 0/60 | 0/60 | 0/60 |

A separate [operator audit](audit.py) applied the inferred relation to every coordinate of the true full sine matrix, including the nonunits. The largest absolute entry error bound was below 6 × 10⁻¹⁵⁰. Exact continuation to the whole family follows from rank and linearity for the ideal rule. The serialized rule is finite precision.

**Can it forecast primitive L-values without seeing any gas?** After freezing the map, the reader received two high spatial samples per visible channel and the exponential cusp model. It recovered all moduli and residue labels and was then given the ordinary odd character basis. It predicted all 127 closure classes. Seven closed onto themselves, 96 onto a distinct conjugate, and 24 needed missing information at this scale. All 103 primitive phases agreed with direct Gauss sums.

At s=1/2+1.37i and s=0.33+3i, the separate high-half integral calculation predicted all 206 primitive L-values within 10⁻²² absolute error. Forcing the same character on both sides passed only the 14 real cases. Forcing the uncorrected fit on the 24 imprimitive characters failed all 48 checks. These 206 primitive values and the preceding 206 withheld gas coordinates answer different questions. They use the same systems and the same evaluation points. Summing both scores would double count evidence.

## What is established and what is supplied

The known theory of induced characters and L-functions is described in [DLMF §25.15](https://dlmf.nist.gov/25.15). The identification of an anonymous return defect with that arithmetic count is derived in [LAW.md](LAW.md). The spatial family, signed channel convention, paired heights, linear grammar and seven powers were supplied. Seeing the channel count narrows the possible modulus. This is an analytical test on a family different from Picard. The data are direct evaluations of infinite theta sums with explicit tails. There is no independent physical instrument, new Picard occupancy or claim of a new number-theory theorem. With the full dictionary one could evaluate Dirichlet L-values directly. The information restriction is essential.

Opening cost was 4,988 real scalars at absolute mesh 10⁻³⁴⁰. Another 254 real scalars supplied the cusp decoder. The spatial test supplied 381 forward and 72 requested return readings. The gas test supplied 254 forward and 48 requested return readings, each complex. The reader used 2m paired positions per system, matrix inversions at high precision and weighted series through n=60 for the character forecasts. This is an expensive proof instrument. The [Compass depth comparison](../../../../../_refactor/handoffs/COMPASS-20261222132326.md) cautions against treating successful adaptive behavior as a cost advantage. Requests here are fixed after calibration.

[FormalGen](kernel.json) checked three [Lean lemmas](Transfer.lean) about extending linear agreement, necessary separation and reconstruction through a section. The analytic theorem remains a written proof. The character grader uses FLINT, with all 254 references cross-checked against weighted Hurwitz sums. The distinct paths share ball arithmetic. The energy corollary was added after grading. Its first check produced a nonfinite interval squaring a zero-crossing ball at modulus 15. Explicit self-multiplication fixed the enclosure before recording any results there. No primary result or criterion changed.

Run bash replay.sh with the Lab environment, python-flint 0.9, DejaVu Sans, Pillow and Lean 4.35. File guards separate the reader stages. Hashes pin the plan, scripts, inputs and outputs. The replay runs single-threaded numerical calculations at reduced priority. OpenCode could not obtain a uniquely attributed Scratch allocation. The checks were local.

## What to test next

The Canon asks whether two observers can recover the same invariant after different omissions. Here we imposed the same omission at both ends. For projections P and Q on opposite sides of a unitary U, the surviving output dimension is dim(range Q* ∩ U range P*). The remaining output dimension is rank(Q U restricted to ker P). This predicts **directional** costs even when the underlying transformation is perfectly reversible. A decisive extension would give each observer a genuinely different arithmetic restriction and ask both to identify their common closed subspace, including the possibility it is empty, before disclosing the matching. Rank alone cannot recover how much energy is left in the partially visible modes, as the [counterexample](ENERGY.md) shows.

Carrier: software_orbit
Geometry: row dependencies between two observed patches of an odd theta vector
Tape-native loop: sample, infer missing directions, commit requests, check reflected gas and roots
Repro: bash replay.sh
Hardware dependency: none
