# Study 290. Do the 65 distinctions survive another instrument?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify290.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test common labels with an independently calibrated spatial reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: seed-only numerical cosine waves and synthetic digitization

Research-Gate: diagnostic transfer of frozen obligations to one independently calibrated numerical instrument

**62 of 65 survive under one consistent rule when the reader's identity is hidden.** We predicted that all 65 would survive. One group of three candidates refutes that prediction. The new reader itself separates 64 pairs. It records enough additional information to resolve the last tie, but the six reported flags discard it.

![One three-way merger, its two shared masks and a local comparison witness](BRIDGE290.png)

## Frozen result

[Plan](PLAN290.md) committed at `2d4efc9b7`. [Spatial coefficients](spatial290.json) and [reader](measure290.py) sealed at `42e7dc322` before grading. The [Study 289](STUDY289.md) audit and full support table were pinned. We rebuilt the exact original list from the previous components and original mask differences. These are 65 pairs of candidates within fixed public contexts, not 65 waves. Every candidate in both panels participates in the graph, including those outside the 65 pairs.

| Criterion | Nine candidates | Ten candidates | Total |
|---|---:|---:|---:|
| Frozen obligations | 20 | 45 | 65 |
| Distinct reports on the new reader alone | 20 | 44 | 64 |
| Old and new masks pooled, disjoint for this pair | 20 | 43 | 63 |
| One consistent rule, new reader identified | 20 | 44 | 64 |
| One consistent rule, new reader hidden | 20 | 42 | **62** |

For each 99:1 mixture the primary and the three original cross signs stay public. We keep that context fixed even if a new channel abstains. All decisive signs agreed with the old context. Within each context a shared mask forces equal labels. Follow these equalities transitively, as in [289's common-label check](exchange289.py). Marking the new instrument makes its symbols distinct from legacy symbols, but does not distinguish two identical replies on the new instrument.

Of 362 new observations, 350 already had a matching old label, ten produced previously unseen masks in their context, and two hit masks assigned to a different label. The consistent decoder can extend the old labels in 138 of 139 contexts, including 27 of the 28 contexts that previously had multiple labels. The number of components over both panels changes from 170 to 169 if the instrument is identified, and to 168 if hidden.

## How one group defeats three claims

The primary is 47. The cross signs are (+, −, −). A mask records which covariance intervals exclude zero. Bits from low to high represent the three variances at norms 5, 13, 17 and the three covariances 5×13, 5×17, 13×17. A 63 means every interval is decisive.

| Secondary | All old masks in this context | New mask |
|---|---|---:|
| 67 | 1, 17, 25 | 29 |
| 71 | 9, 11, 27, 59 | 63 |
| 73 | 0, 29, 31, 63 | 63 |

* **71 and 73** collide directly on the new instrument.
* **67 and 73** collide across instruments at 29.
* **67 and 71** never share a mask. The requirement to label 73 consistently links them anyway.

This provides a general test for the Lab. Collapse each old component to a vertex. Each new case adds an incidence between that vertex and its new report. A report used by multiple vertices links them. If a new report already has an old owner, include the owner whenever the reader is hidden. The connected components of this smaller graph give exactly the surviving distinctions. Any valid label is constant on each incidence. Conversely every report in a component determines its component, so no further equality is forced. The [grader](verify290.py) keeps a shortest path per failed pair. [Independent replay](audit290.py) checks reachability, path lengths and every shared symbol.

## A stronger invariant in the same readings

**Retrospective local result.** We noticed after grading that the two variances have opposite order in the colliding cases. Write V₅ and V₁₇ for their intervals. The following bounds on V₅ − V₁₇ are rounded outward.

| Secondary | Lower | Upper |
|---|---:|---:|
| 67 | 0.0201090 | 0.0208934 |
| 71 | 0.0248125 | 0.0255966 |
| 73 | −0.0008028 | −0.0000180 |

In this context append 0 to every legacy word. For new reports append 1 if the lower bound of V₅ exceeds the upper bound of V₁₇, else 0. This gives (29,1), (63,1), (63,0) respectively. Each is compatible only with its own candidate's extended support. The [exact local certificate](audit290.json) uses integer numerators. With the six flags fixed, zero additional bits cannot separate 71 from 73. One additional bit suffices here, with no new spatial readings. This is an existence result for a change to the message format, found after observing the failures. The registered score stays 62/65.

The [rank-one identity](STUDY287.md) gives Vᵢ = w(1−w)(μᵢᴮ−μᵢᴬ)² for exact partners. Comparing two variances removes the common mixture factor for any 0 < w < 1. Strict order also survives a common strictly increasing response function. Independent channel gains, overlapping intervals or a change of noise model can defeat the observed ordering. The next transferable question is which **relative orders** persist under a specified family of calibrations. The witness here does not establish universal transfer.

## Calibration and independence

The new reader starts with the 76 seed records and their earlier refined spectral coordinates. It reads no fitted coefficients, uncertainty profiles, old product masks, donor tables or labels. No spectral scan or training. The underlying Picard model, spectral locations, normalization and target arithmetic remain shared. This is a separately calibrated numerical instrument with synthetic digitization. It provides no independent physical data, proof of existence for the whole archive, or rigorous infinite-series enclosure.

1. Use one representative per even cosine orbit. For each seed, solve for a unit coefficient at (1,0) by equating direct and modularly folded Fourier projections on triangular midpoint samples. The main radius is 24 and quadrant order 44. A second solve uses radius 26, order 51 and different heights. See the plan for the fixed grids. The two solves share the radial implementation.
2. Evaluate the scaled K function using shifted-contour quadrature and piecewise Chebyshev interpolation. Compare 39 interior check points and the turning point at each location against 448-bit Arb calculations. The largest recorded absolute discrepancy was at most 10⁻¹². Both relative projection residuals stayed within 5 × 10⁻¹². These are numerical checks on the selected samples.
3. At each of 15 turning heights, inject a known unit orbit to measure the cosine response. Check leakage between basis columns and zero input. Apply the calibrated projection to the folded spatial field on a separate order-32 grid, using 528 triangle samples per channel. Round each field value to the nearest multiple of 1/4096 in scaled units, without clipping. Digitization happens before projection. Each coefficient error allowance is the sum of absolute normalized projection weights times half a step, plus a fixed 10⁻⁷ numerical guard. This triangle-inequality bound on rounding requires no independence of the point errors.
4. Project the unrounded samples too. Over 1,140 channels the largest discrepancy among this projection and the two solves was at most 3.16 × 10⁻¹⁰. Rounding allowances ranged from about 0.0000261 to 0.0004042. Every interval contained the unrounded channel and the control fit. No old 0.0001 padding was used. Repeating acquisition reproduced the sealed bytes. An initial implementation stopped before measuring a level because polynomial conversion dropped trailing zeros. Zero-padding the coefficient arrays preserved the polynomials and protocol.
5. Mix intervals after acquisition. Compute the six [287](STUDY287.md) residuals with the prime-square correction and interval squares spanning zero handled explicitly. No false exclusion in 456 single-source controls. Reinserting old reports preserved every distinction. Adding a constant report merged every target pair. Independent rational arithmetic reproduced all 2,172 mixture intervals. The borrowed supports were restored.

## Evidence

The [transfer ledger](transfer290.json) records the new masks, residuals, component maps, decoder status, all 65 obligations and failed paths. Run `bash ../compass_cpu.sh SCRIPT --check` here with [measure290.py](measure290.py), [verify290.py](verify290.py), [audit290.py](audit290.py) and [plot290.py](plot290.py) in order. Use the repository Python 3.14 environment, managed disk scratch, NumPy 2.5.1, SciPy 1.18.0 and python-flint 0.9.0 on the Python path. The sealed grader needs no live fitting and can run without python-flint. One CPU thread. The new calibration is separate from the deployed Compass and Eigenbuddy weights.

Carrier: catalytic_tape
Geometry: component mergers under a new observation channel
Tape-native loop: lend a channel to the support graph, extract merger witnesses and check restoration
Repro: bash ../compass_cpu.sh verify290.py --check
Hardware dependency: none
