# Recovering an angular order without a pairing list

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection partners and angular geometry without supplied pairings
OFF-FRAME: full Gaussian level, known norm dictionary, normalized Hecke laws, finite mixtures

Research-Gate: diagnostic mathematical transfer, one frozen draw, retrospective necessary-condition audit. No optimization or promotion.

**The gas carries information about how it was measured.** In the full Gaussian setting the infinite series identifies both the spatial eigenform and the absolute angular order, even after erasing every multiple of finitely many primes. This extends to finite sums with potentially different orders. The [argument](LAW.md) uses the supplied functional equation. A change of order alters the gamma terms by a polynomial. Finite Euler corrections cannot cancel the resulting rational discrepancy. A simultaneous reflection and reversal of angular sign remains invisible.

The finite reader faced a narrower test. It knew six possible positive orders and a common order within each packet, with at most four active components. It received neither a pairing list nor a dictionary of the forms. It recovered **35 of 35** orders with one extra square. Either fixed square also recovered all 35. We found no accuracy advantage for adaptation.

![Orders excluded by the arithmetic in each opening](ORDER.png)

## Three occupied windows from Study 301

[Third inclusion](occupied.json) · [Proof procedure](occupy.py) · [First inclusion and assumptions](../picard_occupancy/OCCUPANCY.md)

The next center 64.64224840134801 has a spectral parameter within 3.3429198921 × 10⁻¹¹. In the odd unit-invariant sector its window of half-width 10⁻¹⁰ contains exactly one eigenline. This brings coverage to three of the sixteen original centers. No new band was scanned.

Use the previous continuum residual argument with the [rational trial](trial.json) rescaled to maximum coefficient modulus one. Its mass floor is above 0.04061, wall bound below 8.13 × 10⁻¹⁴ and damaged control above 0.0468. Switch the first low column of the inversion system to 4+i. The feedback fraction is below 0.000109. If this anchor vanished, the feedback inequality would force the entire mode to vanish. Normalizing there gives supremum at most 120. This is a change of units. All three original relative ratios overlap after undoing the change.

In the flux formula use frequency squared 4π² × 17. The unit anchor gives norm above 0.05282 after spectral motion. Excess plus feedback and motion give common template radius below 0.014461 in supremum norm. Volume below 1/8 gives diameter below 2 × 0.014461 / √8 in L². This is less than the orthogonal distance floor √2 × 0.05282. The [cosine solve](cosine.py) uses the [previous even-sector construction](../picard_pair/PAIR.md) with 450(√17+1/√17)/2 < 1000 and the looser 450 ceiling. Neither isolation nor this solve proves simplicity in the even sector.

## What the finite test measured

[Plan](PLAN.md) · [Source](emit.py) · [Blind reader](reader.py) · [Questions](requests.json) · [Forecasts](forecasts.json) · [Grade](scores.json)

Use the [Hecke transport](../picard_transport/TRANSPORT.md) for each line. With W odd and C its unit-normalized even partner, the branches have coefficients C ± d W. At a=4+i the source sets

    d² W(a)² = (1+C(a²)−C(17))/2 = C(a)²−C(17).

Both enclosures must overlap and the first must be positive. No square target enters this normalization. The [lookups](access.json) use 1, the 19 split prime norms and 289. All even norms are absent. Opening, sealed questions, direct replies and sealed forecasts have separate hashes. Reader code runs in separate processes with restricted file opens. All packet rows pass through the same stateless function. This is a procedural guard, not adversarial sandboxing.

Every three- and four-subset of six branches appears once with distinct positive weights. These are designed linear combinations of the same six genuine forms. Each opening consists of 392 complex interval coefficients Y(uvr) on three disjoint prime lists including the unit. The source constructs high products by Hecke multiplicativity. This is filtered coefficient access, not direct sampling of 392 high spatial modes or of an L-function at complex arguments. The initial spatial inversions couple many modes, including target modes. The grading test reads held-out spatial entries directly without multiplying prime responses. It shares the same underlying solutions.

For the unit slice H, nonzero k-minors certify at least k active components for every compatible reading in the boxes. All 35 lower witnesses matched the hidden count. Only the 15 quartets force equality given the four-component ceiling. The numerical reader projects to the leading singular spaces and diagonalizes a second slice relative to H. Since each component factors across the three lists, the eigenvectors recover the first list up to scale and permutation. Unit normalization and linear solution give weights and the second list. The other slices give additional component signatures.

| Test | Result |
|---|---:|
| Reflected pairs found | 30 / 30 |
| Unrelated pairs rejected | 120 / 120 |
| False pairings if maximal disjoint matching forced | 20 |
| Learned maps tested on raw complex shells | 90 / 90 |
| Unrequested prime square within .03 | 35 / 35 |
| Signed spatial predictions within .03 of entire reference intervals | 1,440 / 1,440 |

An unrestricted real 2×2 map fitted on six complex prime observations per pair recovered conjugation to stored precision for the accepted pairs. The reader sought reversing near-isometries, a supplied prior. Thirteen more prime observations tested the map. The grade alone used the true labels, aligning anonymous components by signatures at 5, 13 and 17. Products at 65, 85 and 221 then gave 12 oriented modes per component. Worst error against the reference intervals was below 0.000030. This compares point forecasts with intervals. It does not propagate all possible opening perturbations through numerical diagonalization.

## Did choosing the question matter?

Only the real part of a prime square distinguishes the proposed orders after fixing the resolved complex first powers and real weights. The imaginary forecasts coincide. [Algebra](LAW.md#counterexamples-and-the-finite-instrument) · [Answer reader](answer.py)

| Policy | Orders correct | Smallest predicted half-gap | Cases above .03 |
|---|---:|---:|---:|
| Always 25 | 35 | 0.000466 | 21 |
| Always 169 | 35 | 0.000892 | 2 |
| Choose larger half-gap | 35 | 0.006379 | 21 |

The Compass chose 25 on 27 cases and 169 on eight. Both openings that clear .03 using 169 already clear it using 25. Thus one fixed action covers every case with an available action at this threshold. These spacings are between point forecasts over all six orders, including some physically impossible rivals. They are not noise certificates. Following [the Compass board control](../../../../../_refactor/handoffs/COMPASS-20261222115716.md), changing actions alone earns no adaptive claim.

## What the opening alone already forces

The following audit was devised **after** scoring. No reader was retrained. For each of the three lists, hold out that axis and find an invertible k-minor H of the remaining unit slice. For any explanation with exactly k components, the same minor K at prime p gives

    det(K − λ H) = det(H) ∏ᵢ (bᵢ(p) − λ).

The normalized Hecke operator has p+1 terms scaled by 1/√p. Applying it to a bounded eigenfunction and taking suprema gives |a|,|d| ≤ (p+1)/√p for the two real traces. Thus every root must obey

    |Re b / cos(nθ)| + |Im b / sin(nθ)| ≤ 2(p+1)/√p.

The left side is twice the larger decoded absolute trace. One enclosed root wholly outside this region rules out the order. No Ramanujan bound is assumed.

[Direct ball eigensolves](bound.py) failed to resolve 444 of 665 pencils, leaving six packets with a unique survivor. A separate [generalized disc argument](pencil.py) kept the two matrices separate. Choose fixed dyadic left and right multipliers from a midpoint diagonalization to form A,B from K,H. Strict row dominance of B proves both multipliers invertible since H is square. For each row choose a center c near Aᵢᵢ/Bᵢᵢ. A largest-modulus coordinate of a null vector of A−λB implies

    |λ−c| ≤ (|Aᵢᵢ−c Bᵢᵢ| + off(A) + |c| off(B)) / (|Bᵢᵢ| − off(B)),

where off sums off-diagonal absolute values in that row. Scale all off-diagonals continuously from zero to full size. Dominance persists and these discs cover all roots throughout. Each isolated disc therefore contains exactly one root. The code uses balls for all inequalities and encloses each such disc in a box.

The discs isolated 2,266 roots out of 2,280 counted with multiplicity. The [audit](pencils.json) excluded 158 of 175 incorrect order hypotheses at the fitted count, retaining every true order. **10/15 quartets** are determined by the opening and the supplied ceiling. **13/20 triples** are determined only conditional on three components. Passing a necessary condition does not exhibit another globally admissible form.

## Handoff

Replay with bash replay.sh in this folder in the Lab Python environment with python-flint 0.9, NumPy, SciPy and the preceding Lean toolchain. The frozen trial and mixture keys are inputs. Earlier windows use pinned outputs. Rebuild those upstream certificates separately for a full dependency replay. Run python -B chart.py --check to compare the chart with Pillow and DejaVu Sans. [FormalGen receipt](kernel.json) covers three polynomial lemmas only. OpenCode delegate review was unavailable because managed Scratch could not attribute this turn.

The consequential missing step is access. Give a reader complex values of a convergent gas with explicit infinite remainder bounds and hide the coefficient extractor. Ask it to certify an order or a rank from those values alone. A coefficient table built with the supplied multiplication law cannot independently validate that law. This takes priority over tuning the two-square policy.

Carrier: software_orbit
Geometry: disjoint prime observations and the conjugation involution
Tape-native loop: certify another energy, infer labels from odd norms, choose a withheld challenge, check spatial directions
Repro: bash replay.sh
Hardware dependency: none
