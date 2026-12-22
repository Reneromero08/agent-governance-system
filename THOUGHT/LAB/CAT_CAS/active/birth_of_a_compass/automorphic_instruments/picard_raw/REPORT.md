# A fourth component from raw complex gas readings

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rank certificate from unfiltered complex gas values with full infinite tails
OFF-FRAME: Gaussian unit symmetry, real weights, spectral enclosures and supplied Hecke laws

Research-Gate: diagnostic mathematical transfer and retrospective obstruction. No policy optimization, new spectral band or speed claim.

**Two mixtures agree at every power of 2. At the actual angular order 16, measurements involving 5 force at least four Hecke components in one of them.** The reader got complex values with an error bound, without a coefficient table or a supplied component ceiling. Three spectral energies suffice to construct the four components. This counts arithmetic responses, not four different eigenvalues.

![Powers of two and the split-prime test](RAW.png)

[Derivation and assumptions](LAW.md) · [Initial plan](PLAN.md) · [Retrospective extension](SPLIT.md) · [Exact fraction check](residual.py)

## What changes when the order is unknown

Call the first shuffled tape A and the fifth B. In the generated panel A has four components and B has three. The new calculation tests **every** candidate order assuming positive mixtures and the same instrument. Its task is to exclude explanations with three or fewer components.

| Tape | Orders still open under this necessary test | Orders excluded |
|---|---|---|
| A | 4, 12 | 8, 16, 20, 24 |
| B | 16 | 4, 8, 12, 20, 24 |

The [interval search](split.json) and the [separate exact rational certificate](residual.json) agree on these exclusions. No shared order among the six permits both tapes to have at most three components. That conclusion needs neither the generated counts nor a pairing of component identities between tapes. **It does need the shared six-order menu.** With order hidden this test alone cannot assign the fourth component to A. Supplying the actual order resolves that question. A surviving candidate has passed a necessary condition only.

The fraction proof gives more. At order 16, in every admissible explanation of A, the best complex quadratic prediction of the prime-5 response from the prime-2 response has **mean squared error greater than 0.03**. Allowing this much residual still leaves a real discrepancy above 0.02044 at norm 25. This is a mean squared error in normalized coefficient units. It is neither a percentage nor an instrument tolerance. With the common order unknown, at least one of A and B has that residual floor. The proof works even without a bound on the number of terms. It does not prove that the extra term must be a reflected partner.

This illustrates the [Canon's compatibility question](file:///home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/The%20Final%20Polytope.md). Each local list can remain nonempty even when there is no common choice. The [Compass board comparison](../../../../../_refactor/handoffs/COMPASS-20261222121343.md) also separates individual decisions from a global constraint. Here a fixed acquisition already supplies the evidence. No adaptive measurement advantage follows.

## From a vertical line to the lower bound

1. The [source](source.py) uses the [three occupied Picard windows](../picard_unpaired/REPORT.md) and all spatial coefficients through norm 484. In one random draw it makes nine positive linear combinations, using 9,601 complex values per tape at s = 7 + ij/2 with |j|≤4800. The [stored centers](gas.json) are computable approximations. Each disc contains the corresponding genuine infinite series value. Its uniform absolute radius is 0.0000010101174416 including the [full tail](account.json). These are calculated enclosures, not outside observations or nine independent spectra.
2. The [guarded reader](read.py) can open the gas artifact only, plus its saved output on replay. It extracts coefficients through a fixed trigonometric window with an explicit leakage bound for **any** compatible gas in the stated class. Its initial [rank floors](floors.json) matched the number of distinct prime-2 responses on all nine cases. The proof gives lower bounds. The true counts come from grading. The [direct spatial checks](results.json) overlapped 54/54, and shifting the entire first tape by 0.01 failed normalization.
3. Both A and B force three distinct responses at 2. Any two-response rule matching the first three nonconstant moments must miss the next by more than 0.03129. But splitting one component's weight between it and its reflection preserves every power of 2. In both the one-window and three-window interventions the intervals at 5 became disjoint. This catches a change, without by itself establishing an extra component.
4. After the initial grade, the [split test](split.py) used the same tapes at norms 10, 20 and 25. If three terms suffice, each real and imaginary response at 5 must lie in the three-dimensional span already filled by 1, x and x²−1 for the prime-2 response x. Products with 2 measure the projection. The square of 5 checks the missing variation. All six extra direct spatial comparisons agreed. The test and the stronger residual threshold are retrospective. The actual order was known to the researcher at this stage.
5. A [second calculation](euler.py) compared nine heights per tape using 93 local Euler factors with the remaining primes bounded. All 81 comparisons were consistent. Reversing the height sign failed all 72 nonzero comparisons. Both calculations draw on the same spectral enclosures. This checks conventions, not independent spectral acquisition.

## Replay and open frontier

Use bash replay.sh in this directory with the previous Lab Python environment, python-flint 0.9 and Lean 4.35. The [pinned](frozen.sha256) previous spatial enclosures are inputs. Upstream spectral proofs replay separately. No fresh draw is made. Run python -B chart.py --check with Pillow and DejaVu Sans for the chart. The full single-thread replay took about ten seconds here, excluding prior spectral work and the chart. [FormalGen](kernel.json) checked three [polynomial lemmas](Moments.lean) and rejected a statement mutation. The interval and analytic arguments are outside Lean. OpenCode review could not start because managed Scratch could not attribute this turn.

This closes one access gap in the [previous study](../picard_unpaired/REPORT.md). It leaves a larger one. The Gaussian field, vertical coordinates, normalization, six possible orders in the second stage, and Hecke laws were supplied. To separate a property of the source from a property of the instrument, the next test should infer the angular calibration from an independent observation without assuming the calibration tape has three components. A stronger goal is to infer the arithmetic itself from raw functions in an unfamiliar system. The functional equation has not been learned here.

Carrier: software_orbit
Geometry: local Hecke moments extracted from a vertical line of the full gas
Tape-native loop: enclose unfiltered values, infer rank, test direct modes, replay sealed observations
Repro: bash replay.sh
Hardware dependency: none
