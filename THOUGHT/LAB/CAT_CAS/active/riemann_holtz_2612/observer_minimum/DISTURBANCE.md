# Can a system tell us which disturbances are independent?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B disturbance.py --verify && python3 -B disturbance_check.py
Research-Gate: diagnostic foundational theory, three rounds only

**Persistent Lab goal · Raúl · Codex-KB151-Audit · personal work.**
Determine whether the intrinsic disturbances of an undivided system
specify parts that can fail independently. Then ask if the repair
triangle literally supports holographic reconstruction. The [survival
study](SURVIVAL_RESULT.md) and graph branch stay closed. OFF-FRAME for
a complexity crossing. No hardware or speed claim.

Give discovery only the full infinitesimal evolution of density matrices,
in a scrambled global basis. No observer, input state, tensor product,
sites, instrument, jump list or event labels. The analyst has access to
the exact law. Open Markov dynamics are an explicit premise. Use two
independent global orientations (74131, 74132), numerical tolerance 1e-8.
Use exact arguments alongside numerical ranks. Log all outcomes, stop at
three rounds. This is a structural test, with no optimization.

## 1 · Does repair itself name the parts?

Extract the positive noise covariance by projecting the reshaped
generator away from the identity. Compare closed Hamiltonian evolution
to unit-rate Poisson application of the previous open repair channel at
D = 8 (real and complex), 16 (complex) and 27 (complex). Check the
identity projection, rotated jump mixtures and the algebra of its range.
For real data use the complex extension and label that limitation.

Use a strong test of exact independence. The traceless noise span must
be the sum of at least two commuting simple matrix Lie algebras, closed
under adjoints, each furnishing all traceless operators on a factor.
Their unital algebras must generate the entire space. The covariance
must have zero cross blocks, and the dissipator must be reproducible
as a sum of independent terms. Check drift separately. A failed test
excludes this full local noise model only. No choice of a stochastic
trajectory is treated as intrinsic.

## 2 · Does a law on one clock ever select local parts?

Use a single cyclic shift and phase operator in D levels. Admit all
nonidentity displacements returning up to phase within a time cutoff,
at equal rates. No site decomposition in the rule. Test D = 6 with
cutoffs 2, 3, 6 and D = 8, 27, 30 with cutoff 5. Prediction from clock
periods: 6 at 3 and 30 at 5 select commuting complete factors, prime
powers may leave only commuting errors. Verify factors against the
whole operator space. Compare a generator with the same allowable span
at 6 and cutoff 3 but correlated fluctuations between the order-two
and order-three phase directions (normalized Hermitian cosine, cross
coefficient 1/2). Also compare matched eigenvalues with independent
rates. Require covariance information beyond counting allowed directions.
Check loss of first-order information when sampling after multiple jumps.

## 3 · Is a triangle holographic?

As a planted calibration only, scramble the sum of three equal complete
one-site noise laws for real binary, complex binary and complex ternary
data. Recover the bare factors from the generator. A separate test asks
whether those factors alone force an encoding. Seek a symmetry obstruction.
Test the prior repetition words. Search every pair of Latin squares of
orders 2 and 3 for an equal-amplitude encoding with reference and first
share as row and column. This is an existence test after factor discovery,
not a search over all quantum codes. For each successful pair check every
one-share erasure through all logical matrix units. Demand no single
share leaks the logical state, every pair recovers it with coherence, and
test a separable dephased control with identical basis statistics.
Compare the information in every boundary subset, including the empty
and full sets, and distinguish knowing a lost position from locating an
unknown error. No inference of physical dimension from three labels.

Prior leads: [Q57 and Compass](../../birth_of_a_compass/self_expanding_compass/carrying_the_cut/REPORT.md),
[the cut ambiguity](../../../../_refactor/handoffs/GRAPH-20261214074727.md)
and [the Lab's holography distinction](../../../2_substrate_expansion/07_quantum_simulator/REPORT_HOLOGRAPHY_CLAIM_RECONCILIATION.md).

## Closeout · 3/3 complete

[Results and proof](DISTURBANCE_RESULT.md) · [Interactive boundary comparison](disturbance.html).
The short-period clock identifies independent parts in two cases.
The prior repair step fails the full local noise criterion. The
three-qutrit code is a separate existence control. The smallest
recovered clock part rules out that code on its three-part split.
Stopped at the original limit. The frozen protocol above is unchanged.
