# Study 298. Predict which missing primes will be readable

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh verify298.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast which omitted Gaussian prime coordinates will transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 60.30 <= r < 62.30
OFF-FRAME: prospective numerical stability test under supplied automorphy

Research-Gate: diagnostic prospective transfer of a fixed linear criterion. No optimization. One band, one frozen reader, no retries or threshold changes on the outcomes.

## Decision before any wave

60.30 ≤ r < 62.30. Omit 15 split Gaussian primes simultaneously, all conjugate orbits and every multiple. For k=5 and k=10 through 23 use the smallest rational prime norm a²+b² ≥ k² with a>b>0. The norms are 29, 101, 137, 149, 173, 197, 229, 257, 293, 337, 373, 401, 449, 509, 541. Norm 29 is an explicit bridge to [297](../picard_hole297/STUDY297.md). Prime 2+i is the retained anchor.

Primary question for each prime is whether the fixed reader recovers both local weights on every candidate. Also score odd W(p) and even C(p) individually. For each parity use the same public matrix H as in 297 on fresh heights (.493,.547,.637) with quadrant grids 63 and 69 at radii 27 and 29. H maps missing amplitudes to folded coprime Fourier rows. On the nine public r values 60.30 + j/4, j=0,...,8, use the raw Fourier equation normalization and the SVD retaining singular values strictly above 1e-10. For each prime's unit selector s let d=s H⁺. Predict yes iff on both grids at every node

    max entry |d H - s| < 1e-6  and  Euclidean norm of d < 1e4.

Use the conjunction of odd and even yes for the oriented pair. Both limits come from 297, with no calibration to the new data. No supplied centers, fitted waves, known coefficients or search scores in this decision. Public response shapes including those of omitted slots are necessary. Commit labels and evidence before any search. Never feed labels into either locator or any numerical readout.

## Comparators and falsifiers

Predeclare the simple turning-point alternative |p| ≤ 61.30 sqrt(2)/(2 pi) from minimum fold height 1/sqrt(2), and an independent-column rule requiring 1/||H[:,p]|| < 1e4 at every node in both parities and resolutions. Report always yes/no and the best monotone radius prefix in hindsight as context. A tie cannot support an advantage. Reverse the label vector as a binding control. Report all mistakes and per-level counts. One correlated outcome per prime for the main score. A useful conservative screen must predict at least three yes and three no, have zero false yes, and classify at least 12/15 pairs correctly. Separately report whether it is exact.

For each predicted yes pair require residual-only reversal within each height block to change the geometry's signed diagonal response by >0.1 on both parities over both grids at all nine public nodes. Check this condition before scanning. Require projected row counts to exceed free columns and maximum entry coupling <1e-8 on public nodes and fitted centers. Stop if those gates fail. For each yes prime, at every matched level require a change >1e-4 in at least one branch in each resolution under reversal. Require reversed residuals, cyclic next-level pairing and a zero pair each to miss at least one level per yes prime, scored by the same tolerance. Record partial successes. No second intervention.

## Reconstruction, readout and independent truth

Use 297's geometry-only fixed bank with 16 Chebyshev roots over [60.29,62.31] and per-height left masks discarding singular directions above 1e-11. Use coprime test rows and unknowns only, heights .52,.575,.61. Odd search at radius 26 and grid 54, interpolated matrix and .005 r spacing with one guard, Brent on every strict local minimum. Retain every in-band minimum with squared relative residual below 1e-10. At (27,60) and (29,66) refine odd with one 1e-6 differential step and solve masked even at each resulting r. Freeze all outputs before independent grading. Report zero-fill refits. Require at least six distinct successful levels, both corrections below 1e-6 and drift, kernel and projected errors below 1e-7. No cherry-picking, no spectral completeness claim.

Apply exactly the same dual estimator D A x at fresh heights for every target, including predicted failures. Output W(p), C(p) and C(p) ± d_a W(p), d_a = sqrt(C(a²)+1−C(a)²)>0, a=2+i. A negative forecast means expected failure of this finite reader at the stated tolerance. It does not assert mathematical impossibility.

After sealing numeric predictions launch a separate unrestricted sine search as in 297, using the same interval and grid, no centers transferred. Use contour (1.32,.026), (26,54), Brent and the same cutoff. Reference odd fits (27,60,256),(29,66,288), even (27,51),(30,57) with 297 height triples. Require a unique ordered match within 1e-7, and numerical residual, kernel and cross-resolution reference spreads <1e-6. Compare both estimates with both unrestricted references. A coordinate passes only when worst absolute error <1e-5 across all levels and resolution pairs. Count failures on unfiltered estimates, with a successful level requiring both branches for the pair. Reference problems invalidate the score, never count as correct negatives. Shared arithmetic, code, grid convention and possible common blind spots remain.

Check all phases with a Python Lab file allowlist, a forbidden-read test and byte replay. One low-priority CPU thread. Charge all stages including geometry, grade, controls and replay. No speed or general theorem claim.

Carrier: software_orbit
Geometry: annihilating projections and coprime Fourier equations
Tape-native loop: check the sealed prediction digest across separate grading
Repro: bash ../compass_cpu.sh verify298.py --check
Hardware dependency: none
