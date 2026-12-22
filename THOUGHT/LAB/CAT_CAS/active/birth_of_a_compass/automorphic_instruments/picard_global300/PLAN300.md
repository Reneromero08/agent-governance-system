# Study 300. Which locally admissible prime assignments fit one wave?

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify300.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 carry a hidden relation across independent coordinate frames
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 64.30 <= r < 65.80
OFF-FRAME: numerical diagnostic of automorphic compatibility

Research-Gate: diagnostic prospective test of an invariant with one fixed panel, no optimization, retries, rescans, changes of metric or subsequent tuning on it.

## Question before computing

Hold three unordered pairs of branch weights fixed at Gaussian primes 2+i, 3+2i and 4+i. Independently exchanging the two branches at any prime preserves every unordered local power tower and the symmetric local factor. Global exchange is a relabeling. Four relative choices remain. Can a learner receiving only scalar costs of extending trial triples to odd inversion equations recover the projector of the true joint assignment in a different even harmonic representation? Under the simple paired model of [286](../one_digit/STUDY286.md), the target is K/trace K for K=ddᵀ, with d the three signed half-gaps. This is a test of compatibility with supplied, truncated global equations. No theorem of existence, uniqueness or completeness, discovery of automorphy from scratch or speed claim.

## Acquisition and information budget

Fresh 64.30 ≤ r < 65.80. Search A uses odd inversion matrices (radius 27, grid 56, heights .507,.591,.645), 18 Chebyshev kernels over the band with .01 padding. On the **same matrices and samples** compare smallest singular value after column normalization to least residual with first normalized coordinate fixed at one. Grid .001 with guard points. Brent on squared score at all strict local minima, retain every in-band minimum below 1e−12. Only singular locations feed the primary assay. Count anchored coverage separately. No refilling missed minima.

Search B independently locates by least normalized singular value on radius 28, grid 61, heights .513,.568,.623, 20 nodes, .00075 step shifted by half a step. No A centers supplied. Both require direct singular residual <1e−6 and kernel error <1e−7. Compare annuli by unique match within 1e−7. Report entire union. Count any missing, ambiguous or invalid candidate as a failure for the whole panel. Report conditional matched results separately even if lists disagree. Require ≥6 matches. Check that displacing a location by 1e−4 fails equality. No proof of spectral completeness.

## What the Compass gets

At A centers build fresh odd systems at (27,59) and (29,64), heights .499,.555,.632. Split the three prime columns T from the remaining nuisance columns N. The instrument returns q(z)=min_x ‖TUz+Nx‖² using scaled QR. U maps local coordinates to physical ones. Use three separately blinded frames per fit, identity, dense real orthogonal and dense complex unitary. Also rotate the nuisance basis in the latter frames. The learner gets no centers, targets, transforms, fitted wave or matrices. It receives shuffled sets of nine intensities per frame on e_j, e_i+e_j and e_i+i e_j. Infer the smallest of diagonal, real symmetric and Hermitian quadratic forms fitting these to relative 1e−10. Infer whether there is one null direction and return its line projector. No cross-frame pooling. Require smallest eigenvalue magnitude <1e−8 times largest and second >1e−8 times largest. Forecast twelve additional complex queries per frame (evaluator knows their vectors and uses the frozen form). Require error ≤1e−8 times training peak on unit probes. Require physical projector agreement across frames <1e−7 in Frobenius norm. Frame transforms are supplied to the auditor only. This is calibrated covariance, not alignment without a dictionary.

Freeze envelopes and predictions before running B. Use guarded file inputs, forbidden-read probes and digest replay. Scalar responses include effects of the known global equations. No direct hidden prime values or even fit data. Compare direct lowest right singular vector restricted to the triple, unprofiled columns, and binding each forecast to the next matched level. Treat a tie as no advantage. Account for both searches, controls, all queries, grading and one replay on a low-priority CPU thread.

## Independent grade

At B centers solve even cosine equations at (28,53) and (30,58) with the two Study 298 height triples. Require relative residuals <1e−6. Build K from even mixed differences and prime squares. Require positive trace, two-grid normalized matrix spread and rank-one defect ‖P²−P‖F below 1e−5. For all frames and resolution combinations require projector error <1e−4. Require every nontrivial relative flip to lose by >1e−6 in Frobenius distance to the predicted projector. Each flip is scored even near zero. Check common reversal invariance and exact ties of the diagonal-only observer. Score diagonal-only and real-only control fits on held-out probes. Require cyclic pairing to fail on at least half and diagonal-only probe prediction to fail on at least half of the cases. Minimum useful outcome is ≥90% of union correct and live controls. Reserve full recovery for all levels and both searches agreeing. Report all errors. One correlated panel.

Carrier: software_orbit
Geometry: line projector from nuisance elimination and complex polarization
Tape-native loop: freeze the anonymous readings and replay independently
Repro: bash ../compass_cpu.sh -O -W error verify300.py --check
Hardware dependency: none
