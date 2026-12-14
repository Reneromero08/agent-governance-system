# One visible port after the four-port census

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations

Exploratory extension. The two-port results in transfer.holo
(ed17f1b5c22ff9ff) showed that left actions recover 192 classes
on every non-diagonal four-port probe. That suggested the
following claim before running the one-port test.

Let a signed permutation matrix M have entry sᵢ in column
π(i) of row i, with sᵢ equal to ±1. Only row 1 of M⁻¹ C M
is visible, where C may be any signed-permutation conjugate
of a fixed probe A. A left change M ↦ G M implements
C = G⁻¹ A G. The observer knows the change it made.
Testing a sequence of conjugates means testing each one from
the same restored M.

**Claim.** In dimension n ≥ 3 if A moves any port, all such
observations determine M up to simultaneous sign reversal.
For a diagonal A, observations give no information about the
signs of M for fixed π. This is conditional on the full set of
signed reorientations. The right-action readout has a different
access rule.

## Argument

Put p = π⁻¹(1). Write C as an underlying permutation σ with
signs δ. The sole observed row has its entry in column
π(σ(p)) with sign sₚ δₚ s_{σ(p)}. This follows by multiplying
the three rows in order.

1. A moved edge of A can be mapped to any ordered pair of
   distinct indices p,k by relabeling its endpoints and extending
   that bijection to the other indices. Thus a permitted C can
   have σ(p) = k. Conjugating again by the diagonal flip at k
   reverses δₚ. It leaves δ_q unchanged for every q outside
   {p,k}, since σ is injective.
2. Suppose two candidate frames give the same readings and put
   their first visible columns at different indices p,q. Choose
   k different from both. In the pair of experiments above,
   the observed sign changes for the first frame and stays put
   for the second. This contradicts equality. Therefore both
   candidates have the same p.
3. For every k different from p use a C carrying p to k.
   The observed column determines π(k), and the sign after
   removing δₚ gives sₚ sₖ. Together with π(p) = 1 these
   determine the whole permutation and all relative signs.
   Simultaneous reversal cancels from every observation.
4. If A is diagonal, every C is diagonal. The observed column
   is always 1, and the sign is δₚ since sₚ² = 1. Altering
   any signs of the frame leaves this unchanged.

## Test

Keep the same neural bytes, all 384 probes, generators and
all 384 frames. Hide the second visible port. Compare every
learned final block with sign-reversal pairs for moving probes
and with a direct evaluation of the diagonal formula otherwise.
Test smaller n = 3 exhaustively too. Require no mismatches.
Check the recovery argument separately with Lean under an
explicit hypothesis supplying each moved edge and its sign test.
The argument giving those tests from conjugation is mathematical
work by the experimenter. The learner supplies the partitions.

carrier: catalytic_tape
geometry: equal replies under reversible interventions and their surviving families
tape-native loop: borrow a nonzero region, perturb through XOR, recover the instruction and reverse the transfer with SHA-256 restoration
repro: python -B run.py check
hardware dependency: none
