# Q57 · Which erasure is safer for a quantum record?

Research-Gate: diagnostic registration for qch-recovery/001.

[Goal](GOAL.md) · [Gate](../../_research/gates/qch-recovery/001.plan.json)
· [Board](../../_refactor/handoffs/KBQA-20261226080745.md)

## A choice made before the damage

Two equally expensive layouts would lose different known sites in a fault.
Return an estimate of the decoded single-qubit channel and choose the layout
with higher entanglement fidelity. No access to encoded data or decoder
output. The sender knows every encoding gate. No optimization of the decoder
or inference about the original message. One trial and no fitted parameters.

The exact classical [Q57 cut](../../FORMULA/active/v2_3/q57_mera_holography/VERDICT.md)
and [Compass transfer](../../CAT_CAS/active/birth_of_a_compass/self_expanding_compass/carrying_the_cut/REPORT.md)
establish wiring results. Keep the [equal summaries witness](../../_refactor/handoffs/COMPASS-20261214075701.md).
This is a new QCH experiment using the [Wave 6 construction](../wave6/qcat_v6_mera_and_holo_bridge_suite.py).
It leaves the original FORMULA question, its verification mode and peer files unchanged.
The [Wave 8 fixed product test](../wave8_meaning_waves/qcat_v8_meaning_waves_suite.py)
is historical motivation only. Neither the prior scores nor the wiring
bound supply predictions here.

## One prospective draw

Commit this protocol first, pass the gate and commit all code before
generating one 256-bit seed. Commit the draw, program hashes, all forecasts,
controls and timings before opening any oracle for this draw. Reproduce the
circuits from the seed. Do not print forecasts to the decoder worker.
Use independent processes with deterministic single-thread BLAS. A replay
must use the same seed and keep the original timings. Artificial fixtures
may check implementation and orientation only. No graded pilot.

Three panels of twelve independent encoders each. At every scale double
the sites with independent 4 by 2 complex Gaussian QR isometries, correcting
the diagonal phases. From width four onward, mix the adjacent pairs
(1,2), (3,4), ..., (last,0) with independent Haar 4 by 4 unitaries.
The initial qubit is half of a Bell pair with the reference.

* 16 sites with four consecutive erasures.
* 16 sites with two separated erasures at distance five.
* 64 sites with four consecutive erasures.

Choose the first start uniformly on the ring. The second erasure is the
first rotated by half a ring. This permutes parent and child sites by
half a turn at every level and preserves the unweighted wiring. Equal
size and all unlabeled cuts are matched. Any wiring-only invariant must
tie the two scores. Give it the best common score in hindsight, yielding
an absolute-error floor of half the observed gap. Compare at least six
pairs per panel separated by more than 0.00001. Failure to reach this
many is inconclusive and stops the lane. Resolve all such choices correctly.
Describe the number meeting 0.95 fidelity separately. The continuous score
and channel remain primary even for single-class threshold outcomes.

## Fixed decoder and predictions

Reshape the normalized Bell encoding into a matrix W with surviving
configurations as rows and (reference, lost configuration) as columns.
The target takes a thin SVD W = U D V†, sets P = U V†, and applies P†
to the surviving register alone. Interpret its output as a decoded
qubit and a syndrome. Discard syndrome and lost sites. On the unused
orthogonal complement one can prepare a fixed state. No mass of a valid
input needs that branch since P P† W = W. Verify this numerically. The
decoder is fixed by the code and mask, independent of the unknown input.
Check the full normalized two-qubit output on the reference and decoded
site, which specifies the channel, and its Bell overlap F. No optimality
claim. Reject reference, trace, support or positivity failures above 2e-7.

The forecast uses P† W = V D V† = sqrt(W† W). The Gram matrix is the
transpose of the reduced state of the reference and the lost sites, in
this basis. This identity allows a prediction with no encoded vector.
Take the backward cone of the losses. At each scale keep the reduced
state of just the required sites and the untouched reference. Trace out
unused outputs. Gates entirely outside the cone cancel by isometry.
Use the positive square root and compute the channel. Report active
width, tensor sizes and actual process memory. No generic quantum or
catalytic advantage is assumed.

The direct pure-state comparator carries the same cone but retains exit
wires in a vector. Give it the same Gram shortcut. The dense alternative
on 16 sites prepares the full vector once per encoder for both questions.
No 64-site dense allocation. The independent 16-site target builds the
complete vector gate by gate and applies the decoder. At 64 sites trace
dependencies independently at the wire level, keep every exit wire as a
survivor, and actually apply the SVD decoder to that purification. Omitted
downstream operations are one survivor isometry J. Replacing W by J W
leaves W† W unchanged and hence gives the same decoded output. This is
a reduced check at 64, with no physical-device or full-state replay claim.
Cross-check the wire reduction against the full oracle on the 16-site base
cases. Avoid interpreting a synthetic result as a v2_3 blind verdict.

## Intervention, cost and stop

At the first mask independently redraw only the root isometry. Separately
replace all gates outside its causal past. Require one or more replaced
gates in each control, change in the first arm and invariance in the second.
Check all 72 base and 72 control outputs against the decoder. Require
Frobenius error of the normalized two-qubit matrices and absolute error
of F at most 2e-7. Numerical complex128 calculations. No post-hoc fitting.

Time three whole cold worker calls per method per panel, cyclically rotate
order. Count startup, libraries, drawing and validating the encoders,
arranging the two masks, analysis, both channel decisions, internal checks,
serialization, response and exit. Record CPU, wall time, packet and
reply bytes, process peak RSS, gate and intermediate counts. Time the
two interventions, independent decoder runs, small-scale reduction checks
and grading separately. The deployment service predicts outcomes. It
never sees the actual state. Charge the additional bill for testing these
predictions explicitly. A free predictor could avoid the full direct
calculation for both choices. A practical result needs the registered
10 percent saving after the timing reserve on every panel, including
against the direct pruned method. Use the fastest correct median and the
fastest correct individual observation for the reserve. Cap each worker
at 90 s and 1,536 MiB measured RSS. Keep all failures. A tie or loss stops
tuning even when the channel calculation succeeds.
