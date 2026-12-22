# Fresco · choosing an edit after disconnecting the instrument

FRAME: readout
OFF-FRAME: offline choice among guarded four-bit edits on isolated NativeEigenCore instances
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_fresco.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, reuse discovered interventions to learn enough for decisions after disconnection
BRANCH_STATUS: OPEN
OFF_MOONSHOT: Gaussian contexts and simulated rounding, no trained performance claim

Research-Gate: diagnostic transfer and post-score bounds for compass-counterfactual/072. STOP_LOCAL_TUNING.

[Plan](../../../../_research/gates/compass-counterfactual/072.plan.json) · [Protocol](FRESCO_TEST.md) · [Inference](fresco.py) · [Harness](audit_fresco.py) · [Programs](fresco.holo) · [Decisions](fresco_decisions.json) · [Truth](fresco_test.json) · [Scores](fresco_pairs.json)

**After disconnection the Compass chose all 16 best edits and answered all 8,192 later comparisons correctly.** It had measured neither alternative in 4,821 comparisons. Thirteen winners had never been tried. It used 3,900 of 16,384 scalar pair readings. An independent analytic specialist did the same with 3,928 readings. The gate required 16 additional savings in **each** family over its strongest comparator. No family passed.

## Where the capability came from

[Mica](mica.md) learned which simultaneous weight rotations let a rounded experiment proceed without damaging the original terminal output. We recompiled the instrument and found eight disjoint local actions again on each of 16 fresh installations. The signed changes in this test come from one new context per installation. I assigned four independent actions to each bank and sampled 32 settings per bank. The legal combinations form a 32 by 32 table.

The learner sees a signed scalar change for a requested pair. It gets no complex responses, original reading, detector label, pooling width, seed or wiring. Its detector measures either mean power or root-mean-square magnitude over one or two complex channels. The goal is to minimize absolute change. I supplied that objective, the two-bank split, the polynomial language through degree two, the rank search, interpolation and branch convention. The learner chose its coordinate, coefficients, rank and pivot experiments from the measurements.

| Four installations each | Compass reads | Best passing comparator reads | Savings advantage | Unseen pairs correct | Unseen winners |
|---|---:|---:|---:|---:|---:|
| Concat power | 968 | 960 | −8 | 1,203 | 4 |
| Concat RMS | 980 | 982 | +2 | 1,205 | 3 |
| Born power | 972 | 960 | −12 | 1,217 | 3 |
| Born RMS | 980 | 982 | +2 | 1,196 | 3 |

Every complete prediction met the normalized maximum error threshold of \(10^{-6}\). The worst was \(4.92\times10^{-13}\) or less. The smallest absolute margin among comparison pairs was \(4.66\times10^{-10}\) or greater. Each set of 512 comparisons shares one model and one catalog. Test contexts were fixed during acquisition. New choices arrived after sealing. There is no test of predicting responses to unseen inputs from this table.

## The missing reference

Write \(z_{ij}\) for a signed reading and \(C(Z)_{ij}=z_{ij}-z_{i0}-z_{0j}+z_{00}\) for its interaction after removing row and column effects. Disjoint rotations affect disjoint rounded weight blocks. At this terminal token the unobserved complex response is a sum of bank contributions. Thus centered mean power is a cross product of real and imaginary components with rank at most twice the number of pooled channels.

RMS changes hide a reference \(b\). The underlying change of power is

\[
(z+b)^2-b^2=z^2+2bz .
\]

On all eight RMS installations the learner inferred that second coordinate. The largest relative error in its estimate of the withheld reference was below \(1.47\times10^{-9}\). On all eight power installations it kept the reading as given. It selected rank two or four correctly in every case.

How did it know which question to ask? A rank failure on linear measurements triggered a taller rectangle of probes. The learner tested dependencies in the concatenation of centered readings and centered squares. Whenever it found a dependency with proportional coefficient blocks, it obtained one polynomial shared by all columns. A nonzero component of the dependency fixes its linear coefficient. A one-dimensional nullspace gives uniqueness up to scale. Extra null vectors would require more evidence. To invert the quadratic it used the increasing branch. Without this choice, reflecting the answer about the vertex gives the same transformed reading.

After finding the coordinate it selected complete rows and columns by pivoted QR. With the centered pivot block \(W\) of full interaction rank, any missing interaction is its measured row slice times \(W^{-1}\) times its measured column slice. The receiver adds the two main effects and inverts the coordinate. This is ordinary matrix interpolation. The learned quantities determine which physical measurements feed it.

## What broke under intervention

* Removing the last learned pivot, retaining all measurements and restoring every measured cell exactly, caused **197 wrong comparisons and 12 wrong global choices**. Every installation lost at least one decision.
* Retaining those pivots but using the raw coordinate cost 33 comparisons and four global choices across RMS installations. It had no effect on power.
* A cold learner reconstructed every query and prediction. An analytic recompile on the same records also passed every installation. Replacing the pivot implementation is possible. Deleting one representation of it does not erase information already measured.
* A direct additive model passed zero full tables. Raw centered and uncentered cross methods passed the eight power tables and missed every RMS table. Squaring the reported change passed none. The analytic matrix pencil starting at size five passed all 16. The earlier-starting version missed the accuracy threshold on 74402 despite getting the decisions right. Measurements and rank are separate from decision quality.

## A lower bound on entirely unseen cells

The [post-score checker](fresco_proof.py) uses only the sealed programs and exact binary values of the grade archive. It selects a rectangle with **no measured cells**, so a competing representation may store arbitrary exceptions on all measurements. Scale by the maximum absolute true reading. Let \(r\) be the learned interaction rank and \(\epsilon=10^{-6}\). Centering here uses anchors within the unseen rectangle.

On RMS installations a square minor \(B\) of size \(m=r+1\) in the centered raw readings is invertible. An entrywise error of at most \(\epsilon\) induces a perturbation with matrix infinity norm at most \(4m\epsilon\). If \(4m\epsilon\|B^{-1}\|_\infty<1\), the minor must remain invertible. The smallest resulting lower bound on raw rank-\(r\) error exceeds \(1.66\times10^{-5}\), over sixteen times tolerance. Raw rank \(r\) cannot provide this service on these eight tables even with ideal coefficients.

There is a stronger certificate on **all 16**. Take \(r\) columns and \(2r\) rows of the two centered blocks \([C(Z), C(Z^2)]\). Here the square is entrywise. The checker finds an invertible \(2r\) square block. If a nonconstant polynomial \(aZ+bZ^2+c\) gave centered rank below \(r\), there would be a nonzero column dependence \(v\) and hence a null vector \((av,bv)\) of that block. The constant disappears. Within tolerance the square changes by at most \((2+\epsilon)\epsilon\) per entry. The largest exact product

\[
4r\epsilon(3+\epsilon)\|B^{-1}\|_\infty
\]

was below 0.194. The corresponding perturbed block remains invertible. **No common nonconstant polynomial through degree two can use one fewer interaction dimension at the required accuracy.** This is a statement about predictive rank on the recorded cells. It gives no lower bound for arbitrary programs, for comparison accuracy alone or for the number of physical probes. Pivot selection is numerical. Inverse bounds are verified over rationals. [Lean](Fresco.lean) and FormalGen check the offset identity, coefficient uniqueness from a nonzero proportional component, branch selection and its reflection counterexample. The network and matrix certificates run separately.

## Cost, limits and the next obstruction

Individual Compass maps consumed 184–302 measurements. A rank-\(r\) centered cross including its anchors contains \(1024-(31-r)^2\) cells. Only one to seven reads per installation fell outside that cross. The larger opportunity is to discover a representation that needs fewer whole rows or columns. The complex bank contributions are vectors in a *shared* space. Generic rank interpolation uses their products but ignores the relation between their norms and their row and column effects. Any claim that those relations determine an unmeasured decision must survive a search for two compatible configurations with opposite choices.

The seven controllers were charged separately. Additive, raw, square, uncentered, pencil and early pencil consumed 1,008, 4,780, 5,632, 5,188, 3,928 and 4,008 pairs respectively. Their union with the live reads required 6,742 physical pairs before sealing. Each pair cost an unrounded guard and a rounded read. Access used 640 quarter turns, 320 singleton checks, 128 promotions and 128 deletion checks, plus 32 initial responses across both batches. Independent grading repeated access and evaluated all 16,384 guarded pairs. Largest observed normalized guard error was below \(4.52\times10^{-16}\).

Record and reproduction matched all artifacts byte for byte. Record used 38.39 process CPU seconds, 32.52 elapsed seconds and 388,120 KiB peak RSS. Replay used 38.64 CPU and 33.15 elapsed seconds. Run the header command, then `fresco_proof.py` with the same interpreter. Its independent square solve uses no pasted measurement exceptions. These are random CPU initializations, fresh Gaussian contexts and simulated four-bit rounding. No production weights changed.
