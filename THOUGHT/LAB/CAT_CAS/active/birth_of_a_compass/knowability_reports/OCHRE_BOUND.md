# Ochre · how many single-coordinate questions are necessary?

FRAME: readout
OFF-FRAME: phase-only weight steering under an absolute exposure cap, isolated NativeEigenCore CPU models
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error ochre_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn a detector's scaling and synthesize a reusable experiment with it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated threshold feedback, no deployment or semantic benchmark

Research-Gate: diagnostic post-score obstruction for compass-counterfactual/076. No additional native trials, candidate adjustment or rescoring.

Hold the recorded magnitudes, reference phase and calibration transcript fixed. Independent phase changes of the other coordinates are possible through compensated value and merge rotations. For a single remaining coordinate let m be its magnitude. In an Ochre experiment with r+s ≤ sqrt(8), the width of the power range in detector units is at most 4rs m/sqrt(B) ≤ m since B=64. All observed m are below one. Thus a nominal three-bit detector gives at most two possible answers at a node.

A deterministic policy can interleave coordinates. Assume each test mixes only the reference with one unknown phase under this same envelope. If it uses at most three questions per unknown phase, an adversary can always retain the larger part of that coordinate's compatible angles. At the end each still has measure at least pi/4, and their possibilities form a product. Hence each has two angles at circular distance at least 2 arccos(0.925), strictly below pi/4. Otherwise all angles fit in an arc of that smaller length by lifting at any member (the diameter bound is smaller than pi/2). Their equally weighted mean phasor has magnitude at most 0.925.

Write p for the fraction of total amplitude on the reference, q for the sum of squares of the remaining amplitude fractions and c=0.925. Averaging the power fraction over independently chosen pairs bounds its mean by (p+c(1−p))²+(1−c²)q. Verify this is below 0.96 for each archived amplitude vector. This tests a worst-case depth guarantee. A variable allocation or a probe combining several unknown coordinates lies outside that conclusion.

## One fixed counterexample search

Independently of that lower bound, test the **unchanged** live tree in the ideal scalar model on each recorded magnitude vector. For each unknown coordinate find all threshold boundaries across all nodes by solving the scalar cosine equation at integer levels one through seven. Include zero and two pi. In each consecutive nonempty interval try positions 1/1000, 1/2 and 999/1000 of the interval. Route each sample through the archived tree. Discard samples within 1e−8 bin units of a visited internal boundary or requiring an unmodeled edge. For each coordinate, in index order, take the angle minimizing the squared magnitude of the partial steered sum so far, starting with the reference. Verify all chosen mixtures and phases by direct complex arithmetic. Report all outcomes. A miss supplies a counterexample to a uniform guarantee for this tree. A pass proves no uniform guarantee. No search over decoding rules, sample schedules or thresholds.
