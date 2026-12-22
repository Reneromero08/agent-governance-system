# Ochre · can a learned law generate a weak-signal instrument?

FRAME: readout
OFF-FRAME: phase-only weight steering under an absolute exposure cap, isolated NativeEigenCore CPU models
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_ochre.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn a detector's scaling and synthesize a reusable experiment with it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated threshold feedback, no deployment or semantic benchmark

Research-Gate: diagnostic preregistration for compass-counterfactual/076.

[Halite](halite.md) spent more measurements calibrating its own mixtures than it saved. The new task is phase steering. Magnitudes of the final command are fixed, removing the need to recover each gain. Following the [decision probe](../../../../_refactor/DECISION_PROBE.md), evaluate experiments by the final action they enable.

## Access

Use the same two-head Etch Endpoint and first terminal channel on isolated models. Two architectures with seed base plus indices zero through five. Edit widths 8, 16, 32 in pairs, with two then three layers at each width. One input of seven tokens with standard complex Gaussian entries drawn by default_rng(seed+10000). Maximum diagnostic command norm one, public gain ceiling B=64, detector threshold T=2^−48, eight bins and exposure at most 8T. Require gain in (0,B), no zero response components. A final unit write w has all component magnitudes 1/sqrt(width). Grade |hw|² divided by (sum |h_j|)²/width. Seal every command before inspecting native response rows and scoring. No intervention on production weights.

## Identify a law and use it

Only the existing service-free Halite decision record and the earlier [Opal](opal.md) surface enter training. Extract the live pure-axis gain sequences before any combination. Ignore bound fields and hidden audit values. Assume power on each ray follows a shared unknown positive integer exponent 1 through 6 with independent coefficients. For each exponent, intersect all scalar preimage intervals of each axis using action lengths and bins, no supplied per-axis coefficient. At the last bin use the public cap as upper end. Pad both sides by 1e−6 bin units. A zero-width tolerance at the top must never enlarge the true safe region beyond this padding. Require a unique surviving degree consistent with the total degree of Opal's homogeneous terms in displacement and mixture. Recompile both laws from prior records. Failure ends the gate. Also remove repeated measurements, retaining the initial command on every axis to test identifiability from that subset. Direct algebra from the same interface and a full archive recompile are separate controls.

Use this degree for interval inversion and largest permissible amplitude along reference coordinate zero. Start with [0,B]. Use a reserve factor 1−1e−5 on the maximum permitted amplitude, clipped at unit norm. While the lower bound is zero or below half of upper, issue that maximum. Then put the first positive threshold on the arithmetic interval midpoint, checking safety and clipping to one. Finish at relative interval width at most 2^−16 or stop on reaching unit amplitude or 48 calls. Reject nonconvergence. The safe upper endpoint supplies the reference amplitude. A missing law control must be safe for every candidate degree. Check whether even the first dark experiment under all degrees can be made informative by repetition and compare physical replies on the true row.

## Compile once before fresh models

Obtain the old individual-axis power interval midpoints from the selected degree. Take 16 empirical quantiles at (i+1/2)/16. Simulate each magnitude with 128 uniformly spaced phases and reference magnitude one. Treat mixtures in threshold units as r plus s times the simulated complex response divided by sqrt(B), rotated by angle a. Use Opal to compute their normalized powers. Supply the triangle bound r+s ≤ sqrt(8)(1−1e−5), real r≥0, s chosen from 1/8, 1/4, 1/2, 1, 2 and angles from a 32-point uniform grid. Nothing designates a preferred r, phase or answer bin. For each direction enumerate the open intervals of constant predicted bins over r using polynomial crossings with detector levels 1 through 7. Test interval midpoints. An event sweep may aggregate equivalent partitions. Optimize the sum over replies of the absolute resultant of the hidden response vectors (weighted by amplitude). Use the first maximum rounded to ten decimal places relative to the total mass, in the stated s, angle, increasing r order. Stop a branch at depth four, resultant fraction at least 0.985, or no improvement above 1e−9. Emit the negative angle of its resultant as a phase instruction. On an unmodeled bin use the current node estimate and record the miss.

On each new input acquire the reference once. Each compiled command uses r times (T/upper) raised to reciprocal learned degree on the reference, and s times (T/B) raised to that same power on the new axis with the selected angle. No service measurements of that axis. The learner's representation must predict a safe edit with that degree and the inherited response law. Reuse the sealed tree for each other axis. Common phase is free. Keep reference phase zero. No learning from the test models.

## Competitors and checks

Give specialists the true power law. Calibrate the same first axis to the same tolerance. Center a reference of one threshold amplitude using the estimated midpoint. Mix with a new component at half a threshold amplitude under the ceiling. Bisect the unknown phase interval, starting at center zero and radius pi. Rotate by minus center minus pi/2, move center up by half radius for a positive bin and down otherwise, halve radius and repeat. Compare depths three, four, five. Use identical safety checks. Also compare Halite's two-angle and three-angle stars, with their pure gain calibration (stop at lower ≥ 3/4 upper, maximum 32 calls, same T and B), strongest pivot, and equal-modulus final write.

Check a physical knockout by repeating the learned tree without the reference term in every mixed probe, preserving reference history. Rebuild from all retained evidence for a separate code deletion. For a missing-data witness, retain the full pure reference history and use a native sign change on a subset of remaining coordinates with compensating merge changes. Pick signs greedily to balance total amplitude between groups, processing the reference first and then the others by decreasing magnitude. Require every reference bin identical and recompute the relative inner product of the two normalized phase targets weighted by |h_j|. If its magnitude is below 0.92, no common 96 percent solution exists. Also report what the learned readout can do on all existing commands without reacquisition by substituting direct arithmetic. State which interventions delete evidence and which retain it.

Use one deterministic acquisition and one full reproduction, 900 process CPU seconds on acquisition, 512 calls per policy per installation. Log training, interval contradictions, chosen mixtures, commands, bounds, decisions, timings, memory and grades. Require exact cold replay from stored bins and direct response-row agreement. Abort for safety or archive discrepancies. Report the supplied tasks and optimizer separately from the learner's output. No threshold tuning.
