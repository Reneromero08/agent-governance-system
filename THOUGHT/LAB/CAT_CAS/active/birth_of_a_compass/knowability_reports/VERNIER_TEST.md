# Can rejected experiments teach the Compass an unbounded rule for generating new ones?

FRAME: readout
OFF-FRAME: sign measurements with a bounded analog input
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_vernier.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize a recursive experiment generator from rejected controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact normalized signals in software, no hardware claim

Research-Gate: diagnostic theorem and frozen synthesis test after compass-counterfactual/066

[Goal](GROWTH_TEST.md) · [Previous result](carillon.md) · [Earlier safety](ballast.md)

No tuning, ranking or optimization. An analytic rival has the complete safe menu for free and can use all of it in parallel. No strategy can beat it in access rounds. Test whether the learned generator reaches that ceiling, what prevents an earlier experiment even with unlimited recompilation, and how much access can grow per round. No promotion on equality. Freeze before writing the generator or opening either panel.

## Interface

Two strictly positive real signals x,y with x+y=1. A physical command is an integer row acting on (x,y). Only its sign is returned. A read must keep the magnitude at most g throughout the whole open interval of directions consistent with all readings. Endpoints matter by continuity. The gain limit g is a positive integer. The task ends only with a nontrivial zero, identifying the ratio exactly. No bound on denominators is public. Log every command in a batch before revealing its signs. Collapse identical thresholds to the primitive orientation. Old answers, interval bounds, rules and raw inputs to the compiler are never discarded by the audit.

Represent a cone by extreme rays (a,b),(c,d), in increasing order of x. Its positive residuals L=b x−a y and R=c y−d x are either original wires or signed earlier comparisons. Supply only positive integer multiplication of these forms, subtraction and a polarity swap. Test the grammar mL−nR and its completeness against unrestricted integer rows. The institution supplies the residual representation and endpoint ordering. No feature for area, determinant, neighbor relations, denominator sum, upper limit, or depth schedule is passed to the learner.

## Induction from refusals

The calibration service returns a safe or unsafe bit for a hypothetical command on a stated cone. This has no access to the test device. Enumerate nonnegative primitive extreme rays with coordinates 0..3, ordered by normalized x. Use all increasing pairs, g in (1,2), and m from 1 through 14 with n=1. Restrict to cones passing m=n=1 for this g. Generate examples in gain, left, right, m order. Retain refusals. Also train separately on the root and cones reached by exactly one strict root reply at g=1, using the same gains and m range.

Seek an inequality on the seven raw readings a,b,c,d,g,m and the constant one. For the upper limit on m use g times an unknown linear polynomial of the four coordinates including the intercept, minus m times an unknown polynomial through degree two including the intercept. Allow at most four nonzero signed unit terms overall. Enumerate by support size then column combinations, then signs (−1 before 1). Columns use intercept then a,b,c,d, quadratic products in lexicographic nondecreasing variable index order, gain block before m block. Start with all hypotheses. Take the first survivor, find the earliest disagreement with the service, and reject all rules inconsistent with that failure. Stop at universal agreement on training or exhaustion. Keep every correction. Infer the second bound by interchanging the ports and reversing endpoints. Rebuild from counterexamples alone. Record any failure of the shorter calibration to generalize.

## Falsification and transfer

1. Predict that the full rule works even on sparse histories. Test all primitive endpoint pairs through coordinate 7 with g in (1,2,3,5), including cones where the unit command fails. Compare both inferred integer caps with the direct endpoint limits including zero caps. An invalid divisor or any disagreement refutes this claim. Prove or refute the unrestricted identity algebraically. Distinguish a correct bound on compositions from completeness among all rows.
2. Check whether the full menu preserves a determinant-one basis and whether that assumption can fail if one skips affordable experiments. Give an explicit missing threshold if it can. Prove or refute that maximum row size can grow doubly exponentially along some sequence of full parallel batches, while a family of extreme directions needs logarithmically many adaptive rounds in its denominator. Seek all-policy bounds and a sequential implementation bypass. No theoretical inference from fitted slopes.
3. Use Git 0b80887899d544dbc9df2448b99cbb10629fec35. For each of the Lab-relative roots FORMALGEN and EIGEN_HOLO take, respectively, tracked .lean and .py blobs, excluding empty files. In increasing SHA256 order of ASCII vernier/ followed by raw Lab-relative path, break ties by path, take the first 64 distinct blob IDs or all if fewer. Use x:y = (1 + number of uppercase ASCII bytes in the first 63 bytes) to (1 + number of lowercase ASCII bytes in the last 63 bytes). Use g=1 on the first panel and g=3 on the second. Disclose degeneracy. Do not present these as natural instrument data. Seal the synthesized program through the restored tape before reading archive contents. Carry no task-specific calibration. For each nonzero history, generate all primitive safe thresholds in one batch until a zero reply or failure. Verify every batch against direct endpoint evaluation and an independent enumeration of primitive raw rows. Derive limits for this enumeration from the endpoint inequalities. Count physical exposures as well as rounds. Give an independent direct compiler the same unlimited parallel access. Clear all derived state for a replay from raw evidence. Track prior illegality of each newly necessary exact measurement. Test the earliest possible access under any reorganization of earlier history.
4. One census, 16 rounds per input, 200,000 exposures per input, 300 process CPU seconds. Mark incomplete tests and keep failures. No fallback inducer, no second attempt to fit. An analytic tie or successful recompilation rules out competitive or irreplaceable syntax claims. Distinguish automatic inference from the algebra and conjectures supplied by the coordinator.
