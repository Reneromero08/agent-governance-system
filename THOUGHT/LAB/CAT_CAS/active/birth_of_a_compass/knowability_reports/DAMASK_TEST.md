# Can a detector repair what it forgets before the next task?

FRAME: readout
OFF-FRAME: one-pass observation of the Repair Geometry sensor
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_damask.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, preserve downstream decisions by revising the measurement itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with the published simulated sensor

Research-Gate: diagnostic preregistration for compass-counterfactual/059

[Plan](../../../../_research/gates/compass-counterfactual/059.plan.json) · [Earlier compression audit](../../../../_refactor/COMPASS_COMPRESSION.md) · [Original trials](../studies/cooperation/repair_geometry/NOISY.md) · [Recovering lost distinctions](salvage.md)

## Handoff

Use the unchanged Repair Geometry software experiment, including its exact lower-order calibration, designed four-site intervention, twelve sensor hits thresholded at three per site, twelve-bit prediction rounding and held-out Brier Gram. Recover the eleven directions from the public prior. Let each event deliver eleven thresholded bits in order of increasing site. A common read-only program maps (site, state, incoming bit) to a new four-bit state, initially zero. Each event starts fresh. Only the last state can leave the instrument. Give the receiver its accumulation and the calibration, with no access to discarded inputs. One table has at most 11 times 16 times 2 entries of four bits each. The sensor discriminator, clock, read-only tables, public calibration, offline construction and receiver storage are additional costs. There is no total memory, runtime or hardware claim.

Use panels 5900000 through 5900031 for local faults and 5900032 through 5900063 for balanced faults. For each chart freeze all programs from public calibration alone. Serialize and restore them before generating any session. Use private_repair.trial_data and the original designed action on all six hidden slots at 2048 events each, charging all six. Pair exact inputs across arms. Commit forecasts before using truth or slot identities. Score only the specified slot in each panel for the registered comparison. No tuning on other slots. Price every untested intervention of sizes 5, 6 and 7 uniformly. Compare estimation at fixed cost without the sequential alarm for all methods. No healthy-alarm inference.

## Generator

For each of the 2048 possible words let p be its mass at the center and y its eleven signed response coefficients divided by that mass, all from the public Instrument. A pooled cell has mass equal to the sum and vector equal to the conditional mean. For a complete program write F for the mass-weighted sum of outer products of its terminal vectors. The design loss is trace of A = inverse(I + 2048 F). This is the linear estimation risk proxy with unit prior covariance and noise evaluated at the center. It does not assume the secret list. For every arm use the mean of the observed terminal vectors times 2048 A as the estimate. Clip coordinates to the unit interval around zero and round to nearest multiple of 1/4096 with ties to even. Use the original physical-coordinate transform only in grading.

Start with a conditional Ward program. At each site form bins by incoming state and new bit. Give each bin the table of joint masses and signed coefficients indexed by the entire unread suffix. Merge the pair losing least trace of F summed over those suffixes until at most 16 bins remain. Keep the lower bin label. Densely number survivors in label order. Use state times two plus bit as input label. Ties in merge cost rounded to 14 decimal places favor lexicographic order. Unreachable entries default to zero.

Revision uses the complete current program. At a site hold the remaining transitions fixed. Each reachable input bin may route to any of 16 states. For each original word compare its own y to the terminal centroid it would reach by that change. Minimize the sum within the bin of p times the squared norm of this difference transformed by the current A. Use zero for an empty cell. Resolve costs rounded to 16 decimal places by lower state. Propose all bin changes at this site simultaneously. Recompute F and accept only if the full design loss drops by more than 1e-12. Sweep sites from last to first. Repeat until a whole sweep is rejected or eight sweeps are used. Record all accepted programs at sweep boundaries. No teacher-specified state targets, fault labels, holdout actions or later sensor outcomes. This is program synthesis with supplied primitives, objective and update rule.

Controls use the initial program, the result of just the first sweep, ordinary score quantization with identity replacing A in the distance and trace F as the maximization criterion (same acceptance tolerance and sweep cap), and direct last-four-bit memory. Report unrestricted 2048-word performance with the same estimator and count the original exact likelihood classes. The latter requires additional state or raw access. Include full offline and replay costs. One frozen attempt. No hyperparameter sweep.

## Tests

At one cut and on three distinct raw prefixes with one common unread suffix, require three consecutive sweep snapshots including the initial program where appropriate. In the first, all three prefixes enter the same state. In the second exactly two agree, with the separated prefix reaching a different terminal conditional vector. In the third all three prefix states and terminal vectors are distinct. All three terminal vectors must also be distinct in the final program. Test vector distinctions by exact integer proportionality of pooled likelihood rows. A decoder that keeps the older state, even with the entire unprocessed suffix, prior models, program tables and arbitrary downstream recompilation, cannot recover the indicated distinctions. No earlier raw bits survive outside that state. This tests successive changes of expressible measurements. It cannot exclude a different cold program, prove necessity of the training order, or show that the sensor depends on three particular words.

On that chart require exact terminal response rank eleven, certified by a full modular minor. Any three-bit terminal message has rank at most seven by normalization. Verify conjugation by reversing all 16 internal names and adjusting start, transitions and output. Independently recompute all terminal words and sealed estimates. The gate requires at least one witness in each family, zero control errors, and a saving of 10000 parts per million of the center loss against the best entire baseline in each family. Paired dispersion is descriptive. Report full scores even on a miss and STOP_LOCAL_TUNING.
