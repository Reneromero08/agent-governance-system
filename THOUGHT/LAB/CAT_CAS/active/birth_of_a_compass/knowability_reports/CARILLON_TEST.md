# Can a failed separation generate a reusable vector experiment?

FRAME: readout
OFF-FRAME: rational vector measurements through calibrated mixtures
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_carillon.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn an inferred measurement code into successive new inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software readout on archive-derived matrices

Research-Gate: diagnostic preregistration for compass-counterfactual/066

[Plan](../../../../_research/gates/compass-counterfactual/066.plan.json) · [Previous choice test](facet.md) · [Earlier interference](interference.md) · [Moonshot](GROWTH_TEST.md)

## Why change the problem?

In 065 a direct rule reproduced every learned action. Here no possible-world list is available. A sensor measures several unknown linear processes together. A corrected answer becomes a new input before the observer knows what it will do. Check three claims separately. Did the observer acquire an operation collectively cheaper than separate reads? Must any exact observer iterate feedback? Can the proposed synthesis outperform direct joint constructions?

## Interface

Work over rational vectors of dimension 448. A device has 48 settings. A calibration exposure returns one row C[i] = (t, a1, ..., ak). A data exposure sends an arbitrary vector x to setting i and returns

    t T x + sum_j aj A_j x.

T and all A are fixed, otherwise unrestricted unknown matrices. There is no input-dependent noise. A setting may be reused. Charge all 48 calibrations once to every method. Require every column of X, TX, ..., T^8 X where X contains the first eight unit vectors. No giving the learner the archive, example laws, world identifiers, intermediate corrections, T or the leakage matrices. Issue one full eight-column block of commands before seeing any responses for it. The learner receives only the decoded outputs and the public exposures. The audit also grants an arbitrary rival the ability to reorganize batches.

A code for d requested vectors uses one column g per vector with an entry for each setting. At setting i submit the linear combination of inputs with those coefficients. Recovery is possible precisely when the columns t*g are independent modulo the span of all aj*g. Each product is pointwise. This rank test, elementary arithmetic, and linear decoding are supplied. The learner chooses the g programs. Reuse a linearly independent subset of response rows sufficient to span the entire joint design. Price its cardinality. Permit no hidden table reads. Keep calibration and code in .holo.

## One frozen construction

Begin with the constant one as the first g. For each retained g, take g and each measured signature c*g for c a calibration column. Combine with one calibration column by multiplication or division in either order, skipping zero denominators. Preserve this order, breaking further ties by parent index, signature index (bare first), calibration index in table order and operation (multiply, signature divided by column, column divided by signature). Remove duplicates up to overall scalar by keeping the first spelling. Test each addition for a target collision. Keep the feasible candidate with the least resulting joint rank, ties by first occurrence. Rebuild from scratch on failure to replay. Use the largest successful prefix as a batch and repeat on remaining columns up to a total of eight. A failed first column, nonrecoverable choice or certificate error stops the run.

Use projective column normalization and integer linear algebra. The proposer may work modulo 1000003 for speed. If used, verify the selected full codes by exact rational elimination including all unselected settings. Treat any rank or decoding mismatch of a selected code as a failed control. No argument of optimality from search alone. Record attempts, rejected collisions, selected expressions, ranks and recursive depth.

Competitors with the same exact decoder and price include the following.

* Separate projections. Decode each direction alone by a basis of calibration rows.
* Every ordered ratio of distinct nuisance columns. Take powers from degree zero through seven.
* For every choice of nuisance denominator and every permutation of the remaining nuisance coordinates, use all monomials in their ratios in order of increasing total degree, then lexicographic nondecreasing tuples of variable indices, stopping at eight.
* Remove recursive reuse. Run the same candidate search but permit only the original constant as a parent. Retain all calibration and do the same linear decoding.

For each analytic list use the longest valid prefix and restart at the first coordinate of that list when necessary. Use the best per device including the separate and ablated codes. No other optimizer. Calibration is identical. For each arm certify the linear decoder, which verifies every rational input simultaneously. Replaying the live program from bare calibration must reproduce all commands. Separately try coding by the live spelling after deleting promoted expressions but allowing free materialization of equivalent coefficients. If it works, no causal claim for stored syntax survives.

## Sources locked before opening

Use Git dc573c2f207957ef581384578bbef0831051f6ff. Source data are bytes, never executed. Sort tracked blobs under CAT_CAS/active by SHA256 of ASCII carillon/ followed by the Lab-relative path bytes, tie by path. Keep .md, .py, .lean and .json, excluding AGENTS.md. For each file concatenate bytes from offset 16384 through at most 8192 more bytes. Across the seven devices in order consume consecutive nonoverlapping (k+1) blocks of 448 squared bytes from that stream per device. Map bytes to integers by subtracting 128 and reshape row major, T first. Store enough path, blob and range evidence for independent reassembly. These are controlled linear operators on archived data. Do not infer performance on natural sensors.

Use Python Random(seed) separately. First the unscored two-interference control, seed 6600, then the two panels with k=3 and k=4 and seeds equal to panel suffix plus 0, 1, 2. Set r to the row index from 1 to 48. Per row draw t uniformly by randint(1,997). For seed ending in zero use nuisance columns starting with 1, followed by k−1 independent randint(1,997) draws, except for 6600 which uses (1,r). For seed ending in one use powers of r with exponents (0,1,4,6) truncated to k. For seed ending in two use (0,2,5,9) likewise. Present columns in this order. The proposer never receives the formulas. For unseen targets exposure count dominates the registered gate. Also disclose all computation, activation sizes, stored forms, encoded bytes and timing. Enforce one census, 400 exposures per device including calibration and 900 CPU seconds for the measurement. No promotion on incomplete results.

## Proof and causal controls

For k=2 I predict that ratio powers give a rank 2d+1 design through d=8 and that 2d+1 exposures are necessary for one fresh simultaneous full block, even with arbitrary replanning. A universal policy can only stop when every target functional belongs to its measured span. Project onto the nuisance coordinates. If their rank were d, their input vectors would split by leakage ratio. Test this reasoning against repeated settings, exterior probes and arbitrary reconstruction.

For each block retain every older exposure. Seek a rational row functional killing all older commands and equal to one on a new requested column. Adding a rank-one perturbation to T then preserves the transcript including the columns generated so far, but changes the next answer. Check exact rank of the complete trajectory. Test simultaneous suppression of feedback by constructing an adversary for arbitrary deterministic universal policies with fewer than eight batches at the live exposure budget, granting even unmixed outputs. The argument must allow earlier data and any redesign. Separate the need on some continuation from a necessity on the observed archive. Arbitrary priors or knowledge of archive bytes invalidate this argument.

The design, rank scorer, amplitudes, controls and target are supplied. We claim no independent invention of the search algorithm, no mandatory uniqueness of a formula, and no physical hardware gain.
