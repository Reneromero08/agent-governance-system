# What changes when the exact drift is required?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B resolution.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 compare the number of installed observers for partial and full recovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays

This exploratory extension follows the [nine-reply result](README.md)
at `f7b322b2`. Keep all assumptions except the target. Require the
controller to recover both A and d with at most one erroneous reply.
Measure installed copies separately from worst reply depth.

In preliminary search a ten-reply tree reused some pivots more than
three times. A smaller search suggested that a pair of drifts 16
apart could already obstruct full recovery. Check the resulting
conjecture before treating this as a positive result. Each of the
15 such pairs needs at least seven copies across its two pivots.
Together with three copies at the remaining pivot that would mean
at least 108 installations even with adaptive requests.

Attempt a Lean proof for arbitrary adaptive depth and an independent
enumeration of all binary decisions on a quartet. Add a fourth
copy at each of the first 15 pivots using the prior training rule.
Try three binary predicates per pivot. Separate its two primary
settings with all three. Give neighboring and more distant drifts
different intermediate signatures. Use the extra copy for a
membership test modulo 32. Check minimum Hamming distance and
recover the setting on every clean and single-flip input. Validate
at the original pulse interface with fresh operands and permutations
at seeds 2481000 and 2481001. Count reused messages separately.
An optimum number of copies would leave the best possible adaptive
reply depth at that size open.

carrier: catalytic_tape
geometry: separation of neighboring residues by single-use binary reports
tape-native loop: borrow, disturb, extract, restore, calibrate, compose, compare, replay
repro: python3 -B resolution.py --check
hardware dependency: none
