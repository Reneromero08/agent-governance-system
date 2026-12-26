# Can a reader send a useful forecast with no shared coordinates?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm

Register after the [first validation scores](gains.json). The restart
control beat further updating after phase changes. Restricting deployment
to the original direction left most of the gain unclaimed. Test a
different idea on fresh charts. Can we generate every plausible alignment
of prior experience, then let the recipient's own data weight them?

[Hidden stride](../hidden_stride/README.md) used two trusted matches.
Here the readers get no matches, common names, time order or exposed
phase offsets. They do share a hardware model, algorithm and a
**restricted alphabet** of faults. Each bias vector has five +1, five
-1 and one zero, with a uniform prior over all such vectors. The
restrictions and costs apply to all message arms and controls.

## Before new data

The earlier Gram matrix has largest off-diagonal magnitude 256 on
offset differences of two. Try to recover an undirected cycle from
these entries in each reader's own basis. Fix the signs by requiring
the strongest edges to be negative. Check that the remaining coordinate
ambiguity is exactly rotation, reversal and global sign. Bound the
number of possible signed permutations preserving the Gram matrix and
exhibit matching physical relabelings preserving the calibration table.
The [compression control](../../../../_refactor/COMPASS_COMPRESSION.md)
may pool sensor replies after testing exact equality.

Generate all permissible words on this cycle. Partition by these
symmetries and sort by the lexicographically least representative.
I predict 2,772 words in 71 classes, 16 with 22 members and 55 with 44.
If the count holds, a fixed seven-bit index distinguishes every class.
This is a protocol for transmitting an orbit, with no absolute phase.
It assumes both readers have the codebook rule. No broad compression
claim is intended. Record if this geometry cannot be recovered or if
the code does not fit.

## Fixed comparison

Use 128 paired trials with the exact calibration prior and eight pairs
with the fully paid prior, in that order. Reader panels are 1,400,000
plus twice the pair index plus 0 or 1. Use the same anonymous naming,
calibration and learned probe as the parent. For each pair i, use
NumPy default_rng [792400,i] to permute [1,-1] repeated five times
and a final zero. Draw the recipient's shift in 0..10, reversal flag
and sign flag in that order from the same stream. Apply optional
reversal, then roll, then optional negation. The two readers share
only the underlying orbit. Each gets independent sensor data. Use
the parent forward draw convention with [792401,panel] and borrow
each path with [792402,panel]. For exact calibration use the usual
[792381,panel+1]. For paid calibration retain the 55 pairs and
one triple, reporting support mistakes and refusal.

The sender gets 2,048 trials, with a second analysis stopping at 256.
Sum the likelihood of all words in each class and send the index
of the largest mass, ties to the least index. The recipient uses
likelihood-weighted means within that class. For a skeptical reader
put half the prior mass on that class uniformly and half on all
words uniformly. Use the identical rule with a stale packet from
the next pair in the same cohort, wrapping at the end. Stale packets
can match by chance. Compare with the uniform prior over all words
without a packet. At equal total readings let an unassisted recipient
spend the sender's allowance on additional local trials. All forecasts
are clipped to the cube and rounded to 12 binary places. Use
log likelihoods up to a common offset.

Recipient checkpoints are 0, 8, 16, 32, 64, 128 and 256 trials.
For the equal-total control collect 2,304 trials once and use
the relevant prefix. Each trial costs 132 binary readings. Count
the seven-bit payload separately. Report calibration per reader
and the cost of training the source separately from reuse.

Primary comparison is true sender versus no message on supplied
calibration with **32 recipient trials and 2,048 source trials**.
Score on every unseen intervention of sizes 5–7 as before, with
paired differences by chart. Also report the short source, wrong
packet, skeptical rule, equal-total control and paid cohort. Include
zero trials as a test that the shape message gives no signed forecast
without local evidence. Seal packet indices, forecasts, path digests
and calibration receipts before attaching physical coordinates, checking
which codes were right and pricing future predictions. Verify the
likelihood computation separately. No uncharged oracle for alignment
or trust is allowed.

## Next step

carrier: catalytic_tape
geometry: half-spaces of future gain within an eleven-dimensional cube
tape-native loop: borrow, XOR phase changes, read, reverse, verify, decide
repro: python3 -B run_validation.py check
hardware dependency: none
