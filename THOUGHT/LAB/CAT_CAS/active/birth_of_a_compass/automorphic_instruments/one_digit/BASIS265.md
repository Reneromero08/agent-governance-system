# Describe a price by the equations that define it.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh decode265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[The delivery bill](pick265.json) / [Same reader, 103 times](pick264.json)

## Send equations instead of their solutions

The 102-site time list saves one measurement, but transmitting a
seventh line costs more than the measurement saved. A shared
linear program would make its coefficients free to recompute
only under a shared solver convention. Try transmitting the
active equations instead. The decoder knows the finite model,
the price directions and the error contract. It has no LP,
fitted prices, schedule lookup, proposal file or wave readings.

At a vertex of the absolute-error price program, suppose k
time prices are nonzero. The gain condition supplies one
equation. If k-1 coordinate residuals vanish independently
then the k unknown prices are determined. These equalities
are only a proposal mechanism. There is no assumption of
exact vanishing, optimality or uniqueness for the LP output.
The public proof uses the residuals of the actual reconstructed
and rounded prices on **all** coordinates.

Keep both published schedules, the full 14-bit time format,
four-bit count and unsigned eight-bit angles. For each row
send a flag and try the compressed form. Send k in seven bits,
then the lexicographic ranks of its k time indices and k-1
smallest absolute residual indices (break ties by index) in
their respective fixed-size subset alphabets. Use the ceiling
of log2 of the binomial count. Rebuild the square system with
the zero-sum equation. Solve by ball arithmetic, round using
floor after adding one half, recenter at the largest absolute
integer, and compute the certified strip again. Use only rows
whose reconstructed strip price is no greater than the original
integer price, otherwise record the failure and use the literal
40-bit nonzero format with a bitmap. One flagged literal per
row guarantees a fallback under the shared old format.

For each schedule freeze the bitstream and the selected rows.
Then independently decode from the bitstream and public model
alone. Verify all strips and the final diameter with two ticks
of delivery reserve. Only then compare derived costs with
both uncompressed instruments. Keep byte padding, the old
63-bit signed log tick and the 81-bit return. No fresh
measurements. Replay on the three already graded columns at
each size for compatibility. The estimate must agree bit for
bit where previously returned. Those columns are known.
The same laws apply to every accepted column. The difference
between sample and setup costs is the target.

Predict at least five reconstructed lines per design, a setup
shorter than 4,000 bits per schedule, and that the 102-site
design becomes cheaper than the compressed 103-site design
within five deployments. If any fail, keep the result.
No optimality claim. No new bands or observer power. The
shared arithmetic and CPU time to solve the systems replace
some communication. The proposal and those computations are
offline. No source or answer is free side information.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh decode265.py --check
hardware dependency: none
