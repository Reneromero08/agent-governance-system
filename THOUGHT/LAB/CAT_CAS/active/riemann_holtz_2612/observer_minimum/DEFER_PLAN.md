# Spend the whole field before observing

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B defer.py --verify
Research-Gate: diagnostic prospective comparison for observer-minimum/016

OFF-FRAME for discovery. Chain the exact [015 decoder](RETURN.md)
without selecting a message between stages. This is nested pattern
scoring. The next question concerns patterns in the prior decoder's
phase preferences. It is not a claim of better sender recovery.

Start with N binary samples whose two leaf costs are (x,1-x).
At each stage evaluate ALL 2N signed parity hypotheses under the
same aligned block inversion cost of two. For the next stage take the
entire pair of costs at every pattern k as the costs of choosing its
normal or inverted phase. No hard decision, new evidence or renormalized
binary input. Emit the cheapest message 2k+b and its exact total cost
only after R complete stages. Break ties by smallest message. Use 32
and 64 sites and R=2,8. A cost at depth r is at most N^r by choosing
no inversions, so an unsigned 64-bit score suffices.

A common base at a leaf adds to every score at the next stage. Carry
the sum of minima plus every signed difference trit instead of storing
2N wide scores. Equal nonzero gaps have magnitude two after the first
layer. A sum/difference gate on trits is its own inverse. Count both
nonzero operands once for the sum over both branches and multiply by
the number of remaining frequencies. This gives the total added cost
without choosing any intermediate winner. Undo layers in reverse order,
remove the same contributions and divide out N to restore the prior
base exactly on reachable states.

Measure a packed phase chain with complete final field, both with
and without a full inverse. Compare to explicit propagation of every
pair with shared offsets removed, and two direct implementations
allowed the same packed intermediate evolution and a fused terminal
lookup for the winner (looped and fixed length). Lookups may tabulate
four/eight-trit blocks and final choices only. Direct has no obligation
to undo its own clean scratch. Report the direct forward and reversible
totals separately. Also time an exact early observer that computes
each intermediate winner without changing the live field. Require its
terminal output unchanged. Compare early-read cost with the matched
deferred method. No output feedback in the main paths.

In diagnostic passes check every stage against independent cost
propagation. At the first handoff preserve the true scalar base and
only the winning phase preference, erasing every other trit. Count
changes to final message separately from changes to message or cost.
Find two inputs with the same early message and cost that later
separate, and quantify ambiguity in a complete small input space.
Check for repeated fields and short periods. Complement the input
and guards on matched runs, with tied signs handled by the oracle.
Check restored inputs without sourcing the inverse from a copy.

Six fresh reduced-priority headless QEMU boots 16511 through 16516.
128 jobs per boot and cell. Uniform words and planted parity words with
N/8 distinct point flips. Rotate arm order, reverse on alternating
boots. Equal 224 stack/work bytes plus 32 general register bytes per
arm, zero dirty bits and at most 61,568 common read-only bytes.
Time workspace setup, dispatch, input access, propagation, tables,
64-bit accumulation, output, return and inverse where applicable.
Record common verification and any additional return checks. Exclude
fixture generation, independent truth and trace construction, separate
interventions, boot and logging. Count fixed table generation separately.

Two fixed variants, one batch. No local tuning. Eliminating R-1
intermediate score selections could avoid most readout work. The
strongest direct rivals get that option too. Compare fastest eligible
phase chain to fastest direct per boot and cell. Require five percent
lower time after maximum deviation from median on every stratum.
Fail on any wrong result, return or guard or if early erasure changes
fewer than ten percent of complete answers on either uniform size
at either depth. A cheap observer is not evidence of an intrinsic
geometric speed advantage.
