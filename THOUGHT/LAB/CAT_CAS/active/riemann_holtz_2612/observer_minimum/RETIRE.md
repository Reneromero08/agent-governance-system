# When an input changes which answers are still owed

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: adaptive_output_retirement
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
REPRO: python3 -B -W error retire_check.py --verify
Research-Gate: diagnostic theory and falsification, three rounds only

**Persistent Lab goal · Codex-KB151-Audit · C-Wall 2.** Can a computation
change what matters as it runs and permanently discard the rest with
exact restoration? Grant arbitrary addressed write-once output with no
readback. Count every live configuration bit, setup and recovery. Look
for a fixed power saving over sqrt(T) in total workspace, not just fewer
pending answers. General simulation still required for a crossing.
Pure diagnostic. No tuning. Stop after three rounds.

## Ten-line screen

1. Each partial input defines a set of possible final answers.
2. An output coordinate constant across that set may be emitted now.
3. Erase its value forever. Keep its place as a tombstone.
4. A live coordinate retains its truth table on the remaining inputs.
5. Restriction after a probe may settle new coordinates.
6. Compare histories by their remaining obligations, including addresses.
7. Use injectivity to test whether adaptive orders evade the bound.
8. Count arbitrary dirty seeds because their original values are owed.
9. Implement the last two probes with direct completion and adaptive choice.
10. Test permanent erasure separately from savings at peak.

## 1 · All orders

At balanced widths 4, 6, 8, 10 and 12 enumerate every input subcube
at each unread count. Include seven head bits. Measure residual
multiplicities after immediate retirement. Bound the number of states
necessary even with adaptive probe order, delayed writes and any
number of restored dirty bits. Compare fixed prefix order. Seek a
counterexample using an injective streaming control and a worst-case
family. No table from this census goes to the solver.

## 2 · Actual retirement

Read the prefix once, branch over the four completions without seeing
either missing input. Choose the next bit minimizing the larger live
count after its two outcomes, ties by lower address. Compare fixed
order. Erase constants, then restrict again. Use an arbitrary borrowed
bit to orient the final two alternatives and restore it. Disable repair
and corrupt orientation separately. Exhaust balanced widths 2..10,
both seeds, matched clean, fixed-order and direct. Verify that flipping
a retired value in the sink cannot change future writes or restoration.
Test the frozen unrestricted harness.

## 3 · Transfer and stop

Use eight fresh low-bit-first words from Random(22053505) at each of
8, 16, 32, 64, 128 plus zero, one and alternating. Replay complete
answers independently. Compare peak including preparation, pending
payload and address bookkeeping, source probes, gate work and repair.
Report the distinction between one-pass bounds and arbitrary rereads.
Stop regardless of outcome. No hardware dependency.

OFF-FRAME for a complexity crossing.
