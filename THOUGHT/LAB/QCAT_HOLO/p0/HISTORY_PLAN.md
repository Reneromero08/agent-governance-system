# P0.2 · Can conserved counts generate a joint history?

Research-Gate: diagnostic construction and one exact falsification pass. No tuning or performance promotion.

Freeze before implementation, 2026-12-26. [Goal](GOAL.md) ·
[P0.1 open entries](GEOMETRY.md) · [prior adaptive guesses](../../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/GLOBAL_STREAM.md).

The previous proposals used unrelated guesses on inter-block reads or on
returns after departure. Test a new joint law. On each side of each head,
remember the number of departed cells and their total ones. A move deposits
the written bit behind the head. On returning, draw without replacement from
the side entered. Resolve first visits from the immutable input, stationary
reads from the last write and within-block repeats from the compiler. Adapt
to the actual directions. Never supply a route, forecast, true row, oracle
or saved history to the law.

**Prediction.** These four counts of ones and their populations should
produce normalized, correlated proposals with positive probability for
every true path. A uniform segment should force every returning symbol.
Counts alone should lose the order of a balanced segment. In a one-head
out-and-back pass with identity writes, width w divisible by four and
2w−1 transitions, predict valid probability 1/binomial(w−1,k) for k ones
among the w−1 cells left behind at the turn. Try to refute this prediction.
If it holds, a single balanced pass already costs order w bits of probability
loss. Do not tune the counters or block size.

## One bounded test

1. Keep the four-step [compiler](geometry.py) at Git blob
   `10b5e14da78ea0c2b2f94564ab7ed1eb5e070e86` and the [Wall harness](../../CAT_CAS/active/c_wall_2_multitape/moonshot_core/core_wall2_harness.py)
   at `dd4fcc1684128fd5be6e134443a831a6b67fcffa`. Expose the unfiltered
   transition distribution independently of the verifier. Sum all paths
   before checking joins on every paired input of widths 1–3 at horizons
   0, 4 and 8. Check exact normalization, support and full output. Include
   an ambiguous order case even if small S5 examples never branch.
2. For larger runs use a separate exact prefix verifier. It may pay for a
   packed row per tape. Compute the original probability of the unique
   valid path without renormalizing after rejection. Validate every retained
   read, write, controller, head, local edge and final answer independently.
   Compare against exhaustive unfiltered enumeration above. Reject a forged
   entry controller, motion and read. Contrast with a broken verifier that
   loses a prior write. Preserve the 19-case regression.
3. Run the immutable coupled evaluator on its widths 8, 16, 32 and 64.
   Use two new programs with 11 and 31 states from seeds 26122101 and
   26122102 via the P0.1 row protocol. Use input seed 26122103 in program
   order at widths 6, 13, 27 and 53 with two pairs per width, T = w²+1.
   Include both full output and the low bit. Test the identity sweep on
   all left inputs of widths 4 and 8, then homogeneous and alternating
   inputs at 16, 32 and 64 with right input zero. Use the constant low-bit
   answer and read-only identity as the specialized comparator there.
4. Any missing support, bad join, changed output, incorrect probability
   or failed control fails the implementation. Stop after one construction
   and its independent checks. Record losses and costs. Reject a workspace
   claim immediately if a dense verifier, linear b or other compulsory term
   survives. Any empirical optimization would need a new registered plan
   and a pass of the Lab gate on fresh cases.

## Cost contract

Report b = −log₂ P(valid) using exact rational products with integer bounds.
Charge the proposal state, controller, local records and enumeration stack,
read-only inputs, table construction, symbol accesses, local expansions,
exact arithmetic including intermediate denominators, verification, output,
restoration and host time and memory. Separate the cost of measuring b from
answer-only execution. Give ordinary execution the same program and inputs
with no obligation to generate proposals. Keep the [signed check](../../CAT_CAS/active/c_wall_2_multitape/catalytic_2026/GLOBAL_STREAM.md)
separate. No supplied tensor decomposition, free advice, external randomness
in the exact evaluator or additional dirty bits.
